"""Colab T4 GPU embedder for full MMSD2.0 (24,635 images) at vt=280 (256d int8).

Supports sharding across N runtimes (--shard-idx / --num-shards) and resumable
chunk checkpoints (--chunk-size 2000). Uses fp16 forward + float32 mean_pool
with automatic OOM batch-size fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

HERE = Path(globals().get("__file__", "/content/run.py")).resolve().parent
for cand in ("/content", str(HERE)):
    if cand not in sys.path:
        sys.path.insert(0, cand)

from _vt_common import (  # noqa: E402
    DATASET_CFG,
    DATASET_ID,
    MODEL_ID,
    MRL_DIM,
    quantize_256d_int8,
)

VT_BUDGET = 280
SPLITS_ORDER = (("train", 0), ("validation", 1), ("test", 2))


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Mean-pool hidden states in float32 over non-padding tokens (256d)."""
    h32 = hidden.float()
    m32 = mask.unsqueeze(-1).float()
    pooled = (h32 * m32).sum(dim=1) / m32.sum(dim=1).clamp(min=1e-9)
    return pooled[:, :MRL_DIM].cpu().numpy()


def _load_model() -> tuple[Any, Any]:
    """Load google/embeddinggemma-2 in fp16 on CUDA with max_soft_tokens=280."""
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    proc.image_processor.max_soft_tokens = VT_BUDGET
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()
    return proc, model


def _encode_batch(
    proc: Any, model: Any, imgs: list[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one batch of PIL images into 256d float32 and seq_lens."""
    rgb = [[im.convert("RGB")] for im in imgs]
    inp = proc(
        text=[proc.image_token] * len(imgs),
        images=rgb,
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        out = model(**inp)
        embs = _mean_pool(out.last_hidden_state, inp["attention_mask"])
    seq = inp["attention_mask"].sum(dim=1).cpu().numpy().astype(np.int32)
    return embs, seq


def _encode_oom_safe(
    proc: Any, model: Any, imgs: list[Any], bs: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode images with automatic batch-size halving on CUDA OOM."""
    embs_l, seq_l, i = [], [], 0
    while i < len(imgs):
        sub = imgs[i : i + bs]
        try:
            e, s = _encode_batch(proc, model, sub)
            embs_l.append(e)
            seq_l.append(s)
            i += len(sub)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[warn] OOM -> retry bs={bs}", flush=True)
    return np.vstack(embs_l), np.concatenate(seq_l), bs


def _build_chunk_plan(ds: Any, chunk_n: int) -> list[dict[str, Any]]:
    """Build deterministic ordered list of chunks across train/val/test."""
    plan: list[dict[str, Any]] = []
    idx, g_off = 0, 0
    for sp_name, sp_id in SPLITS_ORDER:
        n_sp = len(ds[sp_name])
        for start in range(0, n_sp, chunk_n):
            end = min(start + chunk_n, n_sp)
            plan.append({
                "chunk_id": idx, "split": sp_name, "split_id": sp_id,
                "start": start, "end": end, "global_start": g_off + start,
            })
            idx += 1
        g_off += n_sp
    return plan


def _save_chunk(
    path: Path, imgs: list[Any], labels: np.ndarray, item: dict[str, Any],
    embs: np.ndarray, seq: np.ndarray,
) -> None:
    """Quantize and save one chunk NPZ with explicit native_ids."""
    img_i8, img_sc, _ = quantize_256d_int8(embs)
    sidxs = np.arange(item["start"], item["end"], dtype=np.int64)
    gidxs = np.arange(item["global_start"], item["global_start"] + len(imgs), dtype=np.int64)
    nids = np.asarray([f"{DATASET_CFG}:{item['split']}:{int(i)}" for i in sidxs])
    np.savez_compressed(
        path, img_i8=img_i8, img_scale=img_sc, labels=labels,
        splits=np.full(len(imgs), item["split_id"], dtype=np.int8),
        configs=np.asarray([DATASET_CFG] * len(imgs)),
        native_ids=nids, split_idxs=sidxs, global_idxs=gidxs,
        source_keys=np.asarray(["positional"] * len(imgs)),
        img_widths=np.asarray([im.size[0] for im in imgs], dtype=np.int32),
        img_heights=np.asarray([im.size[1] for im in imgs], dtype=np.int32),
        seq_lens=seq,
    )


def _run_chunk(
    proc: Any, model: Any, ds: Any, item: dict[str, Any], bs: int, out_dir: Path
) -> tuple[Path, int, float, int]:
    """Run or skip one checkpointed chunk and return (path, n, sec, bs)."""
    p = out_dir / f"chunk_{item['chunk_id']:03d}_{item['split']}_{item['start']:05d}_{item['end']:05d}.npz"
    n_rows = item["end"] - item["start"]
    if p.exists():
        print(f"[skip] {p.name}", flush=True)
        return p, n_rows, 0.0, bs
    t0 = time.perf_counter()
    sub = ds[item["split"]].select(list(range(item["start"], item["end"])))
    imgs = list(sub["image"])
    embs, seq, bs = _encode_oom_safe(proc, model, imgs, bs)
    _save_chunk(p, imgs, np.asarray(sub["label"], dtype=np.int64), item, embs, seq)
    dt = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[done] {p.name} n={n_rows} {n_rows/dt:.2f} img/s dt={dt:.1f}s "
          f"bs={bs} vram={vram_gb:.2f}GB", flush=True)
    return p, n_rows, dt, bs


def _merge_shard(paths: list[Path], out_npz: Path) -> dict[str, Any]:
    """Merge this shard's chunk NPZs into a single compressed NPZ."""
    keys = (
        "img_i8", "img_scale", "labels", "splits", "configs", "native_ids",
        "split_idxs", "global_idxs", "source_keys", "img_widths",
        "img_heights", "seq_lens",
    )
    acc: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for p in paths:
        with np.load(p) as z:
            for k in keys:
                acc[k].append(z[k])
    merged = {k: np.concatenate(acc[k], axis=0) for k in keys}
    np.savez_compressed(out_npz, **merged)
    n_nan = int((~np.isfinite(merged["img_scale"])).sum())
    return {"n_images": int(len(merged["labels"])), "n_nan_rows": n_nan}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab T4 full MMSD2.0 vt=280 embedder.")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-size", type=int, default=2000)
    p.add_argument("--out-dir", type=Path, default=Path("/content/mmsd2_full_vt280"))
    return p.parse_args()


def _write_shard_meta(
    out_dir: Path, info: dict[str, Any], shard_idx: int, num_shards: int, wall: float
) -> None:
    """Write shard timing/status JSON and print summary."""
    meta = {
        **info, "shard_idx": shard_idx, "num_shards": num_shards,
        "vt": VT_BUDGET, "wall_sec": round(wall, 2),
        "throughput_img_per_sec": round(info["n_images"] / max(wall, 1e-6), 3),
    }
    (out_dir / f"shard_{shard_idx}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[shard-complete] {json.dumps(meta)}", flush=True)


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(DATASET_ID, DATASET_CFG)
    plan = _build_chunk_plan(ds, args.chunk_size)
    my_chunks = [c for c in plan if c["chunk_id"] % args.num_shards == args.shard_idx]
    print(f"[t4-shard {args.shard_idx}/{args.num_shards}] chunks={len(my_chunks)}/{len(plan)} "
          f"vt={VT_BUDGET} bs={args.batch_size}", flush=True)
    proc, model = _load_model()
    t0, bs, paths = time.perf_counter(), args.batch_size, []
    for item in my_chunks:
        p, _, _, bs = _run_chunk(proc, model, ds, item, bs, args.out_dir)
        paths.append(p)
    out_npz = args.out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}_vt280.npz"
    info = _merge_shard(paths, out_npz)
    _write_shard_meta(args.out_dir, info, args.shard_idx, args.num_shards, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
