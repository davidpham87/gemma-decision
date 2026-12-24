"""Colab TPU v6e-1 (PyTorch/XLA bf16) embedder for MMSD2.0 at vt=280.

Supports two modes:
  --mode bench2k : Embed the exact 2,000 stratified test rows (seed=42) to
                   measure XLA warmup + steady-state throughput & 24k ETA.
  --mode full24k : Embed all 24,635 MMSD2.0 images (train/val/test) in
                   256d int8 with checkpointing every 2,000 images.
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
    FULL_N,
    MODEL_ID,
    MRL_DIM,
    predict_full_runtime,
    quantize_256d_int8,
    sample_stratified_test_indices,
)

VT_BUDGET = 280
FIXED_SEQ_LEN = 320
FIXED_MAX_PATCHES = 2520
SPLITS_ORDER = (("train", 0), ("validation", 1), ("test", 2))


def _get_xla_device_and_sync() -> tuple[Any, Any]:
    """Return (device, sync_fn) for PyTorch/XLA TPU or CUDA fallback."""
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm

        dev = getattr(torch_xla, "device", xm.xla_device)()
        sync = getattr(torch_xla, "sync", xm.mark_step)
        return dev, sync
    except ImportError:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return dev, (lambda: None)


def _mean_pool_256(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool hidden states in float32 and slice MRL 256d on device."""
    h32 = hidden.float()
    m32 = mask.unsqueeze(-1).float()
    pooled = (h32 * m32).sum(dim=1) / m32.sum(dim=1).clamp(min=1e-9)
    return pooled[:, :MRL_DIM]


def _load_model(dev: Any) -> tuple[Any, Any]:
    """Load google/embeddinggemma-2 in bfloat16 with max_soft_tokens=280."""
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    proc.image_processor.max_soft_tokens = VT_BUDGET
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model = model.to(dev)
    model.eval()
    return proc, model


def _pad_dim1(t: torch.Tensor, target: int, pad_val: int = 0) -> torch.Tensor:
    """Right-pad tensor along dim=1 to fixed length for static XLA shapes."""
    cur = t.shape[1]
    if cur >= target:
        return t[:, :target]
    shape = list(t.shape)
    shape[1] = target - cur
    pad = torch.full(shape, pad_val, dtype=t.dtype)
    return torch.cat([t, pad], dim=1)


def _pad_vision_fields(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pad variable-length vision patch tensors to FIXED_MAX_PATCHES."""
    if "pixel_values" in out and out["pixel_values"].ndim >= 3:
        out["pixel_values"] = _pad_dim1(out["pixel_values"], FIXED_MAX_PATCHES)
    if "image_position_ids" in out and out["image_position_ids"].ndim >= 2:
        out["image_position_ids"] = _pad_dim1(
            out["image_position_ids"], FIXED_MAX_PATCHES, pad_val=-1
        )
    return out


def _prepare_static_batch(
    proc: Any, imgs: list[Any], bs: int
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Build static-shape CPU tensors (padded to bs, FIXED_SEQ_LEN, patches)."""
    n_real = len(imgs)
    padded_imgs = imgs + [imgs[-1]] * (bs - n_real)
    rgb = [[im.convert("RGB")] for im in padded_imgs]
    inp = proc(
        text=[proc.image_token] * bs,
        images=rgb,
        padding="max_length",
        max_length=FIXED_SEQ_LEN,
        return_tensors="pt",
    )
    seq = inp["attention_mask"][:n_real].sum(dim=1).numpy().astype(np.int32)
    return _pad_vision_fields(dict(inp)), seq


def _encode_batch_xla(
    proc: Any, model: Any, dev: Any, sync: Any, imgs: list[Any], bs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run one static-shape bf16 forward pass on TPU and return numpy."""
    n_real = len(imgs)
    cpu_inp, seq = _prepare_static_batch(proc, imgs, bs)
    xla_inp = {k: v.to(dev) for k, v in cpu_inp.items()}
    with torch.inference_mode():
        out = model(**xla_inp)
        embs_t = _mean_pool_256(out.last_hidden_state, xla_inp["attention_mask"])
    sync()
    return embs_t[:n_real].cpu().numpy().astype(np.float32), seq


def _encode_image_list(
    proc: Any, model: Any, dev: Any, sync: Any, imgs: list[Any], bs: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Encode a list of PIL images, tracking warmup vs steady-state timing."""
    embs_l, seq_l = [], []
    warmup_s, steady_s = 0.0, 0.0
    for idx in range(0, len(imgs), bs):
        t0 = time.perf_counter()
        e, s = _encode_batch_xla(proc, model, dev, sync, imgs[idx : idx + bs], bs)
        dt = time.perf_counter() - t0
        if idx == 0:
            warmup_s = dt
        else:
            steady_s += dt
        embs_l.append(e)
        seq_l.append(s)
    return np.vstack(embs_l), np.concatenate(seq_l), warmup_s, steady_s


def _save_bench2k(
    out_dir: Path, embs: np.ndarray, seq: np.ndarray, imgs: list[Any],
    labels: np.ndarray, test_idx: np.ndarray, glob_idx: np.ndarray,
    stats: dict[str, Any],
) -> None:
    """Quantize and save 2k benchmark NPZ + timing JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_i8, img_sc, _ = quantize_256d_int8(embs)
    w = np.asarray([im.size[0] for im in imgs], dtype=np.int32)
    h = np.asarray([im.size[1] for im in imgs], dtype=np.int32)
    np.savez_compressed(
        out_dir / "tpu_v6e1_bench2k_vt280_256d_int8.npz",
        img_i8=img_i8, img_scale=img_sc, labels=labels.astype(np.int64),
        test_indices=test_idx, global_indices=glob_idx,
        img_widths=w, img_heights=h, seq_lens=seq,
    )
    (out_dir / "tpu_v6e1_bench2k_meta.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )


def _bench2k_stats(
    embs: np.ndarray, n_imgs: int, bs: int, warm_s: float,
    steady_s: float, wall_s: float,
) -> dict[str, Any]:
    """Assemble pure timing and ETA dictionary for bench2k."""
    steady_ips = max(n_imgs - bs, 1) / max(steady_s, 1e-6)
    return {
        "mode": "bench2k", "vt": VT_BUDGET, "batch_size": bs, "n_images": n_imgs,
        "n_nan_rows": int((~np.isfinite(embs).all(axis=1)).sum()),
        "warmup_batch_sec": round(warm_s, 3), "steady_sec": round(steady_s, 3),
        "total_wall_sec": round(wall_s, 3),
        "steady_img_per_sec": round(steady_ips, 3),
        "eta_full_24635_min": round((FULL_N / steady_ips) / 60.0, 2),
        "proj": predict_full_runtime(wall_s, n_imgs, FULL_N),
    }


def run_bench2k(
    proc: Any, model: Any, dev: Any, sync: Any, bs: int, out_dir: Path
) -> dict[str, Any]:
    """Benchmark 2,000 stratified test images on TPU v6e-1 at vt=280."""
    sp = load_dataset(DATASET_ID, DATASET_CFG, split="test")
    all_y = np.asarray(sp["label"], dtype=np.int64)
    test_idx, glob_idx = sample_stratified_test_indices(all_y)
    imgs = list(sp.select(test_idx.tolist())["image"])
    t0 = time.perf_counter()
    embs, seq, warm_s, steady_s = _encode_image_list(proc, model, dev, sync, imgs, bs)
    wall_s = time.perf_counter() - t0
    stats = _bench2k_stats(embs, len(imgs), bs, warm_s, steady_s, wall_s)
    _save_bench2k(out_dir, embs, seq, imgs, all_y[test_idx], test_idx, glob_idx, stats)
    print(f"[bench2k] wall={wall_s:.1f}s warm={warm_s:.1f}s "
          f"steady={stats['steady_img_per_sec']:.2f} img/s "
          f"ETA_24k={stats['eta_full_24635_min']:.2f}m nans={stats['n_nan_rows']}", flush=True)
    return stats


def _save_split_chunk(
    p: Path, imgs: list[Any], labels: np.ndarray, split_name: str,
    split_id: int, start: int, global_start: int,
    embs: np.ndarray, seq: np.ndarray,
) -> None:
    """Quantize and write one split checkpoint NPZ with explicit native_ids."""
    img_i8, img_sc, _ = quantize_256d_int8(embs)
    sidxs = np.arange(start, start + len(imgs), dtype=np.int64)
    gidxs = np.arange(global_start, global_start + len(imgs), dtype=np.int64)
    nids = np.asarray([f"{DATASET_CFG}:{split_name}:{int(i)}" for i in sidxs])
    np.savez_compressed(
        p, img_i8=img_i8, img_scale=img_sc, labels=labels,
        splits=np.full(len(imgs), split_id, dtype=np.int8),
        configs=np.asarray([DATASET_CFG] * len(imgs)),
        native_ids=nids, split_idxs=sidxs, global_idxs=gidxs,
        source_keys=np.asarray(["positional"] * len(imgs)),
        img_widths=np.asarray([im.size[0] for im in imgs], dtype=np.int32),
        img_heights=np.asarray([im.size[1] for im in imgs], dtype=np.int32),
        seq_lens=seq,
    )


def _embed_split_chunks(
    proc: Any, model: Any, dev: Any, sync: Any, ds: Any, split_name: str,
    split_id: int, bs: int, chunk_n: int, ckpt_dir: Path,
) -> list[Path]:
    """Embed one dataset split in resumable chunks of chunk_n images."""
    sp, paths = ds[split_name], []
    g_off = sum(len(ds[sn]) for sn, sid in SPLITS_ORDER if sid < split_id)
    for start in range(0, len(sp), chunk_n):
        end = min(start + chunk_n, len(sp))
        p = ckpt_dir / f"ckpt_{split_name}_{start:05d}_{end:05d}.npz"
        paths.append(p)
        if p.exists():
            continue
        t0, sub = time.perf_counter(), sp.select(list(range(start, end)))
        imgs = list(sub["image"])
        embs, seq, _, _ = _encode_image_list(proc, model, dev, sync, imgs, bs)
        lbls = np.asarray(sub["label"], dtype=np.int64)
        _save_split_chunk(p, imgs, lbls, split_name, split_id, start, g_off + start, embs, seq)
        print(f"[{split_name}] {end}/{len(sp)} ({len(imgs)/(time.perf_counter()-t0):.2f} img/s)", flush=True)
    return paths


def _merge_full_chunks(paths: list[Path], out_dir: Path, wall_s: float, bs: int) -> None:
    """Merge all split checkpoint NPZs into final 24,635-row vt=280 NPZ."""
    keys = ("img_i8", "img_scale", "labels", "splits", "configs", "native_ids",
            "split_idxs", "global_idxs", "source_keys", "img_widths", "img_heights", "seq_lens")
    acc: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for p in paths:
        with np.load(p) as z:
            for k in keys:
                acc[k].append(z[k])
    merged = {k: np.concatenate(acc[k], axis=0) for k in keys}
    n_nan = int((~np.isfinite(merged["img_scale"])).sum())
    np.savez_compressed(out_dir / "img_vt280_256d_int8.npz", **merged)
    n_img = int(len(merged["labels"]))
    meta = {"mode": "full24k", "vt": VT_BUDGET, "batch_size": bs, "n_images": n_img,
            "n_nan_rows": n_nan, "total_wall_sec": round(wall_s, 2),
            "throughput_img_per_sec": round(n_img / max(wall_s, 1e-6), 3)}
    (out_dir / "metadata_full_vt280.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[full24k] merged N={n_img} wall={wall_s:.1f}s ({meta['throughput_img_per_sec']:.2f} img/s)", flush=True)


def run_full24k(
    proc: Any, model: Any, dev: Any, sync: Any, bs: int, chunk_n: int, out_dir: Path
) -> None:
    """Embed all 24,635 MMSD2.0 images at vt=280 with chunk checkpointing."""
    ds = load_dataset(DATASET_ID, DATASET_CFG)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    all_paths: list[Path] = []
    for sp_name, sp_id in SPLITS_ORDER:
        all_paths.extend(
            _embed_split_chunks(proc, model, dev, sync, ds, sp_name, sp_id, bs, chunk_n, ckpt_dir)
        )
    _merge_full_chunks(all_paths, out_dir, time.perf_counter() - t0, bs)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TPU v6e-1 MMSD2.0 vt=280 embedder.")
    p.add_argument("--mode", choices=("bench2k", "full24k"), default="bench2k")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=2000)
    p.add_argument("--out-dir", type=Path, default=Path("/content/mmsd2_tpu_vt280"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    dev, sync = _get_xla_device_and_sync()
    print(f"[tpu] device={dev} mode={args.mode} vt={VT_BUDGET} bs={args.batch_size}", flush=True)
    proc, model = _load_model(dev)
    if args.mode == "bench2k":
        run_bench2k(proc, model, dev, sync, args.batch_size, args.out_dir)
    else:
        run_full24k(proc, model, dev, sync, args.batch_size, args.chunk_size, args.out_dir)


if __name__ == "__main__":
    main()
