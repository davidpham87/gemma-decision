"""Colab T4 GPU embedder for MMSD2.0 2k stratified test sample across VT."""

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
for cand in ("/content", str(HERE), str(HERE.parent / "gemma_decision")):
    if cand not in sys.path:
        sys.path.insert(0, cand)

from _vt_common import (  # noqa: E402
    DATASET_CFG,
    DATASET_ID,
    MODEL_ID,
    MRL_DIM,
    VALID_SOFT_TOKENS,
    predict_full_runtime,
    quantize_256d_int8,
    sample_stratified_test_indices,
)
from gemma_decision.row_index import (  # noqa: E402
    DEFAULT_ROW_KEYS_NAME,
    RowKeyMap,
    ensure_unique_native_ids,
    extract_native_id,
    hash_row_content,
    load_embeddings_with_keys,
)

DEFAULT_BS = {70: 48, 140: 48, 280: 24, 560: 12, 1120: 6}


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Mean-pool hidden states in float32 over non-padding tokens (256d)."""
    h32 = hidden.float()
    m32 = mask.unsqueeze(-1).float()
    pooled = (h32 * m32).sum(dim=1) / m32.sum(dim=1).clamp(min=1e-9)
    return pooled[:, :MRL_DIM].cpu().numpy()


def _load_model() -> tuple[Any, Any]:
    """Load google/embeddinggemma-2 in fp16 on CUDA."""
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16)
    model = model.to("cuda")
    model.eval()
    return proc, model


def _set_soft_tokens(proc: Any, vt: int) -> None:
    """Validate and configure image processor max_soft_tokens."""
    if int(vt) not in VALID_SOFT_TOKENS:
        raise ValueError(f"Unsupported soft_tokens={vt}: {VALID_SOFT_TOKENS}")
    if not hasattr(proc.image_processor, "max_soft_tokens"):
        raise RuntimeError("image_processor missing max_soft_tokens")
    proc.image_processor.max_soft_tokens = int(vt)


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


def _encode_with_oom_retry(
    proc: Any, model: Any, imgs: list[Any], bs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a chunk of images, halving batch size on CUDA OOM."""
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
    return np.vstack(embs_l), np.concatenate(seq_l)


def _img_sizes(imgs: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Extract (widths, heights) int32 arrays from PIL images."""
    w = np.asarray([im.size[0] for im in imgs], dtype=np.int32)
    h = np.asarray([im.size[1] for im in imgs], dtype=np.int32)
    return w, h


def _run_chunk(
    proc: Any, model: Any, sp: Any, idx_slice: np.ndarray, bs: int
) -> dict[str, Any]:
    """Encode one checkpoint chunk of sampled test rows."""
    t0 = time.perf_counter()
    rows = sp.select(idx_slice.tolist())
    imgs = list(rows["image"])
    w, h = _img_sizes(imgs)
    embs, seq = _encode_with_oom_retry(proc, model, imgs, bs)
    dt = time.perf_counter() - t0
    return {
        "embs": embs.astype(np.float32), "seq": seq,
        "w": w, "h": h, "sec": np.asarray([dt], dtype=np.float64),
    }


def _log_chunk(
    vt: int, en: int, total: int, tot_sec: float, seq: np.ndarray
) -> None:
    """Print progress line for a completed checkpoint chunk."""
    vram = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    rate = en / max(tot_sec, 1e-6)
    print(
        f"[vt={vt}] {en}/{total} | {rate:.2f}/s | "
        f"seq={float(seq.mean()):.1f} | vram={vram:.2f}GB",
        flush=True,
    )


def _load_chunk(cp: Path) -> dict[str, np.ndarray]:
    """Load one checkpoint archive and close its file handle."""
    with np.load(cp, allow_pickle=False) as d:
        return {k: d[k].copy() for k in ("embs", "seq", "w", "h", "sec")}


def _collect_chunks(
    ckpt_dir: Path, proc: Any, model: Any, sp: Any,
    test_idx: np.ndarray, bs: int, ckpt_every: int, vt: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run or resume chunked encoding for 2,000 sampled images."""
    parts, tot_sec = [], 0.0
    for st in range(0, len(test_idx), ckpt_every):
        en = min(st + ckpt_every, len(test_idx))
        cp = ckpt_dir / f"ckpt_{st:04d}_{en:04d}.npz"
        if not cp.exists():
            np.savez(cp, **_run_chunk(proc, model, sp, test_idx[st:en], bs))
        d = _load_chunk(cp)
        parts.append(d)
        tot_sec += float(d["sec"][0])
        _log_chunk(vt, en, len(test_idx), tot_sec, d["seq"])
    return (
        np.vstack([p["embs"] for p in parts]),
        np.concatenate([p["seq"] for p in parts]),
        np.concatenate([p["w"] for p in parts]),
        np.concatenate([p["h"] for p in parts]), tot_sec)


def _strip_image_col(sp: Any) -> Any:
    """Drop image column from HF Dataset to avoid decoding during key build."""
    cols = getattr(sp, "column_names", None) or ()
    return sp.remove_columns(["image"]) if "image" in cols else sp


def _extract_sampled_row_meta(
    meta: Any, sidxs: list[int],
) -> tuple[list[str], list[str], list[str]]:
    """Extract (raw_ids, source_keys, content_hashes) for sampled test rows."""
    rids, skeys, hashes = [], [], []
    for tidx in sidxs:
        row = meta[tidx]
        nid, skey = extract_native_id(
            row, (), config=DATASET_CFG, split="test", split_idx=tidx,
        )
        rids.append(nid)
        skeys.append(skey)
        hashes.append(hash_row_content(text=str(row.get("text") or "")))
    return rids, skeys, hashes


def _build_sampled_row_keys(
    sp: Any, test_idx: np.ndarray, global_idx: np.ndarray,
) -> RowKeyMap:
    """Build bijective RowKeyMap with content_hashes for sampled rows."""
    sidxs = [int(i) for i in test_idx]
    gidxs = [int(i) for i in global_idx]
    cfgs, sps = [DATASET_CFG] * len(sidxs), ["test"] * len(sidxs)
    rids, skeys, hashes = _extract_sampled_row_meta(_strip_image_col(sp), sidxs)
    uniq = ensure_unique_native_ids(rids, cfgs, sps, sidxs)
    return RowKeyMap.from_rows(
        uniq, configs=cfgs, splits=sps, split_idxs=sidxs,
        global_idxs=gidxs, source_keys=skeys, content_hashes=hashes,
    )


def _build_vt_meta(
    vt: int, bs: int, n_images: int, tot_sec: float,
    mean_seq: float, npz_bytes: int,
) -> dict[str, Any]:
    """Build timing metadata dictionary for one VT run."""
    return {
        "vt": vt, "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": bs, "n_images": n_images,
        "elapsed_sec": round(tot_sec, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "mean_seq_len": round(mean_seq, 2), "npz_bytes": npz_bytes,
        **predict_full_runtime(tot_sec, n_images),
    }


def _save_vt_run(
    out_dir: Path, vt: int, bs: int, test_idx: np.ndarray,
    global_idx: np.ndarray, labels: np.ndarray,
    embs: np.ndarray, seq: np.ndarray, w: np.ndarray, h: np.ndarray,
    tot_sec: float, key_map: RowKeyMap,
) -> None:
    """Quantize, save raw_vt{vt}.npz + row_keys.npz, and verify bijection."""
    img_i8, img_sc, _ = quantize_256d_int8(embs)
    npz_path = out_dir / f"raw_vt{vt}.npz"
    keys_path = key_map.save(out_dir / DEFAULT_ROW_KEYS_NAME)
    np.savez_compressed(
        npz_path, img_i8=img_i8, img_scale=img_sc, labels=labels,
        test_indices=test_idx, global_indices=global_idx,
        row_indices=global_idx.astype(np.int64),
        img_widths=w, img_heights=h, seq_lens=seq,
    )
    load_embeddings_with_keys(npz_path, keys_path)
    meta = _build_vt_meta(vt, bs, len(test_idx), tot_sec, float(seq.mean()), npz_path.stat().st_size)
    (out_dir / f"timing_vt{vt}.json").write_text(json.dumps(meta, indent=2))
    print(f"[done vt={vt}] {json.dumps(meta)}", flush=True)


def _run_parity_check(
    out_dir: Path, proc: Any, model: Any, sp: Any,
    test_idx: np.ndarray, global_idx: np.ndarray, n: int,
) -> None:
    """Run n-image vt=70 check for cosine parity vs local cache."""
    if n <= 0:
        return
    _set_soft_tokens(proc, 70)
    res = _run_chunk(proc, model, sp, test_idx[:n], bs=min(32, n))
    i8, sc, _ = quantize_256d_int8(res["embs"])
    np.savez_compressed(
        out_dir / "vt70_parity.npz",
        img_i8=i8, img_scale=sc, seq_lens=res["seq"],
        test_indices=test_idx[:n], global_indices=global_idx[:n],
    )
    print(f"[parity vt=70] saved {n} rows", flush=True)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for visual-token embedding job."""
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="140,280,560,1120")
    p.add_argument("--batch-sizes", default="")
    p.add_argument("--out-dir", default="/content/vt_2k_out")
    p.add_argument("--ckpt-every", type=int, default=200)
    p.add_argument("--parity-n", type=int, default=32)
    p.add_argument("--skip-parity", action="store_true")
    return p.parse_args()


def _parse_bs_map(raw: str) -> dict[int, int]:
    """Parse optional 'vt:bs,...' overrides into batch size map."""
    bs_map = dict(DEFAULT_BS)
    for item in raw.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            bs_map[int(k.strip())] = int(v.strip())
    return bs_map


def _run_one_vt(
    vt: int, bs: int, out_dir: Path, proc: Any, model: Any, sp: Any,
    test_idx: np.ndarray, global_idx: np.ndarray, labels: np.ndarray,
    ckpt_every: int, key_map: RowKeyMap,
) -> None:
    """Execute one visual-token budget end-to-end."""
    _set_soft_tokens(proc, vt)
    torch.cuda.reset_peak_memory_stats()
    ckpt_dir = out_dir / f"ckpts_vt{vt}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    embs, seq, w, h, dt = _collect_chunks(
        ckpt_dir, proc, model, sp, test_idx, bs, ckpt_every, vt
    )
    _save_vt_run(
        out_dir, vt, bs, test_idx, global_idx, labels,
        embs, seq, w, h, dt, key_map,
    )


def main() -> None:
    """Run Colab T4 embedding across requested visual-token budgets."""
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = load_dataset(DATASET_ID, DATASET_CFG)["test"]
    all_lbl = np.asarray(sp["label"], dtype=np.int8)
    test_idx, global_idx = sample_stratified_test_indices(all_lbl)
    key_map = _build_sampled_row_keys(sp, test_idx, global_idx)
    key_map.save(out_dir / DEFAULT_ROW_KEYS_NAME)
    proc, model = _load_model()
    if not args.skip_parity:
        _run_parity_check(out_dir, proc, model, sp, test_idx, global_idx, args.parity_n)
    bs_map = _parse_bs_map(args.batch_sizes)
    for vt in [int(x.strip()) for x in args.tokens.split(",") if x.strip()]:
        _run_one_vt(vt, bs_map.get(vt, 8), out_dir, proc, model, sp,
                    test_idx, global_idx, all_lbl[test_idx], args.ckpt_every, key_map)


if __name__ == "__main__":
    main()


