"""Standalone Colab T4 low-memory worker for EmbeddingGemma 2 chunk encoding.

Uses only stdlib + numpy + torch + datasets + PIL + transformers so it can be
uploaded as a single file to /content/_embed_colab_worker.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import types
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image as PilImage

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _embed_row_codec import (  # noqa: E402
    decode_one_image, detect_cols_from_features, detect_cols_from_row,
    ensure_unique_native_ids, extract_labels, extract_native_id, extract_text,
    hash_row_content, raw_image_bytes, resolve_hub_image,
)

MRL_DIM = 256
MODEL_ID = "google/embeddinggemma-2"
CACHE_MOD = "__eg2_cache__"
SENTINEL = "CHUNK_RESULT_JSON:"

def _l2_norm(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)

def quantize_256d_int8(
    vecs: np.ndarray, dim: int = MRL_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice MRL dim, L2-normalize, and quantize to int8 + float32 scale."""
    if len(vecs) == 0:
        return np.zeros((0, dim), dtype=np.int8), np.zeros((0,), np.float32)
    normed = _l2_norm(vecs[:, :dim].astype(np.float32))
    scale = np.maximum(np.max(np.abs(normed), axis=-1) / 127.0, 1e-12)
    q = np.clip(np.round(normed / scale[:, None]), -127, 127)
    return q.astype(np.int8), scale.astype(np.float32)

def _mean_pool(hidden: Any, mask: Any) -> np.ndarray:
    h32 = hidden.float()
    m32 = mask.unsqueeze(-1).float()
    pooled = (h32 * m32).sum(dim=1) / m32.sum(dim=1).clamp(min=1e-9)
    return pooled.cpu().numpy()

def _get_cache_dict() -> dict[tuple[str, int], tuple[Any, Any]]:
    mod = sys.modules.get(CACHE_MOD)
    if mod is None:
        mod = types.ModuleType(CACHE_MOD)
        mod.models = {}  # type: ignore[attr-defined]
        sys.modules[CACHE_MOD] = mod
    return mod.models  # type: ignore[attr-defined]

def load_eg2_cached(
    model_id: str = MODEL_ID, vt: int = 140,
) -> tuple[Any, Any]:
    """Load and cache EmbeddingGemma 2 proc+model keyed by (model_id, vt)."""
    cache = _get_cache_dict()
    key = (str(model_id), int(vt))
    if key in cache:
        return cache[key]
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    proc.image_processor.max_soft_tokens = int(vt)
    assert int(proc.image_processor.max_soft_tokens) == int(vt)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dt).to(dev)
    model.eval()
    cache[key] = (proc, model)
    return proc, model

def _is_oom(exc: BaseException) -> bool:
    if torch is not None and isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and "out of memory" in msg

def _clear_cuda() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

def encode_oom_safe(
    encode_fn: Callable[[list[Any]], np.ndarray], items: list[Any],
    bs: int, clear_fn: Callable[[], None] | None = None,
) -> tuple[np.ndarray, int]:
    """Encode items in micro-batches, halving bs down to 1 on OOM."""
    if not items:
        return np.zeros((0, MRL_DIM), dtype=np.float32), int(bs)
    cur_bs, cleaner = max(1, int(bs)), clear_fn or _clear_cuda
    out, idx = [], 0
    while idx < len(items):
        try:
            out.append(encode_fn(items[idx : idx + cur_bs]))
            idx += cur_bs
        except Exception as exc:
            if not _is_oom(exc) or cur_bs <= 1:
                raise
            cleaner()
            cur_bs = max(1, cur_bs // 2)
    return np.vstack(out), cur_bs

def _resolve_configs(hf_id: str, cfg_spec: Any) -> list[str | None]:
    if cfg_spec != "auto":
        return list(cfg_spec) if cfg_spec else [None]
    from datasets import get_dataset_config_names

    try:
        return sorted(get_dataset_config_names(hf_id)) or [None]
    except Exception:
        return [None]

def _resolve_splits(hf_id: str, cfg: str | None, sp_spec: Any) -> list[str]:
    if sp_spec:
        return list(sp_spec)
    from datasets import get_dataset_split_names

    try:
        return sorted(get_dataset_split_names(hf_id, cfg)) or ["train"]
    except Exception:
        return ["train"]

def _split_num_examples(ds: Any, sp: str) -> int | None:
    try:
        splits = getattr(getattr(ds, "info", None), "splits", None) or {}
        n = getattr(splits.get(sp), "num_examples", None)
        return int(n) if n is not None else None
    except Exception:
        return None

def _safe_cast_img(ds: Any, spec: dict[str, Any]) -> Any:
    from datasets import Image as HfImage

    feats = getattr(ds, "features", None)
    img_col, _, _ = detect_cols_from_features(feats, spec)
    # Only plain Image features: casting List(Image) -> Image breaks ('|O2').
    if img_col and (not feats or isinstance(feats.get(img_col), HfImage)):
        try:
            return ds.cast_column(img_col, HfImage(decode=False))
        except Exception:
            return ds
    return ds

def _cfg_sp_pairs(spec: dict[str, Any]) -> list[tuple[str | None, str]]:
    hf_id = spec["hf_id"]
    return [
        (cfg, sp)
        for cfg in _resolve_configs(hf_id, spec.get("configs"))
        for sp in _resolve_splits(hf_id, cfg, spec.get("splits"))
    ]

def _load_stream_split(
    hf_id: str, cfg: str | None, sp: str, spec: dict[str, Any],
) -> tuple[Any, int | None]:
    from datasets import load_dataset

    kw = {"name": cfg} if cfg else {}
    ds = _safe_cast_img(load_dataset(hf_id, split=sp, streaming=True, **kw), spec)
    return ds, _split_num_examples(ds, sp)

def _record_yielded_row(
    row: Any, offset: int, cfg: str | None, sp: str,
    state: dict[str, Any], sp_idx: int = 0,
) -> dict[str, Any]:
    cname = cfg or "default"
    state["cfg_used"] = cname
    state["sp_counts"][sp] = state["sp_counts"].get(sp, 0) + 1
    return {"_row": row, "_idx": offset, "_sp_idx": sp_idx, "_sp": sp, "_cfg": cname}


def _iter_tier2_slice_rows(
    spec: dict[str, Any], state: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    from _embed_tier2_adapter import load_tier2_chunk

    ds_id, start, end = spec["dataset_id"], int(spec["start"]), int(spec["end"])
    rows, meta = load_tier2_chunk(ds_id, start=start, chunk_size=end - start)
    state["eof"] = bool(meta.get("eof_reached"))
    for i, row in enumerate(rows):
        cfg = str(row.get("config") or "default").strip() or "default"
        sp = str(row.get("split") or "train").strip() or "train"
        raw_sidx = row.get("split_idx")
        sidx = (start + i) if raw_sidx is None else int(raw_sidx)
        yield _record_yielded_row(row, start + i, cfg, sp, state, sp_idx=sidx)


def _iter_hf_slice_rows(spec: dict[str, Any], state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    hf_id, start, end = spec["hf_id"], int(spec["start"]), int(spec["end"])
    offset, emitted = 0, 0
    for cfg, sp in _cfg_sp_pairs(spec):
        ds, n_sp = _load_stream_split(hf_id, cfg, sp, spec)
        if n_sp is not None and offset + n_sp <= start:
            offset += n_sp
            continue
        sp_idx = (start - offset) if (n_sp is not None and start > offset) else 0
        ds, offset = (ds.skip(sp_idx), start) if sp_idx > 0 else (ds, offset)
        for row in ds:
            if offset >= start and emitted >= (end - start):
                state["eof"] = False
                return
            if offset >= start:
                emitted += 1
                row = resolve_hub_image(row, hf_id, spec.get("image_col") or "")
                yield _record_yielded_row(row, offset, cfg, sp, state, sp_idx=sp_idx)
            offset, sp_idx = offset + 1, sp_idx + 1
    state["eof"] = True


def _iter_slice_rows(spec: dict[str, Any], state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    try:
        from _embed_tier2_adapter import TIER2_ADAPTERS
    except ImportError:
        TIER2_ADAPTERS = ()
    if spec.get("dataset_id") in TIER2_ADAPTERS:
        yield from _iter_tier2_slice_rows(spec, state)
        return
    yield from _iter_hf_slice_rows(spec, state)

def _encode_txt_fn(proc: Any, model: Any) -> Callable[[list[str]], np.ndarray]:
    dev = next(model.parameters()).device

    def _fn(batch: list[str]) -> np.ndarray:
        inp = proc(
            text=batch, padding=True, truncation=True, max_length=256,
            return_tensors="pt",
        ).to(dev)
        with torch.inference_mode():
            out = model(**inp)
        return _mean_pool(out.last_hidden_state, inp["attention_mask"])

    return _fn

def _encode_img_fn(proc: Any, model: Any) -> Callable[[list[Any]], np.ndarray]:
    dev = next(model.parameters()).device

    def _fn(batch: list[Any]) -> np.ndarray:
        inp = proc(
            text=[proc.image_token] * len(batch),
            images=[[im] for im in batch], padding=True, return_tensors="pt",
        ).to(dev)
        with torch.inference_mode():
            out = model(**inp)
        return _mean_pool(out.last_hidden_state, inp["attention_mask"])

    return _fn

def _encode_mm_fn(proc: Any, model: Any) -> Callable[[list[Any]], np.ndarray]:
    dev = next(model.parameters()).device

    def _fn(batch: list[tuple[str, Any]]) -> np.ndarray:
        txts = [f"{proc.image_token} {t}" for t, _ in batch]
        inp = proc(
            text=txts, images=[[im] for _, im in batch],
            padding=True, truncation=True, max_length=256, return_tensors="pt",
        ).to(dev)
        with torch.inference_mode():
            out = model(**inp)
        return _mean_pool(out.last_hidden_state, inp["attention_mask"])

    return _fn

META_KEYS = (
    "valid", "ws", "hs", "seqs", "lbls", "idxs", "sidxs", "sps",
    "cfgs", "rids", "skeys", "hashes",
)


def _append_row_meta(
    acc: dict[str, list[Any]], item: dict[str, Any], img_col: str,
    txt_cols: list[str], lbl_cols: list[str], max_side: int,
    id_cols: list[str] = (),
) -> None:
    r, cfg, sp = item["_row"], str(item.get("_cfg", "default")), str(item["_sp"])
    gidx, sidx = int(item["_idx"]), int(item.get("_sp_idx", item["_idx"]))
    raw_im = r.get(img_col)
    im, w, h = decode_one_image(raw_im, max_side=max_side)
    t, ok = extract_text(r, txt_cols), im is not None
    nid, skey = extract_native_id(r, id_cols, config=cfg, split=sp, split_idx=sidx)
    chash = hash_row_content(text=t, image_bytes=raw_image_bytes(raw_im))
    vals = (im if ok else PilImage.new("RGB", (16, 16), 0), t or " ", ok, w, h,
            len(t.split()), extract_labels(r, lbl_cols), gidx, sidx, sp, cfg, nid, skey, chash)
    for k, v in zip(("imgs", "txts", *META_KEYS), vals):
        acc[k].append(v)


def _prepare_batch(
    raw_rows: list[dict[str, Any]], spec: dict[str, Any],
) -> dict[str, Any]:
    img_col, txt_cols, lbl_cols = detect_cols_from_row(
        raw_rows[0]["_row"], spec.get("image_col") or "",
        list(spec.get("text_cols") or []), list(spec.get("label_cols") or []),
    )
    max_side, id_cols = int(spec.get("max_side", 1536)), list(spec.get("id_cols") or [])
    acc: dict[str, list[Any]] = {k: [] for k in ("imgs", "txts", *META_KEYS)}
    for item in raw_rows:
        _append_row_meta(acc, item, img_col, txt_cols, lbl_cols, max_side, id_cols)
    return acc


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.stem}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return int(path.stat().st_size)


def _zero_invalid(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    out = arr.copy()
    out[~valid] = 0.0
    return out


def _as_str_arr(vals: list[str]) -> np.ndarray:
    width = max((len(s) for s in vals), default=1)
    return np.asarray(vals, dtype=f"<U{max(1, width)}")


def _row_key_payload(meta: dict[str, Any]) -> dict[str, np.ndarray]:
    gidxs = np.asarray(meta["idxs"], dtype=np.int64)
    sidxs = np.asarray(meta.get("sidxs", meta["idxs"]), dtype=np.int64)
    cfgs, sps = list(meta["cfgs"]), list(meta["sps"])
    nids = ensure_unique_native_ids(list(meta["rids"]), cfgs, sps, sidxs.tolist())
    return {
        "row_indices": gidxs, "global_idxs": gidxs, "split_idxs": sidxs,
        "native_ids": _as_str_arr(nids), "splits": _as_str_arr(sps),
        "configs": _as_str_arr(cfgs), "source_keys": _as_str_arr(list(meta["skeys"])),
        "content_hashes": _as_str_arr(list(meta["hashes"])),
    }


def _build_npz_payload(
    meta: dict[str, Any], mod: str, img_v: np.ndarray,
    txt_v: np.ndarray | None, mm_v: np.ndarray | None,
) -> dict[str, np.ndarray]:
    valid = np.asarray(meta["valid"], dtype=bool)
    i_i8, i_sc = quantize_256d_int8(_zero_invalid(img_v, valid))
    pl: dict[str, np.ndarray] = {
        "img_i8": i_i8, "img_scale": i_sc, "valid_mask": valid, **_row_key_payload(meta),
        "img_widths": np.asarray(meta["ws"], dtype=np.int32),
        "img_heights": np.asarray(meta["hs"], dtype=np.int32),
        "seq_lens": np.asarray(meta["seqs"], dtype=np.int32),
        "labels_json": np.asarray(json.dumps(meta["lbls"])),
    }
    if mod == "image+text":
        t0 = txt_v if txt_v is not None else np.zeros((0, MRL_DIM), np.float32)
        m0 = mm_v if mm_v is not None else np.zeros((0, MRL_DIM), np.float32)
        t_i8, t_sc = quantize_256d_int8(_zero_invalid(t0, valid))
        m_i8, m_sc = quantize_256d_int8(_zero_invalid(m0, valid))
        pl.update({"txt_i8": t_i8, "txt_scale": t_sc, "mm_i8": m_i8, "mm_scale": m_sc})
    return pl


def _encode_step(
    b: dict[str, Any], fns: tuple[Any, Any, Any], bs: int, mod: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int, float, float]:
    img_fn, txt_fn, mm_fn = fns
    t0 = time.perf_counter()
    iv, bs = encode_oom_safe(img_fn, b["imgs"], bs)
    dt_img = time.perf_counter() - t0
    if mod != "image+text":
        return iv, None, None, bs, dt_img, 0.0
    t1 = time.perf_counter()
    tv, bs = encode_oom_safe(txt_fn, b["txts"], bs)
    dt_txt = time.perf_counter() - t1
    mv, bs = encode_oom_safe(mm_fn, list(zip(b["txts"], b["imgs"])), bs)
    return iv, tv, mv, bs, dt_img, dt_txt


def _maybe_gc(step: int) -> None:
    if (step + 1) % 8 == 0:
        gc.collect()
        _clear_cuda()


def _iter_microbatches(
    it: Iterator[dict[str, Any]], bs: int,
) -> Iterator[list[dict[str, Any]]]:
    buf: list[dict[str, Any]] = []
    for item in it:
        buf.append(item)
        if len(buf) >= bs:
            yield buf
            buf = []
    if buf:
        yield buf


def _vstack_or_empty(parts: list[np.ndarray]) -> np.ndarray:
    return np.vstack(parts) if parts else np.zeros((0, MRL_DIM), np.float32)


def _stream_and_encode(
    spec: dict[str, Any], proc: Any, model: Any, state: dict[str, Any],
) -> tuple[Any, ...]:
    bs, mod = int(spec.get("batch_size", 32)), spec.get("modality", "image+text")
    fns = (_encode_img_fn(proc, model), _encode_txt_fn(proc, model), _encode_mm_fn(proc, model))
    meta: dict[str, list[Any]] = {k: [] for k in META_KEYS}
    ip, tp, mp, t_img, t_txt = [], [], [], 0.0, 0.0
    for step, raw_b in enumerate(_iter_microbatches(_iter_slice_rows(spec, state), bs)):
        b = _prepare_batch(raw_b, spec)
        for k in meta:
            meta[k].extend(b[k])
        iv, tv, mv, bs, di, dt = _encode_step(b, fns, bs, mod)
        ip.append(iv)
        t_img, t_txt = t_img + di, t_txt + dt
        if tv is not None and mv is not None:
            tp.append(tv)
            mp.append(mv)
        _maybe_gc(step)
    return meta, _vstack_or_empty(ip), _vstack_or_empty(tp), _vstack_or_empty(mp), bs, t_img, t_txt

def _hw_stats() -> tuple[float, float]:
    vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    return round(float(vram), 3), round(float(ram), 3)

def _format_result(
    spec: dict[str, Any], meta: dict[str, Any], state: dict[str, Any],
    npz_path: Path, npz_bytes: int, final_bs: int,
    t_img: float, t_txt: float, t0: float,
) -> dict[str, Any]:
    n_rows = len(meta["valid"])
    n_valid = int(sum(1 for v in meta["valid"] if v))
    vram_gb, ram_gb = _hw_stats()
    return {
        "dataset_id": spec["dataset_id"], "chunk_idx": int(spec["chunk_idx"]),
        "start": int(spec["start"]), "end": int(spec["end"]),
        "n_rows": n_rows, "n_corrupt": n_rows - n_valid, "n_valid": n_valid,
        "img_ips": round(n_rows / max(t_img, 1e-6), 2),
        "txt_ips": round(n_rows / max(t_txt, 1e-6), 2) if t_txt > 0 else 0.0,
        "wall_sec": round(time.perf_counter() - t0, 3), "vram_gb": vram_gb,
        "ram_gb": ram_gb, "final_bs": final_bs, "eof_reached": bool(state["eof"]),
        "npz_path": str(npz_path), "npz_bytes": npz_bytes,
        "config_used": state["cfg_used"], "split_summary": state["sp_counts"],
        "error_summary": "",
    }

def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one chunk embedding job and write atomic NPZ."""
    t0 = time.perf_counter()
    out_dir = Path(spec.get("out_dir", "/content/embed_work"))
    out_dir.mkdir(parents=True, exist_ok=True)
    guard_gb = float(spec.get("disk_guard_gb", 0.2))
    if shutil.disk_usage(out_dir).free < guard_gb * (1024**3):
        raise RuntimeError(f"disk_full_guard: free space below {guard_gb} GB")
    proc, model = load_eg2_cached(spec.get("model_id", MODEL_ID), int(spec.get("vt", 140)))
    state: dict[str, Any] = {"eof": True, "cfg_used": "default", "sp_counts": {}}
    meta, img_v, txt_v, mm_v, bs, t_img, t_txt = _stream_and_encode(spec, proc, model, state)
    if meta["valid"] and not any(meta["valid"]):
        raise RuntimeError("hf_schema: zero valid images decoded in chunk")
    payload = _build_npz_payload(meta, spec.get("modality", "image+text"), img_v, txt_v, mm_v)
    npz_path = out_dir / f"{spec['dataset_id']}__chunk_{int(spec['chunk_idx']):05d}.npz"
    npz_bytes = _save_npz_atomic(npz_path, payload)
    return _format_result(spec, meta, state, npz_path, npz_bytes, bs, t_img, t_txt, t0)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-spec", default="/content/job_spec.json")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.job_spec).read_text(encoding="utf-8"))
    res = run_job(spec)
    print(f"{SENTINEL}{json.dumps(res, separators=(',', ':'))}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
