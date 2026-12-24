"""Colab T4 queue-mode embedder for core repo datasets in 256d int8.

Reads QUEUE_DATASET_ID from env (banking77, scienceqa_mm, goemotions, sst2,
ag_news, jigsaw), embeds full dataset + policy prompts using EmbeddingGemma 2,
and enforces <46 MB per .npz file for GitHub safety.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from sklearn.cluster import KMeans
from transformers import AutoModel, AutoProcessor

HERE = Path(globals().get("__file__", "/content/run.py")).resolve().parent
for cand in ("/content", str(HERE)):
    if cand not in sys.path:
        sys.path.insert(0, cand)

from _all_datasets_policy import all_prompts, get_policy  # noqa: E402

MODEL_ID = "google/embeddinggemma-2"
MRL_DIM = 256
SOFT_TOKENS = 70
MAX_NPZ_BYTES = 46 * 1024 * 1024
OUT_ROOT = Path("/content/full_256d_int8")
SUBJ_MAP = {"natural science": 0, "social science": 1, "language science": 2}
JIGSAW_COLS = (
    "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"
)


def l2_norm(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize 2D float32 array row-wise."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)


def quantize_256d_int8(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 256d MRL, L2-normalize, and quantize to int8 + float32 scale."""
    normed = l2_norm(vecs[:, :MRL_DIM].astype(np.float32))
    scale = np.maximum(np.max(np.abs(normed), axis=-1) / 127.0, 1e-12)
    q = np.clip(np.round(normed / scale[:, None]), -127, 127)
    return q.astype(np.int8), scale.astype(np.float32), normed


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Mean-pool transformer hidden states with attention mask."""
    m = mask.unsqueeze(-1).type_as(hidden)
    pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return pooled.float().cpu().numpy()


def load_eg2() -> tuple[Any, Any]:
    """Load google/embeddinggemma-2 in fp16 on CUDA with 70 soft tokens."""
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    if hasattr(proc.image_processor, "max_soft_tokens"):
        proc.image_processor.max_soft_tokens = SOFT_TOKENS
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16)
    model = model.to("cuda")
    model.eval()
    return proc, model


def encode_texts(
    proc: Any, model: Any, texts: list[str], batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode texts in batches into 256d int8, scales, and float32."""
    chunks, total, t0 = [], len(texts), time.perf_counter()
    with torch.inference_mode():
        for i in range(0, total, batch_size):
            inp = proc(
                text=texts[i : i + batch_size], padding=True,
                truncation=True, max_length=256, return_tensors="pt",
            ).to("cuda")
            out = model(**inp)
            pool = mean_pool(out.last_hidden_state, inp["attention_mask"])
            chunks.append(pool)
            done = min(i + batch_size, total)
            if total > 5000 and (done % 25600 < batch_size or done == total):
                dt = max(time.perf_counter() - t0, 1e-3)
                print(f"[txt] {done}/{total} {done/dt:.1f}/s", flush=True)
    return quantize_256d_int8(np.vstack(chunks))


def encode_images_list(
    proc: Any, model: Any, ds: Any, refs: list[tuple[str, int]], bs: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream ScienceQA PIL images by index without holding all in RAM."""
    chunks, total, t0 = [], len(refs), time.perf_counter()
    with torch.inference_mode():
        for i in range(0, total, bs):
            sub = refs[i : i + bs]
            imgs = [ds[sn][idx]["image"].convert("RGB") for sn, idx in sub]
            inp = proc(
                text=[proc.image_token] * len(imgs),
                images=[[im] for im in imgs], padding=True, return_tensors="pt",
            ).to("cuda")
            out = model(**inp)
            pl = mean_pool(out.last_hidden_state, inp["attention_mask"])
            chunks.append(pl)
            done = min(i + bs, total)
            if done % 1200 < bs or done == total:
                print(f"[img] {done}/{total}", flush=True)
    return quantize_256d_int8(np.vstack(chunks))


def _save_npz_safe(
    out_dir: Path, base_name: str, arrays: dict[str, np.ndarray]
) -> dict[str, int]:
    """Save .npz, splitting into part0/part1 if size exceeds 46 MB."""
    path = out_dir / f"{base_name}.npz"
    np.savez_compressed(path, **arrays)
    if path.stat().st_size <= MAX_NPZ_BYTES:
        return {path.name: path.stat().st_size}
    path.unlink()
    n = len(next(iter(arrays.values())))
    mid = n // 2
    sizes: dict[str, int] = {}
    for pid, sl in ((0, slice(0, mid)), (1, slice(mid, n))):
        p = out_dir / f"{base_name}_part{pid}.npz"
        np.savez_compressed(p, **{k: v[sl] for k, v in arrays.items()})
        sizes[p.name] = p.stat().st_size
    return sizes


SPLIT_NAMES = {0: "train", 1: "validation", 2: "test"}
ID_COLS = (
    "id", "doc_id", "item_id", "image_id", "comment_id", "qid", "uuid",
)


def _extract_id(row: Any, cfg: str, sp: str, sidx: int) -> tuple[str, str]:
    for col in ID_COLS:
        val = row.get(col) if hasattr(row, "get") else None
        if val is not None and str(val).strip():
            return str(val).strip(), col
    return f"{cfg}:{sp}:{sidx}", "positional"


def _row_key_arrays(
    raw_ids: list[str], cfgs: list[str], sps: list[str],
    sidxs: list[int], skeys: list[str],
) -> dict[str, np.ndarray]:
    seen: dict[str, int] = {}
    for k in raw_ids:
        seen[k] = seen.get(k, 0) + 1
    dups = {k for k, c in seen.items() if c > 1}
    nids = [f"{c}:{s}:{r}" if r in dups else r for r, c, s in zip(raw_ids, cfgs, sps)]
    return {
        "native_ids": np.asarray(nids), "configs": np.asarray(cfgs),
        "splits_str": np.asarray(sps),
        "split_idxs": np.asarray(sidxs, dtype=np.int64),
        "global_idxs": np.arange(len(nids), dtype=np.int64),
        "source_keys": np.asarray(skeys),
        "content_hashes": np.asarray([""] * len(nids)),
    }


def _collect_split_keys(
    sp_ds: Any, cfg: str, sn: str,
) -> tuple[list[str], list[str], list[str], list[int], list[str]]:
    rids, cfgs, sps, sidxs, skeys = [], [], [], [], []
    cols = set(getattr(sp_ds, "column_names", ()) or ())
    hit = next((c for c in ID_COLS if c in cols), None)
    vals = sp_ds[hit] if hit else None
    for i in range(len(sp_ds)):
        if vals is not None and vals[i] is not None and str(vals[i]).strip():
            rids.append(str(vals[i]).strip())
            skeys.append(hit)
        else:
            rids.append(f"{cfg}:{sn}:{i}")
            skeys.append("positional")
        cfgs.append(cfg)
        sps.append(sn)
        sidxs.append(i)
    return rids, cfgs, sps, sidxs, skeys


def _save_row_keys(out_dir: Path, rkeys: dict[str, np.ndarray]) -> int:
    sidecar = {
        "native_ids": rkeys["native_ids"],
        "configs": rkeys["configs"],
        "splits": rkeys["splits_str"],
        "split_idxs": rkeys["split_idxs"],
        "global_idxs": rkeys["global_idxs"],
        "source_keys": rkeys["source_keys"],
        "content_hashes": rkeys["content_hashes"],
    }
    p = out_dir / "row_keys.npz"
    np.savez_compressed(p, **sidecar)
    return p.stat().st_size


def _append_split_keys(acc: list[list[Any]], part: tuple[Any, ...]) -> None:
    for dst, src in zip(acc, part):
        dst.extend(src)


def _load_banking77() -> dict[str, Any]:
    """Load full mteb/banking77 train and test splits."""
    ds = load_dataset("mteb/banking77")
    texts, labels, splits = [], [], []
    acc: list[list[Any]] = [[], [], [], [], []]
    for sn, sid in (("train", 0), ("test", 2)):
        sp = ds[sn]
        texts.extend(str(t) for t in sp["text"])
        labels.extend(int(y) for y in sp["label"])
        splits.extend([sid] * len(sp))
        _append_split_keys(acc, _collect_split_keys(sp, "default", sn))
    return {"texts": texts, "labels": np.asarray(labels, dtype=np.int16),
            "splits": np.asarray(splits, dtype=np.int8),
            "row_keys": _row_key_arrays(*acc)}


def _load_goemotions() -> dict[str, Any]:
    """Load full google-research-datasets/go_emotions simplified."""
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    texts, splits, rows_y = [], [], []
    acc: list[list[Any]] = [[], [], [], [], []]
    for sn, sid in (("train", 0), ("validation", 1), ("test", 2)):
        sp = ds[sn]
        texts.extend(str(t) for t in sp["text"])
        splits.extend([sid] * len(sp))
        _append_split_keys(acc, _collect_split_keys(sp, "simplified", sn))
        for ys in sp["labels"]:
            vec = np.zeros(28, dtype=np.int8)
            for idx in ys:
                vec[int(idx)] = 1
            rows_y.append(vec)
    return {"texts": texts, "labels_28": np.vstack(rows_y),
            "splits": np.asarray(splits, dtype=np.int8),
            "row_keys": _row_key_arrays(*acc)}


def _load_sst2() -> dict[str, Any]:
    """Load stanfordnlp/sst2 train and validation splits."""
    ds = load_dataset("stanfordnlp/sst2")
    texts, labels, splits = [], [], []
    acc: list[list[Any]] = [[], [], [], [], []]
    for sn, sid in (("train", 0), ("validation", 1)):
        sp = ds[sn]
        texts.extend(str(t) for t in sp["sentence"])
        labels.extend(int(y) for y in sp["label"])
        splits.extend([sid] * len(sp))
        _append_split_keys(acc, _collect_split_keys(sp, "default", sn))
    return {"texts": texts, "labels": np.asarray(labels, dtype=np.int8),
            "splits": np.asarray(splits, dtype=np.int8),
            "row_keys": _row_key_arrays(*acc)}


def _load_ag_news() -> dict[str, Any]:
    """Load full fancyzhx/ag_news train and test splits."""
    ds = load_dataset("fancyzhx/ag_news")
    texts, labels, splits = [], [], []
    acc: list[list[Any]] = [[], [], [], [], []]
    for sn, sid in (("train", 0), ("test", 2)):
        sp = ds[sn]
        texts.extend(str(t) for t in sp["text"])
        labels.extend(int(y) for y in sp["label"])
        splits.extend([sid] * len(sp))
        _append_split_keys(acc, _collect_split_keys(sp, "default", sn))
    return {"texts": texts, "labels": np.asarray(labels, dtype=np.int8),
            "splits": np.asarray(splits, dtype=np.int8),
            "row_keys": _row_key_arrays(*acc)}


def _load_jigsaw() -> dict[str, Any]:
    """Load full 159,571 labeled Jigsaw toxic comment rows."""
    sp = load_dataset(
        "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        split="train",
    )
    texts = [str(t) for t in sp["comment_text"]]
    cols = [np.asarray(sp[c], dtype=np.int8) for c in JIGSAW_COLS]
    mat = np.column_stack(cols)
    rkeys = _row_key_arrays(*_collect_split_keys(sp, "default", "train"))
    return {
        "texts": texts,
        "labels_6": mat,
        "labels": mat.max(axis=1).astype(np.int8),
        "splits": np.zeros(len(texts), dtype=np.int8),
        "row_keys": rkeys,
    }


def _load_scienceqa_mm() -> dict[str, Any]:
    """Load derek-thomas/ScienceQA refs for rows that have images."""
    ds = load_dataset("derek-thomas/ScienceQA")
    texts, refs, labels, splits = [], [], [], []
    acc: list[list[Any]] = [[], [], [], [], []]
    for sn, sid in (("train", 0), ("validation", 1), ("test", 2)):
        for idx, row in enumerate(ds[sn]):
            if row["image"] is None:
                continue
            nid, skey = _extract_id(row, "default", sn, idx)
            texts.append(f"{row['question']} {row['hint']}".strip())
            refs.append((sn, idx))
            labels.append(SUBJ_MAP.get(str(row["subject"]), 0))
            splits.append(sid)
            _append_split_keys(acc, ([nid], ["default"], [sn], [idx], [skey]))
    return {"texts": texts, "ds": ds, "refs": refs,
            "labels": np.asarray(labels, dtype=np.int8),
            "splits": np.asarray(splits, dtype=np.int8),
            "row_keys": _row_key_arrays(*acc)}


def _build_sqa_subq(
    img_f32: np.ndarray, labels: np.ndarray, splits: np.ndarray
) -> dict[str, np.ndarray]:
    """Build train-only visual prototypes for scienceqa_mm."""
    tr = np.where(splits == 0)[0]
    p_idx = tr[labels[tr] == 0]
    n_idx = tr[labels[tr] != 0]
    km_p = KMeans(n_clusters=4, random_state=42, n_init=10).fit(img_f32[p_idx])
    km_n = KMeans(n_clusters=4, random_state=42, n_init=10).fit(img_f32[n_idx])
    pm = l2_norm(km_p.cluster_centers_.mean(axis=0, keepdims=True))[0]
    nm = l2_norm(km_n.cluster_centers_.mean(axis=0, keepdims=True))[0]
    diff = l2_norm((pm - nm)[None, :])
    d_i8, d_sc, d_f32 = quantize_256d_int8(diff)
    return {
        "proto_names": np.asarray(["img_nat_vs_soc"]),
        "pos_centroids_f32": pm[None, :], "neg_centroids_f32": nm[None, :],
        "diff_i8": d_i8, "diff_scale": d_sc, "diff_f32": d_f32,
    }


def _inline_key_fields(rkeys: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v for k, v in rkeys.items() if k != "splits_str"}


def _run_text_dataset(
    did: str, out_dir: Path, proc: Any, model: Any, data: dict[str, Any]
) -> dict[str, Any]:
    """Embed and save one text-only queued dataset."""
    t0 = time.perf_counter()
    txt_i8, txt_sc, _ = encode_texts(proc, model, data["texts"])
    t_txt = time.perf_counter() - t0
    arrays = {"txt_i8": txt_i8, "txt_scale": txt_sc, "splits": data["splits"]}
    for key in ("labels", "labels_6", "labels_28"):
        if key in data:
            arrays[key] = data[key]
    arrays.update(_inline_key_fields(data["row_keys"]))
    fbytes = _save_npz_safe(out_dir, "embeddings_256d_int8", arrays)
    fbytes["row_keys.npz"] = _save_row_keys(out_dir, data["row_keys"])
    return {"text_sec": round(t_txt, 3), "file_bytes": fbytes,
            "n_rows": len(data["texts"])}


def _run_sqa_dataset(
    out_dir: Path, proc: Any, model: Any, d: dict[str, Any]
) -> dict[str, Any]:
    """Embed and save multimodal scienceqa_mm + train-only prototypes."""
    t0 = time.perf_counter()
    t_i8, t_sc, t_f32 = encode_texts(proc, model, d["texts"])
    t_txt, t0 = time.perf_counter() - t0, time.perf_counter()
    i_i8, i_sc, i_f32 = encode_images_list(proc, model, d["ds"], d["refs"])
    t_img = time.perf_counter() - t0
    mm_i8, mm_sc, _ = quantize_256d_int8(0.5 * (t_f32 + i_f32))
    pl = {"txt_i8": t_i8, "txt_scale": t_sc, "img_i8": i_i8, "img_scale": i_sc,
          "mm_i8": mm_i8, "mm_scale": mm_sc, "labels": d["labels"],
          "splits": d["splits"], **_inline_key_fields(d["row_keys"])}
    fb = _save_npz_safe(out_dir, "embeddings_256d_int8", pl)
    fb["row_keys.npz"] = _save_row_keys(out_dir, d["row_keys"])
    sp = out_dir / "image_subq_embs_256d_int8.npz"
    np.savez_compressed(sp, **_build_sqa_subq(i_f32, d["labels"], d["splits"]))
    fb[sp.name] = sp.stat().st_size
    return {"text_sec": round(t_txt, 3), "image_sec": round(t_img, 3),
            "file_bytes": fb, "n_rows": len(d["texts"])}


def _load_queued_data(did: str) -> dict[str, Any]:
    """Dispatch dataset loader for one queued dataset id."""
    loaders = {
        "banking77": _load_banking77, "scienceqa_mm": _load_scienceqa_mm,
        "goemotions": _load_goemotions, "sst2": _load_sst2,
        "ag_news": _load_ag_news, "jigsaw": _load_jigsaw,
    }
    return loaders[did]()


def main() -> None:
    """Embed one queued dataset specified by QUEUE_DATASET_ID."""
    did = os.environ.get("QUEUE_DATASET_ID", "banking77")
    _ = get_policy(did)
    out_dir = OUT_ROOT / did
    out_dir.mkdir(parents=True, exist_ok=True)
    t_s, (proc, model), pr = time.perf_counter(), load_eg2(), all_prompts(did)
    p_i8, p_sc, p_f32 = encode_texts(proc, model, pr, batch_size=64)
    pp = out_dir / "prompt_embs_256d_int8.npz"
    np.savez_compressed(pp, keys=np.asarray(pr), embs_i8=p_i8, scales=p_sc,
                        embs_f32=p_f32)
    data = _load_queued_data(did)
    res = (_run_sqa_dataset(out_dir, proc, model, data) if did == "scienceqa_mm"
           else _run_text_dataset(did, out_dir, proc, model, data))
    res["file_bytes"][pp.name] = pp.stat().st_size
    meta = {"dataset_id": did, "model_id": MODEL_ID, "mrl_dim": MRL_DIM,
            "gpu_name": torch.cuda.get_device_name(0), "n_prompts": len(pr),
            "total_sec": round(time.perf_counter() - t_s, 3), **res}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("QUEUE_DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
