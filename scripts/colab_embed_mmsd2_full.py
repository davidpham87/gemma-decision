"""Colab T4 embedding job for full MMSD2.0 (24,635 rows) in 256d int8.

Runs on Google Colab T4 GPU with google/embeddinggemma-2 (max_soft_tokens=70),
quantizes MRL 256d embeddings to int8 + per-row float32 scales, embeds all
policy prompt strings, and builds train-only image-as-example sub-questions.
"""

from __future__ import annotations

import json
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

from _mmsd2_policy import (  # noqa: E402
    IMAGE_EXEMPLAR_SPEC,
    all_unique_prompt_strings,
)

MODEL_ID = "google/embeddinggemma-2"
DATASET_ID = "coderchen01/MMSD2.0"
DATASET_CFG = "mmsd-v2"
MRL_DIM = 256
SOFT_TOKENS = 70
OUT_DIR = Path("/content/mmsd2_full_256d_int8")


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize 2D float32 array row-wise."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)


def quantize_256d_int8(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 256d MRL, L2-normalize, and quantize to int8 + float32 scale."""
    normed = l2_normalize(vecs[:, :MRL_DIM].astype(np.float32))
    scale = np.maximum(np.max(np.abs(normed), axis=-1) / 127.0, 1e-12)
    q = np.clip(np.round(normed / scale[:, None]), -127, 127)
    return q.astype(np.int8), scale.astype(np.float32), normed


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Mean-pool transformer hidden states with attention mask."""
    m = mask.unsqueeze(-1).type_as(hidden)
    pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return pooled.float().cpu().numpy()


def load_eg2_model() -> tuple[Any, Any]:
    """Load google/embeddinggemma-2 in fp16 on CUDA with 70 soft tokens."""
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    if hasattr(proc.image_processor, "max_soft_tokens"):
        proc.image_processor.max_soft_tokens = SOFT_TOKENS
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16)
    model = model.to("cuda")
    model.eval()
    return proc, model


def _encode_txt_batch(proc: Any, model: Any, batch: list[str]) -> np.ndarray:
    """Encode one batch of text strings into float32 pooled embeddings."""
    inp = proc(
        text=batch, padding=True, truncation=True, max_length=256,
        return_tensors="pt",
    ).to("cuda")
    out = model(**inp)
    return mean_pool(out.last_hidden_state, inp["attention_mask"])


def encode_texts(
    proc: Any, model: Any, texts: list[str], batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode list of texts into 256d int8, scales, and float32 normed."""
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            chunks.append(
                _encode_txt_batch(proc, model, texts[i : i + batch_size])
            )
    return quantize_256d_int8(np.vstack(chunks))


def _encode_img_batch(
    proc: Any, model: Any, imgs: list[Any]
) -> np.ndarray:
    """Encode one batch of PIL images into float32 pooled vectors."""
    inp = proc(
        text=[proc.image_token] * len(imgs),
        images=[[im.convert("RGB")] for im in imgs],
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    out = model(**inp)
    return mean_pool(out.last_hidden_state, inp["attention_mask"])


def _encode_range(
    proc: Any, model: Any, sp: Any, start: int, end: int, bs: int
) -> np.ndarray:
    """Encode image slice [start, end) of one dataset split."""
    buf = []
    with torch.inference_mode():
        for i in range(start, end, bs):
            imgs = sp[i : min(i + bs, end)]["image"]
            buf.append(_encode_img_batch(proc, model, imgs))
    return np.vstack(buf)


def encode_images(
    proc: Any, model: Any, ds: Any, batch_size: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream dataset PIL images in 2400-row resumable checkpoints."""
    ckpt_dir = OUT_DIR / "img_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    chunks, done, t0 = [], 0, time.perf_counter()
    for sn in ("train", "validation", "test"):
        sp = ds[sn]
        for st in range(0, len(sp), 2400):
            en, cp = min(st + 2400, len(sp)), ckpt_dir / f"{sn}_{st}.npy"
            if not cp.exists():
                np.save(cp, _encode_range(proc, model, sp, st, en, batch_size))
            chunks.append(np.load(cp))
            done += len(chunks[-1])
            dt = max(time.perf_counter() - t0, 1e-3)
            print(f"[img] {done}/24635 {done/dt:.1f}/s", flush=True)
    return quantize_256d_int8(np.vstack(chunks))


def _medoids_for_class(
    embs: np.ndarray,
    indices: np.ndarray,
    n_clusters: int,
    k_pick: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run K-means and pick nearest real train medoids per cluster."""
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(embs)
    centers = l2_normalize(km.cluster_centers_.astype(np.float32))
    per_c = max(1, k_pick // n_clusters)
    picked = [
        int(indices[j])
        for c in range(n_clusters)
        for j in np.argsort(-(embs @ centers[c]))[:per_c]
    ]
    return np.asarray(picked[:k_pick], dtype=np.int32), centers


def _filter_indices(
    train_idx: np.ndarray, mask: np.ndarray, scores: np.ndarray
) -> np.ndarray:
    """Select top-35% scoring subset of train indices for prototypes."""
    sub = train_idx[mask]
    if len(sub) < 64:
        return sub
    k = max(64, int(len(sub) * 0.35))
    return sub[np.argsort(-scores[sub])[:k]]


def _pool_for_hint(
    hint: str,
    tr: np.ndarray,
    labels: np.ndarray,
    img_f32: np.ndarray,
    pmap: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return train-only pos/neg index pools matching prototype filter_hint."""
    kw = None
    if hint == "high_has_visual_contradiction":
        kw = "broken object"
    elif hint == "meme_screenshot_vs_natural":
        kw = "reaction meme"
    if kw is None:
        return tr[labels[tr] == 1], tr[labels[tr] == 0]
    sc = img_f32 @ next(v for k, v in pmap.items() if kw in k)
    return (
        _filter_indices(tr, labels[tr] == 1, sc),
        _filter_indices(tr, labels[tr] == 0, -sc),
    )


def _one_prototype(
    pname: str, spec: dict[str, Any], tr: np.ndarray,
    labels: np.ndarray, img_f32: np.ndarray, pmap: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute one train-only visual prototype and its medoid exemplars."""
    seed, nc = int(IMAGE_EXEMPLAR_SPEC["seed"]), spec["n_clusters"]
    pp, np_ = _pool_for_hint(spec["filter_hint"], tr, labels, img_f32, pmap)
    p_i, p_c = _medoids_for_class(img_f32[pp], pp, nc, spec["k_pos"], seed)
    n_i, n_c = _medoids_for_class(img_f32[np_], np_, nc, spec["k_neg"], seed)
    pm = l2_normalize(img_f32[p_i].mean(axis=0, keepdims=True))[0]
    nm = l2_normalize(img_f32[n_i].mean(axis=0, keepdims=True))[0]
    df = l2_normalize((pm - nm)[None, :])[0]
    return {"name": pname, "pm": pm, "nm": nm, "df": df, "p_idx": p_i,
            "n_idx": n_i, "p_c": p_c, "n_c": n_c}


def _pack_exemplars(
    res: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten exemplar train indices, labels, and prototype names."""
    idx = [int(i) for r in res for i in list(r["p_idx"]) + list(r["n_idx"])]
    lbl = [
        v for r in res for v in [1] * len(r["p_idx"]) + [0] * len(r["n_idx"])
    ]
    pro = [
        r["name"] for r in res
        for _ in range(len(r["p_idx"]) + len(r["n_idx"]))
    ]
    return (
        np.asarray(idx, dtype=np.int32),
        np.asarray(lbl, dtype=np.int8),
        np.asarray(pro),
    )


def build_image_subquestions(
    img_f32: np.ndarray, labels: np.ndarray, splits: np.ndarray, pmap: dict
) -> dict[str, np.ndarray]:
    """Build train-only visual prototypes and K-means sub-questions."""
    tr, protos = np.where(splits == 0)[0], IMAGE_EXEMPLAR_SPEC["prototypes"]
    res = [_one_prototype(pn, sp, tr, labels, img_f32, pmap)
           for pn, sp in protos.items()]
    d_i8, d_sc, d_f32 = quantize_256d_int8(np.vstack([r["df"] for r in res]))
    ex_idx, ex_lbl, ex_pro = _pack_exemplars(res)
    g = next(r for r in res if r["name"] == "img_proto_sarcasm_global")
    return {
        "proto_names": np.asarray([r["name"] for r in res]),
        "pos_centroids_f32": np.vstack([r["pm"] for r in res]),
        "neg_centroids_f32": np.vstack([r["nm"] for r in res]),
        "diff_i8": d_i8, "diff_scale": d_sc, "diff_f32": d_f32,
        "global_pos_clusters_f32": g["p_c"].astype(np.float32),
        "global_neg_clusters_f32": g["n_c"].astype(np.float32),
        "exemplar_indices": ex_idx, "exemplar_labels": ex_lbl,
        "exemplar_protos": ex_pro,
    }


ID_COLS = (
    "id", "doc_id", "item_id", "image_id", "tweet_id", "uuid",
)


def _extract_split_keys(sp: Any, sn: str) -> tuple[list[str], list[int], list[str]]:
    cols = set(getattr(sp, "column_names", ()) or ())
    hit = next((c for c in ID_COLS if c in cols), None)
    vals = sp[hit] if hit else None
    rids, sidxs, skeys = [], [], []
    for i in range(len(sp)):
        if vals is not None and vals[i] is not None and str(vals[i]).strip():
            rids.append(str(vals[i]).strip())
            skeys.append(hit)
        else:
            rids.append(f"{DATASET_CFG}:{sn}:{i}")
            skeys.append("positional")
        sidxs.append(i)
    return rids, sidxs, skeys


def _build_row_keys(
    rids: list[str], sps: list[str], sidxs: list[int], skeys: list[str],
) -> dict[str, np.ndarray]:
    seen: dict[str, int] = {}
    for k in rids:
        seen[k] = seen.get(k, 0) + 1
    dups = {k for k, c in seen.items() if c > 1}
    nids = [f"{DATASET_CFG}:{s}:{r}" if r in dups else r for r, s in zip(rids, sps)]
    return {
        "native_ids": np.asarray(nids),
        "configs": np.asarray([DATASET_CFG] * len(nids)),
        "splits": np.asarray(sps),
        "split_idxs": np.asarray(sidxs, dtype=np.int64),
        "global_idxs": np.arange(len(nids), dtype=np.int64),
        "source_keys": np.asarray(skeys),
        "content_hashes": np.asarray([""] * len(nids)),
    }


def _collect_rows() -> tuple[Any, list[str], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load MMSD2.0 train/validation/test metadata without decoding images."""
    ds = load_dataset(DATASET_ID, DATASET_CFG)
    texts, labels, splits = [], [], []
    rids, sps, sidxs, skeys = [], [], [], []
    for sname, sid in (("train", 0), ("validation", 1), ("test", 2)):
        sp = ds[sname]
        texts.extend(str(t) for t in sp["text"])
        labels.extend(int(y) for y in sp["label"])
        splits.extend([sid] * len(sp))
        sr, si, sk = _extract_split_keys(sp, sname)
        rids.extend(sr)
        sps.extend([sname] * len(sp))
        sidxs.extend(si)
        skeys.extend(sk)
    rk = _build_row_keys(rids, sps, sidxs, skeys)
    return ds, texts, np.asarray(labels, dtype=np.int8), np.asarray(splits, dtype=np.int8), rk


def _save_prompts(proc: Any, model: Any) -> tuple[dict[str, np.ndarray], float]:
    """Embed and save all unique policy prompt strings."""
    t0 = time.perf_counter()
    prompts = all_unique_prompt_strings()
    p_i8, p_sc, p_f32 = encode_texts(proc, model, prompts, batch_size=64)
    dt = time.perf_counter() - t0
    np.savez_compressed(
        OUT_DIR / "prompt_embs_256d_int8.npz",
        keys=np.asarray(prompts), embs_i8=p_i8, scales=p_sc, embs_f32=p_f32,
    )
    print(f"Embedded {len(prompts)} prompts in {dt:.2f}s", flush=True)
    return {k: p_f32[i] for i, k in enumerate(prompts)}, dt


def _write_meta(
    splits: np.ndarray, n_prompts: int, timings: dict[str, float]
) -> None:
    """Write metadata.json with throughput, GPU, and file sizes."""
    names = ["embeddings_256d_int8.npz", "prompt_embs_256d_int8.npz",
             "image_subq_embs_256d_int8.npz", "row_keys.npz"]
    meta = {
        "dataset": DATASET_ID, "config": DATASET_CFG, "model_id": MODEL_ID,
        "soft_tokens": SOFT_TOKENS, "mrl_dim": MRL_DIM,
        "quant": "per_row_symmetric_int8_127",
        "mm_fusion": "l2_normalized_mean_txt_img", "n_rows": len(splits),
        "splits": {"train": int((splits == 0).sum()),
                   "val": int((splits == 1).sum()),
                   "test": int((splits == 2).sum())},
        "n_prompts": n_prompts, "gpu_name": torch.cuda.get_device_name(0),
        "file_bytes": {n: (OUT_DIR / n).stat().st_size for n in names},
        **timings,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("DONE:", json.dumps(meta), flush=True)


def _save_embeddings(
    txt_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    img_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    labels: np.ndarray,
    splits: np.ndarray,
    row_keys: dict[str, np.ndarray],
) -> None:
    """Fuse multimodal embeddings and write embeddings + row_keys.npz."""
    mm_i8, mm_sc, _ = quantize_256d_int8(0.5 * (txt_pack[2] + img_pack[2]))
    inline_keys = {k: v for k, v in row_keys.items() if k != "splits"}
    np.savez_compressed(
        OUT_DIR / "embeddings_256d_int8.npz",
        txt_i8=txt_pack[0], txt_scale=txt_pack[1],
        img_i8=img_pack[0], img_scale=img_pack[1],
        mm_i8=mm_i8, mm_scale=mm_sc, labels=labels, splits=splits,
        **inline_keys,
    )
    np.savez_compressed(OUT_DIR / "row_keys.npz", **row_keys)


def main() -> None:
    """Run full MMSD2.0 embedding, prompt embedding, and prototype export."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start, (proc, model) = time.perf_counter(), load_eg2_model()
    ds, texts, labels, splits, row_keys = _collect_rows()
    pmap, t_pr = _save_prompts(proc, model)
    t0 = time.perf_counter()
    txt_pack = encode_texts(proc, model, texts, batch_size=64)
    t_txt, t0 = time.perf_counter() - t0, time.perf_counter()
    img_pack = encode_images(proc, model, ds, batch_size=48)
    t_img = time.perf_counter() - t0
    _save_embeddings(txt_pack, img_pack, labels, splits, row_keys)
    subq = build_image_subquestions(img_pack[2], labels, splits, pmap)
    np.savez_compressed(OUT_DIR / "image_subq_embs_256d_int8.npz", **subq)
    _write_meta(splits, len(pmap), {
        "prompts_sec": round(t_pr, 3), "text_sec": round(t_txt, 3),
        "image_sec": round(t_img, 3),
        "total_sec": round(time.perf_counter() - t_start, 3),
        "items_per_sec": round(len(texts) / max(t_txt + t_img, 1e-6), 2),
    })


if __name__ == "__main__":
    main()
