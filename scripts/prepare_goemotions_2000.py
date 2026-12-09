#!/usr/bin/env python3
"""Download and cache 2,000 stratified real comments from Google Research GoEmotions.

Splits (sampled from official non-overlapping GoEmotions train/dev/test TSVs):
  - train: 1,600 (400 negative / 1,200 non-negative)
  - eval:    200 ( 50 negative /   150 non-negative)
  - test:    200 ( 50 negative /   150 non-negative)

Caches both 768d fp32 and 256d int8 embeddings via length-sorted ONNX Q4
(`task: classification | query: <comment>`).
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models" / "onnx_q4"
OUT_DIR = BASE_DIR / "data" / "goemotions_2000"

GH_RAW = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
EMPTY_FEAT = np.zeros((0, 512), dtype=np.float32)

TRACKED_NEG_SUBLABELS = [
    "anger",
    "annoyance",
    "disapproval",
    "disgust",
    "sadness",
    "disappointment",
    "fear",
]
TRACKED_POS_VETO = [
    "gratitude",
    "admiration",
    "joy",
]


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())


def parse_tsv(path: Path, emotions: list[str], neg_set: set[str]) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        text, label_str, ex_id = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not text:
            continue
        emo_ids = [int(x) for x in label_str.split(",") if x.strip().isdigit()]
        emo_names = [emotions[i] for i in emo_ids if 0 <= i < len(emotions)]
        emo_set = set(emo_names)
        is_neg = 1 if (emo_set & neg_set) else 0
        labels = {k: (1 if k in emo_set else 0) for k in TRACKED_NEG_SUBLABELS + TRACKED_POS_VETO}
        rows.append({
            "id": ex_id,
            "text": text,
            "emotions": emo_names,
            "is_negative": is_neg,
            "labels": labels,
        })
    return rows


def stratified_sample(rows: list[dict], n_pos: int, n_neg: int, rng: random.Random, split_name: str) -> list[dict]:
    pos = [r for r in rows if r["is_negative"] == 1]
    neg = [r for r in rows if r["is_negative"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    picked = pos[:n_pos] + neg[:n_neg]
    rng.shuffle(picked)
    out = []
    for r in picked:
        item = dict(r)
        item["split"] = split_name
        out.append(item)
    return out


def embed_all_cached(samples: list[dict], batch_size: int = 16, max_len: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    t_load0 = time.perf_counter()
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_DIR / "model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
    pad_id = tok.token_to_id("<pad>") or 0
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    t_tok0 = time.perf_counter()
    texts = [f"task: classification | query: {s['text']}" for s in samples]
    encs = tok.encode_batch(texts)
    tok_ids = [e.ids[:max_len] for e in encs]
    tok_ms = (time.perf_counter() - t_tok0) * 1000.0

    # Length-sort for near-100% padding efficiency
    order = sorted(range(len(samples)), key=lambda i: len(tok_ids[i]))
    embs_768 = np.zeros((len(samples), 768), dtype=np.float32)

    total_real_tokens = sum(len(x) for x in tok_ids)
    total_padded_tokens = 0

    t_emb0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        seq_len = max(len(tok_ids[i]) for i in batch_idx)
        B = len(batch_idx)
        ids = np.full((B, seq_len), pad_id, dtype=np.int64)
        mask = np.zeros((B, seq_len), dtype=np.int64)
        for bi, orig_i in enumerate(batch_idx):
            L = len(tok_ids[orig_i])
            ids[bi, :L] = tok_ids[orig_i]
            mask[bi, :L] = 1
        total_padded_tokens += B * seq_len
        (out,) = sess.run(
            ["sentence_embedding"],
            {
                "input_ids": ids,
                "attention_mask": mask,
                "image_features": EMPTY_FEAT,
                "video_features": EMPTY_FEAT,
                "audio_features": EMPTY_FEAT,
            },
        )
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = (out / np.maximum(norms, 1e-12)).astype(np.float32)
        for bi, orig_i in enumerate(batch_idx):
            embs_768[orig_i] = out[bi]
        if (start // batch_size) % 25 == 0:
            done = min(start + batch_size, len(order))
            el = time.perf_counter() - t_emb0
            print(f"  Embedded {done}/{len(order)} ({el:.1f}s)", flush=True)

    embed_s = time.perf_counter() - t_emb0

    # MRL 256d + symmetric int8 quantization
    e256 = embs_768[:, :256].copy()
    e256 /= np.maximum(np.linalg.norm(e256, axis=1, keepdims=True), 1e-12)
    scales_256 = (np.max(np.abs(e256), axis=1) / 127.0).astype(np.float32)
    scales_256 = np.maximum(scales_256, 1e-8)
    embs_256_i8 = np.clip(np.round(e256 / scales_256[:, None]), -127, 127).astype(np.int8)

    timings = {
        "runtime": "ONNX Runtime Q4 (onnx-community/embeddinggemma-2-ONNX)",
        "prefix": "task: classification | query: <comment>",
        "batch_size": batch_size,
        "max_len_tokens": max_len,
        "num_samples": len(samples),
        "load_ms": round(load_ms, 1),
        "tokenize_ms": round(tok_ms, 1),
        "embed_total_s": round(embed_s, 2),
        "ms_per_sample": round((embed_s * 1000.0) / len(samples), 2),
        "samples_per_sec": round(len(samples) / embed_s, 2),
        "total_real_tokens": int(total_real_tokens),
        "total_padded_tokens": int(total_padded_tokens),
        "padding_efficiency_pct": round(100.0 * total_real_tokens / max(total_padded_tokens, 1), 2),
        "effective_tokens_per_sec": round(total_real_tokens / embed_s, 1),
    }
    return embs_768, embs_256_i8, scales_256, timings


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("emotions.txt", "sentiment_dict.json", "train.tsv", "dev.tsv", "test.tsv"):
        download_file(f"{GH_RAW}/{fname}", OUT_DIR / fname)

    emotions = (OUT_DIR / "emotions.txt").read_text(encoding="utf-8").splitlines()
    sent_dict = json.loads((OUT_DIR / "sentiment_dict.json").read_text(encoding="utf-8"))
    neg_set = set(sent_dict["negative"])

    rng = random.Random(42)
    tr_all = parse_tsv(OUT_DIR / "train.tsv", emotions, neg_set)
    ev_all = parse_tsv(OUT_DIR / "dev.tsv", emotions, neg_set)
    te_all = parse_tsv(OUT_DIR / "test.tsv", emotions, neg_set)

    samples = (
        stratified_sample(tr_all, 400, 1200, rng, "train")
        + stratified_sample(ev_all, 50, 150, rng, "eval")
        + stratified_sample(te_all, 50, 150, rng, "test")
    )

    split_counts = {}
    for sp in ("train", "eval", "test"):
        sub = [s for s in samples if s["split"] == sp]
        counts = {"total": len(sub), "is_negative": sum(s["is_negative"] for s in sub)}
        for k in TRACKED_NEG_SUBLABELS + TRACKED_POS_VETO:
            counts[k] = sum(s["labels"][k] for s in sub)
        split_counts[sp] = counts

    print("GoEmotions 2,000 split counts:", json.dumps(split_counts, indent=2), flush=True)

    embs_768, embs_256_i8, scales_256, timings = embed_all_cached(samples, batch_size=16, max_len=128)
    print("Stage 1 cache timings:", json.dumps(timings, indent=2), flush=True)

    (OUT_DIR / "dataset.json").write_text(
        json.dumps({"split_counts": split_counts, "samples": samples}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "cache_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT_DIR / "cached_embeddings.npz",
        embs_768=embs_768,
        embs_256_i8=embs_256_i8,
        scales_256=scales_256,
    )
    npz_mb = (OUT_DIR / "cached_embeddings.npz").stat().st_size / (1024 * 1024)
    print(f"Saved cache ({npz_mb:.2f} MiB) to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
