#!/usr/bin/env python3
"""Download 2,000 stratified real Jigsaw Toxicity comments (1,600 train / 200 eval / 200 test)
and cache length-sorted batched ONNX Q4 EmbeddingGemma 2 embeddings (`768d fp32` + `256d int8`)."""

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
OUT_DIR = BASE_DIR / "data" / "jigsaw_2000"
DATASET_JSON = OUT_DIR / "dataset.json"
CACHE_NPZ = OUT_DIR / "cached_embeddings.npz"
TIMINGS_JSON = OUT_DIR / "cache_timings.json"

SUB_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
EMPTY_FEAT = np.zeros((0, 512), dtype=np.float32)


import csv
import io

JIGSAW_CSV_URL = (
    "https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge"
    "/resolve/main/train.csv"
)


def fetch_jigsaw_stratified(n_pos: int = 500, n_neg: int = 1500, seed: int = 42) -> list[dict]:
    """Stream Jigsaw train.csv in 1 HTTP request and collect n_pos toxic + n_neg clean real comments."""
    raw_csv = OUT_DIR / "jigsaw_train.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not raw_csv.exists():
        print(f"Downloading Jigsaw train.csv directly from HF Hub...", flush=True)
        req = urllib.request.Request(JIGSAW_CSV_URL, headers={"User-Agent": "jigsaw-2000-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(raw_csv, "wb") as f_out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f_out.write(chunk)
        print(f"Downloaded {raw_csv.name} ({raw_csv.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    pos_rows: list[dict] = []
    neg_rows: list[dict] = []
    with open(raw_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            txt = str(row.get("comment_text", "")).strip()
            if len(txt) < 10:
                continue
            lbls = {k: int(row.get(k, 0)) for k in SUB_LABELS}
            is_tox = int(any(lbls.values()))
            rec = {
                "row_idx": row_idx,
                "text": txt,
                "is_toxic": is_tox,
                "labels": lbls,
            }
            if is_tox and len(pos_rows) < n_pos:
                pos_rows.append(rec)
            elif not is_tox and len(neg_rows) < n_neg:
                neg_rows.append(rec)
            if len(pos_rows) >= n_pos and len(neg_rows) >= n_neg:
                break

    assert len(pos_rows) == n_pos and len(neg_rows) == n_neg, f"Got pos={len(pos_rows)}, neg={len(neg_rows)}"

    rng = random.Random(seed)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)

    # Stratified splits: 1,600 train (400 pos / 1,200 neg), 200 eval (50 / 150), 200 test (50 / 150)
    splits = [
        ("train", pos_rows[:400] + neg_rows[:1200]),
        ("eval", pos_rows[400:450] + neg_rows[1200:1350]),
        ("test", pos_rows[450:500] + neg_rows[1350:1500]),
    ]
    all_samples = []
    for split_name, subset in splits:
        rng.shuffle(subset)
        for idx, item in enumerate(subset):
            item["id"] = f"{split_name}_{idx:04d}"
            item["split"] = split_name
            all_samples.append(item)

    return all_samples


def embed_all_length_sorted(samples: list[dict], batch_size: int = 16, max_len: int = 256) -> tuple[np.ndarray, dict]:
    """Length-sorted batched ONNX Q4 embedding to eliminate wasted padding on variable-length comments."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t_load0 = time.perf_counter()
    sess = ort.InferenceSession(str(ONNX_DIR / "model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
    pad_id = tok.token_to_id("<pad>") or 0
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    prompts = [f"task: classification | query: {s['text']}" for s in samples]
    t_tok0 = time.perf_counter()
    encs = tok.encode_batch(prompts)
    tok_ms = (time.perf_counter() - t_tok0) * 1000.0

    # Sort indices by truncated token length so every batch has near-identical lengths
    trunc_ids = [e.ids[:max_len] for e in encs]
    order = sorted(range(len(samples)), key=lambda i: len(trunc_ids[i]))

    N = len(samples)
    embs = np.empty((N, 768), dtype=np.float32)
    total_real_tokens = 0
    total_padded_tokens = 0

    t_emb0 = time.perf_counter()
    num_batches = (N + batch_size - 1) // batch_size
    for b_idx in range(num_batches):
        batch_indices = order[b_idx * batch_size : (b_idx + 1) * batch_size]
        B = len(batch_indices)
        seq_len = max(len(trunc_ids[i]) for i in batch_indices)
        input_ids = np.full((B, seq_len), pad_id, dtype=np.int64)
        attn_mask = np.zeros((B, seq_len), dtype=np.int64)
        for j, orig_i in enumerate(batch_indices):
            ids = trunc_ids[orig_i]
            L = len(ids)
            input_ids[j, :L] = ids
            attn_mask[j, :L] = 1
            total_real_tokens += L
        total_padded_tokens += B * seq_len

        (sent_emb,) = sess.run(
            ["sentence_embedding"],
            {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "image_features": EMPTY_FEAT,
                "video_features": EMPTY_FEAT,
                "audio_features": EMPTY_FEAT,
            },
        )
        norms = np.linalg.norm(sent_emb, axis=1, keepdims=True)
        sent_emb = (sent_emb / np.maximum(norms, 1e-12)).astype(np.float32)
        for j, orig_i in enumerate(batch_indices):
            embs[orig_i] = sent_emb[j]

        if (b_idx + 1) % 25 == 0 or (b_idx + 1) == num_batches:
            elapsed = time.perf_counter() - t_emb0
            done = min((b_idx + 1) * batch_size, N)
            print(
                f"  Embedded {done:4d}/{N} ({done/N*100:5.1f}%) | elapsed={elapsed:5.1f}s | "
                f"{total_real_tokens/elapsed:5.1f} tok/s | {done/elapsed:4.2f} samples/s",
                flush=True,
            )

    embed_s = time.perf_counter() - t_emb0
    timings = {
        "runtime": "ONNX Runtime Q4 (onnx-community/embeddinggemma-2-ONNX)",
        "prefix": "task: classification | query: <comment>",
        "batch_size": batch_size,
        "max_len_tokens": max_len,
        "num_samples": N,
        "load_ms": round(load_ms, 1),
        "tokenize_ms": round(tok_ms, 1),
        "embed_total_s": round(embed_s, 2),
        "ms_per_sample": round((embed_s * 1000.0) / N, 2),
        "samples_per_sec": round(N / embed_s, 2),
        "total_real_tokens": total_real_tokens,
        "total_padded_tokens": total_padded_tokens,
        "padding_efficiency_pct": round((total_real_tokens / total_padded_tokens) * 100.0, 2),
        "effective_tokens_per_sec": round(total_real_tokens / embed_s, 1),
    }
    return embs, timings


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_JSON.exists():
        with open(DATASET_JSON, "r", encoding="utf-8") as f:
            ds = json.load(f)
        samples = ds["samples"]
        print(f"Loaded existing {len(samples)} Jigsaw samples from {DATASET_JSON}", flush=True)
    else:
        samples = fetch_jigsaw_stratified(n_pos=500, n_neg=1500, seed=42)
        split_counts = {}
        for sp in ("train", "eval", "test"):
            sub = [s for s in samples if s["split"] == sp]
            split_counts[sp] = {
                "total": len(sub),
                "is_toxic": sum(s["is_toxic"] for s in sub),
                **{k: sum(s["labels"][k] for s in sub) for k in SUB_LABELS},
            }
        with open(DATASET_JSON, "w", encoding="utf-8") as f:
            json.dump({"split_counts": split_counts, "samples": samples}, f, indent=2)
        print(f"Saved {len(samples)} samples to {DATASET_JSON}:", json.dumps(split_counts, indent=2), flush=True)

    embs_768, timings = embed_all_length_sorted(samples, batch_size=16, max_len=256)
    assert not np.isnan(embs_768).any(), "NaN found in embeddings!"

    # Also store MRL 256d int8 cache alongside 768d fp32
    sub256 = embs_768[:, :256].copy()
    sub256 /= np.maximum(np.linalg.norm(sub256, axis=1, keepdims=True), 1e-12)
    sc256 = np.maximum(np.max(np.abs(sub256), axis=1, keepdims=True) / 127.0, 1e-12).astype(np.float32)
    embs_256_i8 = np.clip(np.round(sub256 / sc256), -127, 127).astype(np.int8)

    np.savez(
        CACHE_NPZ,
        embs_768=embs_768,
        embs_256_i8=embs_256_i8,
        scales_256=sc256.squeeze(-1),
    )
    with open(TIMINGS_JSON, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)

    print("\nCaching complete!", json.dumps(timings, indent=2), flush=True)
    print(f"Cache file: {CACHE_NPZ} ({CACHE_NPZ.stat().st_size / (1024*1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
