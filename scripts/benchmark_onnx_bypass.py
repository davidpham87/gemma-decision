#!/usr/bin/env python3
"""Bypass MediaPipe UniversalEmbedder using ONNX Runtime (`onnx-community/embeddinggemma-2-ONNX` Q4):
1. Verify drop-in 768-dim vector compatibility with MediaPipe `270M` `.litertlm` & `.head` on 120 real AG News articles.
2. Benchmark batched CPU throughput (tokens/sec, words/sec, 8,000-token doc wall time) vs. UniversalEmbedder.
3. Verify >1,024-token single-call support (1,536 & 2,048 tokens) that UniversalEmbedder rejects.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tiktoken
from tokenizers import Tokenizer

from benchmark_batch_throughput_stability import parse_linear_head

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models" / "onnx_q4"
AG_NEWS_JSON = BASE_DIR / "data" / "ag_news_real.json"
MP_EMB_CACHE = BASE_DIR / "data" / "ag_news_270m_embs.npz"
FITTED_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
OUT_JSON = BASE_DIR / "results" / "benchmark_onnx_bypass.json"

LABELS = ["world", "sports", "business", "sci_tech"]
EMPTY_FEAT = np.zeros((0, 512), dtype=np.float32)


def encode_batch_onnx(sess: ort.InferenceSession, tok: Tokenizer, texts: list[str], max_len: int = 2048) -> tuple[np.ndarray, int]:
    """Tokenize with dynamic padding to longest in batch (no bucket cliffs!) and run ONNX Q4."""
    encs = tok.encode_batch(texts)
    pad_id = tok.token_to_id("<pad>") or 0
    seq_len = min(max(len(e.ids) for e in encs), max_len)
    B = len(encs)
    input_ids = np.full((B, seq_len), pad_id, dtype=np.int64)
    attn_mask = np.zeros((B, seq_len), dtype=np.int64)
    total_real_toks = 0
    for i, e in enumerate(encs):
        ids = e.ids[:seq_len]
        L = len(ids)
        input_ids[i, :L] = ids
        attn_mask[i, :L] = 1
        total_real_toks += L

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
    return (sent_emb / np.maximum(norms, 1e-12)).astype(np.float32), total_real_toks


def build_8k_text(enc_cl100k) -> tuple[list[int], int]:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)
    paras = []
    tot = 0
    for art in squad["data"]:
        for p in art["paragraphs"]:
            t = p["context"].strip()
            paras.append(t)
            tot += len(enc_cl100k.encode(t))
            if tot >= 8500:
                joined = "\n\n".join(paras)
                toks = enc_cl100k.encode(joined)[:8000]
                words = len(enc_cl100k.decode(toks).split())
                return toks, words
    raise RuntimeError("Not enough text")


def main() -> None:
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(ONNX_DIR / "model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
    # Warm up
    _ = encode_batch_onnx(sess, tok, ["task: classification | query: warmup sentence"])
    print(f"Loaded ONNX Q4 EmbeddingGemma 2 in {load_ms:.1f} ms (CPU threads={so.intra_op_num_threads})\n", flush=True)

    # =========================================================================
    # 1. DROP-IN COMPATIBILITY WITH MEDIAPIPE 270M & `.head` ON 120 AG NEWS DOCS
    # =========================================================================
    with open(AG_NEWS_JSON, "r", encoding="utf-8") as f:
        ag = json.load(f)
    test_rows = ag["test"]
    y_true = [LABELS[r["label"]] if isinstance(r["label"], int) else r["label"].lower().replace("/", "_") for r in test_rows]
    mp_cls = np.load(MP_EMB_CACHE)["cls_vecs"]  # [120, 768] from MediaPipe 270M
    classes, W, b = parse_linear_head(FITTED_HEAD.read_bytes())

    cls_prompts = [f"task: classification | query: {r['text']}" for r in test_rows]
    t0 = time.perf_counter()
    onnx_chunks = []
    ag_gemma_toks = 0
    B_AG = 16
    for s in range(0, len(cls_prompts), B_AG):
        emb, nt = encode_batch_onnx(sess, tok, cls_prompts[s : s + B_AG])
        onnx_chunks.append(emb)
        ag_gemma_toks += nt
    ag_ms = (time.perf_counter() - t0) * 1000.0
    onnx_cls = np.vstack(onnx_chunks)

    # Cosine similarity between ONNX Q4 and MediaPipe 270M vectors
    cos_sims = np.sum(onnx_cls * mp_cls, axis=1)
    mp_preds = [classes[j] for j in np.argmax(mp_cls @ W.T + b, axis=1)]
    onnx_preds = [classes[j] for j in np.argmax(onnx_cls @ W.T + b, axis=1)]
    mp_acc = sum(t == p for t, p in zip(y_true, mp_preds)) / len(y_true) * 100.0
    onnx_acc = sum(t == p for t, p in zip(y_true, onnx_preds)) / len(y_true) * 100.0
    cross_agree = sum(a == b_ for a, b_ in zip(mp_preds, onnx_preds))

    print("=" * 82, flush=True)
    print("1. DROP-IN COMPATIBILITY: ONNX Q4 -> MediaPipe `.head` (120 real AG News articles)", flush=True)
    print(f"   ONNX Q4 vs MediaPipe 270M vector cosine: mean={cos_sims.mean():.4f} (min={cos_sims.min():.4f}, max={cos_sims.max():.4f})", flush=True)
    print(f"   MediaPipe 270M -> MP .head Acc:          {mp_acc:.2f}% | Stage 1 time: ~37,000 ms (308 ms/doc)", flush=True)
    print(f"   ONNX Q4 (B=16) -> MP .head Acc:          {onnx_acc:.2f}% | Stage 1 time: {ag_ms:7.1f} ms ({ag_ms/120:.1f} ms/doc, {37000/ag_ms:.2f}x vs MP!)", flush=True)
    print(f"   Cross-runtime label agreement:           {cross_agree}/120 ({cross_agree/120*100:.1f}%)\n", flush=True)

    # =========================================================================
    # 2. BATCHED ENCODING THROUGHPUT & >1,024-TOKEN SUPPORT
    # =========================================================================
    enc_cl = tiktoken.get_encoding("cl100k_base")
    toks_8k, words_8k = build_8k_text(enc_cl)

    print("=" * 82, flush=True)
    print("2. ONNX Q4 CHUNK & BATCH THROUGHPUT (including >1,024 tok unsupported in UniversalEmbedder)", flush=True)
    print(f"{'Chunk Tok':>9} {'Batch B':>7} | {'Total ms':>9} {'ms/chunk':>9} | {'Tokens/sec':>11} {'Words/sec':>10}", flush=True)
    print("-" * 74, flush=True)

    sweep = []
    for c_tok, batches in [(128, [1, 8, 16]), (256, [1, 8, 16]), (512, [1, 4, 8]), (1536, [1]), (2000, [1])]:
        for B in batches:
            batch_texts = [
                f"task: classification | query: {enc_cl.decode(toks_8k[(i * c_tok) % (8000 - c_tok) : ((i * c_tok) % (8000 - c_tok)) + c_tok])}"
                for i in range(B)
            ]
            # Warm once if needed
            if B == 1 and c_tok >= 1536:
                pass
            t0 = time.perf_counter()
            emb_b, _ = encode_batch_onnx(sess, tok, batch_texts, max_len=2048)
            ms = (time.perf_counter() - t0) * 1000.0
            tot_cl_toks = B * c_tok
            tot_words = sum(len(t.split()) - 4 for t in batch_texts)
            tps = tot_cl_toks / (ms / 1000.0)
            wps = tot_words / (ms / 1000.0)
            row = {
                "chunk_tokens": c_tok,
                "batch_size": B,
                "total_ms": round(ms, 1),
                "ms_per_chunk": round(ms / B, 1),
                "tokens_per_sec": round(tps, 1),
                "words_per_sec": round(wps, 1),
                "output_shape": list(emb_b.shape),
            }
            sweep.append(row)
            print(f"{c_tok:9d} {B:7d} | {ms:9.1f} {ms/B:9.1f} | {tps:11.1f} {wps:10.1f}", flush=True)

    # Full 8,000-token document in ONNX Q4 (chunk=256, B=8)
    chunks_256 = [f"task: classification | query: {enc_cl.decode(toks_8k[i : i + 256])}" for i in range(0, 8000, 256)]
    t0 = time.perf_counter()
    for s in range(0, len(chunks_256), 8):
        _ = encode_batch_onnx(sess, tok, chunks_256[s : s + 8])
    doc8k_s = time.perf_counter() - t0
    doc8k_tps = 8000.0 / doc8k_s
    doc8k_wps = words_8k / doc8k_s
    print("\n" + "=" * 82, flush=True)
    print(f"3. FULL 8,000-TOKEN DOC (32 chunks x 256t, B=8) IN ONNX Q4 vs. UniversalEmbedder:", flush=True)
    print(f"   UniversalEmbedder (270M LiteRT-LM, best 235-480t): 25.16 s | 318.0 tok/s | 243.7 words/s", flush=True)
    print(f"   ONNX Runtime Q4   (256t chunks, B=8):              {doc8k_s:5.2f} s | {doc8k_tps:5.1f} tok/s | {doc8k_wps:5.1f} words/s | speedup={25.16/doc8k_s:.2f}x", flush=True)
    print("=" * 82, flush=True)

    out = {
        "load_ms": round(load_ms, 1),
        "agnews_compatibility": {
            "cosine_mean": round(float(cos_sims.mean()), 5),
            "cosine_min": round(float(cos_sims.min()), 5),
            "mp_270m_acc": round(mp_acc, 2),
            "onnx_q4_acc_on_mp_head": round(onnx_acc, 2),
            "cross_runtime_label_agree": f"{cross_agree}/120",
            "onnx_120docs_b16_ms": round(ag_ms, 1),
        },
        "chunk_batch_sweep": sweep,
        "full_8k_tokens_b8_256t": {
            "total_s": round(doc8k_s, 2),
            "tokens_per_sec": round(doc8k_tps, 1),
            "words_per_sec": round(doc8k_wps, 1),
            "speedup_vs_universal_embedder": round(25.16 / doc8k_s, 2),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
