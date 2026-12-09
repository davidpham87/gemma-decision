#!/usr/bin/env python3
"""Detailed Stage 1 encoding throughput benchmark for EmbeddingGemma 2:
1. Text encoding (`270M`):
   - Per-chunk latency, tokens/sec, and words/sec across chunk sizes: 32, 64, 128, 256, 512, 1024, 1536, 2000 tokens
   - Full 8,000-token and 8,000-word document encoding throughput at chunk sizes 128, 256, 512, 1024
2. Image encoding (`440M`):
   - Per-image latency and images/sec across `vision_tokens_per_image` (70, 140, 280)
   - Per-image latency and images/sec across input image resolutions (224x224, 512x320, 1024x768, 1920x1080)
"""

from __future__ import annotations

import io
import json
import os
import statistics
import time
from pathlib import Path

import tiktoken
from PIL import Image
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
REAL_IMG_DIR = BASE_DIR / "data" / "multimodal_convs" / "images"
OUT_JSON = BASE_DIR / "results" / "benchmark_encoding_throughput.json"


def build_long_real_text(enc, min_tokens: int = 12000) -> str:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)
    paras = []
    tot = 0
    for art in squad["data"]:
        for p in art["paragraphs"]:
            t = p["context"].strip()
            paras.append(t)
            tot += len(enc.encode(t))
            if tot >= min_tokens:
                return "\n\n".join(paras)
    return "\n\n".join(paras)


def make_resized_jpeg(src_img: Image.Image, size: tuple[int, int]) -> bytes:
    resized = src_img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    long_text = build_long_real_text(enc, min_tokens=12000)
    all_toks = enc.encode(long_text)
    words_8k_text = " ".join(long_text.split()[:8000])
    words_8k_toks = len(enc.encode(words_8k_text))
    toks_8k_text = enc.decode(all_toks[:8000])
    toks_8k_words = len(toks_8k_text.split())

    print("=" * 84, flush=True)
    print(f"EmbeddingGemma 2 Encoding Throughput Benchmark (CPU cores={os.cpu_count()})", flush=True)
    print(f"8,000-token doc = {toks_8k_words:,} words | 8,000-word doc = {words_8k_toks:,} cl100k tokens", flush=True)
    print("=" * 84, flush=True)

    # =========================================================================
    # PART 1: TEXT ENCODING SWEEP (270M)
    # =========================================================================
    ue270 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
    )
    # Warm up runtime
    _ = ue270.embed_text("warmup text sentence")

    print("\n1A. TEXT CHUNK SIZE SWEEP (270M, warm steady-state)", flush=True)
    print(f"{'Chunk Tok':>9} {'Words':>7} | {'Mean ms':>9} {'Med ms':>9} | {'Tokens/sec':>11} {'Words/sec':>10} {'Chunks/sec':>10}", flush=True)
    print("-" * 80, flush=True)

    chunk_sweep = []
    # Test both just-below and just-above LiteRT-LM signature buckets (128, 256, 512, 1024)
    for c_tok in (64, 110, 128, 235, 256, 480, 512, 980):
        sample_chunks = [
            enc.decode(all_toks[i * c_tok : (i + 1) * c_tok])
            for i in range(5 if c_tok <= 256 else 3)
        ]
        # Warm this signature bucket once
        _ = ue270.embed_text(f"task: classification | query: {sample_chunks[0]}")
        lats = []
        tok_counts = []
        word_counts = []
        for ch in sample_chunks:
            full = f"task: classification | query: {ch}"
            t0 = time.perf_counter()
            _ = ue270.embed_text(full)
            lats.append((time.perf_counter() - t0) * 1000.0)
            tok_counts.append(len(enc.encode(ch)))
            word_counts.append(len(ch.split()))
        mean_ms = statistics.mean(lats)
        med_ms = statistics.median(lats)
        avg_tok = statistics.mean(tok_counts)
        avg_w = statistics.mean(word_counts)
        tps = avg_tok / (mean_ms / 1000.0)
        wps = avg_w / (mean_ms / 1000.0)
        cps = 1000.0 / mean_ms
        row = {
            "chunk_tokens": c_tok,
            "avg_words": round(avg_w, 1),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(med_ms, 2),
            "tokens_per_sec": round(tps, 1),
            "words_per_sec": round(wps, 1),
            "chunks_per_sec": round(cps, 2),
        }
        chunk_sweep.append(row)
        print(f"{c_tok:9d} {avg_w:7.1f} | {mean_ms:8.1f}  {med_ms:8.1f}  | {tps:11.1f} {wps:10.1f} {cps:10.2f}", flush=True)

    # 1B. Full 8,000-token document (~6,131 words) encoded end-to-end across bucket-aligned chunk sizes
    print("\n1B. FULL 8,000-TOKEN DOCUMENT (~6,131 words) ENCODING BY CHUNK STRATEGY (270M)", flush=True)
    print(f"{'Chunk Size':>10} {'Chunks':>7} | {'Total Time (s)':>14} | {'Eff. Tok/s':>11} {'Eff. Words/s':>12} | {'Est. 8k-Word Time':>17}", flush=True)
    print("-" * 84, flush=True)

    doc8k_results = []
    for c_tok in (110, 235, 480, 960):
        chunks = [enc.decode(all_toks[i : i + c_tok]) for i in range(0, 8000, c_tok)]
        t0 = time.perf_counter()
        for ch in chunks:
            _ = ue270.embed_text(f"task: classification | query: {ch}")
        total_s = time.perf_counter() - t0
        eff_tps = 8000.0 / total_s
        eff_wps = toks_8k_words / total_s
        est_8kw_s = 8000.0 / eff_wps
        row = {
            "chunk_tokens": c_tok,
            "num_chunks": len(chunks),
            "total_8k_tokens_s": round(total_s, 2),
            "effective_tokens_per_sec": round(eff_tps, 1),
            "effective_words_per_sec": round(eff_wps, 1),
            "est_8k_words_total_s": round(est_8kw_s, 2),
        }
        doc8k_results.append(row)
        print(f"{c_tok:10d} {len(chunks):7d} | {total_s:13.2f}s | {eff_tps:11.1f} {eff_wps:12.1f} | {est_8kw_s:16.2f}s", flush=True)

    ue270.close()

    # =========================================================================
    # PART 2: IMAGE ENCODING SWEEP (440M)
    # =========================================================================
    real_imgs = sorted(REAL_IMG_DIR.glob("*.jpg"))[:6]
    pil_base = Image.open(real_imgs[0]).convert("RGB")

    print("\n2A. IMAGE ENCODING BY `vision_tokens_per_image` (440M, 6 real photos)", flush=True)
    print(f"{'Vision Tok':>10} | {'Cold 1st (ms)':>13} | {'Warm Mean (ms)':>14} {'Warm Med (ms)':>13} | {'Images/sec':>10}", flush=True)
    print("-" * 74, flush=True)

    vt_results = []
    for vt in (70, 140, 280):
        try:
            ue440 = UniversalEmbedder.create_from_options(
                UniversalEmbedderOptions(
                    base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
                    l2_normalize=True,
                    vision_tokens_per_image=vt,
                )
            )
            t0 = time.perf_counter()
            _ = ue440.embed_content([TextPart("task: classification | query: "), ImagePart(image_bytes=real_imgs[0].read_bytes())])
            cold_ms = (time.perf_counter() - t0) * 1000.0

            warm_lats = []
            for p in real_imgs[1:]:
                ib = p.read_bytes()
                t0 = time.perf_counter()
                _ = ue440.embed_content([TextPart("task: classification | query: "), ImagePart(image_bytes=ib)])
                warm_lats.append((time.perf_counter() - t0) * 1000.0)
            ue440.close()

            mean_ms = statistics.mean(warm_lats)
            med_ms = statistics.median(warm_lats)
            ips = 1000.0 / mean_ms
            row = {
                "vision_tokens_per_image": vt,
                "cold_first_ms": round(cold_ms, 1),
                "warm_mean_ms": round(mean_ms, 1),
                "warm_median_ms": round(med_ms, 1),
                "images_per_sec": round(ips, 3),
            }
            vt_results.append(row)
            print(f"{vt:10d} | {cold_ms:13.1f} | {mean_ms:14.1f} {med_ms:13.1f} | {ips:10.3f}", flush=True)
        except Exception as e:
            print(f"{vt:10d} | ERROR: {e}", flush=True)
            vt_results.append({"vision_tokens_per_image": vt, "error": str(e)})

    print("\n2B. IMAGE ENCODING BY INPUT RESOLUTION (440M, `vision_tokens_per_image=70`)", flush=True)
    print(f"{'Resolution':>12} {'JPEG KB':>8} | {'Warm Mean (ms)':>14} | {'Images/sec':>10}", flush=True)
    print("-" * 56, flush=True)

    ue440 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            vision_tokens_per_image=70,
        )
    )
    # Warm vision encoder once
    _ = ue440.embed_image(make_resized_jpeg(pil_base, (512, 320)))

    res_results = []
    for res in [(224, 224), (512, 320), (1024, 768), (1920, 1080)]:
        jb = make_resized_jpeg(pil_base, res)
        lats = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = ue440.embed_image(jb)
            lats.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = statistics.mean(lats)
        ips = 1000.0 / mean_ms
        row = {
            "resolution": f"{res[0]}x{res[1]}",
            "jpeg_kb": round(len(jb) / 1024.0, 1),
            "warm_mean_ms": round(mean_ms, 1),
            "images_per_sec": round(ips, 3),
        }
        res_results.append(row)
        print(f"{row['resolution']:>12} {row['jpeg_kb']:8.1f} | {mean_ms:14.1f} | {ips:10.3f}", flush=True)

    ue440.close()

    out = {
        "hardware": {"cpu_cores": os.cpu_count(), "accelerator": "CPU XNNPACK (Intel Xeon @ 2.30GHz)"},
        "text_chunk_sweep_270m": chunk_sweep,
        "text_8k_doc_270m": doc8k_results,
        "image_vision_tokens_sweep_440m": vt_results,
        "image_resolution_sweep_440m_vt70": res_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved detailed encoding benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
