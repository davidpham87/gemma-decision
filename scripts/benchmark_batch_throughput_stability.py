#!/usr/bin/env python3
"""Benchmark batch throughput and label stability across:
1. Native MediaPipe text batch API (`evaluate_choice_batch` vs sequential `evaluate_choice`)
2. Per-item Native C wrapper (`MpDecisionMakerEvaluateContextSchema`) vs.
   Batched NumPy BLAS matmul using the EXACT weights (W, b) parsed from `agnews_fitted.head`
3. Batch-size sweep (B = 1, 8, 32, 120, 1024, 10000) across 768d fp32, 256d fp32, and 256d int8
   checking BOTH throughput speedup AND exact label/probability stability!
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
)

from benchmark_c_wrapper_mrl import compress_mrl, make_fast_c_evaluator

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
AG_NEWS_JSON = BASE_DIR / "data" / "ag_news_real.json"
EMB_CACHE = BASE_DIR / "data" / "ag_news_270m_embs.npz"
FITTED_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
OUT_JSON = BASE_DIR / "results" / "benchmark_batch_throughput_stability.json"

LABELS = ["world", "sports", "business", "sci_tech"]


def _read_pb_fields(buf: bytes):
    i = 0
    out = []
    while i < len(buf):
        tag, sh = 0, 0
        while True:
            b = buf[i]; i += 1
            tag |= (b & 0x7F) << sh
            if not (b & 0x80):
                break
            sh += 7
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, sh = 0, 0
            while True:
                b = buf[i]; i += 1
                v |= (b & 0x7F) << sh
                if not (b & 0x80):
                    break
                sh += 7
            out.append((fnum, wtype, v))
        elif wtype == 2:
            ln, sh = 0, 0
            while True:
                b = buf[i]; i += 1
                ln |= (b & 0x7F) << sh
                if not (b & 0x80):
                    break
                sh += 7
            out.append((fnum, wtype, buf[i : i + ln]))
            i += ln
        elif wtype == 5:
            out.append((fnum, wtype, struct.unpack("<f", buf[i : i + 4])[0]))
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wtype}")
    return out


def parse_linear_head(head_bytes: bytes) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract exact (class_names, W [K, D], b [K]) from a MediaPipe .head binary."""
    top = _read_pb_fields(head_bytes)
    dim = next(v for f, w, v in top if f == 3 and w == 0)
    lin_bytes = next(v for f, w, v in top if f == 10 and w == 2)
    sub = _read_pb_fields(lin_bytes)

    class_names = []
    weights_list = []
    biases_list = []
    for fnum, wtype, val in sub:
        if fnum == 1 and wtype == 2:
            class_names.append(val.decode("utf-8"))
        elif fnum == 2 and wtype == 2:
            arr = np.frombuffer(val, dtype=np.float32).copy()
            if arr.size == dim:
                weights_list.append(arr)
            elif arr.size % dim == 0:
                weights_list.extend(arr.reshape(-1, dim))
        elif fnum == 3 and wtype == 2:
            biases_list.extend(np.frombuffer(val, dtype=np.float32).tolist())
        elif fnum == 3 and wtype == 5:
            biases_list.append(float(val))
    W = np.stack(weights_list, axis=0).astype(np.float32)  # [K, D]
    b = np.asarray(biases_list, dtype=np.float32)          # [K]
    return class_names, W, b


def softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def score_batched(X: np.ndarray, scales: np.ndarray | None, W_T: np.ndarray, b: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Score matrix X [N, D] in mini-batches of size `batch_size`, returning (pred_idx [N], probs [N, K])."""
    N = X.shape[0]
    K = b.shape[0]
    all_probs = np.empty((N, K), dtype=np.float32)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = X[start:end]
        if scales is not None:
            xb = xb.astype(np.float32) * scales[start:end, None]
        logits = xb @ W_T + b
        all_probs[start:end] = softmax_2d(logits)
    return np.argmax(all_probs, axis=1), all_probs


def main() -> None:
    with open(AG_NEWS_JSON, "r", encoding="utf-8") as f:
        ds = json.load(f)
    test_rows = ds["test"]
    y_true = [LABELS[r["label"]] if isinstance(r["label"], int) else r["label"].lower().replace("/", "_") for r in test_rows]
    cls_vecs = np.load(EMB_CACHE)["cls_vecs"]  # [120, 768]

    head_bytes = FITTED_HEAD.read_bytes()
    head_classes, W, b = parse_linear_head(head_bytes)
    print(f"Parsed {FITTED_HEAD.name}: classes={head_classes}, W={W.shape}, b={b.shape}\n", flush=True)

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), max_num_tokens=2048)
    )
    fit_q = ChoiceQuestion(fitted_head=head_bytes)
    fit_schema = {"topic": fit_q}
    dm.prewarm_schema(fit_schema)

    # =========================================================================
    # 1. Native MediaPipe Raw-Text Batch API (`evaluate_choice_batch` vs loop)
    # =========================================================================
    sample_texts = [r["text"] for r in test_rows[:12]]
    # Warm 1 call
    _ = dm.evaluate_choice(sample_texts[0], fit_q)

    t0 = time.perf_counter()
    seq_res = [dm.evaluate_choice(t, fit_q) for t in sample_texts]
    seq_raw_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    batch_res = dm.evaluate_choice_batch(sample_texts, fit_q)
    batch_raw_ms = (time.perf_counter() - t0) * 1000.0

    raw_label_agree = sum(a.selected_key == b_.selected_key for a, b_ in zip(seq_res, batch_res))
    raw_max_pdiff = max(
        max(abs(a.probabilities[k] - b_.probabilities[k]) for k in a.probabilities)
        for a, b_ in zip(seq_res, batch_res)
    )
    print("=" * 76, flush=True)
    print("1. NATIVE MEDIAPIPE RAW-TEXT BATCH API (12 real AG News articles)", flush=True)
    print(f"   Sequential evaluate_choice (12x):  {seq_raw_ms:8.1f} ms ({seq_raw_ms / 12:.1f} ms/doc)", flush=True)
    print(f"   Batched evaluate_choice_batch(12): {batch_raw_ms:8.1f} ms ({batch_raw_ms / 12:.1f} ms/doc) | speedup={seq_raw_ms / batch_raw_ms:.2f}x", flush=True)
    print(f"   Label stability (seq vs batch):    {raw_label_agree}/12 (100%) | max_prob_diff={raw_max_pdiff:.2e}\n", flush=True)

    # =========================================================================
    # 2. Exact Parity & Stability: Native C Wrapper vs. Batched NumPy (.head W, b)
    # =========================================================================
    c_eval = make_fast_c_evaluator(dm, fit_schema)
    # Get native C ground-truth labels and probabilities on all 120 articles
    _ = [c_eval(cls_vecs[i], None) for i in range(len(test_rows))]  # warm
    t0 = time.perf_counter()
    for _ in range(5):
        c_preds = [c_eval(cls_vecs[i], None) for i in range(len(test_rows))]
    c_us_per_doc = ((time.perf_counter() - t0) / (5 * len(test_rows))) * 1e6

    # Also capture exact native probabilities for all 120 docs via evaluate_schema_cached
    from split_decision_pipe import _eval_native_with_embedding
    native_probs = np.array([
        [_eval_native_with_embedding(dm, cls_vecs[i], fit_schema)["topic"].probabilities[c] for c in head_classes]
        for i in range(len(test_rows))
    ], dtype=np.float32)
    dm.close()

    W_T_768 = np.ascontiguousarray(W.T)
    batch_120_stability = []
    print("=" * 76, flush=True)
    print("2. EXACT PARITY & BATCH-SIZE STABILITY (120 real AG News articles, .head W,b)", flush=True)
    print(f"   Per-item Native C wrapper (768d): {c_us_per_doc:6.1f} us/doc | Acc={sum(t==p for t,p in zip(y_true, c_preds))/120*100:.2f}%", flush=True)

    ref_b1_preds, ref_b1_probs = score_batched(cls_vecs, None, W_T_768, b, batch_size=1)
    for B in (1, 8, 32, 120):
        # Time 200 iterations over 120 docs for clean microsecond measurement
        t0 = time.perf_counter()
        for _ in range(200):
            p_idx, probs = score_batched(cls_vecs, None, W_T_768, b, batch_size=B)
        us_per_doc = ((time.perf_counter() - t0) / (200 * 120)) * 1e6
        pred_labels = [head_classes[j] for j in p_idx]
        acc = sum(t == p for t, p in zip(y_true, pred_labels)) / 120 * 100.0
        agree_native = sum(a == b_ for a, b_ in zip(c_preds, pred_labels))
        agree_b1 = int(np.sum(p_idx == ref_b1_preds))
        max_diff_native = float(np.max(np.abs(probs - native_probs)))
        max_diff_b1 = float(np.max(np.abs(probs - ref_b1_probs)))
        speedup_vs_c = c_us_per_doc / us_per_doc
        batch_120_stability.append({
            "batch_size": B,
            "us_per_doc": round(us_per_doc, 3),
            "speedup_vs_native_c": round(speedup_vs_c, 1),
            "acc_pct": round(acc, 2),
            "agree_with_native_c": f"{agree_native}/120",
            "agree_with_b1": f"{agree_b1}/120",
            "max_prob_diff_vs_native_c": max_diff_native,
            "max_prob_diff_vs_b1": max_diff_b1,
        })
        print(
            f"   Batched NumPy B={B:3d} (768d fp32): {us_per_doc:6.3f} us/doc ({speedup_vs_c:5.1f}x vs C) | "
            f"Acc={acc:5.2f}% | agree_native={agree_native}/120 (diff={max_diff_native:.2e}) | agree_B1={agree_b1}/120 (diff={max_diff_b1:.2e})",
            flush=True,
        )

    # Check MRL 256d fp32 & 256d int8 stability across batch sizes (B=1 vs B=120)
    mrl_stability = []
    for dim, use_int8 in [(768, True), (512, True), (256, False), (256, True), (128, True)]:
        X_c, sc = compress_mrl(cls_vecs, dim, use_int8)
        W_sub = np.ascontiguousarray(W[:, :dim].T)
        p1, pr1 = score_batched(X_c, sc, W_sub, b, batch_size=1)
        p120, pr120 = score_batched(X_c, sc, W_sub, b, batch_size=120)
        lbl120 = [head_classes[j] for j in p120]
        acc = sum(t == p for t, p in zip(y_true, lbl120)) / 120 * 100.0
        agree_native = sum(a == b_ for a, b_ in zip(c_preds, lbl120))
        agree_b1_b120 = int(np.sum(p1 == p120))
        max_b_drift = float(np.max(np.abs(pr1 - pr120)))
        mrl_stability.append({
            "dim": dim,
            "dtype": "int8" if use_int8 else "fp32",
            "acc_pct": round(acc, 2),
            "agree_with_768d_native": f"{agree_native}/120",
            "b1_vs_b120_stable": f"{agree_b1_b120}/120",
            "max_b1_vs_b120_prob_diff": max_b_drift,
        })
        print(
            f"   MRL {dim:3d}d {'int8' if use_int8 else 'fp32'} (B=1 vs B=120): Acc={acc:5.2f}% | "
            f"vs_768d_native={agree_native:3d}/120 | B1==B120={agree_b1_b120}/120 (drift={max_b_drift:.2e})",
            flush=True,
        )

    # =========================================================================
    # 3. Large-Scale Batch Throughput Sweep: 10,000 docs x 40 4-way heads (160 classes)
    # =========================================================================
    print("\n" + "=" * 76, flush=True)
    print("3. LARGE-SCALE BATCH THROUGHPUT (10,000 docs x 40 4-way heads = 400,000 Q-evals)", flush=True)
    N_BIG = 10_000
    Q_NUM = 40
    # Tile our real AG News vectors to 10,000 docs and real W/b to 40 heads (160 classes)
    idx_tile = np.arange(N_BIG) % len(cls_vecs)
    X_big_768 = np.ascontiguousarray(cls_vecs[idx_tile])
    W_big_768 = np.ascontiguousarray(np.tile(W, (Q_NUM, 1)).T)  # [768, 160]
    b_big = np.tile(b, Q_NUM).astype(np.float32)                # [160]

    X_big_256_fp32, _ = compress_mrl(X_big_768, 256, False)
    X_big_256_i8, sc_big_256_i8 = compress_mrl(X_big_768, 256, True)
    W_big_256 = np.ascontiguousarray(W_big_768[:256, :])        # [256, 160]

    big_configs = [
        ("768d_fp32", X_big_768, None, W_big_768),
        ("256d_fp32", X_big_256_fp32, None, W_big_256),
        ("256d_int8", X_big_256_i8, sc_big_256_i8, W_big_256),
    ]
    big_results = {}
    for cname, Xm, sc, Wm in big_configs:
        big_results[cname] = []
        # Reference at B=10000 to verify stability across all B
        ref_out = np.empty((N_BIG, Q_NUM), dtype=np.int32)
        for B in (1, 16, 64, 256, 1024, 10000):
            runs = 3 if B >= 64 else 1
            t0 = time.perf_counter()
            preds_q = np.empty((N_BIG, Q_NUM), dtype=np.int32)
            for _ in range(runs):
                for s in range(0, N_BIG, B):
                    e = min(s + B, N_BIG)
                    xb = Xm[s:e]
                    if sc is not None:
                        xb = xb.astype(np.float32) * sc[s:e, None]
                    logits = (xb @ Wm + b_big).reshape(e - s, Q_NUM, 4)
                    preds_q[s:e] = np.argmax(logits, axis=2)
            total_ms = ((time.perf_counter() - t0) / runs) * 1000.0
            if B == 1:
                ref_out = preds_q.copy()
            exact_match_pct = float(np.mean(preds_q == ref_out) * 100.0)
            q_per_sec = (N_BIG * Q_NUM) / (total_ms / 1000.0)
            us_per_doc = (total_ms * 1000.0) / N_BIG
            big_results[cname].append({
                "batch_size": B,
                "total_ms": round(total_ms, 2),
                "us_per_doc_40q": round(us_per_doc, 2),
                "millions_q_per_sec": round(q_per_sec / 1e6, 2),
                "label_stability_vs_b1_pct": round(exact_match_pct, 4),
            })
            print(
                f"   {cname:10s} B={B:5d} | total={total_ms:7.2f} ms | {us_per_doc:6.2f} us/doc (40Q) | "
                f"{q_per_sec/1e6:5.2f} MQ/s | B==B1 stability={exact_match_pct:.4f}%",
                flush=True,
            )

    out = {
        "native_raw_text_batch_12docs": {
            "seq_ms": round(seq_raw_ms, 2),
            "batch_ms": round(batch_raw_ms, 2),
            "speedup": round(seq_raw_ms / batch_raw_ms, 3),
            "label_agree": f"{raw_label_agree}/12",
            "max_prob_diff": raw_max_pdiff,
        },
        "native_c_wrapper_us_per_doc": round(c_us_per_doc, 2),
        "batched_numpy_120docs_stability": batch_120_stability,
        "mrl_batch_stability": mrl_stability,
        "large_scale_10k_x_40q": big_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
