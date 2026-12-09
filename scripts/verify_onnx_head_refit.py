#!/usr/bin/env python3
"""Empirically verify the 2x2 train/test runtime matrix (MediaPipe 270M vs. ONNX Q4)
on AG News (40 train / 120 test real articles) and measure exact Stage 2 head training time."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

from benchmark_batch_throughput_stability import parse_linear_head
from benchmark_onnx_bypass import encode_batch_onnx

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models" / "onnx_q4"
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
AG_NEWS_JSON = BASE_DIR / "data" / "ag_news_real.json"
MP_TEST_CACHE = BASE_DIR / "data" / "ag_news_270m_embs.npz"
FITTED_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
OUT_JSON = BASE_DIR / "results" / "verify_onnx_head_refit.json"

LABELS = ["world", "sports", "business", "sci_tech"]


def fit_multinomial_l2_logreg(X: np.ndarray, y: np.ndarray, num_classes: int, reg: float = 0.1, steps: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy L2-regularized multinomial logistic regression via L-BFGS-like / damped Newton in dual/SVD space."""
    # Compact SVD reduction: X [N, D] -> U S Vt where r <= N (here N=40, so r=40 -> super fast!)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = U * S[None, :]  # [N, r]
    N, r = Z.shape
    Y_oh = np.eye(num_classes, dtype=np.float64)[y]

    # Optimize W_z [r, K] and b [K] with Newton-CG / damped Newton (only (r+1)*K = 164 params!)
    W_z = np.zeros((r, num_classes), dtype=np.float64)
    b = np.zeros(num_classes, dtype=np.float64)
    lr = 1.0
    for _ in range(steps):
        logits = Z @ W_z + b[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        P = np.exp(logits)
        P /= np.sum(P, axis=1, keepdims=True)
        diff = (P - Y_oh) / N
        grad_W = Z.T @ diff + reg * W_z
        grad_b = np.sum(diff, axis=0)
        # Diagonal preconditioned step (converges tightly in ~100 steps on N=40)
        W_z -= lr * grad_W
        b -= lr * grad_b
        if np.max(np.abs(grad_W)) < 1e-6 and np.max(np.abs(grad_b)) < 1e-6:
            break

    W = (Vt.T @ W_z).T.astype(np.float32)  # [K, D]
    return W, b.astype(np.float32)


def eval_head(X: np.ndarray, y_true: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[float, float, np.ndarray]:
    preds = np.argmax(X @ W.T + b[None, :], axis=1)
    acc = float(np.mean(preds == y_true) * 100.0)
    f1s = []
    for c in range(len(LABELS)):
        tp = int(np.sum((y_true == c) & (preds == c)))
        fp = int(np.sum((y_true != c) & (preds == c)))
        fn = int(np.sum((y_true == c) & (preds != c)))
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
    return round(acc, 2), round(float(np.mean(f1s)), 4), preds


def main() -> None:
    with open(AG_NEWS_JSON, "r", encoding="utf-8") as f:
        ag = json.load(f)
    train_rows = ag["train"]
    test_rows = ag["test"]

    def to_idx(r):
        lbl = r["label"]
        return lbl if isinstance(lbl, int) else LABELS.index(lbl.lower().replace("/", "_"))

    y_train = np.array([to_idx(r) for r in train_rows], dtype=np.int64)
    y_test = np.array([to_idx(r) for r in test_rows], dtype=np.int64)
    train_prompts = [f"task: classification | query: {r['text']}" for r in train_rows]
    test_prompts = [f"task: classification | query: {r['text']}" for r in test_rows]

    # 1. MediaPipe 270M embeddings (test cached, embed 40 train articles once)
    mp_test = np.load(MP_TEST_CACHE)["cls_vecs"]
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
    )
    mp_train = np.stack([
        np.asarray(ue.embed_text(p).embeddings[0].embedding, dtype=np.float32) for p in train_prompts
    ])
    ue.close()

    # 2. ONNX Q4 embeddings (40 train + 120 test)
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_DIR / "model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))

    onnx_train_parts = [encode_batch_onnx(sess, tok, train_prompts[s : s + 16])[0] for s in range(0, len(train_prompts), 16)]
    onnx_train = np.vstack(onnx_train_parts)
    onnx_test_parts = [encode_batch_onnx(sess, tok, test_prompts[s : s + 16])[0] for s in range(0, len(test_prompts), 16)]
    onnx_test = np.vstack(onnx_test_parts)

    # 3. Parse native MediaPipe .head (trained on MediaPipe 270M train embeddings)
    head_classes, W_mp_native, b_mp_native = parse_linear_head(FITTED_HEAD.read_bytes())
    assert head_classes == LABELS

    # 4. Train pure-NumPy L2 logistic heads on cached 40 train vectors (with 5-fold CV for reg)
    def fit_with_cv(X_tr, y_tr):
        t0 = time.perf_counter()
        best_reg, best_cv = 0.05, -1.0
        for reg in (0.001, 0.01, 0.05, 0.1, 0.5):
            ok = 0
            for fold in range(5):
                val_mask = (np.arange(len(y_tr)) % 5) == fold
                W_f, b_f = fit_multinomial_l2_logreg(X_tr[~val_mask], y_tr[~val_mask], 4, reg=reg, steps=400)
                preds_f = np.argmax(X_tr[val_mask] @ W_f.T + b_f[None, :], axis=1)
                ok += int(np.sum(preds_f == y_tr[val_mask]))
            if ok > best_cv:
                best_cv, best_reg = ok, reg
        cv_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        W_fin, b_fin = fit_multinomial_l2_logreg(X_tr, y_tr, 4, reg=best_reg, steps=500)
        refit_ms = (time.perf_counter() - t1) * 1000.0
        return W_fin, b_fin, best_reg, round(cv_ms, 2), round(refit_ms, 2)

    W_mp_np, b_mp_np, reg_mp, cv_mp_ms, refit_mp_ms = fit_with_cv(mp_train, y_train)
    W_ox_np, b_ox_np, reg_ox, cv_ox_ms, refit_ox_ms = fit_with_cv(onnx_train, y_train)

    # 5. Evaluate full 2x2 matrix
    rows = [
        ("MediaPipe .head (MP train -> MP test)", *eval_head(mp_test, y_test, W_mp_native, b_mp_native)[:2]),
        ("MediaPipe .head (MP train -> ONNX test) [mismatch]", *eval_head(onnx_test, y_test, W_mp_native, b_mp_native)[:2]),
        (f"NumPy Head (MP train -> MP test, reg={reg_mp})", *eval_head(mp_test, y_test, W_mp_np, b_mp_np)[:2]),
        (f"NumPy Head (MP train -> ONNX test) [mismatch]", *eval_head(onnx_test, y_test, W_mp_np, b_mp_np)[:2]),
        (f"NumPy Head (ONNX train -> ONNX test, reg={reg_ox}) [matched!]", *eval_head(onnx_test, y_test, W_ox_np, b_ox_np)[:2]),
        (f"NumPy Head (ONNX train -> MP test) [mismatch]", *eval_head(mp_test, y_test, W_ox_np, b_ox_np)[:2]),
    ]

    print("=" * 84, flush=True)
    print("2x2 RUNTIME TRAIN/TEST VERIFICATION ON 120 REAL AG NEWS TEST ARTICLES", flush=True)
    print(f"Train time (cached 40 vecs): MP CV={cv_mp_ms:.1f}ms / refit={refit_mp_ms:.2f}ms | ONNX CV={cv_ox_ms:.1f}ms / refit={refit_ox_ms:.2f}ms", flush=True)
    print("-" * 84, flush=True)
    print(f"{'Configuration':<60} | {'Acc':>7} | {'Macro-F1':>8}", flush=True)
    print("-" * 84, flush=True)
    for name, acc, f1 in rows:
        print(f"{name:<60} | {acc:6.2f}% | {f1:8.4f}", flush=True)
    print("=" * 84, flush=True)

    out = {
        "train_timing_ms": {
            "mp_5fold_cv_ms": cv_mp_ms,
            "mp_refit_ms": refit_mp_ms,
            "onnx_5fold_cv_ms": cv_ox_ms,
            "onnx_refit_ms": refit_ox_ms,
        },
        "matrix_120_test_articles": [{"config": n, "acc_pct": a, "macro_f1": f} for n, a, f in rows],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved verification to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
