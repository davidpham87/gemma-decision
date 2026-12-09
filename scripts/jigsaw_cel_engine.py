#!/usr/bin/env python3
"""Reusable Subquestion Schema + Real CEL Evaluation Engine for Jigsaw 2,000.

Enforces strict dataset hygiene:
  - `train` (1,600): Only for fitting atomic subquestion linear heads (NEVER overall `is_toxic`).
  - `eval`  (200):   Used for iterative schema improvement, error inspection, & CEL threshold tuning.
  - `test`  (200):   Strictly held-out; evaluated only for unbiased reporting, never inspected for tuning.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import celpy
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models" / "onnx_q4"
DATA_DIR = BASE_DIR / "data" / "jigsaw_2000"
DATASET_JSON = DATA_DIR / "dataset.json"
CACHE_NPZ = DATA_DIR / "cached_embeddings.npz"

EMPTY_FEAT = np.zeros((0, 512), dtype=np.float32)


def load_jigsaw_cache() -> dict[str, Any]:
    with open(DATASET_JSON, "r", encoding="utf-8") as f:
        ds = json.load(f)
    samples = ds["samples"]
    npz = np.load(CACHE_NPZ)
    embs_768 = npz["embs_768"]
    embs_256_i8 = npz["embs_256_i8"]
    scales_256 = npz["scales_256"]

    splits: dict[str, dict[str, Any]] = {}
    for sp in ("train", "eval", "test"):
        idx = [i for i, s in enumerate(samples) if s["split"] == sp]
        splits[sp] = {
            "indices": idx,
            "samples": [samples[i] for i in idx],
            "X768": embs_768[idx],
            "X256_i8": embs_256_i8[idx],
            "sc256": scales_256[idx],
            "y_toxic": np.array([samples[i]["is_toxic"] for i in idx], dtype=np.int64),
            "sub_labels": {
                k: np.array([samples[i]["labels"][k] for i in idx], dtype=np.int64)
                for k in ("severe_toxic", "obscene", "threat", "insult", "identity_hate")
            },
        }
    return {"split_counts": ds["split_counts"], "splits": splits}


class OptionEmbedder:
    """Embeds subquestion positive/negative prototype texts in the exact same ONNX Q4 space."""

    def __init__(self) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(ONNX_DIR / "model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
        self.pad_id = self.tok.token_to_id("<pad>") or 0
        self._cache: dict[str, np.ndarray] = {}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            encs = self.tok.encode_batch(missing)
            seq_len = min(max(len(e.ids) for e in encs), 256)
            B = len(encs)
            ids = np.full((B, seq_len), self.pad_id, dtype=np.int64)
            mask = np.zeros((B, seq_len), dtype=np.int64)
            for i, e in enumerate(encs):
                L = min(len(e.ids), seq_len)
                ids[i, :L] = e.ids[:L]
                mask[i, :L] = 1
            (out,) = self.sess.run(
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
            for t, v in zip(missing, out):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts], axis=0)


def compile_zeroshot_subquestions(
    embedder: OptionEmbedder,
    subq_specs: dict[str, tuple[str, str]],
    temp: float = 0.05,
) -> tuple[list[str], np.ndarray, float]:
    """Compile zero-shot binary subquestions (`name -> (pos_desc, neg_desc)`) into
    a centroid-whitened contrast matrix W [Q, 768] so scoring all Q subquestions on N docs
    is a single BLAS matmul: `p_yes = sigmoid((X @ W.T) / temp)`.
    """
    names = list(subq_specs.keys())
    pos_texts = [f"title: yes | text: {subq_specs[k][0]}" for k in names]
    neg_texts = [f"title: no | text: {subq_specs[k][1]}" for k in names]
    V_pos = embedder.embed_texts(pos_texts)  # [Q, 768]
    V_neg = embedder.embed_texts(neg_texts)  # [Q, 768]

    # Within-question centroid whitening (matches MediaPipe DecisionMaker prewarm):
    # w_pos = norm(v_pos - mean), w_neg = norm(v_neg - mean) = -w_pos -> diff = 2 * w_pos
    diff = V_pos - V_neg
    diff_norm = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12)
    # Since w_pos = +diff_norm and w_neg = -diff_norm, logit_yes - logit_no = 2 * (x . diff_norm) / temp
    W = (2.0 * diff_norm).astype(np.float32)
    return names, W, temp


def score_zeroshot_subquestions(X: np.ndarray, W: np.ndarray, temp: float = 0.05) -> np.ndarray:
    """Return [N, Q] calibrated probabilities in (0, 1) via one BLAS SGEMM."""
    logits = np.clip((X @ W.T) / temp, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def fit_binary_l2_head(X: np.ndarray, y: np.ndarray, reg: float = 0.01, balanced: bool = True, steps: int = 400) -> tuple[np.ndarray, float]:
    """Fast L2-regularized binary logistic regression on cached embeddings [N, D]."""
    N, D = X.shape
    y_f = y.astype(np.float64)
    if balanced:
        n_pos = max(float(np.sum(y_f == 1)), 1.0)
        n_neg = max(float(np.sum(y_f == 0)), 1.0)
        sw = np.where(y_f == 1, N / (2.0 * n_pos), N / (2.0 * n_neg))
    else:
        sw = np.ones(N, dtype=np.float64)
    sw /= np.sum(sw)

    # Compact Newton / damped gradient with momentum in primal space (D=768, N=1600 -> ~30ms)
    w = np.zeros(D, dtype=np.float64)
    b = 0.0
    m_w = np.zeros(D, dtype=np.float64)
    v_w = np.zeros(D, dtype=np.float64)
    m_b, v_b = 0.0, 0.0
    lr = 0.15
    for t in range(1, steps + 1):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y_f) * sw
        gw = X.T @ err + reg * w
        gb = float(np.sum(err))
        m_w = 0.9 * m_w + 0.1 * gw
        v_w = 0.999 * v_w + 0.001 * (gw * gw)
        m_b = 0.9 * m_b + 0.1 * gb
        v_b = 0.999 * v_b + 0.001 * (gb * gb)
        mw_hat = m_w / (1.0 - 0.9 ** t)
        vw_hat = v_w / (1.0 - 0.999 ** t)
        mb_hat = m_b / (1.0 - 0.9 ** t)
        vb_hat = v_b / (1.0 - 0.999 ** t)
        w -= lr * mw_hat / (np.sqrt(vw_hat) + 1e-8)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
        if t % 50 == 0 and np.max(np.abs(gw)) < 1e-5:
            break
    return w.astype(np.float32), float(b)


def eval_cel_tree(
    cel_expr: str,
    feature_names: list[str],
    scores_nq: np.ndarray,
    constants: dict[str, float],
) -> tuple[np.ndarray, float]:
    """Compile and evaluate a real `cel-python` deterministic boolean tree over N samples."""
    env = celpy.Environment()
    ast = env.compile(cel_expr)
    prog = env.program(ast)

    cel_consts = {k: celpy.celtypes.DoubleType(float(v)) for k, v in constants.items()}
    N = scores_nq.shape[0]
    preds = np.empty(N, dtype=np.int64)

    t0 = time.perf_counter()
    for i in range(N):
        activation = dict(cel_consts)
        row = scores_nq[i]
        for j, name in enumerate(feature_names):
            activation[name] = celpy.celtypes.DoubleType(float(row[j]))
        res = prog.evaluate(activation)
        preds[i] = 1 if bool(res) else 0
    cel_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / N
    return preds, cel_ms_per_sample


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # Negative class F1 for macro F1
    n_prec = tn / (tn + fn) if (tn + fn) else 0.0
    n_rec = tn / (tn + fp) if (tn + fp) else 0.0
    n_f1 = 2 * n_prec * n_rec / (n_prec + n_rec) if (n_prec + n_rec) else 0.0

    acc = (tp + tn) / len(y_true)
    return {
        "accuracy": round(acc * 100.0, 2),
        "pos_f1": round(f1, 4),
        "pos_precision": round(prec, 4),
        "pos_recall": round(rec, 4),
        "macro_f1": round(0.5 * (f1 + n_f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
