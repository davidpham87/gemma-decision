#!/usr/bin/env python3
"""Real-world AG News benchmark for EmbeddingGemma 2 (270M):
- Downloads 120 balanced test articles (30/class) + 40 balanced train articles (10/class)
  from HuggingFace Datasets Server API (`fancyzhx/ag_news`).
- Embeds all 120 test articles ONCE with UniversalEmbedder (qa + cls prefixes) and 40 train
  articles (cls prefix) + 4 option descriptions.
- Benchmarks native DecisionMaker (768d) via `_eval_native_with_embedding` from
  `split_decision_pipe.py` for BOTH Zero-Shot ChoiceQuestion and Fitted-Head ChoiceQuestion.
- Runs a full Matryoshka Representation Learning (MRL) dimension & quantization sweep:
  d in [768, 512, 256, 128, 64] x {fp32, symmetric int8}:
  * Zero-shot centroid-whitened accuracy (120 real test articles)
  * Linear classifier (L2-regularized Ridge + Multinomial Logistic Regression trained on the
    40 train vectors truncated to d) accuracy (120 real test articles)
  * Storage footprint per vector (bytes) and for 1M cached vectors (MiB)
  * Vectorized scoring latency for 10,000 cached embeddings x 40 4-way questions (160 options)
- Saves full JSON results to `results/benchmark_agnews_mrl.json`.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
)
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

# Ensure scripts/ is on sys.path for split_decision_pipe import
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = SCRIPT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DATA_PATH = BASE_DIR / "data" / "ag_news_real.json"
HEAD_PATH = BASE_DIR / "heads" / "agnews_fitted.head"
OUT_PATH = BASE_DIR / "results" / "benchmark_agnews_mrl.json"

HF_API_URL = "https://datasets-server.huggingface.co/rows"
DATASET_NAME = "fancyzhx/ag_news"

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
CLASS_KEYS = ["world", "sports", "business", "sci_tech"]
KEY_TO_IDX = {k: i for i, k in enumerate(CLASS_KEYS)}

CHOICE_INSTRUCTIONS = "Classify the topic category of this news article."
CHOICE_CRITERIA = {
    "world": "World news about international politics, foreign governments, diplomacy, military conflicts, and global affairs.",
    "sports": "Sports news about athletic games, matches, tournaments, teams, players, coaches, scores, and leagues.",
    "business": "Business and finance news about companies, stock markets, corporate earnings, mergers, trade, and the economy.",
    "sci_tech": "Science and technology news about computers, software, hardware, the internet, space exploration, and scientific research.",
}

MRL_DIMS = [768, 512, 256, 128, 64]


# ---------------------------------------------------------------------------
# 1. HuggingFace Datasets Server API Download
# ---------------------------------------------------------------------------

def fetch_hf_rows(split: str, offset: int, length: int = 100, retries: int = 4) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "dataset": DATASET_NAME,
        "config": "default",
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"{HF_API_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "agnews-mrl-bench/1.0"})
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return [r["row"] for r in payload.get("rows", [])]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_balanced_split(split: str, per_class: int, initial_rows: int) -> list[dict[str, Any]]:
    buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(4)}
    offset = 0
    fetched_total = 0

    while True:
        # Fetch in pages of 100 (HF Datasets Server max page size)
        page_len = 100
        rows = fetch_hf_rows(split=split, offset=offset, length=page_len)
        if not rows:
            break
        for idx_in_page, row in enumerate(rows):
            lbl = int(row["label"])
            if lbl in buckets and len(buckets[lbl]) < per_class:
                buckets[lbl].append({
                    "row_idx": offset + idx_in_page,
                    "text": str(row["text"]).strip(),
                    "label": lbl,
                    "label_name": CLASS_NAMES[lbl],
                    "label_key": CLASS_KEYS[lbl],
                })
        offset += len(rows)
        fetched_total += len(rows)
        all_full = all(len(v) >= per_class for v in buckets.values())
        if all_full and fetched_total >= initial_rows:
            break
        if all_full:
            break
        if offset >= 1000:
            break

    missing = {CLASS_NAMES[k]: per_class - len(v) for k, v in buckets.items() if len(v) < per_class}
    if missing:
        raise RuntimeError(f"Insufficient rows for split={split}: missing {missing}")

    # Interleave classes cleanly so order is deterministic and balanced
    selected: list[dict[str, Any]] = []
    for i in range(per_class):
        for c in range(4):
            selected.append(buckets[c][i])
    return selected


def download_agnews_subset() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("Downloading AG News from HuggingFace Datasets Server API...", flush=True)
    test_articles = fetch_balanced_split(split="test", per_class=30, initial_rows=200)
    train_articles = fetch_balanced_split(split="train", per_class=10, initial_rows=100)
    dl_sec = time.perf_counter() - t0

    dataset = {
        "dataset": DATASET_NAME,
        "source_api": HF_API_URL,
        "classes": [
            {"label": i, "name": CLASS_NAMES[i], "key": CLASS_KEYS[i]}
            for i in range(4)
        ],
        "counts": {
            "test_total": len(test_articles),
            "test_per_class": 30,
            "train_total": len(train_articles),
            "train_per_class": 10,
        },
        "test": test_articles,
        "train": train_articles,
    }
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(
        f"Saved {len(test_articles)} test + {len(train_articles)} train articles to "
        f"{DATA_PATH.name} in {dl_sec:.2f}s",
        flush=True,
    )
    return dataset


# ---------------------------------------------------------------------------
# 2. Math Helpers: L2-norm, Symmetric int8 Quantization, Metrics, Linear Models
# ---------------------------------------------------------------------------

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def mrl_truncate(x: np.ndarray, d: int) -> np.ndarray:
    return l2_normalize(np.ascontiguousarray(x[..., :d], dtype=np.float32))


def quantize_symmetric_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector symmetric absmax quantization to int8."""
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.maximum(max_abs / 127.0, 1e-12).astype(np.float32)
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_symmetric_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scale


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> dict[str, Any]:
    acc = float(np.mean(y_true == y_pred))
    correct = int(np.sum(y_true == y_pred))
    per_class = {}
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        support = int(np.sum(y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[CLASS_NAMES[c]] = {
            "accuracy": round(rec, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "correct": tp,
            "support": support,
        }
    return {
        "accuracy": round(acc, 4),
        "correct": correct,
        "total": int(len(y_true)),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


def latency_stats(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "total_ms": round(float(np.sum(arr)), 2),
    }


def fit_ridge_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 4,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2-regularized Ridge multiclass classifier via dual Woodbury form.
    Returns (W [num_classes, d], b [num_classes]).
    """
    X = X_train.astype(np.float64)
    n, d = X.shape
    Y = np.zeros((n, num_classes), dtype=np.float64)
    Y[np.arange(n), y_train] = 1.0

    # Center X and Y to handle unregularized bias cleanly
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean

    # Dual form: (Xc Xc^T + alpha I)^{-1} Yc  (n x n = 40 x 40, fast & exact)
    K = Xc @ Xc.T + alpha * np.eye(n, dtype=np.float64)
    dual = np.linalg.solve(K, Yc)
    W = (Xc.T @ dual).T  # (C, d)
    b = (y_mean - x_mean @ W.T).ravel()  # (C,)
    return W.astype(np.float32), b.astype(np.float32)


def fit_logistic_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 4,
    reg: float = 0.05,
    steps: int = 400,
    lr: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic L2-regularized multinomial logistic regression in pure numpy."""
    X = X_train.astype(np.float64)
    n, d = X.shape
    Y = np.zeros((n, num_classes), dtype=np.float64)
    Y[np.arange(n), y_train] = 1.0

    W = np.zeros((num_classes, d), dtype=np.float64)
    b = np.zeros(num_classes, dtype=np.float64)
    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    momentum = 0.9

    for _ in range(steps):
        logits = X @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        diff = (probs - Y) / n
        grad_W = diff.T @ X + reg * W
        grad_b = diff.sum(axis=0)

        vW = momentum * vW - lr * grad_W
        vb = momentum * vb - lr * grad_b
        W += vW
        b += vb

    return W.astype(np.float32), b.astype(np.float32)


def benchmark_vectorized_10k_40q(
    sample_vecs_d: np.ndarray,
    option_vecs_d: np.ndarray,
    dtype_mode: str,
    n_docs: int = 10_000,
    n_questions: int = 40,
    n_options_per_q: int = 4,
    warmup: int = 2,
    repeats: int = 7,
) -> dict[str, Any]:
    """Benchmark vectorized scoring of 10,000 cached embeddings x 40 4-way questions (160 options).

    For `fp32`:
      X_fp32 (10000, d) @ W_fp32.T (d, 160) -> reshape (10000, 40, 4) -> argmax
    For `int8`:
      Cached doc embeddings stored as X_q (10000, d) int8 + scales sx (10000, 1) fp32;
      Option matrix stored as W_q (160, d) int8 + scales sw (160, 1) fp32 (dequantized once to W_deq).
      Scores computed in cache-friendly chunks of 1,000 docs via dequant + BLAS SGEMM + scale + argmax.
    """
    d = sample_vecs_d.shape[1]
    # Tile real AG News embeddings to 10,000 cached vectors & 40 4-way questions (160 options)
    tile_docs = (n_docs + len(sample_vecs_d) - 1) // len(sample_vecs_d)
    X_fp32 = np.ascontiguousarray(np.tile(sample_vecs_d, (tile_docs, 1))[:n_docs], dtype=np.float32)
    W_fp32 = np.ascontiguousarray(np.tile(option_vecs_d, (n_questions, 1)), dtype=np.float32)
    assert W_fp32.shape == (n_questions * n_options_per_q, d)

    if dtype_mode == "fp32":
        def run_once() -> np.ndarray:
            scores = (X_fp32 @ W_fp32.T).reshape(n_docs, n_questions, n_options_per_q)
            return scores.argmax(axis=-1)

        vec_bytes_payload = d * 4
        vec_bytes_total = d * 4
    elif dtype_mode == "int8":
        X_q, s_x = quantize_symmetric_int8(X_fp32)
        W_q, s_w = quantize_symmetric_int8(W_fp32)
        # Dequantize the tiny 160-option schema matrix once at schema load time
        W_deq_T = np.ascontiguousarray(dequantize_symmetric_int8(W_q, s_w).T, dtype=np.float32)
        chunk_size = 1000

        def run_once() -> np.ndarray:
            preds = np.empty((n_docs, n_questions), dtype=np.int64)
            for start in range(0, n_docs, chunk_size):
                end = min(start + chunk_size, n_docs)
                # Dequantize chunk on the fly from compact int8 cache, run SGEMM, apply scale
                scores = (X_q[start:end].astype(np.float32) @ W_deq_T) * s_x[start:end]
                preds[start:end] = scores.reshape(-1, n_questions, n_options_per_q).argmax(axis=-1)
            return preds

        vec_bytes_payload = d * 1
        vec_bytes_total = d * 1 + 4  # int8 payload + 1 float32 per-vector scale
    else:
        raise ValueError(f"Unknown dtype_mode: {dtype_mode}")

    for _ in range(warmup):
        _ = run_once()

    run_times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = run_once()
        run_times_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(run_times_ms))
    mean_ms = float(np.mean(run_times_ms))
    total_q_evals = n_docs * n_questions  # 400,000 question evaluations
    q_evals_per_sec = total_q_evals / (median_ms / 1000.0)
    per_doc_40q_us = (median_ms * 1000.0) / n_docs

    return {
        "n_docs": n_docs,
        "n_questions": n_questions,
        "n_options_total": n_questions * n_options_per_q,
        "median_ms": round(median_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "min_ms": round(float(np.min(run_times_ms)), 3),
        "per_doc_40q_us": round(per_doc_40q_us, 3),
        "million_q_evals_per_sec": round(q_evals_per_sec / 1e6, 3),
        "vector_bytes_payload": vec_bytes_payload,
        "vector_bytes_with_scale": vec_bytes_total,
        "storage_1m_payload_mib": round((vec_bytes_payload * 1_000_000) / (1024 ** 2), 2),
        "storage_1m_with_scale_mib": round((vec_bytes_total * 1_000_000) / (1024 ** 2), 2),
        "compression_vs_768_fp32": round((768 * 4) / vec_bytes_total, 2),
    }


# ---------------------------------------------------------------------------
# 3. Main Benchmark Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Download real AG News subset
    dataset = download_agnews_subset()
    test_articles = dataset["test"]
    train_articles = dataset["train"]
    y_test = np.array([a["label"] for a in test_articles], dtype=np.int64)
    y_train = np.array([a["label"] for a in train_articles], dtype=np.int64)

    # Step 2: Embed all 120 test articles ONCE (qa + cls), 40 train articles (cls), and 4 options
    print("\nLoading UniversalEmbedder (270M)...", flush=True)
    t0 = time.perf_counter()
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            l2_normalize=True,
        )
    )
    ue_load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"UniversalEmbedder loaded in {ue_load_ms:.1f} ms", flush=True)

    # Warmup 1 embed so XNNPACK / runtime caches are warm
    _ = ue.embed_text("task: question answering | query: warmup")

    qa_vecs = np.empty((len(test_articles), 768), dtype=np.float32)
    cls_vecs = np.empty((len(test_articles), 768), dtype=np.float32)
    qa_embed_ms: list[float] = []
    cls_embed_ms: list[float] = []

    print(f"Embedding {len(test_articles)} test articles (qa + cls prefixes)...", flush=True)
    for i, art in enumerate(test_articles):
        text = art["text"]

        t0 = time.perf_counter()
        qa_res = ue.embed_text(f"task: question answering | query: {text}")
        qa_embed_ms.append((time.perf_counter() - t0) * 1000.0)
        qa_vecs[i] = np.asarray(qa_res.embeddings[0].embedding, dtype=np.float32)

        t0 = time.perf_counter()
        cls_res = ue.embed_text(f"task: classification | query: {text}")
        cls_embed_ms.append((time.perf_counter() - t0) * 1000.0)
        cls_vecs[i] = np.asarray(cls_res.embeddings[0].embedding, dtype=np.float32)

        if (i + 1) % 30 == 0:
            print(
                f"  embedded {i + 1}/{len(test_articles)} test articles "
                f"(avg qa={np.mean(qa_embed_ms):.1f}ms, cls={np.mean(cls_embed_ms):.1f}ms)",
                flush=True,
            )

    train_cls_vecs = np.empty((len(train_articles), 768), dtype=np.float32)
    train_embed_ms: list[float] = []
    print(f"Embedding {len(train_articles)} train articles (cls prefix)...", flush=True)
    for i, art in enumerate(train_articles):
        t0 = time.perf_counter()
        res = ue.embed_text(f"task: classification | query: {art['text']}")
        train_embed_ms.append((time.perf_counter() - t0) * 1000.0)
        train_cls_vecs[i] = np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    # Embed 4 option descriptions for zero-shot MRL centroid-whitened scoring.
    # EmbeddingGemma 2 asymmetric QA uses `title: none | text: ...` for document/option side;
    # also test plain `<instructions>\n<criterion>` to verify closest parity to DecisionMaker.
    option_templates = {
        "title_none_with_inst": [
            f"title: none | text: {CHOICE_INSTRUCTIONS}\n{CHOICE_CRITERIA[k]}" for k in CLASS_KEYS
        ],
        "title_none_desc_only": [
            f"title: none | text: {CHOICE_CRITERIA[k]}" for k in CLASS_KEYS
        ],
        "plain_with_inst": [
            f"{CHOICE_INSTRUCTIONS}\n{CHOICE_CRITERIA[k]}" for k in CLASS_KEYS
        ],
    }
    option_vecs_by_tpl: dict[str, np.ndarray] = {}
    for tpl_name, prompts in option_templates.items():
        vecs = np.stack([
            np.asarray(ue.embed_text(p).embeddings[0].embedding, dtype=np.float32)
            for p in prompts
        ])
        option_vecs_by_tpl[tpl_name] = vecs

    ue.close()

    # Step 3: Native DecisionMaker (768d) — Zero-Shot & Fitted-Head via _eval_native_with_embedding
    print("\nRunning Native DecisionMaker (768d) benchmarks...", flush=True)
    dm_options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        max_num_tokens=2048,
    )

    # 3a. Export Fitted Head (.head) from the 40 real train articles
    train_examples_by_key: dict[str, list[str]] = {k: [] for k in CLASS_KEYS}
    for art in train_articles:
        train_examples_by_key[art["label_key"]].append(art["text"])

    fitted_train_q = ChoiceQuestion(
        input_prompt=InputPrompt.CLASSIFICATION,
        examples=train_examples_by_key,
    )
    dm_train = DecisionMaker.create_from_options(dm_options)
    t0 = time.perf_counter()
    exported_heads = dm_train.export_fitted_heads({"agnews_topic": fitted_train_q})
    head_export_ms = (time.perf_counter() - t0) * 1000.0
    dm_train.close()

    head_bytes = exported_heads["agnews_topic"]
    HEAD_PATH.write_bytes(head_bytes)
    print(f"Exported {HEAD_PATH.name}: {len(head_bytes):,} bytes in {head_export_ms:.1f} ms", flush=True)

    # 3b. Prewarm BOTH zero-shot ChoiceQuestion and fitted-head ChoiceQuestion on a fresh DecisionMaker
    zs_schema = {
        "agnews_zs": ChoiceQuestion(
            instructions=CHOICE_INSTRUCTIONS,
            criteria=CHOICE_CRITERIA,
        )
    }
    fh_schema = {
        "agnews_fh": ChoiceQuestion(
            fitted_head=head_bytes,
        )
    }

    dm = DecisionMaker.create_from_options(dm_options)
    t0 = time.perf_counter()
    dm.prewarm_schema(zs_schema)
    zs_prewarm_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(fh_schema)
    fh_prewarm_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup 1 call each
    _ = _eval_native_with_embedding(dm, qa_vecs[0], zs_schema)
    _ = _eval_native_with_embedding(dm, cls_vecs[0], fh_schema)

    native_zs_preds = np.empty(len(test_articles), dtype=np.int64)
    native_fh_preds = np.empty(len(test_articles), dtype=np.int64)
    native_zs_ms: list[float] = []
    native_fh_ms: list[float] = []

    for i in range(len(test_articles)):
        t0 = time.perf_counter()
        res_zs = _eval_native_with_embedding(dm, qa_vecs[i], zs_schema)["agnews_zs"]
        native_zs_ms.append((time.perf_counter() - t0) * 1000.0)
        native_zs_preds[i] = KEY_TO_IDX[res_zs.selected_key]

        t0 = time.perf_counter()
        res_fh = _eval_native_with_embedding(dm, cls_vecs[i], fh_schema)["agnews_fh"]
        native_fh_ms.append((time.perf_counter() - t0) * 1000.0)
        native_fh_preds[i] = KEY_TO_IDX[res_fh.selected_key]

    dm.close()

    native_zs_metrics = compute_metrics(y_test, native_zs_preds)
    native_fh_metrics = compute_metrics(y_test, native_fh_preds)
    qa_embed_stats = latency_stats(qa_embed_ms)
    cls_embed_stats = latency_stats(cls_embed_ms)
    native_zs_lat = latency_stats(native_zs_ms)
    native_fh_lat = latency_stats(native_fh_ms)

    print(
        f"Native DecisionMaker (768d) Zero-Shot:  "
        f"acc={native_zs_metrics['accuracy']*100:.2f}% ({native_zs_metrics['correct']}/120), "
        f"macro_f1={native_zs_metrics['macro_f1']:.4f} | "
        f"Stage1={qa_embed_stats['mean_ms']:.2f}ms vs Stage2={native_zs_lat['mean_ms']:.4f}ms "
        f"({qa_embed_stats['mean_ms']/native_zs_lat['mean_ms']:,.0f}x faster)",
        flush=True,
    )
    print(
        f"Native DecisionMaker (768d) FittedHead: "
        f"acc={native_fh_metrics['accuracy']*100:.2f}% ({native_fh_metrics['correct']}/120), "
        f"macro_f1={native_fh_metrics['macro_f1']:.4f} | "
        f"Stage1={cls_embed_stats['mean_ms']:.2f}ms vs Stage2={native_fh_lat['mean_ms']:.4f}ms "
        f"({cls_embed_stats['mean_ms']/native_fh_lat['mean_ms']:,.0f}x faster)",
        flush=True,
    )

    # Pick option prompt template with highest 768d agreement with native DecisionMaker
    best_tpl = None
    best_agree = -1.0
    tpl_diagnostics: dict[str, Any] = {}
    for tpl_name, raw_opt in option_vecs_by_tpl.items():
        opt_w = l2_normalize(raw_opt - raw_opt.mean(axis=0, keepdims=True))
        preds_768 = (qa_vecs @ opt_w.T).argmax(axis=-1)
        agree = float(np.mean(preds_768 == native_zs_preds))
        acc = float(np.mean(preds_768 == y_test))
        tpl_diagnostics[tpl_name] = {
            "agreement_with_native_dm_768d": round(agree, 4),
            "accuracy_768d": round(acc, 4),
        }
        if agree > best_agree or (agree == best_agree and acc > tpl_diagnostics.get(best_tpl or "", {}).get("accuracy_768d", -1)):
            best_agree = agree
            best_tpl = tpl_name

    assert best_tpl is not None
    raw_opt_vecs = option_vecs_by_tpl[best_tpl]
    print(
        f"\nSelected zero-shot MRL option template `{best_tpl}` "
        f"(768d agreement with native DM = {best_agree*100:.2f}%, "
        f"acc = {tpl_diagnostics[best_tpl]['accuracy_768d']*100:.2f}%)",
        flush=True,
    )

    # Step 4: Matryoshka Embedding Size Sweep (d in [768, 512, 256, 128, 64] x fp32 / int8)
    print("\nRunning Matryoshka (MRL) sweep across dims x {fp32, int8}...", flush=True)
    mrl_sweep: list[dict[str, Any]] = []

    for d in MRL_DIMS:
        # Truncate to [:d] and re-L2-normalize
        qa_d_fp32 = mrl_truncate(qa_vecs, d)
        cls_test_d_fp32 = mrl_truncate(cls_vecs, d)
        cls_train_d_fp32 = mrl_truncate(train_cls_vecs, d)
        opt_d_fp32 = mrl_truncate(raw_opt_vecs, d)
        # Centroid-whiten options within the truncated d-dim subspace + L2-normalize
        opt_d_whitened_fp32 = l2_normalize(opt_d_fp32 - opt_d_fp32.mean(axis=0, keepdims=True))

        for dtype_mode in ("fp32", "int8"):
            if dtype_mode == "fp32":
                qa_eval = qa_d_fp32
                opt_eval = opt_d_whitened_fp32
                cls_train_eval = cls_train_d_fp32
                cls_test_eval = cls_test_d_fp32
                quant_cos_sim_mean = 1.0
            else:
                # Symmetric int8 quantization on cached embeddings & whitened options
                qa_q, qa_s = quantize_symmetric_int8(qa_d_fp32)
                qa_eval = dequantize_symmetric_int8(qa_q, qa_s)

                opt_q, opt_s = quantize_symmetric_int8(opt_d_whitened_fp32)
                opt_eval = dequantize_symmetric_int8(opt_q, opt_s)

                tr_q, tr_s = quantize_symmetric_int8(cls_train_d_fp32)
                cls_train_eval = dequantize_symmetric_int8(tr_q, tr_s)

                te_q, te_s = quantize_symmetric_int8(cls_test_d_fp32)
                cls_test_eval = dequantize_symmetric_int8(te_q, te_s)

                # Measure cosine fidelity of int8 quantization vs fp32 at dim d
                cos_fid = np.sum(qa_d_fp32 * l2_normalize(qa_eval), axis=-1)
                quant_cos_sim_mean = float(np.mean(cos_fid))

            # 4a. Zero-shot centroid-whitened accuracy
            zs_scores = qa_eval @ opt_eval.T
            zs_preds = zs_scores.argmax(axis=-1)
            zs_metrics = compute_metrics(y_test, zs_preds)
            zs_agree_native = float(np.mean(zs_preds == native_zs_preds))

            # 4b. Linear classifiers trained on 40 train vectors truncated to d
            W_ridge, b_ridge = fit_ridge_classifier(cls_train_eval, y_train, num_classes=4, alpha=1.0)
            ridge_preds = (cls_test_eval @ W_ridge.T + b_ridge).argmax(axis=-1)
            ridge_metrics = compute_metrics(y_test, ridge_preds)
            ridge_agree_native = float(np.mean(ridge_preds == native_fh_preds))

            W_log, b_log = fit_logistic_classifier(cls_train_eval, y_train, num_classes=4, reg=0.05)
            log_preds = (cls_test_eval @ W_log.T + b_log).argmax(axis=-1)
            log_metrics = compute_metrics(y_test, log_preds)
            log_agree_native = float(np.mean(log_preds == native_fh_preds))

            # 4c. Vectorized scoring latency: 10,000 cached embeddings x 40 4-way questions (160 options)
            vec_bench = benchmark_vectorized_10k_40q(
                sample_vecs_d=qa_d_fp32,
                option_vecs_d=opt_d_whitened_fp32,
                dtype_mode=dtype_mode,
            )

            entry = {
                "dim": d,
                "dtype": dtype_mode,
                "quant_cosine_fidelity": round(quant_cos_sim_mean, 6),
                "zero_shot": {
                    "accuracy": zs_metrics["accuracy"],
                    "correct": zs_metrics["correct"],
                    "total": zs_metrics["total"],
                    "macro_f1": zs_metrics["macro_f1"],
                    "agreement_with_native_dm_768d": round(zs_agree_native, 4),
                    "per_class": zs_metrics["per_class"],
                },
                "linear_ridge": {
                    "accuracy": ridge_metrics["accuracy"],
                    "correct": ridge_metrics["correct"],
                    "total": ridge_metrics["total"],
                    "macro_f1": ridge_metrics["macro_f1"],
                    "agreement_with_native_fh_768d": round(ridge_agree_native, 4),
                    "per_class": ridge_metrics["per_class"],
                },
                "linear_logistic": {
                    "accuracy": log_metrics["accuracy"],
                    "correct": log_metrics["correct"],
                    "total": log_metrics["total"],
                    "macro_f1": log_metrics["macro_f1"],
                    "agreement_with_native_fh_768d": round(log_agree_native, 4),
                    "per_class": log_metrics["per_class"],
                },
                "storage": {
                    "bytes_per_vec_payload": vec_bench["vector_bytes_payload"],
                    "bytes_per_vec_with_scale": vec_bench["vector_bytes_with_scale"],
                    "mib_per_1m_payload": vec_bench["storage_1m_payload_mib"],
                    "mib_per_1m_with_scale": vec_bench["storage_1m_with_scale_mib"],
                    "compression_vs_768_fp32": vec_bench["compression_vs_768_fp32"],
                },
                "scoring_10k_x_40q": {
                    "median_ms": vec_bench["median_ms"],
                    "mean_ms": vec_bench["mean_ms"],
                    "min_ms": vec_bench["min_ms"],
                    "per_doc_40q_us": vec_bench["per_doc_40q_us"],
                    "million_q_evals_per_sec": vec_bench["million_q_evals_per_sec"],
                },
            }
            mrl_sweep.append(entry)

    total_runtime_s = time.perf_counter() - t_start

    results = {
        "benchmark": "ag_news_real_world_mrl_sweep",
        "model": MODEL_PATH.name,
        "dataset": {
            "name": DATASET_NAME,
            "path": str(DATA_PATH),
            "test_count": len(test_articles),
            "test_per_class": 30,
            "train_count": len(train_articles),
            "train_per_class": 10,
            "classes": CLASS_NAMES,
            "avg_test_chars": round(float(np.mean([len(a["text"]) for a in test_articles])), 1),
            "avg_test_words": round(float(np.mean([len(a["text"].split()) for a in test_articles])), 1),
        },
        "stage1_embedding_latency": {
            "universal_embedder_load_ms": round(ue_load_ms, 2),
            "test_qa_prefix": qa_embed_stats,
            "test_cls_prefix": cls_embed_stats,
            "train_cls_prefix": latency_stats(train_embed_ms),
        },
        "native_decision_maker_768d": {
            "zero_shot": {
                "metrics": native_zs_metrics,
                "prewarm_ms": round(zs_prewarm_ms, 2),
                "stage2_eval_latency": native_zs_lat,
                "stage2_speedup_vs_stage1": round(qa_embed_stats["mean_ms"] / native_zs_lat["mean_ms"], 1),
            },
            "fitted_head": {
                "head_path": str(HEAD_PATH),
                "head_bytes": len(head_bytes),
                "head_export_ms": round(head_export_ms, 2),
                "prewarm_ms": round(fh_prewarm_ms, 2),
                "metrics": native_fh_metrics,
                "stage2_eval_latency": native_fh_lat,
                "stage2_speedup_vs_stage1": round(cls_embed_stats["mean_ms"] / native_fh_lat["mean_ms"], 1),
            },
        },
        "mrl_option_template_selected": best_tpl,
        "mrl_option_template_diagnostics": tpl_diagnostics,
        "mrl_sweep": mrl_sweep,
        "total_runtime_sec": round(total_runtime_s, 2),
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print clean summary table
    print("\n" + "=" * 108)
    print(f"AG News Real-World MRL Sweep (120 test articles, 30/class | 40 train articles, 10/class | 270M)")
    print("=" * 108)
    print(
        f"Native DecisionMaker 768d | Zero-Shot: {native_zs_metrics['accuracy']*100:5.2f}% "
        f"(F1={native_zs_metrics['macro_f1']:.4f}, Stage2={native_zs_lat['mean_ms']:.4f}ms) | "
        f"Fitted Head: {native_fh_metrics['accuracy']*100:5.2f}% "
        f"(F1={native_fh_metrics['macro_f1']:.4f}, Stage2={native_fh_lat['mean_ms']:.4f}ms, {len(head_bytes):,}B)"
    )
    print(
        f"Stage 1 Embed Latency     | QA mean={qa_embed_stats['mean_ms']:.2f}ms (med={qa_embed_stats['median_ms']:.2f}ms) | "
        f"CLS mean={cls_embed_stats['mean_ms']:.2f}ms (med={cls_embed_stats['median_ms']:.2f}ms)"
    )
    print("-" * 108)
    header = (
        f"{'Dim':>4} {'Dtype':>5} | {'ZS Acc':>7} {'ZS F1':>6} | "
        f"{'Ridge':>7} {'LogReg':>7} | {'Bytes/v':>8} {'1M (MiB)':>9} {'Comp':>6} | "
        f"{'10k x 40Q':>10} {'MQ/s':>6}"
    )
    print(header)
    print("-" * 108)
    for row in mrl_sweep:
        print(
            f"{row['dim']:>4} {row['dtype']:>5} | "
            f"{row['zero_shot']['accuracy']*100:6.2f}% {row['zero_shot']['macro_f1']:6.4f} | "
            f"{row['linear_ridge']['accuracy']*100:6.2f}% {row['linear_logistic']['accuracy']*100:6.2f}% | "
            f"{row['storage']['bytes_per_vec_with_scale']:>7}B {row['storage']['mib_per_1m_with_scale']:>8.1f} "
            f"{row['storage']['compression_vs_768_fp32']:>5.1f}x | "
            f"{row['scoring_10k_x_40q']['median_ms']:>8.2f}ms {row['scoring_10k_x_40q']['million_q_evals_per_sec']:>6.2f}"
        )
    print("=" * 108)
    print(f"Saved full results to {OUT_PATH} | Total runtime: {total_runtime_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
