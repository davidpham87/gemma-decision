"""Pure FN/FP Topic Clustering & Snapshot Engine for Policy APO.

Every 10 iterations (0, 10, 20, 30, 40, 50), clusters False Positives and False
Negatives in 256d EmbeddingGemma-2 space, maps each cluster centroid to its
nearest semantic discussion topic, extracts TF-IDF keywords, top co-occurring
GoEmotions labels, and representative centroid examples. Zero disk/network I/O.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from gemma_decision import normalize_l2


def _cluster_keywords(texts: Sequence[str], top_k: int = 5) -> list[str]:
    if len(texts) < 2:
        return []
    try:
        vec = TfidfVectorizer(
            stop_words="english", max_features=200, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        )
        mat = vec.fit_transform(texts)
        scores = np.asarray(mat.mean(axis=0)).reshape(-1)
        vocab = vec.get_feature_names_out()
        order = np.argsort(-scores)[:top_k]
        return [str(vocab[i]) for i in order if scores[i] > 0]
    except ValueError:
        return []


def _nearest_topic(
    centroid: np.ndarray, topic_vecs: Mapping[str, np.ndarray],
) -> tuple[str, float]:
    best_name, best_cos = "unassigned", -1.0
    for name, vec in topic_vecs.items():
        c = float(np.dot(centroid, vec))
        if c > best_cos:
            best_name, best_cos = name, c
    return best_name, round(best_cos, 4)


def _top_emotions(
    l28_sub: np.ndarray, label_names: Sequence[str], top_k: int = 3,
) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for row in l28_sub:
        for idx in np.flatnonzero(row > 0):
            counts[label_names[int(idx)]] += 1
    n = max(len(l28_sub), 1)
    return [
        {"label": lbl, "count": int(cnt), "pct": round(100.0 * cnt / n, 1)}
        for lbl, cnt in counts.most_common(top_k)
    ]


def _representative_texts(
    X_c: np.ndarray, centroid: np.ndarray, idxs_c: np.ndarray,
    texts: Sequence[str], probs: np.ndarray, l28: np.ndarray,
    label_names: Sequence[str], k: int = 3,
) -> list[dict[str, Any]]:
    sims = X_c @ centroid
    order = np.argsort(-sims)[:k]
    out: list[dict[str, Any]] = []
    for j in order:
        g_idx = int(idxs_c[int(j)])
        emos = [label_names[c] for c in np.flatnonzero(l28[g_idx] > 0)]
        out.append({
            "idx": g_idx, "prob": round(float(probs[g_idx]), 4),
            "emotions": emos, "text": str(texts[g_idx])[:180],
        })
    return out


def _mean_binary_log_loss(y_c: np.ndarray, probs_c: np.ndarray) -> float:
    p_c = np.clip(probs_c, 1e-6, 1.0 - 1e-6)
    return float(np.mean(-(y_c * np.log(p_c) + (1 - y_c) * np.log(1.0 - p_c))))


def _describe_one_cluster(
    cid: int, idxs_c: np.ndarray, total_err: int, ctx: Mapping[str, Any],
) -> dict[str, Any]:
    X_c, probs, y_true = ctx["X"][idxs_c], ctx["probs"], ctx["y_true"]
    centroid = normalize_l2(np.mean(X_c, axis=0, keepdims=True).astype(np.float32))[0]
    topic_id, topic_cos = _nearest_topic(centroid, ctx["topic_vecs"])
    c_texts = [str(ctx["texts"][int(i)]) for i in idxs_c]
    return {
        "cluster_id": cid, "size": int(len(idxs_c)),
        "share_pct": round(100.0 * len(idxs_c) / max(total_err, 1), 1),
        "topic": topic_id, "topic_cos": topic_cos,
        "keywords": _cluster_keywords(c_texts, top_k=5),
        "mean_prob": round(float(np.mean(probs[idxs_c])), 4),
        "mean_log_loss": round(_mean_binary_log_loss(y_true[idxs_c], probs[idxs_c]), 4),
        "top_emotions": _top_emotions(ctx["l28"][idxs_c], ctx["label_names"], top_k=3),
        "examples": _representative_texts(X_c, centroid, idxs_c, ctx["texts"], probs, ctx["l28"], ctx["label_names"]),
        "_centroid": centroid,
    }


def _assign_spherical_clusters(X_err: np.ndarray, max_k: int) -> tuple[np.ndarray, int]:
    n_err = len(X_err)
    k = min(max_k, max(1, n_err // 8))
    if k == 1 or n_err < 4:
        return np.zeros(n_err, dtype=np.int32), 1
    km = KMeans(n_clusters=k, n_init=5, random_state=42)
    return km.fit_predict(X_err), k


def cluster_error_slice(
    err_idxs: np.ndarray, X: np.ndarray, y_true: np.ndarray, probs: np.ndarray,
    texts: Sequence[str], l28: np.ndarray, label_names: Sequence[str],
    topic_vecs: Mapping[str, np.ndarray], max_k: int = 5,
) -> list[dict[str, Any]]:
    """Spherical K-Means over error embeddings -> sorted topic cluster summaries."""
    n_err = len(err_idxs)
    if n_err == 0:
        return []
    labels, k = _assign_spherical_clusters(X[err_idxs], max_k)
    ctx = {"X": X, "y_true": y_true, "probs": probs, "texts": texts,
           "l28": l28, "label_names": label_names, "topic_vecs": topic_vecs}
    clusters = [
        _describe_one_cluster(cid, err_idxs[labels == cid], n_err, ctx)
        for cid in range(k) if np.any(labels == cid)
    ]
    return sorted(clusters, key=lambda c: (-c["size"], -c["mean_log_loss"]))


def _strip_private(clusters: Sequence[dict[str, Any]], keep: bool) -> list[dict[str, Any]]:
    if keep:
        return list(clusters)
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in clusters]


def snapshot_fn_fp_clusters(
    iteration: int, split_name: str, X: np.ndarray, y_true: np.ndarray,
    probs: np.ndarray, preds: np.ndarray, texts: Sequence[str],
    l28: np.ndarray, label_names: Sequence[str],
    topic_vecs: Mapping[str, np.ndarray], max_k: int = 5,
    keep_centroids: bool = False,
) -> dict[str, Any]:
    """Produce a complete FN & FP topic cluster snapshot at `iteration`."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(preds, dtype=int)
    fp_idxs = np.flatnonzero((yt == 0) & (yp == 1))
    fn_idxs = np.flatnonzero((yt == 1) & (yp == 0))
    fp_c = cluster_error_slice(fp_idxs, X, yt, probs, texts, l28, label_names, topic_vecs, max_k)
    fn_c = cluster_error_slice(fn_idxs, X, yt, probs, texts, l28, label_names, topic_vecs, max_k)
    return {
        "iteration": int(iteration), "split": split_name,
        "n_fp": int(len(fp_idxs)), "n_fn": int(len(fn_idxs)),
        "fp_clusters": _strip_private(fp_c, keep_centroids),
        "fn_clusters": _strip_private(fn_c, keep_centroids),
    }
