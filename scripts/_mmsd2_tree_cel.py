"""Pure helpers: int8 256d dequant/scoring and sklearn tree -> C99 CEL."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from gemma_decision import (
    CompiledSchema,
    FittedLinearHead,
    ParameterizedCEL,
    dequantize_int8,
    normalize_l2,
)
from gemma_decision.schema import _pack_question_specs


def dequant_l2_256d(q_i8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize int8 [N, D] + float32 scales and L2-normalize to float32."""
    raw = dequantize_int8(q_i8, scales)
    return np.ascontiguousarray(normalize_l2(raw), dtype=np.float32)


def build_prompt_lookup(
    keys: Sequence[str], embs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map prompt string -> L2-normalized float32 vector."""
    normed = normalize_l2(np.asarray(embs, dtype=np.float32))
    return {str(k): np.ascontiguousarray(normed[i]) for i, k in enumerate(keys)}


def contrast_spec(
    name: str, vp: np.ndarray, vn: np.ndarray,
    temp: float = 0.05, mode: str = "cls",
) -> dict[str, Any]:
    """Build a zero-shot ContrastQuestion spec from precomputed vectors."""
    diff = normalize_l2(np.asarray(vp, np.float32) - np.asarray(vn, np.float32))
    W = (2.0 * diff)[None, :].astype(np.float32)
    return {
        "name": name, "kind": "binary_sigmoid", "prompt_mode": mode,
        "W": W, "b": np.zeros(1, np.float32), "class_names": ("true",),
        "temperature": float(temp), "threshold": 0.5, "is_zeroshot": True,
    }


def rubric_spec(
    name: str, vecs: Sequence[np.ndarray],
    temp: float = 0.08, mode: str = "cls",
) -> dict[str, Any]:
    """Build a zero-shot 5-level ScoreQuestion rubric spec from vectors."""
    mat = np.stack([np.asarray(v, np.float32) for v in vecs], axis=0)
    centered = normalize_l2(mat - np.mean(mat, axis=0, keepdims=True))
    cnames = tuple(str(i + 1) for i in range(len(vecs)))
    return {
        "name": name, "kind": "score", "prompt_mode": mode,
        "W": centered.astype(np.float32), "b": np.zeros(len(vecs), np.float32),
        "class_names": cnames, "temperature": float(temp),
        "threshold": 0.5, "is_zeroshot": True,
    }


def fitted_spec(
    name: str, head: FittedLinearHead, thresh: float = 0.5,
) -> dict[str, Any]:
    """Build a FittedLinearHead weight spec."""
    kind = "binary_sigmoid" if head.is_binary_sigmoid else "choice"
    return {
        "name": name, "kind": kind, "prompt_mode": head.prompt_mode,
        "W": head.weights, "b": head.biases, "class_names": head.class_names,
        "temperature": float(head.temperature), "threshold": float(thresh),
        "is_zeroshot": False,
    }


def compile_specs_to_schema(
    specs: Sequence[dict[str, Any]], dim: int = 256, model_id: str = "",
) -> CompiledSchema:
    """Pack pure weight specs into a CompiledSchema without MediaPipe."""
    slots, Wc, bc, Wq, bq, final_dim = _pack_question_specs(specs)
    return CompiledSchema(
        slots, Wc, bc, Wq, bq, dim=final_dim, model_id=model_id,
    )


def eval_schema_scores(
    schema: CompiledSchema, X: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate a CompiledSchema on [N, D] embeddings and return SoA scores."""
    Xc = X if schema.needs_cls else None
    Xq = X if schema.needs_qa else None
    res = schema.evaluate_embeddings(
        X_cls=Xc, X_qa=Xq, return_str_labels=False,
    )
    return res.scores_for_cel


def _combine_branch_cel(
    fname: str, pname: str, l_cel: str, r_cel: str,
) -> str:
    if l_cel == "true" and r_cel == "false":
        return f"({fname} <= op.{pname})"
    if l_cel == "false" and r_cel == "true":
        return f"({fname} > op.{pname})"
    return f"(({fname} <= op.{pname}) ? ({l_cel}) : ({r_cel}))"


def _tree_node_to_cel(
    tree_: Any, classes: np.ndarray, node_id: int,
    feature_names: Sequence[str], op_params: dict[str, float],
) -> str:
    left = int(tree_.children_left[node_id])
    if left == -1:
        pred = int(classes[int(np.argmax(tree_.value[node_id][0]))])
        return "true" if pred == 1 else "false"
    right = int(tree_.children_right[node_id])
    l_cel = _tree_node_to_cel(tree_, classes, left, feature_names, op_params)
    r_cel = _tree_node_to_cel(tree_, classes, right, feature_names, op_params)
    if l_cel == r_cel:
        return l_cel
    fname = feature_names[int(tree_.feature[node_id])]
    pname = f"t{node_id}"
    op_params[pname] = float(tree_.threshold[node_id])
    return _combine_branch_cel(fname, pname, l_cel, r_cel)


def sklearn_tree_to_cel(
    clf: DecisionTreeClassifier, feature_names: Sequence[str],
) -> tuple[str, dict[str, float]]:
    """Export fitted binary DecisionTreeClassifier to exact CEL + op params."""
    if len(feature_names) != int(clf.n_features_in_):
        raise ValueError(
            f"Expected {clf.n_features_in_} feats, got {len(feature_names)}"
        )
    op_params: dict[str, float] = {}
    expr = _tree_node_to_cel(
        clf.tree_, clf.classes_, 0, feature_names, op_params,
    )
    return expr, op_params


def compile_sklearn_tree_cel(
    clf: DecisionTreeClassifier,
    feature_names: Sequence[str],
    cache_dir: str | Path | None = None,
    use_openmp: bool = False,
) -> tuple[ParameterizedCEL, dict[str, float]]:
    """Convert sklearn DecisionTreeClassifier -> ParameterizedCEL + C99."""
    expr, op_params = sklearn_tree_to_cel(clf, feature_names)
    cel = ParameterizedCEL(expr)
    cel.compile_c(cache_dir=cache_dir, use_openmp=use_openmp)
    return cel, op_params


def scores_matrix_to_dict(
    X: np.ndarray, feature_names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Convert [N, F] float32 array to SoA dict[str, float32[N]]."""
    arr = np.asarray(X, dtype=np.float32)
    return {
        name: np.ascontiguousarray(arr[:, i], dtype=np.float32)
        for i, name in enumerate(feature_names)
    }


def _prf1(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, float, float]:
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(yt), 1)
    return acc, f1, prec, rec


def _auc_pair(
    yt: np.ndarray, y_score: np.ndarray | None,
) -> tuple[float, float]:
    if y_score is None or len(np.unique(yt)) <= 1:
        return 0.0, 0.0
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    return float(average_precision_score(yt, ys)), float(roc_auc_score(yt, ys))


def binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray,
    y_score: np.ndarray | None = None, hp_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Acc, F1, Precision, Recall, PR-AUC, ROC-AUC, HP-F1@0.85."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    acc, f1, prec, rec = _prf1(yt, yp)
    hp_f1 = (
        _prf1(yt, np.asarray(hp_pred, np.int64))[1]
        if hp_pred is not None else (f1 if prec >= 0.85 else 0.0)
    )
    pr_auc, roc_auc = _auc_pair(yt, y_score)
    return {
        "acc": round(acc, 4), "f1": round(f1, 4),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "pr_auc": round(pr_auc, 4), "roc_auc": round(roc_auc, 4),
        "hp_f1": round(hp_f1, 4),
    }


def _grid_prf1(
    yv: np.ndarray, preds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.sum((yv[None, :] == 1) & preds, axis=1).astype(np.float64)
    fp = np.sum((yv[None, :] == 0) & preds, axis=1).astype(np.float64)
    fn = np.sum((yv[None, :] == 1) & (~preds), axis=1).astype(np.float64)
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    rec = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    den = np.maximum(prec + rec, 1e-12)
    f1 = np.where((prec + rec) > 0, 2.0 * prec * rec / den, 0.0)
    return prec, rec, f1


def tune_val_thresholds(
    scores_val: np.ndarray, y_val: np.ndarray, target_p: float = 0.85,
) -> dict[str, float]:
    """Tune max-F1 and high-precision (P>=target_p) thresholds on val."""
    sc = np.asarray(scores_val, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_val, dtype=np.int64).reshape(-1)
    cands = np.unique(np.quantile(sc, np.linspace(0.01, 0.99, 199)))
    prec, _, f1 = _grid_prf1(yv, sc[None, :] >= cands[:, None])
    hp_mask = prec >= target_p
    hp_vals = np.where(hp_mask, f1, -1.0)
    hp_idx = (
        int(np.argmax(hp_vals)) if np.any(hp_mask) else int(np.argmax(prec))
    )
    return {
        "max_f1": float(cands[int(np.argmax(f1))]),
        "hp_85": float(cands[hp_idx]),
    }
