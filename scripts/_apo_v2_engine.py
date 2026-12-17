"""Pure functional helpers for Positive-Choice-Only APO v2 (Track A + B)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import re
from typing import Any, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from gemma_decision import normalize_l2
from scripts._all6_apo_helpers import (
    clean_binary_metrics,
    tune_val_thresholds_clean,
    verify_binary_tree_cel_parity,
)
from scripts._head_align_helpers import (
    eval_direction_scores,
    fit_unit_head,
    residual_decomposition,
)
from scripts._loss_apo_engine import (
    _fit_logreg,
    check_abstraction_lint,
    compute_flip_matrix,
)

_NEG_WORD_RE = re.compile(
    r"\b(no|not|never|without|non|none|neither|nor|lack|lacking|lacks|"
    r"absent|absence|devoid|avoid|avoiding|cannot|can't|isn't|aren't|"
    r"doesn't|don't|didn't|won't|wouldn't|shouldn't|couldn't|free of)\b",
    re.IGNORECASE,
)
_NON_PFX_RE = re.compile(r"\bnon-[a-z0-9]+", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+")


def word_5grams(text: str) -> set[tuple[str, ...]]:
    """Extract lowercased 5-word n-grams from text."""
    toks = _WORD_RE.findall(text.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def check_positive_choice_lint(text: str) -> dict[str, Any]:
    """Reject negation words, non- prefixes, and abstraction violations."""
    neg_hits = [m.group(0).lower() for m in _NEG_WORD_RE.finditer(text)]
    pfx_hits = [m.group(0).lower() for m in _NON_PFX_RE.finditer(text)]
    neg_v = sorted(set(neg_hits + pfx_hits))
    abs_v = check_abstraction_lint(text)["violations"]
    return {
        "ok": len(neg_v) == 0 and len(abs_v) == 0,
        "neg_violations": neg_v,
        "abs_violations": abs_v,
    }


def check_choice_spec_lint(
    spec: dict[str, Any], val_5g: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Lint all pos_choices & neg_choices in a sub-question spec."""
    opts = list(spec.get("pos_choices", ())) + list(spec.get("neg_choices", ()))
    bad_lint = [
        {"text": t, **check_positive_choice_lint(t)}
        for t in opts
        if not check_positive_choice_lint(t)["ok"]
    ]
    bad_5g = (
        [t for t in opts if len(word_5grams(t) & val_5g) > 0]
        if val_5g else []
    )
    ok = len(opts) >= 2 and len(bad_lint) == 0 and len(bad_5g) == 0
    return {"ok": ok, "lint_bad": bad_lint, "five_gram_bad": bad_5g}


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)


def score_multichoice(
    X: np.ndarray,
    W_pos: np.ndarray,
    W_neg: np.ndarray,
    temp: float = 0.05,
) -> np.ndarray:
    """Compute P(pos) = sum(softmax(X @ W_choices.T / T)[pos_idx])."""
    wp = normalize_l2(np.asarray(W_pos, dtype=np.float32))
    wn = normalize_l2(np.asarray(W_neg, dtype=np.float32))
    W = np.vstack([wp, wn])
    logits = (np.asarray(X, dtype=np.float32) @ W.T) / float(temp)
    probs = _softmax_rows(logits)
    return np.sum(probs[:, : len(wp)], axis=1).astype(np.float32)


def multichoice_spec(
    name: str,
    pos_vecs: Sequence[np.ndarray],
    neg_vecs: Sequence[np.ndarray],
    temp: float = 0.05,
) -> dict[str, Any]:
    """Build CompiledSchema-compatible 'choice' spec from pos/neg vectors."""
    wp = normalize_l2(np.stack([np.asarray(v, np.float32) for v in pos_vecs]))
    wn = normalize_l2(np.stack([np.asarray(v, np.float32) for v in neg_vecs]))
    W = np.vstack([wp, wn]).astype(np.float32)
    cnames = tuple(
        [f"pos_{i}" for i in range(len(wp))]
        + [f"neg_{j}" for j in range(len(wn))]
    )
    return {
        "name": name, "kind": "choice", "prompt_mode": "cls",
        "W": W, "b": np.zeros(len(W), np.float32), "class_names": cnames,
        "temperature": float(temp), "threshold": 0.5, "is_zeroshot": True,
    }


def score_specs_matrix(
    specs: Sequence[dict[str, Any]],
    X: np.ndarray,
    lookup: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Score positive-choice specs on X -> ([N, F], feature_names)."""
    cols: list[np.ndarray] = []
    names: list[str] = []
    for sp in specs:
        wp = np.stack([lookup[s] for s in sp["pos_choices"]], axis=0)
        wn = np.stack([lookup[s] for s in sp["neg_choices"]], axis=0)
        t = float(sp.get("temperature", 0.05))
        cols.append(score_multichoice(X, wp, wn, temp=t))
        names.append(str(sp["name"]))
    mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    return mat, names


def margin_direction(W_pos: np.ndarray, W_neg: np.ndarray) -> np.ndarray:
    """Compute unit direction normalize(mean(W_pos) - mean(W_neg))."""
    mp = np.mean(np.asarray(W_pos, dtype=np.float32), axis=0)
    mn = np.mean(np.asarray(W_neg, dtype=np.float32), axis=0)
    diff = (mp - mn).astype(np.float32)
    return np.ascontiguousarray(
        normalize_l2(diff[None, :])[0], dtype=np.float32,
    )


def compute_neg_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Negative Recall (TNR = TN / (TN + FP))."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    denom = tn + fp
    return 1.0 if denom == 0 else float(tn / denom)


def binary_metrics_tnr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    hp_pred: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute binary metrics including neg_recall (TNR)."""
    m = clean_binary_metrics(y_true, y_pred, y_score=y_score, hp_pred=hp_pred)
    m["neg_recall"] = round(compute_neg_recall(y_true, y_pred), 4)
    return m


def _sweep_logreg_tnr(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, reg_cs: Sequence[float],
) -> tuple[float, dict[str, Any], np.ndarray]:
    tr, va = splits == 0, splits == 1
    best = (-1.0, 1.0, {}, np.zeros(len(y), dtype=np.float32))
    for c in reg_cs:
        sc = _fit_logreg(X, y, tr, float(c))
        th = tune_val_thresholds_clean(sc[va], y[va])
        yp = (sc[va] >= th["max_f1"]).astype(np.int64)
        f1_v = float(clean_binary_metrics(y[va], yp)["f1"] or 0.0)
        if f1_v > best[0]:
            best = (f1_v, float(c), th, sc)
    return best[1], best[2], best[3]


def fit_eval_linear_apo_tnr(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    reg_cs: Sequence[float] = (0.1, 0.25, 1.0, 2.0), eval_test: bool = False,
) -> dict[str, Any]:
    """Fit LogReg on train, tune on val, return metrics with TNR."""
    bc, bth, bsc = _sweep_logreg_tnr(X, y, splits, reg_cs)
    preds = (bsc >= bth["max_f1"]).astype(np.int64)
    act = (("train", 0), ("val", 1), ("test", 2))
    metrics: dict[str, dict[str, float | None]] = {}
    for sn, sid in (act if eval_test else act[:2]):
        m = splits == sid
        yp = (bsc[m] >= bth["max_f1"]).astype(np.int64)
        hp = (bsc[m] >= bth["hp_85"]).astype(int) if bth["hp_85"] else None
        metrics[sn] = binary_metrics_tnr(y[m], yp, bsc[m], hp)
    return {
        "best_c": bc, "thresholds": bth, "scores": bsc,
        "preds": preds, "metrics": metrics,
    }


def _select_tree_val(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, depths: Sequence[int],
) -> tuple[int, str | None, DecisionTreeClassifier]:
    tr, va = splits == 0, splits == 1
    best: tuple[float, int, str | None, Any] = (
        -1.0, int(depths[0]), None, None,
    )
    for d in depths:
        for cw in (None, "balanced"):
            clf = DecisionTreeClassifier(
                max_depth=int(d), min_samples_leaf=20,
                class_weight=cw, random_state=42,
            ).fit(X[tr], y[tr])
            f1_v = float(
                clean_binary_metrics(y[va], clf.predict(X[va]))["f1"] or 0.0,
            )
            if f1_v > best[0]:
                best = (f1_v, int(d), cw, clf)
    assert best[3] is not None
    return best[1], best[2], best[3]


def fit_eval_tree_cel_tnr(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int] = (3, 4, 5, 6),
    eval_test: bool = False,
) -> dict[str, Any]:
    """Tune tree on val, compile C99 CEL (5-backend 0-diff), include TNR."""
    bd, bcw, clf = _select_tree_val(X, y, splits, depths)
    cel, op_p, y_c = verify_binary_tree_cel_parity(clf, X, feature_names)
    probs = clf.predict_proba(X)[:, 1].astype(np.float32)
    act = (("train", 0), ("val", 1), ("test", 2))[: 3 if eval_test else 2]
    metrics = {
        sn: binary_metrics_tnr(y[splits == sid], y_c[splits == sid],
                               probs[splits == sid])
        for sn, sid in act
    }
    return {
        "best_depth": bd, "class_weight": bcw, "clf": clf,
        "cel": cel, "op_params": op_p, "preds": y_c,
        "probs": probs, "metrics": metrics,
    }


def _single_tree_path(
    clf: DecisionTreeClassifier, row: np.ndarray,
    names: Sequence[str],
) -> str:
    tr = clf.tree_
    node, parts = 0, []
    while tr.children_left[node] != tr.children_right[node]:
        f = int(tr.feature[node])
        th = float(tr.threshold[node])
        v = float(row[f])
        go_left = v <= th
        op = "<=" if go_left else ">"
        parts.append(f"{names[f]}({v:.3f}) {op} {th:.3f}")
        ch = tr.children_left if go_left else tr.children_right
        node = int(ch[node])
    cnts = tr.value[node][0]
    p1 = float(cnts[1] / max(float(np.sum(cnts)), 1e-9))
    pred = int(np.argmax(cnts))
    return " & ".join(parts) + f" -> pred={pred}(p={p1:.2f})"


def extract_tree_error_paths(
    clf: DecisionTreeClassifier, X: np.ndarray,
    feature_names: Sequence[str], indices: Sequence[int],
    max_n: int = 5,
) -> list[dict[str, Any]]:
    """Extract root-to-leaf decision paths for given row indices."""
    out: list[dict[str, Any]] = []
    for idx in list(indices)[:max_n]:
        i = int(idx)
        out.append({
            "idx": i,
            "path": _single_tree_path(clf, X[i], feature_names),
        })
    return out


def track_b_step_eval(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    w_fit: np.ndarray, W_pos: np.ndarray, W_neg: np.ndarray,
    eval_test: bool = False,
) -> dict[str, Any]:
    """Evaluate Track B margin direction, cos(w_margin, w_fit), and TNR."""
    wm = margin_direction(W_pos, W_neg)
    cos_v, r = residual_decomposition(wm, w_fit)
    res = eval_direction_scores(X, y, splits, wm, eval_test=eval_test)
    sc, th = res["scores"], res["thresholds"]
    for sn, sid in (("train", 0), ("val", 1), ("test", 2)):
        if sn in res["metrics"]:
            m = splits == sid
            tnr = compute_neg_recall(y[m], (sc[m] >= th["max_f1"]).astype(int))
            res["metrics"][sn]["neg_recall"] = round(tnr, 4)
    return {
        "w_margin": wm, "cos_fit": round(cos_v, 4), "residual_r": r,
        "thresholds": th, "metrics": res["metrics"],
    }


__all__ = [
    "binary_metrics_tnr",
    "check_choice_spec_lint",
    "check_positive_choice_lint",
    "compute_flip_matrix",
    "compute_neg_recall",
    "extract_tree_error_paths",
    "fit_eval_linear_apo_tnr",
    "fit_eval_tree_cel_tnr",
    "fit_unit_head",
    "margin_direction",
    "multichoice_spec",
    "residual_decomposition",
    "score_multichoice",
    "score_specs_matrix",
    "track_b_step_eval",
    "word_5grams",
]
