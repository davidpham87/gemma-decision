"""Pure functional helpers for prompt-to-fitted-head alignment (Track B)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from gemma_decision import normalize_l2
from scripts._all6_apo_helpers import (
    bench_cel_speed,
    clean_binary_metrics,
    tune_val_thresholds_clean,
    verify_binary_tree_cel_parity,
)
from scripts._loss_apo_engine import check_abstraction_lint
from scripts._mmsd2_tree_cel import build_prompt_lookup

_WORD_RE = re.compile(r"[a-z0-9']+")


def fit_unit_head(
    X_train: np.ndarray, y_train: np.ndarray, reg_c: float = 1.0,
) -> np.ndarray:
    """Fit L2-normalized logistic-regression head on train split ONLY."""
    clf = LogisticRegression(C=reg_c, max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    w = np.asarray(clf.coef_[0], dtype=np.float32)
    return np.ascontiguousarray(normalize_l2(w[None, :])[0], dtype=np.float32)


def prompt_direction(v_pos: np.ndarray, v_neg: np.ndarray) -> np.ndarray:
    """Compute unit direction normalize(emb(pos) - emb(neg))."""
    diff = np.asarray(v_pos, dtype=np.float32) - np.asarray(
        v_neg, dtype=np.float32,
    )
    return np.ascontiguousarray(
        normalize_l2(diff[None, :])[0], dtype=np.float32,
    )


def residual_decomposition(
    w_prompt: np.ndarray, w_fit: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return (cos(w_prompt, w_fit), unit residual orthogonal to w_prompt)."""
    wp = np.asarray(w_prompt, dtype=np.float32).reshape(-1)
    wf = np.asarray(w_fit, dtype=np.float32).reshape(-1)
    cos_v = float(np.clip(np.dot(wp, wf), -1.0, 1.0))
    raw_r = (wf - cos_v * wp).astype(np.float32)
    norm_r = float(np.linalg.norm(raw_r))
    if norm_r < 1e-8:
        return cos_v, np.zeros_like(wf, dtype=np.float32)
    return cos_v, np.ascontiguousarray(raw_r / norm_r, dtype=np.float32)


def _neg_pool(
    y: np.ndarray, sibling_mask: np.ndarray | None, min_k: int,
) -> np.ndarray:
    if sibling_mask is not None:
        sib = np.flatnonzero((y == 0) & sibling_mask)
        if len(sib) >= min_k:
            return sib
    return np.flatnonzero(y == 0)


def build_contrast_ex_head(
    X_train: np.ndarray, y_train: np.ndarray, w_fit: np.ndarray,
    top_k: int = 32, sibling_mask_tr: np.ndarray | None = None,
) -> np.ndarray:
    """Build unit head from top-k train contrastive examples (0 leakage)."""
    s_fit = (X_train @ w_fit).astype(np.float32)
    pos_all = np.flatnonzero(y_train == 1)
    pos_idx = pos_all[np.argsort(-s_fit[pos_all])[:top_k]]
    neg_pool = _neg_pool(y_train, sibling_mask_tr, top_k)
    neg_idx = neg_pool[np.argsort(-s_fit[neg_pool])[:top_k]]
    diff = np.mean(X_train[pos_idx], axis=0) - np.mean(
        X_train[neg_idx], axis=0,
    )
    return np.ascontiguousarray(
        normalize_l2(diff[None, :].astype(np.float32))[0], dtype=np.float32,
    )


def _clip_text(txt: str, max_len: int = 160) -> str:
    clean = " ".join(str(txt).split())
    return clean[:max_len] + ("..." if len(clean) > max_len else "")


def _ranked_examples(
    texts: Sequence[str], scores: np.ndarray, indices: np.ndarray,
    top_k: int, descending: bool = True,
) -> list[dict[str, Any]]:
    if len(indices) == 0:
        return []
    sub = scores[indices]
    order = np.argsort(-sub if descending else sub)[:top_k]
    return [
        {
            "val_pos": int(indices[j]),
            "score": round(float(scores[indices[j]]), 4),
            "text": _clip_text(texts[int(indices[j])]),
        }
        for j in order
    ]


def extract_contrastive_val_examples(
    X_val: np.ndarray, y_val: np.ndarray, val_texts: Sequence[str],
    w_fit: np.ndarray, w_prompt: np.ndarray, r: np.ndarray,
    top_k: int = 5, r_k: int = 4, sibling_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract sharpest val contrastive pairs & +r/-r residual examples."""
    s_fit = (X_val @ w_fit).astype(np.float32)
    s_r = (X_val @ r).astype(np.float32)
    s_pr = (X_val @ w_prompt).astype(np.float32)
    pos_i = np.flatnonzero(y_val == 1)
    neg_i = _neg_pool(y_val, sibling_mask, top_k)
    return {
        "sharp_pos": _ranked_examples(val_texts, s_fit, pos_i, top_k, True),
        "sharp_neg": _ranked_examples(val_texts, s_fit, neg_i, top_k, True),
        "plus_r": _ranked_examples(val_texts, s_r, pos_i, r_k, True),
        "minus_r": _ranked_examples(val_texts, s_r, neg_i, r_k, False),
        "prompt_mean_gap": round(
            float(np.mean(s_pr[pos_i]) - np.mean(s_pr[neg_i])), 4,
        ),
    }


def eval_direction_scores(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    w_dir: np.ndarray, eval_test: bool = False,
) -> dict[str, Any]:
    """Score [N, D] @ w_dir, tune max_f1 on val, evaluate splits."""
    sc = (X @ w_dir).astype(np.float32)
    th = tune_val_thresholds_clean(sc[splits == 1], y[splits == 1])
    active = (("train", 0), ("val", 1), ("test", 2))
    metrics: dict[str, dict[str, float | None]] = {}
    for sn, sid in (active if eval_test else active[:2]):
        m = splits == sid
        yp = (sc[m] >= th["max_f1"]).astype(np.int64)
        hp = (
            (sc[m] >= th["hp_85"]).astype(np.int64)
            if th["hp_85"] is not None else None
        )
        metrics[sn] = clean_binary_metrics(y[m], yp, sc[m], hp)
    return {"thresholds": th, "metrics": metrics, "scores": sc}


def load_align_prompt_lookup(
    base_prompts: dict[str, np.ndarray],
    align_npz_path: Path | None,
) -> dict[str, np.ndarray]:
    """Merge base prompt_embs with align_prompts_256d_int8.npz."""
    merged = dict(base_prompts)
    if align_npz_path is not None and align_npz_path.exists():
        with np.load(align_npz_path, allow_pickle=False) as z:
            merged.update(build_prompt_lookup(z["keys"], z["embs_f32"]))
    return merged


def _five_grams(text: str) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def check_abstract_and_5gram(
    prompts: Sequence[str], val_texts: Sequence[str],
) -> dict[str, Any]:
    """Verify abstraction lint and 0 five-word n-gram overlap with val."""
    lint_bad = [
        {"prompt": p, "viols": check_abstraction_lint(p)["violations"]}
        for p in prompts
        if not check_abstraction_lint(p)["ok"]
    ]
    val_5g: set[tuple[str, ...]] = set()
    for t in val_texts:
        val_5g.update(_five_grams(t))
    overlaps = [
        p for p in prompts if len(_five_grams(p) & val_5g) > 0
    ]
    return {
        "ok": len(lint_bad) == 0 and len(overlaps) == 0,
        "lint_violations": lint_bad,
        "five_gram_overlaps": overlaps,
    }


def _select_aligned_tree_val(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, depths: Sequence[int],
) -> tuple[int, str | None, DecisionTreeClassifier]:
    tr, va = splits == 0, splits == 1
    best = (-1.0, int(depths[0]), None, None)
    for cw in (None, "balanced"):
        for d in depths:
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


def _tree_metrics(
    y: np.ndarray, y_c: np.ndarray, probs: np.ndarray,
    splits: np.ndarray, eval_test: bool,
) -> dict[str, dict[str, float | None]]:
    act = (("train", 0), ("val", 1), ("test", 2))
    return {
        sn: clean_binary_metrics(
            y[splits == sid], y_c[splits == sid], probs[splits == sid], None,
        )
        for sn, sid in (act if eval_test else act[:2])
    }


def fit_eval_aligned_tree_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int] = (3, 4, 5, 6),
    eval_test: bool = False,
) -> dict[str, Any]:
    """Tune (depth, class_weight) on val, compile C99 CEL, verify 0-diff."""
    best_d, best_cw, clf = _select_aligned_tree_val(X, y, splits, depths)
    cel, op_p, y_c = verify_binary_tree_cel_parity(clf, X, feature_names)
    probs = clf.predict_proba(X)[:, 1].astype(np.float32)
    metrics = _tree_metrics(y, y_c, probs, splits, eval_test)
    sp = (
        bench_cel_speed(cel, op_p, X, feature_names, splits == 2)
        if eval_test else None
    )
    return {
        "best_depth": best_d, "class_weight": best_cw,
        "cel_expr": cel.cel_expr, "op_params": op_p,
        "metrics": metrics, "speed": sp,
    }
