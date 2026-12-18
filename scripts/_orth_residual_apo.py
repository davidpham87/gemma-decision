"""Pure functional helpers for Orthogonal Residual & Stability-Preserving APO.

Zero disk/network I/O. Provides:
- Gram-Schmidt orthogonalization in embedding space (R^D) and sample space (R^N)
- Residual-aligned orthogonal prompt-pair mining from cached prompt matrices
- Train-only orthogonal residual contrastive head fitting
- Newton-damped shallow residual decision tree steps (transparent & stable)
- Stability & regression preservation metrics
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from gemma_decision import normalize_l2


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def orthonormal_basis(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Build [K, D] orthonormal basis via QR over non-empty 1D vectors."""
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    mat = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors], axis=1)
    q, r = np.linalg.qr(mat, mode="reduced")
    keep = np.abs(np.diag(r)) > 1e-7
    return np.ascontiguousarray(q[:, keep].T, dtype=np.float32)


def gram_schmidt_residualize(
    vec: np.ndarray, basis: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Project `vec` orthogonal to orthonormal rows of `basis`; return (v_perp, ratio)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm_v = float(np.linalg.norm(v))
    if norm_v < 1e-12:
        return np.zeros_like(v, dtype=np.float32), 0.0
    if basis.size == 0 or basis.shape[0] == 0:
        return (v / norm_v).astype(np.float32), 1.0
    b64 = np.asarray(basis, dtype=np.float64)
    proj = b64.T @ (b64 @ v)
    perp = v - proj
    norm_p = float(np.linalg.norm(perp))
    if norm_p < 1e-12:
        return np.zeros_like(v, dtype=np.float32), 0.0
    return (perp / norm_p).astype(np.float32), round(float(norm_p / norm_v), 5)


def sample_orthogonality_and_res_corr(
    col_tr: np.ndarray, active_cols_tr: Sequence[np.ndarray], residuals_tr: np.ndarray,
) -> tuple[float, float]:
    """Return (orthogonality_ratio, |corr(col_perp, residuals)|) on train."""
    c = np.asarray(col_tr, dtype=np.float64) - float(np.mean(col_tr))
    r = np.asarray(residuals_tr, dtype=np.float64) - float(np.mean(residuals_tr))
    if not active_cols_tr:
        denom = float(np.linalg.norm(c) * np.linalg.norm(r))
        return 1.0, round(abs(float(np.dot(c, r)) / max(denom, 1e-12)), 5)
    centered = [np.asarray(a, dtype=np.float64) - float(np.mean(a)) for a in active_cols_tr]
    basis = orthonormal_basis(centered)
    c_perp, orth = gram_schmidt_residualize(c, basis)
    denom = float(np.linalg.norm(c_perp) * np.linalg.norm(r))
    corr = abs(float(np.dot(c_perp, r)) / max(denom, 1e-12))
    return orth, round(corr, 5)


def orthogonal_residual_direction(
    X_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray, emb_basis: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute residual gradient X_tr^T (y - p) projected orthogonal to `emb_basis`."""
    res = (np.asarray(y_tr, dtype=np.float64) - np.asarray(p_tr, dtype=np.float64))
    grad = (X_tr.T @ res.astype(np.float32)).astype(np.float64)
    return gram_schmidt_residualize(grad, emb_basis)


def mine_orthogonal_prompt_pairs(
    d_perp: np.ndarray, prompt_keys: Sequence[str], prompt_mat: np.ndarray,
    used_pairs: set[tuple[str, str]], top_k: int = 3,
) -> list[dict[str, Any]]:
    """Mine top zero-negation (pos, neg) prompt pairs aligned with `d_perp`."""
    dots = (prompt_mat @ np.asarray(d_perp, dtype=np.float32)).astype(np.float32)
    pos_idx, neg_idx = np.argsort(-dots)[:12], np.argsort(dots)[:12]
    cands: list[dict[str, Any]] = []
    for pi in pos_idx:
        for ni in neg_idx:
            pair = (prompt_keys[int(pi)], prompt_keys[int(ni)])
            if pair[0] != pair[1] and pair not in used_pairs:
                diff = prompt_mat[int(pi)] - prompt_mat[int(ni)]
                cos_v = float(np.dot(normalize_l2(diff[None, :])[0], d_perp))
                cands.append({"pos": pair[0], "neg": pair[1], "cos_d_perp": round(cos_v, 5)})
    cands.sort(key=lambda x: -x["cos_d_perp"])
    return cands[:top_k]


def fit_orthogonal_residual_head(
    X_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray,
    emb_basis: np.ndarray, alpha: float = 1.0,
) -> tuple[dict[str, Any], float]:
    """Fit residual-weighted LogReg on train, then orthogonalize against `emb_basis`."""
    res_abs = np.abs(np.asarray(y_tr, dtype=np.float64) - np.asarray(p_tr, dtype=np.float64))
    sw = (1.0 + 4.0 * res_abs).astype(np.float32)
    clf = LogisticRegression(alpha=alpha, max_iter=300, random_state=42)
    clf.fit(X_tr, y_tr, sample_weight=sw)
    w_raw = np.asarray(clf.coef_[0], dtype=np.float32)
    w_perp, orth = gram_schmidt_residualize(w_raw, emb_basis)
    proj = (X_tr @ w_perp).astype(np.float64)
    b = float(-np.median(proj))
    return {"w": w_perp, "b": b}, orth


def _newton_leaf_deltas(
    leaf_ids_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray,
    n_nodes: int, reg_lambda: float = 15.0, max_step: float = 2.0,
) -> np.ndarray:
    deltas = np.zeros(n_nodes, dtype=np.float32)
    res = np.asarray(y_tr, dtype=np.float64) - np.asarray(p_tr, dtype=np.float64)
    hess = np.maximum(np.asarray(p_tr, dtype=np.float64) * (1.0 - np.asarray(p_tr, dtype=np.float64)), 1e-4)
    for lid in np.unique(leaf_ids_tr):
        m = leaf_ids_tr == lid
        step = float(np.sum(res[m]) / (np.sum(hess[m]) + reg_lambda))
        deltas[int(lid)] = float(np.clip(step, -max_step, max_step))
    return deltas


def fit_stability_residual_step(
    F_tr: np.ndarray, y_tr: np.ndarray, p_prev_all: np.ndarray,
    F_all: np.ndarray, tr_mask: np.ndarray,
    max_depth: int = 3, min_leaf: int = 35, eta: float = 0.30, reg_lambda: float = 15.0,
) -> dict[str, Any]:
    """Fit a shallow Newton-damped residual decision tree in log-odds space."""
    p_tr = p_prev_all[tr_mask]
    res_tr = (np.asarray(y_tr, dtype=np.float32) - p_tr).astype(np.float32)
    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=42)
    tree.fit(F_tr, res_tr)
    deltas = _newton_leaf_deltas(tree.apply(F_tr), y_tr, p_tr, tree.tree_.node_count, reg_lambda)
    p_new = _sigmoid(_logit(p_prev_all) + float(eta) * deltas[tree.apply(F_all)])
    return {"tree": tree, "deltas": deltas, "p_new": p_new,
            "eta": eta, "n_nodes": int(tree.tree_.node_count)}


def compute_stability_metrics(
    y_true: np.ndarray, prev_pred: np.ndarray, new_pred: np.ndarray,
    prev_p: np.ndarray, new_p: np.ndarray,
) -> dict[str, Any]:
    """Compute preservation rate, regressions, gains, and drift on correct rows."""
    yt, pb, pa = y_true.astype(int), prev_pred.astype(int), new_pred.astype(int)
    prev_ok = yt == pb
    preserved = int(np.sum(prev_ok & (yt == pa)))
    regressions = int(np.sum(prev_ok & (yt != pa)))
    gains = int(np.sum((~prev_ok) & (yt == pa)))
    drift = float(np.mean(np.abs(new_p[prev_ok] - prev_p[prev_ok]))) if np.any(prev_ok) else 0.0
    return {
        "prev_correct": int(np.sum(prev_ok)), "preserved": preserved,
        "regressions": regressions, "gains": gains, "net_gain": gains - regressions,
        "correct_preserved_rate": round(preserved / max(int(np.sum(prev_ok)), 1), 5),
        "correct_prob_drift": round(drift, 5),
    }
