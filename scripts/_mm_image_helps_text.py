"""Experiment 2: Can Images Actually Improve a Textual Classifier?

Tests Regime B1 (the_cauldron 4-class) and Regime B2 (MMSD2.0 binary sarcasm)
evaluated on PURE-TEXT test queries, comparing:
  1. text_only
  2. image_only_to_text (raw & modality-mean-centered)
  3. naive_text_plus_images
  4. centered_text_plus_images (val-tuned image weight, zero test leakage)
  5. lupi_distilled_text_student (MM teacher -> pure-text student, zero test images)
Zero top-level MediaPipe imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gemma_decision import FittedLinearHead, normalize_l2


@dataclass(frozen=True)
class SplitBundle:
    """Bundled train/val/test modality matrices and labels for Regime B."""

    X_txt_tr: np.ndarray
    X_img_tr: np.ndarray
    y_tr: np.ndarray
    X_txt_val: np.ndarray
    X_img_val: np.ndarray
    y_val: np.ndarray
    X_txt_te: np.ndarray
    y_te: np.ndarray
    classes: tuple[str, ...]
    X_img_te: np.ndarray | None = None
    X_mm_tr: np.ndarray | None = None
    X_mm_val: np.ndarray | None = None


@dataclass(frozen=True)
class CrossModalPolicy:
    """Hyperparameter grids and seed settings for Regime B experiments."""

    reg_grid: tuple[float, ...] = (0.001, 0.005, 0.02, 0.08)
    pool_regs: tuple[float, ...] = (0.002, 0.01, 0.05)
    w_img_grid: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
    lupi_alphas: tuple[float, ...] = (0.25, 0.5, 0.75)
    lupi_temps: tuple[float, ...] = (1.0, 2.0)
    n_seeds: int = 5
    base_seed: int = 42


def compute_modality_gap(
    X_txt_tr: np.ndarray, X_img_tr: np.ndarray
) -> dict[str, float]:
    """Measure modality gap and matched vs unmatched cosine on train ONLY."""
    mu_t, mu_i = np.mean(X_txt_tr, axis=0), np.mean(X_img_tr, axis=0)
    sim = np.asarray(X_txt_tr, dtype=np.float32) @ np.asarray(X_img_tr, dtype=np.float32).T
    n = len(X_txt_tr)
    matched = float(np.trace(sim) / max(n, 1))
    unmatched = float((np.sum(sim) - np.trace(sim)) / max(n * (n - 1), 1))
    return {
        "centroid_l2_gap": round(float(np.linalg.norm(mu_t - mu_i)), 4),
        "matched_cos_mean": round(matched, 4),
        "unmatched_cos_mean": round(unmatched, 4),
    }


def align_image_to_text(
    X_img: np.ndarray, mu_img_tr: np.ndarray, mu_txt_tr: np.ndarray
) -> np.ndarray:
    """Shift image embeddings to text centroid using train-only means."""
    shifted = np.asarray(X_img, dtype=np.float32) - mu_img_tr + mu_txt_tr
    return normalize_l2(shifted).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _adam_step_w(
    W: np.ndarray, mw: np.ndarray, vw: np.ndarray, gw: np.ndarray, t: int, lr: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mw = 0.9 * mw + 0.1 * gw
    vw = 0.999 * vw + 0.001 * (gw * gw)
    step = lr * (mw / (1.0 - 0.9 ** t)) / (np.sqrt(vw / (1.0 - 0.999 ** t)) + 1e-8)
    return W - step, mw, vw


def fit_weighted_multiclass(
    X: np.ndarray, y_soft: np.ndarray, class_names: tuple[str, ...],
    sample_weights: np.ndarray | None = None, reg: float = 0.005,
    steps: int = 300, lr: float = 0.15,
) -> FittedLinearHead:
    """L2-regularized soft/hard-target multinomial regression on [N, D]."""
    X64, Y = np.asarray(X, dtype=np.float64), np.asarray(y_soft, dtype=np.float64)
    sw = np.ones(len(X64), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    sw = (sw / np.sum(sw))[:, None]
    W, b = np.zeros((Y.shape[1], X64.shape[1]), dtype=np.float64), np.zeros(Y.shape[1], dtype=np.float64)
    mw, vw = np.zeros_like(W), np.zeros_like(W)
    for t in range(1, steps + 1):
        err = (_softmax(X64 @ W.T + b) - Y) * sw
        W, mw, vw = _adam_step_w(W, mw, vw, err.T @ X64 + reg * W, t, lr)
        b -= lr * np.sum(err, axis=0)
    return FittedLinearHead(class_names=class_names, weights=W.astype(np.float32), biases=b.astype(np.float32))


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    oh = np.zeros((len(y), k), dtype=np.float64)
    oh[np.arange(len(y)), y] = 1.0
    return oh


def _balanced_weights(y: np.ndarray, k: int) -> np.ndarray:
    counts = np.maximum(np.bincount(y, minlength=k), 1)
    return (len(y) / (k * counts[y])).astype(np.float64)


def predict_head(head: FittedLinearHead, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_indices, probs [N, K]) from a FittedLinearHead."""
    logits = (np.asarray(X, dtype=np.float32) @ head.weights.T + head.biases) / head.temperature
    probs = _softmax(logits.astype(np.float64)).astype(np.float32)
    return np.argmax(probs, axis=1).astype(np.int64), probs


def eval_multiclass(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> dict[str, float]:
    """Compute accuracy and macro-F1 for K classes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1s = []
    for c in range(k):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        f1s.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
    return {"acc": round(float(np.mean(yt == yp)), 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def stratified_subsample(y: np.ndarray, k_per_class: int, seed: int) -> np.ndarray:
    """Select deterministic stratified k_per_class indices from y."""
    rng = np.random.default_rng(seed)
    idx_list = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        take = min(k_per_class, len(pool))
        idx_list.append(rng.choice(pool, size=take, replace=False))
    return np.sort(np.concatenate(idx_list))


def _tune_reg_soft(
    X_tr: np.ndarray, y_soft: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    classes: tuple[str, ...], sw: np.ndarray,
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> FittedLinearHead:
    k = len(classes)
    best_hd, best_f1 = None, -1.0
    for reg in policy.reg_grid:
        hd = fit_weighted_multiclass(X_tr, y_soft, classes, sample_weights=sw, reg=reg)
        f1 = eval_multiclass(y_val, predict_head(hd, X_val)[0], k)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_hd = f1, hd
    assert best_hd is not None
    return best_hd


def _tune_reg(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    classes: tuple[str, ...], sw: np.ndarray | None = None,
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> FittedLinearHead:
    k = len(classes)
    w = _balanced_weights(y_tr, k) if sw is None else sw
    return _tune_reg_soft(X_tr, _one_hot(y_tr, k), X_val, y_val, classes, w, policy)


def _fit_pooled_text_img(
    X_txt_sub: np.ndarray, y_sub: np.ndarray, X_img_tr: np.ndarray,
    b: SplitBundle, policy: CrossModalPolicy = CrossModalPolicy(),
) -> FittedLinearHead:
    k = len(b.classes)
    X_pool = np.vstack([X_txt_sub, X_img_tr])
    y_pool = _one_hot(np.concatenate([y_sub, b.y_tr]), k)
    w_txt = _balanced_weights(y_sub, k)
    w_img_base = _balanced_weights(b.y_tr, k)
    best_hd, best_f1 = None, -1.0
    for w_img in policy.w_img_grid:
        sw = np.concatenate([w_txt, w_img * w_img_base])
        for reg in policy.pool_regs:
            hd = fit_weighted_multiclass(X_pool, y_pool, b.classes, sample_weights=sw, reg=reg)
            f1 = eval_multiclass(b.y_val, predict_head(hd, b.X_txt_val)[0], k)["macro_f1"]
            if f1 > best_f1:
                best_f1, best_hd = f1, hd
    assert best_hd is not None
    return best_hd


def _build_teacher_feats(
    X_txt: np.ndarray, X_img: np.ndarray, X_mm: np.ndarray | None
) -> np.ndarray:
    cols = [X_txt, X_img] if X_mm is None else [X_txt, X_img, X_mm]
    return normalize_l2(np.hstack(cols)).astype(np.float32)


def _fit_mm_teacher_logits(
    b: SplitBundle, idx: np.ndarray, policy: CrossModalPolicy
) -> np.ndarray:
    xm_sub = None if b.X_mm_tr is None else b.X_mm_tr[idx]
    X_m_tr = _build_teacher_feats(b.X_txt_tr[idx], b.X_img_tr[idx], xm_sub)
    X_m_val = _build_teacher_feats(b.X_txt_val, b.X_img_val, b.X_mm_val)
    teacher = _tune_reg(X_m_tr, b.y_tr[idx], X_m_val, b.y_val, b.classes, policy=policy)
    return X_m_tr @ teacher.weights.T + teacher.biases


def fit_lupi_student(
    b: SplitBundle, sub: np.ndarray | None = None,
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> FittedLinearHead:
    """Train MM Teacher, distill onto Pure-Text Student with val-tuned reg."""
    idx = np.arange(len(b.y_tr)) if sub is None else sub
    y_sub, k = b.y_tr[idx], len(b.classes)
    y_oh, sw = _one_hot(y_sub, k), _balanced_weights(y_sub, k)
    t_logits = _fit_mm_teacher_logits(b, idx, policy)
    best_st, best_f1 = None, -1.0
    for alpha in policy.lupi_alphas:
        for temp in policy.lupi_temps:
            y_soft = (1.0 - alpha) * y_oh + alpha * _softmax(t_logits / temp)
            st = _tune_reg_soft(b.X_txt_tr[idx], y_soft, b.X_txt_val, b.y_val, b.classes, sw, policy)
            f1 = eval_multiclass(b.y_val, predict_head(st, b.X_txt_val)[0], k)["macro_f1"]
            if f1 > best_f1:
                best_f1, best_st = f1, st
    assert best_st is not None
    return best_st


def _eval_zero_text_k0(
    b: SplitBundle, policy: CrossModalPolicy = CrossModalPolicy()
) -> dict[str, dict[str, float]]:
    k = len(b.classes)
    mu_t, mu_i = np.mean(b.X_txt_tr, axis=0), np.mean(b.X_img_tr, axis=0)
    X_img_al = align_image_to_text(b.X_img_tr, mu_i, mu_t)
    hd_raw = _tune_reg(b.X_img_tr, b.y_tr, b.X_txt_val, b.y_val, b.classes, policy=policy)
    hd_cen = _tune_reg(X_img_al, b.y_tr, b.X_txt_val, b.y_val, b.classes, policy=policy)
    _, p_t = predict_head(hd_cen, b.X_txt_tr)
    st0 = fit_weighted_multiclass(b.X_txt_tr, p_t, b.classes, reg=0.01)
    return {
        "text_only": {"acc": round(1.0 / k, 4), "macro_f1": round(1.0 / k, 4)},
        "image_only_to_text_raw": eval_multiclass(b.y_te, predict_head(hd_raw, b.X_txt_te)[0], k),
        "image_only_to_text_centered": eval_multiclass(b.y_te, predict_head(hd_cen, b.X_txt_te)[0], k),
        "naive_text_plus_images": eval_multiclass(b.y_te, predict_head(hd_raw, b.X_txt_te)[0], k),
        "centered_text_plus_images": eval_multiclass(b.y_te, predict_head(hd_cen, b.X_txt_te)[0], k),
        "lupi_distilled_text_student": eval_multiclass(b.y_te, predict_head(st0, b.X_txt_te)[0], k),
    }


def _fit_seed_heads(
    b: SplitBundle, k_pc: int, seed: int,
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> dict[str, FittedLinearHead]:
    sub = stratified_subsample(b.y_tr, k_pc, seed)
    X_img_al = align_image_to_text(b.X_img_tr, np.mean(b.X_img_tr, axis=0), np.mean(b.X_txt_tr, axis=0))
    return {
        "text_only": _tune_reg(b.X_txt_tr[sub], b.y_tr[sub], b.X_txt_val, b.y_val, b.classes, policy=policy),
        "image_only_to_text_raw": _tune_reg(b.X_img_tr, b.y_tr, b.X_txt_val, b.y_val, b.classes, policy=policy),
        "image_only_to_text_centered": _tune_reg(X_img_al, b.y_tr, b.X_txt_val, b.y_val, b.classes, policy=policy),
        "naive_text_plus_images": _fit_pooled_text_img(b.X_txt_tr[sub], b.y_tr[sub], b.X_img_tr, b, policy),
        "centered_text_plus_images": _fit_pooled_text_img(b.X_txt_tr[sub], b.y_tr[sub], X_img_al, b, policy),
        "lupi_distilled_text_student": fit_lupi_student(b, sub=sub, policy=policy),
    }


def _eval_one_seed(
    b: SplitBundle, k_pc: int, seed: int,
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> dict[str, dict[str, float]]:
    k = len(b.classes)
    heads = _fit_seed_heads(b, k_pc, seed, policy)
    return {m: eval_multiclass(b.y_te, predict_head(hd, b.X_txt_te)[0], k) for m, hd in heads.items()}


def fit_full_pure_text_heads(
    b: SplitBundle, policy: CrossModalPolicy = CrossModalPolicy()
) -> dict[str, FittedLinearHead]:
    """Fit all Regime B heads at full training size (k = min class count)."""
    max_pc = int(np.bincount(b.y_tr, minlength=len(b.classes)).min())
    return _fit_seed_heads(b, max_pc, policy.base_seed, policy)


def _avg_seed_results(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    methods = list(runs[0].keys())
    return {
        m: {
            "acc": round(float(np.mean([r[m]["acc"] for r in runs])), 4),
            "macro_f1": round(float(np.mean([r[m]["macro_f1"] for r in runs])), 4),
        }
        for m in methods
    }


def run_images_help_text_curve(
    b: SplitBundle, k_grid: tuple[int, ...],
    policy: CrossModalPolicy = CrossModalPolicy(),
) -> dict[str, Any]:
    """Run Regime B pure-text evaluation across k_text_per_class."""
    max_per_cls = min(int(np.bincount(b.y_tr, minlength=len(b.classes)).min()), max(k_grid))
    curve = []
    for k_pc in k_grid:
        if k_pc == 0:
            res = _eval_zero_text_k0(b, policy)
        else:
            s0 = policy.base_seed
            seeds = [s0] if k_pc >= max_per_cls else list(range(s0, s0 + policy.n_seeds))
            runs = [_eval_one_seed(b, k_pc, s, policy) for s in seeds]
            res = _avg_seed_results(runs)
        curve.append({"k_text_per_class": k_pc, "methods": res})
    return {"modality_gap_train": compute_modality_gap(b.X_txt_tr, b.X_img_tr), "curve": curve}


def run_cauldron_fusion_comparison(
    b: SplitBundle, policy: CrossModalPolicy = CrossModalPolicy()
) -> dict[str, dict[str, float]]:
    """Compare text_only vs image_only vs multimodal fusion at test time."""
    assert b.X_img_te is not None
    k = len(b.classes)
    hd_t = _tune_reg(b.X_txt_tr, b.y_tr, b.X_txt_val, b.y_val, b.classes, policy=policy)
    hd_i = _tune_reg(b.X_img_tr, b.y_tr, b.X_img_val, b.y_val, b.classes, policy=policy)
    X_mm_tr = normalize_l2(np.hstack([b.X_txt_tr, b.X_img_tr]))
    X_mm_val = normalize_l2(np.hstack([b.X_txt_val, b.X_img_val]))
    X_mm_te = normalize_l2(np.hstack([b.X_txt_te, b.X_img_te]))
    hd_mm = _tune_reg(X_mm_tr, b.y_tr, X_mm_val, b.y_val, b.classes, policy=policy)
    return {
        "text_only": eval_multiclass(b.y_te, predict_head(hd_t, b.X_txt_te)[0], k),
        "image_only": eval_multiclass(b.y_te, predict_head(hd_i, b.X_img_te)[0], k),
        "multimodal_fusion": eval_multiclass(b.y_te, predict_head(hd_mm, X_mm_te)[0], k),
    }
