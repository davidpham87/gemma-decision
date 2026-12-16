"""Experiment 1 helpers: OOF features, stats, XGBoost->C99 CEL, and APO sweep.

Strict zero data leakage: all OOF heads, trees, and thresholds fit on train/val;
test is evaluated once locked at the end. Zero top-level MediaPipe imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.stats import binomtest
import xgboost as xgb

from gemma_decision import ParameterizedCEL, fit_binary_head_cv, xgboost_to_cel


@dataclass(frozen=True)
class TreePolicy:
    """Policy parameters for tree sweeps, operating points, and benchmarking."""

    target_p: float = 0.85
    target_r: float = 0.90
    hybrid_depths: tuple[int, ...] = (1, 2, 3, 4)
    hybrid_rounds: tuple[int, ...] = (1, 5, 10, 20, 30)
    hybrid_regs: tuple[float, ...] = (2.0, 5.0, 15.0)
    base_depths: tuple[int, ...] = (1, 2, 3)
    base_rounds: tuple[int, ...] = (5, 20)
    base_regs: tuple[float, ...] = (2.0, 15.0)
    bench_n: int = 10000


def _sigmoid_1d(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute Acc, Precision, Recall, F1, and confusion counts."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(yt), 1)
    return {
        "acc": round(acc, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "f1": round(f1, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def mcnemar_exact_p(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> float:
    """Exact two-sided McNemar binomial test p-value."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    a_ok = yt == np.asarray(pred_a, dtype=np.int64).reshape(-1)
    b_ok = yt == np.asarray(pred_b, dtype=np.int64).reshape(-1)
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def _batch_f1_acc(
    yt_b: np.ndarray, yp_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tp = np.sum((yt_b == 1) & (yp_b == 1), axis=1)
    fp = np.sum((yt_b == 0) & (yp_b == 1), axis=1)
    fn = np.sum((yt_b == 1) & (yp_b == 0), axis=1)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)
    acc = np.mean(yt_b == yp_b, axis=1)
    return f1, acc


def _ci_bounds(arr: np.ndarray) -> list[float]:
    return [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)]


def paired_bootstrap_ci(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
    n_boot: int = 2000, seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for delta_f1 and delta_acc (B minus A)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pa = np.asarray(pred_a, dtype=np.int64).reshape(-1)
    pb = np.asarray(pred_b, dtype=np.int64).reshape(-1)
    idx = np.random.default_rng(seed).integers(0, len(yt), size=(n_boot, len(yt)))
    f1_a, acc_a = _batch_f1_acc(yt[idx], pa[idx])
    f1_b, acc_b = _batch_f1_acc(yt[idx], pb[idx])
    df1, dacc = f1_b - f1_a, acc_b - acc_a
    obs_f1 = binary_metrics(yt, pb)["f1"] - binary_metrics(yt, pa)["f1"]
    obs_acc = binary_metrics(yt, pb)["acc"] - binary_metrics(yt, pa)["acc"]
    return {
        "delta_f1": round(float(obs_f1), 4), "ci95_f1": _ci_bounds(df1),
        "delta_acc": round(float(obs_acc), 4), "ci95_acc": _ci_bounds(dacc),
        "p_boot_f1_gt_0": round(float(np.mean(df1 > 0.0)), 4),
    }


def _stratified_folds(y: np.ndarray, n_folds: int) -> np.ndarray:
    folds = np.zeros(len(y), dtype=np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    folds[pos] = np.arange(len(pos)) % n_folds
    folds[neg] = np.arange(len(neg)) % n_folds
    return folds


def compute_oof_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    n_folds: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strict stratified K-fold OOF linear head probabilities on train."""
    yi = np.asarray(y_tr, dtype=np.int64).reshape(-1)
    folds = _stratified_folds(yi, n_folds)
    oof = np.zeros(len(yi), dtype=np.float32)
    inner_k = max(2, n_folds - 1)
    for f in range(n_folds):
        vm = folds == f
        hd, _ = fit_binary_head_cv(X_tr[~vm], yi[~vm], n_folds=inner_k)
        oof[vm] = _sigmoid_1d(X_tr[vm] @ hd.weights[0] + hd.biases[0])
    full_hd, best_reg = fit_binary_head_cv(X_tr, yi, n_folds=n_folds)
    p_val = _sigmoid_1d(X_val @ full_hd.weights[0] + full_hd.biases[0])
    p_te = _sigmoid_1d(X_te @ full_hd.weights[0] + full_hd.biases[0])
    return oof, p_val, p_te, float(best_reg)


def _cand_thresholds(scores: np.ndarray) -> np.ndarray:
    uniq = np.unique(np.asarray(scores, dtype=np.float64))
    if len(uniq) <= 1:
        return np.array([float(uniq[0]) - 1e-4, float(uniq[0]) + 1e-4])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    return np.concatenate([[uniq[0] - 1e-4], mids, [uniq[-1] + 1e-4]])


def _eval_thresh_grid(
    scores: np.ndarray, y: np.ndarray, cands: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds = (scores[None, :] >= cands[:, None]).astype(np.int64)
    yt = y[None, :]
    tp = np.sum((yt == 1) & (preds == 1), axis=1).astype(np.float64)
    fp = np.sum((yt == 0) & (preds == 1), axis=1).astype(np.float64)
    fn = np.sum((yt == 1) & (preds == 0), axis=1).astype(np.float64)
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    rec = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return prec, rec, f1


def _pick_constrained(
    primary: np.ndarray, tie: np.ndarray, mask: np.ndarray
) -> int:
    if not np.any(mask):
        return int(np.argmax(primary))
    return int(np.argmax(np.where(mask, primary + 1e-4 * tie, -1.0)))


def tune_1d_operating_points(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    policy: TreePolicy = TreePolicy(),
) -> dict[str, float]:
    """Tune max_f1, high_precision, and high_recall thresholds on val."""
    sc = np.asarray(scores_val, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_val, dtype=np.int64).reshape(-1)
    cands = _cand_thresholds(sc)
    prec, rec, f1 = _eval_thresh_grid(sc, yv, cands)
    hp_mask = prec >= policy.target_p
    hr_mask = rec >= policy.target_r
    hp_idx = _pick_constrained(rec, f1, hp_mask) if np.any(hp_mask) else int(np.argmax(prec))
    hr_idx = _pick_constrained(prec, f1, hr_mask) if np.any(hr_mask) else int(np.argmax(rec))
    return {
        "max_f1": round(float(cands[int(np.argmax(f1))]), 6),
        "high_precision": round(float(cands[hp_idx]), 6),
        "high_recall": round(float(cands[hr_idx]), 6),
    }


def _fit_xgb_booster(
    S_tr: np.ndarray,
    y_tr: np.ndarray,
    feature_names: list[str],
    params: dict[str, Any],
) -> xgb.Booster:
    dtr = xgb.DMatrix(S_tr, label=y_tr, feature_names=feature_names)
    p = {
        "tree_method": "hist",
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "seed": 42,
        "max_depth": int(params.get("max_depth", 2)),
        "eta": float(params.get("eta", 0.15)),
        "reg_lambda": float(params.get("reg_lambda", 5.0)),
    }
    rounds = int(params.get("num_boost_round", 10))
    return xgb.train(p, dtr, num_boost_round=rounds)


def _scores_dict(
    mat: np.ndarray, feature_names: list[str]
) -> dict[str, np.ndarray]:
    return {
        name: np.ascontiguousarray(mat[:, i], dtype=np.float32)
        for i, name in enumerate(feature_names)
    }


def _verify_c99_parity(
    cel: ParameterizedCEL,
    booster: xgb.Booster,
    base_margin: float,
    mat: np.ndarray,
    feature_names: list[str],
    ops: dict[str, float],
) -> None:
    dmat = xgb.DMatrix(mat, feature_names=feature_names)
    xgb_m = booster.predict(dmat, output_margin=True) - base_margin
    sdict = _scores_dict(mat, feature_names)
    for op_name, thresh in ops.items():
        p_xgb = (xgb_m >= thresh).astype(np.int64)
        p_celpy, _ = cel.eval_celpy(sdict, {"t_score": thresh})
        p_c99 = cel.eval_c(sdict, {"t_score": thresh})
        assert np.array_equal(p_xgb, p_celpy), f"celpy diff on {op_name}"
        assert np.array_equal(p_xgb, p_c99), f"c99 diff on {op_name}"


def _time_5_ms(fn: Any) -> float:
    t0 = time.perf_counter()
    for _ in range(5):
        fn()
    return ((time.perf_counter() - t0) / 5.0) * 1000.0


def _measure_cel_vs_xgb_ms(
    cel: ParameterizedCEL, booster: xgb.Booster,
    mat: np.ndarray, feature_names: list[str], thresh: float,
    bench_n: int = 10000,
) -> dict[str, float]:
    reps = max(1, (bench_n + len(mat) - 1) // len(mat))
    big = np.ascontiguousarray(np.tile(mat, (reps, 1))[:bench_n], dtype=np.float32)
    sdict = _scores_dict(big, feature_names)
    dmat = xgb.DMatrix(big, feature_names=feature_names)
    c99_ms = _time_5_ms(lambda: cel.eval_c(sdict, {"t_score": thresh}))
    xgb_ms = _time_5_ms(lambda: booster.predict(dmat, output_margin=True))
    scale = bench_n / 1e6
    return {
        "c99_10k_ms": round(c99_ms, 4), "c99_m_docs_s": round(scale / max(c99_ms / 1000.0, 1e-9), 3),
        "xgb_10k_ms": round(xgb_ms, 4), "xgb_m_docs_s": round(scale / max(xgb_ms / 1000.0, 1e-9), 3),
    }


def _eval_ops_metrics(
    sc: np.ndarray, y: np.ndarray, ops: dict[str, float]
) -> dict[str, dict[str, Any]]:
    return {k: binary_metrics(y, (sc >= t).astype(np.int64)) for k, t in ops.items()}


def _fit_and_transpile_xgb(
    S_tr: np.ndarray, y_tr: np.ndarray,
    feature_names: list[str], params: dict[str, Any],
) -> tuple[xgb.Booster, ParameterizedCEL, str, float]:
    booster = _fit_xgb_booster(S_tr, y_tr, feature_names, params)
    cel_expr, base_m = xgboost_to_cel(booster, feature_names)
    cel = ParameterizedCEL(cel_expr)
    cel.compile_c(use_openmp=False)
    return booster, cel, cel_expr, float(base_m)


def train_xgb_to_c99_cel(
    S_tr: np.ndarray, y_tr: np.ndarray, S_val: np.ndarray, y_val: np.ndarray,
    S_te: np.ndarray, y_te: np.ndarray, feature_names: list[str], params: dict[str, Any],
    policy: TreePolicy = TreePolicy(),
) -> dict[str, Any]:
    """Train XGBoost on train, tune on val, verify 0-diff C99 parity, eval test."""
    booster, cel, cel_expr, base_m = _fit_and_transpile_xgb(S_tr, y_tr, feature_names, params)
    sc_val = booster.predict(xgb.DMatrix(S_val, feature_names=feature_names), output_margin=True) - base_m
    sc_te = booster.predict(xgb.DMatrix(S_te, feature_names=feature_names), output_margin=True) - base_m
    ops = tune_1d_operating_points(sc_val, y_val, policy)
    _verify_c99_parity(cel, booster, base_m, S_val, feature_names, ops)
    _verify_c99_parity(cel, booster, base_m, S_te, feature_names, ops)
    tp = _measure_cel_vs_xgb_ms(cel, booster, S_te, feature_names, ops["max_f1"], policy.bench_n)
    return {
        "params": params, "cel_expr": cel_expr, "base_margin": round(base_m, 6), "operating_points": ops,
        "val_metrics": _eval_ops_metrics(sc_val, y_val, ops), "test_metrics": _eval_ops_metrics(sc_te, y_te, ops),
        "test_preds_max_f1": (sc_te >= ops["max_f1"]).astype(np.int64), "test_scores": sc_te.astype(np.float32),
        "parity_ok": True, "throughput": tp,
    }


def _sweep_one_config(
    feat_name: str, S_tr: np.ndarray, S_val: np.ndarray,
    y_tr: np.ndarray, y_val: np.ndarray,
    fnames: list[str], params: dict[str, Any],
    policy: TreePolicy = TreePolicy(),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    booster = _fit_xgb_booster(S_tr, y_tr, fnames, params)
    sc_val = booster.predict(xgb.DMatrix(S_val, feature_names=fnames), output_margin=True)
    ops = tune_1d_operating_points(sc_val, y_val, policy)
    m_val = binary_metrics(y_val, (sc_val >= ops["max_f1"]).astype(np.int64))
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "feature_set": feat_name, **params,
        "val_f1": m_val["f1"], "val_acc": m_val["acc"], "iter_ms": round(ms, 3),
    }


def _build_sweep_grid(
    feature_sets: dict[str, Any], policy: TreePolicy = TreePolicy()
) -> list[tuple[str, dict[str, Any]]]:
    grid: list[tuple[str, dict[str, Any]]] = []
    if "mm_tree_hybrid" in feature_sets:
        for d in policy.hybrid_depths:
            for r in policy.hybrid_rounds:
                for lam in policy.hybrid_regs:
                    grid.append(("mm_tree_hybrid", {"max_depth": d, "num_boost_round": r, "reg_lambda": lam}))
    for fname in feature_sets:
        if fname == "mm_tree_hybrid":
            continue
        for d in policy.base_depths:
            for r in policy.base_rounds:
                for lam in policy.base_regs:
                    grid.append((fname, {"max_depth": d, "num_boost_round": r, "reg_lambda": lam}))
    return grid


def _best_for_fs(rows: list[dict[str, Any]], fn: str) -> dict[str, Any]:
    sub = [r for r in rows if r["feature_set"] == fn]
    return max(sub, key=lambda r: (r["val_f1"], r["val_acc"]))


def run_decision_tree_apo_sweep(
    feature_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]],
    y_tr: np.ndarray, y_val: np.ndarray, policy: TreePolicy = TreePolicy(),
) -> dict[str, Any]:
    """Sweep >=72 cached tree/schema configs on train->val with zero test leakage."""
    grid = _build_sweep_grid(feature_sets, policy)
    t0 = time.perf_counter()
    rows = [_sweep_one_config(fn, *feature_sets[fn][:2], y_tr=y_tr, y_val=y_val, fnames=feature_sets[fn][3], params=p, policy=policy) for fn, p in grid]
    total_ms = (time.perf_counter() - t0) * 1000.0
    best_by_fs = {fn: _best_for_fs(rows, fn) for fn in feature_sets}
    return {
        "n_configs": len(rows), "total_sweep_ms": round(total_ms, 2),
        "per_iter_ms": round(total_ms / max(len(rows), 1), 3),
        "best_overall": max(rows, key=lambda r: (r["val_f1"], r["val_acc"])),
        "best_by_feature_set": best_by_fs,
        "top_10": sorted(rows, key=lambda r: (-r["val_f1"], -r["val_acc"]))[:10],
    }


def _err_rec(
    it: dict[str, Any], yt: int, pa: int, pb: int, sc: float
) -> dict[str, Any]:
    return {
        "id": it["id"], "text": it.get("text", ""), "y_true": yt,
        "pred_a": pa, "pred_b": pb, "score_b": round(sc, 4),
    }


def collect_error_examples(
    items_te: list[dict[str, Any]], y_te: np.ndarray,
    pred_a: np.ndarray, pred_b: np.ndarray, scores_b: np.ndarray,
    win_key: str = "txt_fail_mm_win", lose_key: str = "mm_fail_txt_win",
    max_n: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    """Collect test examples for A-fail/B-win, B-fail/A-win, and both-fail."""
    wins, losses, both_miss = [], [], []
    for i, it in enumerate(items_te):
        yt, pa, pb = int(y_te[i]), int(pred_a[i]), int(pred_b[i])
        rec = _err_rec(it, yt, pa, pb, float(scores_b[i]))
        if pa != yt and pb == yt and len(wins) < max_n:
            wins.append(rec)
        elif pa == yt and pb != yt and len(losses) < max_n:
            losses.append(rec)
        elif pa != yt and pb != yt and len(both_miss) < max_n:
            both_miss.append(rec)
    return {win_key: wins, lose_key: losses, "both_fail": both_miss}
