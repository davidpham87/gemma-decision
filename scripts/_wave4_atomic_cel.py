"""Pure functional Wave 4 atomic-fact linear & single-tree CEL engine."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
import xgboost as xgb

from gemma_decision.cel import ParameterizedCEL
from scripts._all6_apo_helpers import (
    clean_binary_metrics, multiclass_metrics,
    scores_matrix_to_dict, tune_val_thresholds_clean,
)
from scripts._apo_v2_engine import binary_metrics_tnr, check_choice_spec_lint

DEFAULT_BANNED_NAMES: frozenset[str] = frozenset({
    "mc_toxic", "mc_toxic_abuse", "mc_anger_hostile",
    "mono_zs", "monolithic_zs",
})


DEFAULT_BANNED_TOKENS: tuple[str, ...] = (
    "mono_zs", "monolithic", "toxic_abuse", "toxic_margin", "unified_",
)

def _is_direct_target(
    spec: dict[str, Any], banned: frozenset[str], tokens: tuple[str, ...],
) -> bool:
    if bool(spec.get("is_direct_target", False)):
        return True
    name = str(spec.get("name", "")).lower()
    return (name in banned) or any(t in name for t in tokens)

def _has_nested(spec: dict[str, Any]) -> bool:
    return int(spec.get("depth", 1)) > 1 or bool(
        spec.get("subquestions") or spec.get("children"),
    )


def filter_pure_atomic_facts(
    specs: Sequence[dict[str, Any]],
    banned_names: frozenset[str] = DEFAULT_BANNED_NAMES,
    banned_tokens: tuple[str, ...] = DEFAULT_BANNED_TOKENS,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Keep flat depth-1 positive-choice atomic specs, reject targets."""
    kept, rejected = [], []
    for sp in specs:
        nm = str(sp.get("name", ""))
        if _is_direct_target(sp, banned_names, banned_tokens):
            rejected.append({"name": nm, "reason": "direct_target"})
        elif _has_nested(sp):
            rejected.append({"name": nm, "reason": "nested_subquestion"})
        elif not check_choice_spec_lint(sp)["ok"]:
            rejected.append({"name": nm, "reason": "lint_failed"})
        else:
            kept.append(sp)
    return kept, rejected


def _linear_cel_expr(
    weights: np.ndarray, intercept: float, feature_names: Sequence[str],
) -> str:
    terms = [repr(float(intercept))]
    for w, fn in zip(weights, feature_names):
        terms.append(f"({repr(float(w))}) * {fn}")
    return " + ".join(terms)


def eval_linear_python(
    X: np.ndarray, weights: np.ndarray, intercept: float,
) -> np.ndarray:
    """Evaluate intercept + sum_i w_i * X[:, i] in left-to-right float64."""
    acc = np.full(len(X), float(intercept), dtype=np.float64)
    for i, w in enumerate(weights):
        acc = acc + float(w) * X[:, i].astype(np.float64)
    return acc


def verify_cel_5backend_parity(
    cel: ParameterizedCEL, op_params: dict[str, float],
    X: np.ndarray, feature_names: Sequence[str],
    y_ref: np.ndarray, celpy_limit: int = 200,
) -> np.ndarray:
    """Assert 0-diff parity across ref, celpy, NumPy, C99-col, C99-mat."""
    sd = scores_matrix_to_dict(X, feature_names)
    n_cp = min(len(X), celpy_limit)
    sd_cp = scores_matrix_to_dict(np.ascontiguousarray(X[:n_cp]), feature_names)
    y_np = cel.eval_numpy_compiled(sd, op_params)
    y_c = cel.eval_c(sd, op_params)
    y_cm = cel.eval_c_matrix(cel.pack_score_matrix(sd), op_params)
    y_cp, _ = cel.eval_celpy(sd_cp, op_params)
    if not (
        np.array_equal(y_ref, y_np) and np.array_equal(y_ref, y_c)
        and np.array_equal(y_ref, y_cm) and np.array_equal(y_ref[:n_cp], y_cp)
    ):
        raise AssertionError("Wave 4 CEL 5-backend 0-diff parity mismatch!")
    return y_c


def _fit_linear_model(
    X_tr: np.ndarray, y_tr: np.ndarray, kind: str, reg_val: float,
) -> tuple[np.ndarray, float]:
    if kind == "ridge":
        m = Ridge(alpha=float(reg_val), random_state=42).fit(X_tr, y_tr)
        return np.asarray(m.coef_, dtype=np.float64), float(m.intercept_)
    m = LogisticRegression(
        C=float(reg_val), max_iter=1000, random_state=42,
    ).fit(X_tr, y_tr)
    return np.asarray(m.coef_[0], dtype=np.float64), float(m.intercept_[0])


def _split_metrics(
    y: np.ndarray, preds: np.ndarray, scores: np.ndarray,
    splits: np.ndarray, hp_th: float | None, eval_test: bool,
) -> dict[str, dict[str, float | None]]:
    act = (("train", 0), ("val", 1), ("test", 2))[: 3 if eval_test else 2]
    out: dict[str, dict[str, float | None]] = {}
    for sn, sid in act:
        m = splits == sid
        hp = (scores[m] >= hp_th).astype(np.int64) if hp_th else None
        out[sn] = binary_metrics_tnr(y[m], preds[m], scores[m], hp)
    return out


def _sweep_linear_val(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    kind: str, reg_grid: Sequence[float],
) -> tuple[float, np.ndarray, float, dict[str, Any], np.ndarray]:
    tr, va = splits == 0, splits == 1
    best: Any = (-1.0, float(reg_grid[0]), np.zeros(1), 0.0, {}, np.zeros(1))
    for rv in reg_grid:
        w, b = _fit_linear_model(X[tr], y[tr], kind, float(rv))
        sc = eval_linear_python(X, w, b)
        th = tune_val_thresholds_clean(sc[va], y[va])
        yp = (sc[va] >= th["max_f1"]).astype(np.int64)
        f1_v = float(clean_binary_metrics(y[va], yp)["f1"] or 0.0)
        if f1_v > best[0]:
            best = (f1_v, float(rv), w, b, th, sc)
    return best[1], best[2], best[3], best[4], best[5]


def _compile_verify(
    expr: str, op_p: dict[str, float], X: np.ndarray,
    feature_names: Sequence[str], y_ref: np.ndarray,
    cache_dir: str | Path | None,
) -> tuple[ParameterizedCEL, np.ndarray]:
    cel = ParameterizedCEL(expr)
    cel.compile_c(cache_dir=cache_dir)
    return cel, verify_cel_5backend_parity(cel, op_p, X, feature_names, y_ref)


def fit_linear_combination_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, kind: str = "ridge",
    reg_grid: Sequence[float] = (0.1, 1.0, 10.0),
    eval_test: bool = False, cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit Ridge/LogReg over all M facts, tune op.t on val, compile C99."""
    brv, bw, bb, bth, bsc = _sweep_linear_val(X, y, splits, kind, reg_grid)
    expr = f"({_linear_cel_expr(bw, bb, feature_names)}) >= op.t"
    op_p = {"t": float(bth["max_f1"])}
    y_ref = (bsc >= op_p["t"]).astype(np.int64)
    cel, y_c = _compile_verify(expr, op_p, X, feature_names, y_ref, cache_dir)
    return {
        "kind": kind, "best_reg": brv, "weights": bw, "intercept": bb,
        "thresholds": bth, "cel": cel, "op_params": op_p, "preds": y_c,
        "scores": bsc, "used_features": int(np.sum(np.abs(bw) > 0.0)),
        "total_features": len(bw),
        "metrics": _split_metrics(y, y_c, bsc, splits, bth["hp_85"], eval_test),
    }


def _xgb_feat_name(raw_f: str, feature_names: Sequence[str]) -> str:
    if raw_f.startswith("f") and raw_f[1:].isdigit():
        return str(feature_names[int(raw_f[1:])])
    return raw_f


def _xgb_node_to_cel(
    node: dict[str, Any], feature_names: Sequence[str], used: set[str],
) -> str:
    if "leaf" in node:
        return repr(float(node["leaf"]))
    fn = _xgb_feat_name(str(node["split"]), feature_names)
    used.add(fn)
    th = repr(float(np.float32(node["split_condition"])))
    ch = {int(c["nodeid"]): c for c in node["children"]}
    y_cel = _xgb_node_to_cel(ch[int(node["yes"])], feature_names, used)
    n_cel = _xgb_node_to_cel(ch[int(node["no"])], feature_names, used)
    return f"({fn} < {th} ? {y_cel} : {n_cel})"


def xgb_single_tree_to_cel(
    model: xgb.XGBModel, feature_names: Sequence[str], op_param: str = "t",
) -> tuple[ParameterizedCEL, set[str]]:
    """Parse XGBoost 1-tree JSON dump into ParameterizedCEL + used set."""
    tree = json.loads(model.get_booster().get_dump(dump_format="json")[0])
    used: set[str] = set()
    body = _xgb_node_to_cel(tree, feature_names, used)
    return ParameterizedCEL(f"({body}) > op.{op_param}"), used


def _fit_one_xgb(
    X_tr: np.ndarray, y_tr: np.ndarray, max_depth: int,
    reg_lambda: float, min_child_weight: float,
) -> xgb.XGBClassifier:
    clf = xgb.XGBClassifier(
        n_estimators=1, max_depth=int(max_depth), learning_rate=1.0,
        base_score=0.5, colsample_bytree=1.0,
        min_child_weight=float(min_child_weight), gamma=0.0,
        reg_lambda=float(reg_lambda), tree_method="hist",
        random_state=42, n_jobs=1,
    )
    return clf.fit(X_tr, y_tr)


def _eval_xgb_cand(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, params: tuple[int, float, float],
) -> tuple[float, int, Any, ParameterizedCEL, set[str]]:
    d, rl, mcw = params
    clf = _fit_one_xgb(X[splits == 0], y[splits == 0], d, rl, mcw)
    cel, used = xgb_single_tree_to_cel(clf, feature_names)
    yp = clf.predict(X[splits == 1]).astype(np.int64)
    f1_v = float(clean_binary_metrics(y[splits == 1], yp)["f1"] or 0.0)
    return f1_v, int(d), clf, cel, used


def _sweep_xgb_val(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int],
    reg_lambdas: Sequence[float], min_child_weights: Sequence[float],
) -> tuple[Any, Any]:
    b_all, b_any = None, None
    grid = [
        (d, r, m)
        for d in depths for r in reg_lambdas for m in min_child_weights
    ]
    for p in grid:
        cand = _eval_xgb_cand(X, feature_names, y, splits, p)
        if b_any is None or cand[0] > b_any[0]:
            b_any = cand
        full = len(cand[4]) == len(feature_names)
        if full and (b_all is None or cand[0] > b_all[0]):
            b_all = cand
    return b_all, b_any


def _pick_xgb_best(
    b_all: Any, b_any: Any, n_feat: int, require_full: bool,
) -> tuple[int, Any, ParameterizedCEL, set[str]]:
    chosen = b_all if b_all is not None else b_any
    assert chosen is not None
    if require_full and len(chosen[4]) != n_feat:
        raise ValueError(f"XGB 1-tree used {len(chosen[4])}/{n_feat}")
    return chosen[1], chosen[2], chosen[3], chosen[4]


def _build_xgb_result(
    bd: int, clf: Any, cel: ParameterizedCEL, used: set[str],
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, eval_test: bool, cache_dir: str | Path | None,
) -> dict[str, Any]:
    cel.compile_c(cache_dir=cache_dir)
    y_ref = clf.predict(X).astype(np.int64)
    y_c = verify_cel_5backend_parity(cel, {"t": 0.0}, X, feature_names, y_ref)
    probs = clf.predict_proba(X)[:, 1].astype(np.float32)
    return {
        "best_depth": bd, "clf": clf, "cel": cel, "op_params": {"t": 0.0},
        "preds": y_c, "probs": probs, "used_features": sorted(used),
        "used_count": len(used), "total_features": len(feature_names),
        "metrics": _split_metrics(y, y_c, probs, splits, None, eval_test),
    }


def fit_single_xgb_tree_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int] = (4, 5, 6, 7),
    reg_lambdas: Sequence[float] = (1.0, 0.1),
    min_child_weights: Sequence[float] = (1.0, 0.5),
    require_full_coverage: bool = True, eval_test: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit 1-tree XGBClassifier using all M facts, compile C99, 0-diff."""
    ba, bany = _sweep_xgb_val(
        X, feature_names, y, splits, depths, reg_lambdas, min_child_weights,
    )
    bd, clf, cel, used = _pick_xgb_best(
        ba, bany, len(feature_names), require_full_coverage,
    )
    return _build_xgb_result(
        bd, clf, cel, used, X, feature_names, y, splits, eval_test, cache_dir,
    )


def _route_xgb_leaves(
    node: dict[str, Any], X: np.ndarray, idx: np.ndarray,
    feat_map: dict[str, int], out_leaf: np.ndarray,
) -> None:
    if "leaf" in node:
        out_leaf[idx] = int(node["nodeid"])
        return
    fn = _xgb_feat_name(str(node["split"]), list(feat_map.keys()))
    fi = feat_map[fn]
    go_yes = X[idx, fi] < float(np.float32(node["split_condition"]))
    ch = {int(c["nodeid"]): c for c in node["children"]}
    _route_xgb_leaves(ch[int(node["yes"])], X, idx[go_yes], feat_map, out_leaf)
    _route_xgb_leaves(ch[int(node["no"])], X, idx[~go_yes], feat_map, out_leaf)


def _fit_leaf_linear_models(
    tree: dict[str, Any], X_tr: np.ndarray, y_tr: np.ndarray,
    feature_names: Sequence[str], ridge_alpha: float,
) -> dict[int, tuple[np.ndarray, float]]:
    fmap = {fn: i for i, fn in enumerate(feature_names)}
    leaves = np.full(len(X_tr), -1, dtype=np.int64)
    _route_xgb_leaves(tree, X_tr, np.arange(len(X_tr)), fmap, leaves)
    gw, _ = _fit_linear_model(X_tr, y_tr, "ridge", ridge_alpha)
    models: dict[int, tuple[np.ndarray, float]] = {}
    for lid in np.unique(leaves):
        m = leaves == lid
        if int(np.sum(m)) >= 8 and np.ptp(y_tr[m]) > 0:
            w, b = _fit_linear_model(X_tr[m], y_tr[m], "ridge", ridge_alpha)
            if np.all(np.abs(w) > 0.0):
                models[int(lid)] = (w, b)
                continue
        models[int(lid)] = (gw, float(np.mean(y_tr[m])))
    return models


def _linear_leaf_to_cel(
    node: dict[str, Any], feature_names: Sequence[str],
    leaf_models: dict[int, tuple[np.ndarray, float]],
) -> str:
    if "leaf" in node:
        w, b = leaf_models[int(node["nodeid"])]
        return f"({_linear_cel_expr(w, b, feature_names)})"
    fn = _xgb_feat_name(str(node["split"]), feature_names)
    th = repr(float(np.float32(node["split_condition"])))
    ch = {int(c["nodeid"]): c for c in node["children"]}
    yc = _linear_leaf_to_cel(ch[int(node["yes"])], feature_names, leaf_models)
    nc = _linear_leaf_to_cel(ch[int(node["no"])], feature_names, leaf_models)
    return f"({fn} < {th} ? {yc} : {nc})"


def _eval_linear_leaf_python(
    tree: dict[str, Any], X: np.ndarray, feature_names: Sequence[str],
    leaf_models: dict[int, tuple[np.ndarray, float]],
) -> np.ndarray:
    fmap = {fn: i for i, fn in enumerate(feature_names)}
    leaves = np.full(len(X), -1, dtype=np.int64)
    _route_xgb_leaves(tree, X, np.arange(len(X)), fmap, leaves)
    scores = np.zeros(len(X), dtype=np.float64)
    for lid, (w, b) in leaf_models.items():
        m = leaves == lid
        if np.any(m):
            scores[m] = eval_linear_python(X[m], w, b)
    return scores


def _sweep_linear_leaf_val(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int], ridge_alpha: float,
) -> tuple[int, dict[str, Any], dict[int, Any], dict[str, Any], np.ndarray]:
    tr, va = splits == 0, splits == 1
    best: Any = None
    for d in depths:
        clf = _fit_one_xgb(X[tr], y[tr], d, 1.0, 20.0)
        tree = json.loads(clf.get_booster().get_dump(dump_format="json")[0])
        lmods = _fit_leaf_linear_models(
            tree, X[tr], y[tr], feature_names, ridge_alpha,
        )
        sc = _eval_linear_leaf_python(tree, X, feature_names, lmods)
        th = tune_val_thresholds_clean(sc[va], y[va])
        yp = (sc[va] >= th["max_f1"]).astype(np.int64)
        f1_v = float(clean_binary_metrics(y[va], yp)["f1"] or 0.0)
        if best is None or f1_v > best[0]:
            best = (f1_v, int(d), tree, lmods, th, sc)
    assert best is not None
    return best[1], best[2], best[3], best[4], best[5]


def _compile_verify(
    expr: str, op_p: dict[str, float], X: np.ndarray,
    feature_names: Sequence[str], y_ref: np.ndarray,
    cache_dir: str | Path | None,
) -> tuple[ParameterizedCEL, np.ndarray]:
    cel = ParameterizedCEL(expr)
    cel.compile_c(cache_dir=cache_dir)
    y_c = verify_cel_5backend_parity(cel, op_p, X, feature_names, y_ref)
    return cel, y_c


def fit_linear_leaf_tree_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int] = (2, 3),
    ridge_alpha: float = 1.0, eval_test: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit shallow XGBoost 1-tree + Ridge over all M facts per leaf -> C99."""
    bd, btree, blmods, bth, bsc = _sweep_linear_leaf_val(
        X, feature_names, y, splits, depths, ridge_alpha,
    )
    expr = f"({_linear_leaf_to_cel(btree, feature_names, blmods)}) >= op.t"
    op_p = {"t": float(bth["max_f1"])}
    y_ref = (bsc >= op_p["t"]).astype(np.int64)
    cel, y_c = _compile_verify(expr, op_p, X, feature_names, y_ref, cache_dir)
    return {
        "best_depth": bd, "n_leaves": len(blmods), "thresholds": bth,
        "cel": cel, "op_params": op_p, "preds": y_c, "scores": bsc,
        "used_count": len(feature_names), "total_features": len(feature_names),
        "metrics": _split_metrics(y, y_c, bsc, splits, bth["hp_85"], eval_test),
    }


def _rank_facts_val(X_va: np.ndarray, y_va: np.ndarray, k: int) -> list[int]:
    yc = y_va.astype(np.float64) - float(np.mean(y_va))
    corrs = []
    for j in range(X_va.shape[1]):
        xc = X_va[:, j].astype(np.float64) - float(np.mean(X_va[:, j]))
        den = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
        corrs.append((abs(float(np.sum(xc * yc))) / max(den, 1e-12), j))
    return [j for _, j in sorted(corrs, reverse=True)[:k]]


def select_active_atomic_facts(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, max_facts: int = 10,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Select active M atomic facts on train/val so 100% are used in 4B."""
    tr, va = splits == 0, splits == 1
    order = _rank_facts_val(X[va], y[va], max_facts)
    clf = _fit_one_xgb(X[tr][:, order], y[tr], 6, 0.1, 1.0)
    sub_names = [feature_names[j] for j in order]
    _, used = xgb_single_tree_to_cel(clf, sub_names)
    kept_idx = [j for j, nm in zip(order, sub_names) if nm in used] or order[:1]
    kept_names = [feature_names[j] for j in kept_idx]
    X_sub = np.ascontiguousarray(X[:, kept_idx], dtype=np.float32)
    return X_sub, kept_names, kept_idx


def _fit_ovr_one(
    X: np.ndarray, names: Sequence[str], yc: np.ndarray, splits: np.ndarray,
    mode: str, cache_dir: str | Path | None,
) -> dict[str, Any]:
    if mode == "4a":
        return fit_linear_combination_cel(
            X, names, yc, splits, "ridge", eval_test=True, cache_dir=cache_dir,
        )
    if mode == "4b":
        return fit_single_xgb_tree_cel(
            X, names, yc, splits, depths=(5, 6, 7), reg_lambdas=(0.1,),
            min_child_weights=(0.5,), require_full_coverage=False,
            eval_test=True, cache_dir=cache_dir,
        )
    return fit_linear_leaf_tree_cel(
        X, names, yc, splits, eval_test=True, cache_dir=cache_dir,
    )


def _ovr_summary(
    per_c: list[dict[str, Any]], y: np.ndarray, splits: np.ndarray,
    mode: str, n_feat: int,
) -> dict[str, Any]:
    k = "preds" if mode == "4b" else "scores"
    preds = np.argmax(np.column_stack([r[k] for r in per_c]), axis=1)
    m = {
        sn: multiclass_metrics(y[splits == s], preds[splits == s])
        for sn, s in (("train", 0), ("val", 1), ("test", 2))
    }
    umin = min(int(r.get("used_count", 0)) for r in per_c)
    if mode == "4a":
        umin = min(int(r.get("used_features", 0)) for r in per_c)
    return {
        "mode": mode, "per_class": per_c, "preds": preds, "metrics": m,
        "used_min": umin, "total_features": n_feat,
        "ovr_cel": [(None, r["cel"], r["op_params"]) for r in per_c],
    }


def fit_ovr_wave4_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, n_classes: int, mode: str = "4a",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit OvR Wave 4 models (4a/4b/4c) -> C99 CEL for multiclass tasks."""
    fn, cd = feature_names, cache_dir
    per_c = [
        _fit_ovr_one(X, fn, (y == c).astype(int), splits, mode, cd)
        for c in range(n_classes)
    ]
    return _ovr_summary(per_c, y, splits, mode, len(fn))
