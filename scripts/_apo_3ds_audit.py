"""Web-auditable explanations, CEL verification, 2x2 diagnostics, and LOO audits.

Produces reviewer-ready JSON payloads conforming to Strategy §4.1–§4.3:
- Aggregate-criteria ParameterizedCEL compiled & 0-diff verified vs cel-python
- Per-node 2x2 diagnostic quadrants (calibrated strictly from train split)
- Parallel Leave-One-Node-Out (LOO) counterfactual flip audits
- Per-sample locked-test question contributions (signed logit + fixed-model
  train-median ablations + active tree path + fired CEL clauses)
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from gemma_decision.cel import ParamBound, ParameterizedCEL, optimize_thresholds
from scripts._apo_3ds_common import (
    compute_metrics,
    eval_policy_columns,
    fit_newton_residual_step,
    logit,
    sigmoid,
    tune_f1_threshold,
)


def serialize_tree_dict(step: Mapping[str, Any], feats: Sequence[str]) -> dict[str, Any]:
    """Serialize a Newton residual tree with split feature names and deltas."""
    raw = step["tree"].tree_
    return {
        "max_depth": int(step["max_depth"]),
        "min_leaf": int(step["min_leaf"]),
        "eta": round(float(step["eta"]), 4),
        "reg_lambda": round(float(step["reg_lambda"]), 2),
        "children_left": raw.children_left.tolist(),
        "children_right": raw.children_right.tolist(),
        "feature_names": [feats[f] if f >= 0 else None for f in raw.feature.tolist()],
        "feature_idx": raw.feature.tolist(),
        "threshold": [round(float(t), 5) for t in raw.threshold.tolist()],
        "deltas": [round(float(d), 5) for d in step["deltas"].tolist()],
        "n_samples_node": [int(n) for n in raw.n_node_samples.tolist()],
    }


def _apply_serialized_tree(tree_d: Mapping[str, Any], row: Sequence[float]) -> tuple[int, list[dict[str, Any]], float]:
    node = 0
    path: list[dict[str, Any]] = []
    while int(tree_d["children_left"][node]) >= 0:
        fi = int(tree_d["feature_idx"][node])
        fname = tree_d["feature_names"][node]
        val = float(row[fi])
        thr = float(tree_d["threshold"][node])
        go_left = val <= thr
        path.append({"node": node, "feature": fname, "score": round(val, 4),
                     "threshold": round(thr, 4), "direction": "LEFT (<=)" if go_left else "RIGHT (>)"})
        node = int(tree_d["children_left"][node] if go_left else tree_d["children_right"][node])
    delta = float(tree_d["eta"]) * float(tree_d["deltas"][node])
    return node, path, delta


def eval_stack_exact(
    F: np.ndarray, base: Mapping[str, Any], trees: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Replay exact base logistic + Newton residual trees from serialized stack."""
    coef = np.asarray(base["coefficients"], dtype=np.float64)
    z = F.astype(np.float64) @ coef + float(base["intercept"])
    for td in trees:
        l_ids = _batch_leaf_ids(td, F)
        z = z + float(td["eta"]) * np.asarray(td["deltas"], dtype=np.float64)[l_ids]
    return sigmoid(z)


def _batch_leaf_ids(td: Mapping[str, Any], F: np.ndarray) -> np.ndarray:
    left = np.asarray(td["children_left"], dtype=np.int64)
    right = np.asarray(td["children_right"], dtype=np.int64)
    fi = np.asarray(td["feature_idx"], dtype=np.int64)
    thr = np.asarray(td["threshold"], dtype=np.float64)
    nodes = np.zeros(len(F), dtype=np.int64)
    for _ in range(len(left)):
        act = np.flatnonzero(left[nodes] >= 0)
        if not len(act):
            return nodes
        cur = nodes[act]
        go_l = F[act, fi[cur]] <= thr[cur]
        nodes[act] = np.where(go_l, left[cur], right[cur])
    return nodes


def _build_agg_cel_expr(policy: Mapping[str, Any]) -> tuple[str, list[str], dict[str, ParamBound]]:
    rubrics = [nid for nid, n in policy["judgments"].items() if n["kind"] == "rubric"]
    top = rubrics[-1]
    subs = [r for r in rubrics if r != top]
    if len(subs) >= 2:
        expr = f"{top} >= op.t_top || ({subs[0]} >= op.t_a && {subs[1]} >= op.t_b)"
        names = [top, subs[0], subs[1]]
        bounds = {
            "t_top": ParamBound(0.05, 0.95, 0.50),
            "t_a": ParamBound(0.05, 0.95, 0.50),
            "t_b": ParamBound(0.05, 0.95, 0.50),
        }
        return expr, names, bounds
    expr = f"{top} >= op.t_top"
    return expr, [top], {"t_top": ParamBound(0.05, 0.95, 0.50)}


def _clause_eval_for_row(
    cel_names: Sequence[str], scores_row: Mapping[str, float], op_params: Mapping[str, float],
) -> list[dict[str, Any]]:
    if len(cel_names) >= 3:
        defs = [(cel_names[0], "t_top", "OR_top"), (cel_names[1], "t_a", "AND_sub_0"), (cel_names[2], "t_b", "AND_sub_1")]
    else:
        defs = [(cel_names[0], "t_top", "TOP")]
    return [
        {"feature": fn, "param": pk, "role": role, "score": round(float(scores_row[fn]), 4),
         "threshold": round(float(op_params[pk]), 4), "fired": bool(scores_row[fn] >= op_params[pk])}
        for fn, pk, role in defs
    ]


def _cel_mode_metrics(
    cel: ParameterizedCEL, te_mat: np.ndarray, y_te: np.ndarray,
    ops: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    modes = {}
    for mname, opm in ops.items():
        preds = cel.eval_c_matrix(te_mat, opm).astype(np.int64)
        modes[mname] = {
            "op_params": {k: round(float(v), 4) for k, v in opm.items()},
            "test_metrics": compute_metrics(y_te, preds.astype(np.float32), 0.5),
        }
    return modes


def compile_and_verify_cel(
    policy: Mapping[str, Any], cols: Mapping[str, np.ndarray], ds: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile aggregate-criteria CEL to C99, tune on val, verify 0-diff on test."""
    expr, cel_names, bounds = _build_agg_cel_expr(policy)
    va, te = ds["va"], ds["te"]
    va_sc = {k: cols[k][va].astype(np.float32) for k in cel_names}
    te_sc = {k: cols[k][te].astype(np.float32) for k in cel_names}
    cel = ParameterizedCEL(expr)
    cel.compile_c(use_openmp=False)
    op_f1, _ = optimize_thresholds(cel, va_sc, ds["y"][va], bounds=bounds, objective="max_f1", n_restarts=4, seed=42)
    op_hp, _ = optimize_thresholds(cel, va_sc, ds["y"][va], bounds=bounds, objective="high_precision", target_p=0.90, n_restarts=4, seed=42)
    op_hr, _ = optimize_thresholds(cel, va_sc, ds["y"][va], bounds=bounds, objective="high_recall", target_r=0.85, n_restarts=4, seed=42)
    cel.verify_exact(te_sc, op_f1)
    ops = {"balanced_f1": op_f1, "high_precision": op_hp, "high_recall": op_hr}
    modes = _cel_mode_metrics(cel, cel.pack_score_matrix(te_sc), ds["y"][te], ops)
    return {
        "expression": expr, "feature_names": cel_names, "verify_exact_diff": 0,
        "modes": modes, "balanced_op": {k: round(float(v), 4) for k, v in op_f1.items()},
    }


def _quadrant_summary(mask: np.ndarray, y_te: np.ndarray, pos_m: np.ndarray, n_te: int) -> dict[str, Any]:
    n_q = int(np.sum(mask))
    return {
        "count": n_q, "share_pct": round(100.0 * n_q / max(n_te, 1), 1),
        "gold_pos_rate": round(float(np.mean(y_te[mask])) if n_q else 0.0, 4),
        "fp": int(np.sum((y_te[mask] == 0) & pos_m[mask])),
        "fn": int(np.sum((y_te[mask] == 1) & (~pos_m[mask]))),
    }


def compute_node_2x2_diagnostics(
    policy: Mapping[str, Any], cols: Mapping[str, np.ndarray], ds: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Compute train-calibrated (pos/neg x high/low conf) 2x2 matrices per active node."""
    tr, te, y_te = ds["tr"], ds["te"], ds["y"][ds["te"]]
    out = []
    for nid in policy["decisions"]["features"]:
        c_tr, c_te = cols[nid][tr], cols[nid][te]
        mid = float(np.median(c_tr))
        span = max(float(np.quantile(np.abs(c_tr - mid), 0.95)), 1e-4)
        pos_m = c_te >= mid
        hi_m = np.clip(np.abs(c_te - mid) / span, 0.0, 1.0) >= 0.50
        masks = (("pos_high_conf", pos_m & hi_m), ("pos_low_conf", pos_m & (~hi_m)),
                 ("neg_high_conf", (~pos_m) & hi_m), ("neg_low_conf", (~pos_m) & (~hi_m)))
        quads = {qn: _quadrant_summary(m, y_te, pos_m, len(te)) for qn, m in masks}
        out.append({"node_id": nid, "train_mid": round(mid, 4), "train_span95": round(span, 4), "quadrants": quads})
    return out


def _fit_subset_stack(
    feats: Sequence[str], cols: Mapping[str, np.ndarray],
    step_cfgs: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
) -> tuple[np.ndarray, float]:
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    tr, va = ds["tr"], ds["va"]
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42)
    clf.fit(F[tr], ds["y"][tr])
    p_cur = clf.predict_proba(F)[:, 1].astype(np.float32)
    for sc in step_cfgs:
        res = fit_newton_residual_step(
            F, ds["y"][tr], p_cur, tr, max_depth=sc["max_depth"], min_leaf=sc["min_leaf"], eta=sc["eta"],
        )
        p_cur = res["p_new"]
    return p_cur, tune_f1_threshold(ds["y"][va], p_cur[va])


def _counterfactual_examples(
    flips: np.ndarray, full_ev: Mapping[str, Any], p_wo_te: np.ndarray,
    y_te: np.ndarray, pr_w: np.ndarray, ds: Mapping[str, Any],
) -> list[dict[str, Any]]:
    te = ds["te"]
    ex_idxs = flips[np.argsort(-np.abs(full_ev["p_te"][flips] - p_wo_te[flips]))[:4]]
    return [
        {"row_idx": int(ds["row_indices"][te[i]]), "y_true": int(y_te[i]),
         "p_with": round(float(full_ev["p_te"][i]), 4), "p_without": round(float(p_wo_te[i]), 4),
         "rescued": bool(pr_w[i] == y_te[i])}
        for i in ex_idxs
    ]


def _ablate_node(
    nid: str, feats: Sequence[str], cols: Mapping[str, np.ndarray],
    step_cfgs: Sequence[Mapping[str, Any]], full_ev: Mapping[str, Any],
    policy: Mapping[str, Any], ds: Mapping[str, Any],
) -> dict[str, Any]:
    p_wo, tau_wo = _fit_subset_stack([f for f in feats if f != nid], cols, step_cfgs, ds)
    te, y_te = ds["te"], ds["y"][ds["te"]]
    m_te = compute_metrics(y_te, p_wo[te], tau_wo)
    pr_w, pr_wo = full_ev["pred_te"], (p_wo[te] >= tau_wo).astype(np.int64)
    flips = np.flatnonzero(pr_w != pr_wo)
    rescued = int(np.sum(pr_w[flips] == y_te[flips]))
    hurt, nd = int(len(flips) - rescued), policy["judgments"][nid]
    return {
        "node_id": nid, "kind": nd["kind"], "semantic_label": nd.get("semantic_label", nid),
        "delta_test_log_loss": round(float(m_te["log_loss"] - full_ev["m_te"]["log_loss"]), 6),
        "delta_test_roc_auc": round(float(full_ev["m_te"]["roc_auc"] - m_te["roc_auc"]), 6),
        "delta_test_f1": round(float(full_ev["m_te"]["f1"] - m_te["f1"]), 5),
        "n_flips_test": int(len(flips)), "rescued": rescued, "hurt": hurt, "net_impact": rescued - hurt,
        "counterfactual_examples": _counterfactual_examples(flips, full_ev, p_wo[te], y_te, pr_w, ds),
    }


def run_loo_audit(
    policy: Mapping[str, Any], cols: Mapping[str, np.ndarray],
    step_cfgs: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run parallel Leave-One-Node-Out counterfactual importance audit."""
    feats = list(policy["decisions"]["features"])
    p_full, tau_full = _fit_subset_stack(feats, cols, step_cfgs, ds)
    te = ds["te"]
    full_ev = {"p_te": p_full[te], "pred_te": (p_full[te] >= tau_full).astype(np.int64),
               "m_te": compute_metrics(ds["y"][te], p_full[te], tau_full)}
    workers = min(4, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda nid: _ablate_node(nid, feats, cols, step_cfgs, full_ev, policy, ds), feats))
    rows.sort(key=lambda r: (-r["delta_test_log_loss"], -r["n_flips_test"], -r["delta_test_roc_auc"]))
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def _pick_sample_indices(y_te: np.ndarray, p_te: np.ndarray, tau: float, k_each: int = 4) -> list[int]:
    pred = (p_te >= tau).astype(np.int64)
    conf = np.abs(p_te - tau) / max(tau, 1.0 - tau, 1e-6)
    buckets = [
        np.flatnonzero((y_te == 1) & (pred == 1)),
        np.flatnonzero((y_te == 0) & (pred == 0)),
        np.flatnonzero((y_te == 0) & (pred == 1)),
        np.flatnonzero((y_te == 1) & (pred == 0)),
        np.flatnonzero(conf < 0.20),
    ]
    picked: list[int] = []
    for b in buckets:
        order = b[np.argsort(-np.abs(p_te[b] - 0.5))] if len(b) else b
        for idx in order[:k_each]:
            if int(idx) not in picked:
                picked.append(int(idx))
    return picked


def _sample_obs_evidence(ds: Mapping[str, Any], g_idx: int) -> dict[str, Any]:
    from scripts._apo_3ds_sidecar import extract_sample_evidence
    from scripts._apo_3ds_specs import DATASET_META
    side, resolver = ds.get("sidecar") or [], ds.get("obs_resolver")
    if resolver is not None and not side:
        return resolver.fetch_many([g_idx])[g_idx]
    row = side[g_idx] if (side and not DATASET_META.get(ds["dataset_id"], {}).get("redacted", True)) else None
    return extract_sample_evidence(ds["dataset_id"], row)


def _sample_verdict_meta(
    ds: Mapping[str, Any], g_idx: int, p_orig: float, tau: float, c_min: float,
) -> dict[str, Any]:
    y_true, pred = int(ds["y"][g_idx]), int(p_orig >= tau)
    conf = float(np.clip(abs(p_orig - tau) / max(tau, 1.0 - tau, 1e-6), 0.0, 1.0))
    verdict = ("ACCEPT_POS" if pred == 1 else "ACCEPT_NEG") if conf >= c_min else "ABSTAIN_ESCALATE"
    status = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(y_true, pred)]
    meta = (f"cat={ds['top_cats'][g_idx]}" if ds["top_cats"]
            else f"seq_len={int(ds['seq_lens'][g_idx])}, img={int(ds['img_widths'][g_idx])}x{int(ds['img_heights'][g_idx])}")
    rk, ev = ds.get("row_keys"), _sample_obs_evidence(ds, g_idx)
    return {
        "row_idx": int(ds["row_indices"][g_idx]),
        "native_id": str(rk.native_ids[g_idx]) if rk is not None else str(int(ds["row_indices"][g_idx])),
        "source_key": str(rk.source_keys[g_idx]) if rk is not None else "row_index",
        "content_hash": str(rk.content_hashes[g_idx]) if rk is not None else "",
        "meta": meta, "y_true": y_true, "pred": pred, "status": status, "verdict": verdict,
        "margin_conf": round(conf, 4), "sample_text": ev["sample_text"], "sublabels": ev["sublabels"]}


def _explain_one_sample(
    loc_i: int, feats: Sequence[str], F_te: np.ndarray, ds: Mapping[str, Any],
    base: Mapping[str, Any], trees: Sequence[Mapping[str, Any]], tau: float, c_min: float,
    policy: Mapping[str, Any], cel_info: Mapping[str, Any], cols_te: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    row = F_te[loc_i]
    coef, meds = np.asarray(base["coefficients"], np.float64), np.asarray(base["train_medians"], np.float64)
    p_orig = float(eval_stack_exact(row[None, :], base, trees)[0])
    lg_orig = float(logit(np.array([p_orig]))[0])
    contribs = _question_contributions(row, feats, coef, meds, p_orig, lg_orig, base, trees, policy)
    cel_scores = {k: float(cols_te[k][loc_i]) for k in cel_info["feature_names"]}
    cel_row = _clause_eval_for_row(cel_info["feature_names"], cel_scores, cel_info["balanced_op"])
    vm = _sample_verdict_meta(ds, int(ds["te"][loc_i]), p_orig, tau, c_min)
    return {
        **vm, "test_pos": loc_i, "prob": round(p_orig, 5), "logit": round(lg_orig, 4),
        "tau": round(tau, 4), "c_min": round(c_min, 2),
        "base_intercept": round(float(base["intercept"]), 4),
        "contributions": contribs, "tree_traces": _trace_trees(trees, row), "cel_trace": cel_row,
    }


def _one_contrib(
    j: int, fn: str, row: np.ndarray, coef: np.ndarray, meds: np.ndarray,
    p_orig: float, lg_orig: float, base: Mapping[str, Any],
    trees: Sequence[Mapping[str, Any]], nd: Mapping[str, Any],
) -> dict[str, Any]:
    abl = row.copy()
    abl[j] = meds[j]
    p_abl = float(eval_stack_exact(abl[None, :], base, trees)[0])
    return {
        "node_id": fn, "kind": nd["kind"], "modality": nd.get("modality", "dag"),
        "question": nd.get("question", fn), "semantic_label": nd.get("semantic_label", fn),
        "score": round(float(row[j]), 4), "train_median": round(float(meds[j]), 4),
        "base_coef": round(float(coef[j]), 4),
        "linear_logit_contrib": round(float(coef[j] * (row[j] - meds[j])), 4),
        "ablation_delta_prob": round(p_orig - p_abl, 5),
        "ablation_delta_logit": round(lg_orig - float(logit(np.array([p_abl]))[0]), 4),
    }


def _question_contributions(
    row: np.ndarray, feats: Sequence[str], coef: np.ndarray, meds: np.ndarray,
    p_orig: float, lg_orig: float, base: Mapping[str, Any],
    trees: Sequence[Mapping[str, Any]], policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    items = [
        _one_contrib(j, fn, row, coef, meds, p_orig, lg_orig, base, trees, policy["judgments"][fn])
        for j, fn in enumerate(feats)
    ]
    items.sort(key=lambda x: (-abs(x["ablation_delta_logit"]), -abs(x["linear_logit_contrib"])))
    return items


def _trace_trees(trees: Sequence[Mapping[str, Any]], row: np.ndarray) -> list[dict[str, Any]]:
    traces = []
    for idx, td in enumerate(trees):
        lid, path, delta = _apply_serialized_tree(td, row)
        traces.append({"step": idx + 1, "leaf_id": int(lid), "logit_delta": round(delta, 4), "path": path})
    return traces


def build_sample_explanations(
    policy: Mapping[str, Any], cols: Mapping[str, np.ndarray], ds: Mapping[str, Any],
    base: Mapping[str, Any], trees: Sequence[Mapping[str, Any]],
    tau: float, c_min: float, cel_info: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    """Build reviewer-ready locked-test explanations and verify replay error."""
    feats = list(policy["decisions"]["features"])
    te = ds["te"]
    F_te = np.column_stack([cols[f][te] for f in feats]).astype(np.float32)
    p_te = eval_stack_exact(F_te, base, trees)
    idxs = _pick_sample_indices(ds["y"][te], p_te, tau, k_each=4)
    cols_te = {k: v[te] for k, v in cols.items()}
    explanations = [
        _explain_one_sample(i, feats, F_te, ds, base, trees, tau, c_min, policy, cel_info, cols_te)
        for i in idxs
    ]
    max_diff = max(abs(e["prob"] - float(p_te[e["test_pos"]])) for e in explanations) if explanations else 0.0
    return explanations, round(float(max_diff), 7)
