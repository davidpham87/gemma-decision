"""Leave-One-Node-Out (LOO) Importance, Counterfactual Flips & 2x2 Node Diagnostics.

Provides:
1. Parallel Leave-One-Node-Out (LOO) ablation over every active judgment node
   once cumulative flips >= 25, returning exact importance metrics and concrete
   counterfactual test examples showing which comments flip if a node is absent.
2. Per-node 2x2 diagnostic matrix: (Choice + vs Choice -) x (High Confidence vs
   Low Confidence) with counts, gold anger rates, error rates, and representative
   examples for every node.

All functions <= 20 lines, zero disk/network I/O.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from gemma_decision.policy import evaluate_policy_soa
from scripts._apo_goemotions_helpers import compute_split_metrics
from scripts._orth_residual_apo import fit_stability_residual_step
from scripts.apo_policy_50iter import _tune_f1_threshold


def _fit_replay_stack_subset(
    feats: Sequence[str], soa_cols: Mapping[str, np.ndarray],
    step_history: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
) -> tuple[np.ndarray, float]:
    """Replay the calibrated base model + residual tree steps over `feats` strictly on train."""
    F = np.column_stack([soa_cols[f] for f in feats]).astype(np.float32)
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42)
    clf.fit(F[tr], ctx["y"][tr])
    p_cur = clf.predict_proba(F)[:, 1].astype(np.float32)
    for st in step_history:
        res = fit_stability_residual_step(
            F[tr], ctx["y"][tr], p_cur, F, tr,
            max_depth=int(st["max_depth"]), min_leaf=int(st["min_leaf"]), eta=float(st["eta"]),
        )
        p_cur = res["p_new"]
    tau = _tune_f1_threshold(ctx["y"][va], p_cur[va])
    return p_cur, tau


def _classify_counterfactual_flip(y_i: int, pred_with: int, pred_without: int) -> tuple[str, str]:
    tag = f"{'TP' if (y_i == 1 and pred_with == 1) else 'TN' if (y_i == 0 and pred_with == 0) else 'FP' if pred_with == 1 else 'FN'}->"
    tag += "TP" if (y_i == 1 and pred_without == 1) else "TN" if (y_i == 0 and pred_without == 0) else "FP" if pred_without == 1 else "FN"
    role = "rescued_by_node" if pred_with == y_i else "hurt_by_node"
    return tag, role


def _extract_counterfactual_examples(
    node_id: str, p_with_te: np.ndarray, pred_with_te: np.ndarray,
    p_wo_te: np.ndarray, pred_wo_te: np.ndarray, node_col_te: np.ndarray,
    ctx: Mapping[str, Any], max_examples: int = 8,
) -> tuple[list[dict[str, Any]], int, int]:
    te = ctx["sp"] == 2
    y_te, l28_te, texts_te = ctx["y"][te], ctx["l28"][te], ctx["texts_test"]
    flip_idxs = np.flatnonzero(pred_with_te != pred_wo_te)
    rescued = int(np.sum((pred_with_te[flip_idxs] == y_te[flip_idxs])))
    hurt = int(len(flip_idxs) - rescued)
    order = flip_idxs[np.argsort(-np.abs(p_with_te[flip_idxs] - p_wo_te[flip_idxs]))[:max_examples]]
    examples = [
        _format_cf_example(int(i), y_te, l28_te, texts_te, p_with_te, pred_with_te, p_wo_te, pred_wo_te, node_col_te, ctx["label_names"])
        for i in order
    ]
    return examples, rescued, hurt


def _format_cf_example(
    i: int, y_te: np.ndarray, l28_te: np.ndarray, texts_te: Sequence[str],
    p_w: np.ndarray, pr_w: np.ndarray, p_wo: np.ndarray, pr_wo: np.ndarray,
    col_te: np.ndarray, label_names: Sequence[str],
) -> dict[str, Any]:
    tag, role = _classify_counterfactual_flip(int(y_te[i]), int(pr_w[i]), int(pr_wo[i]))
    emos = [label_names[c] for c in np.flatnonzero(l28_te[i] > 0)]
    return {
        "test_idx": i, "y_true": int(y_te[i]), "emotions": emos,
        "text": str(texts_te[i])[:220], "node_score": round(float(col_te[i]), 4),
        "p_with_node": round(float(p_w[i]), 4), "p_without_node": round(float(p_wo[i]), 4),
        "delta_prob": round(float(p_w[i] - p_wo[i]), 4),
        "flip_if_removed": tag, "impact": role,
    }


def _pack_ablation_row(
    node_id: str, node: Mapping[str, Any], full_eval: Mapping[str, Any],
    m_va: Mapping[str, Any], m_te: Mapping[str, Any],
    examples: list[dict[str, Any]], rescued: int, hurt: int,
) -> dict[str, Any]:
    return {
        "node_id": node_id, "kind": node["kind"], "dimension": node.get("dimension", node_id),
        "question": node.get("question", ""),
        "delta_val_log_loss": round(float(m_va["log_loss"] - full_eval["m_va"]["log_loss"]), 6),
        "delta_test_log_loss": round(float(m_te["log_loss"] - full_eval["m_te"]["log_loss"]), 6),
        "delta_test_roc_auc": round(float(full_eval["m_te"]["roc_auc"] - m_te["roc_auc"]), 6),
        "delta_test_f1": round(float(full_eval["m_te"]["f1"] - m_te["f1"]), 5),
        "n_counterfactual_flips_test": int(rescued + hurt),
        "rescued_by_node": rescued, "hurt_by_node": hurt,
        "net_correct_impact": int(rescued - hurt), "counterfactual_examples": examples,
    }


def _ablate_one_node(
    node_id: str, all_feats: Sequence[str], soa_cols: Mapping[str, np.ndarray],
    step_history: Sequence[Mapping[str, Any]], full_eval: Mapping[str, Any],
    pol: Mapping[str, Any], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    sub_feats = [f for f in all_feats if f != node_id]
    p_wo, tau_wo = _fit_replay_stack_subset(sub_feats, soa_cols, step_history, ctx)
    va, te = ctx["sp"] == 1, ctx["sp"] == 2
    m_va = compute_split_metrics(ctx["y"][va], p_wo[va], tau_wo)
    m_te = compute_split_metrics(ctx["y"][te], p_wo[te], tau_wo)
    pred_wo_te = (p_wo[te] >= tau_wo).astype(np.int64)
    examples, rescued, hurt = _extract_counterfactual_examples(
        node_id, full_eval["p_te"], full_eval["pred_te"], p_wo[te], pred_wo_te, soa_cols[node_id][te], ctx,
    )
    return _pack_ablation_row(node_id, pol["judgments"][node_id], full_eval, m_va, m_te, examples, rescued, hurt)


def _eval_full_loo_baseline(
    feats: Sequence[str], soa_cols: Mapping[str, np.ndarray],
    step_history: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    p_full, tau_full = _fit_replay_stack_subset(feats, soa_cols, step_history, ctx)
    va, te = ctx["sp"] == 1, ctx["sp"] == 2
    return {
        "p_te": p_full[te], "pred_te": (p_full[te] >= tau_full).astype(np.int64),
        "m_va": compute_split_metrics(ctx["y"][va], p_full[va], tau_full),
        "m_te": compute_split_metrics(ctx["y"][te], p_full[te], tau_full),
    }


def run_loo_counterfactual_audit(
    pol: Mapping[str, Any], step_history: Sequence[Mapping[str, Any]],
    ctx: Mapping[str, Any], trigger_gen: int, cumulative_flips: int,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run parallel Leave-One-Node-Out importance & counterfactual flip audit."""
    soa = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    feats = list(pol["decisions"]["features"])
    full_ev = _eval_full_loo_baseline(feats, soa["columns"], step_history, ctx)
    workers = max_workers or min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda nid: _ablate_one_node(nid, feats, soa["columns"], step_history, full_ev, pol, ctx), feats))
    rows.sort(key=lambda r: (-r["delta_test_log_loss"], -r["n_counterfactual_flips_test"], -r["delta_test_roc_auc"]))
    for rank, r in enumerate(rows, start=1):
        r["importance_rank"] = rank
    return {
        "trigger_generation": int(trigger_gen), "cumulative_flips_at_trigger": int(cumulative_flips),
        "baseline_full_test": full_ev["m_te"], "nodes": rows,
    }


def _node_choice_labels(node: Mapping[str, Any]) -> tuple[str, str]:
    kind = node.get("kind", "rubric")
    if kind == "positive_description":
        pos = str(node["pos"][0])[:90] if node.get("pos") else "Positive"
        neg = str(node["neg"][0])[:90] if node.get("neg") else "Negative"
        return pos, neg
    if kind == "contrastive_head":
        return str(node.get("pos_label", "positive")), str(node.get("neg_label", "negative"))
    dim = str(node.get("dimension", "rubric"))
    return f"High {dim}", f"Low {dim}"


def _node_midpoint_and_conf(s_tr: np.ndarray, s_te: np.ndarray) -> tuple[float, np.ndarray]:
    frac_hi = float(np.mean(s_tr >= 0.5))
    mid = 0.5 if 0.05 <= frac_hi <= 0.95 else float(np.median(s_tr))
    span = max(float(np.percentile(np.abs(s_tr - mid), 95)), 1e-4)
    conf = np.clip(np.abs(s_te - mid) / span, 0.0, 1.0).astype(np.float32)
    return round(mid, 4), conf


def _format_quad_example(i: int, qctx: Mapping[str, Any]) -> dict[str, Any]:
    l28_i = qctx["l28"][i]
    return {
        "test_idx": i, "y_true": int(qctx["y"][i]), "p_anger": round(float(qctx["p"][i]), 4),
        "node_score": round(float(qctx["s"][i]), 4), "node_conf": round(float(qctx["conf"][i]), 4),
        "emotions": [qctx["names"][c] for c in np.flatnonzero(l28_i > 0)],
        "text": str(qctx["texts"][i])[:190],
    }


def _summarize_quadrant(idxs: np.ndarray, qctx: Mapping[str, Any], high_conf: bool) -> dict[str, Any]:
    if len(idxs) == 0:
        return {"count": 0, "share_pct": 0.0, "mean_score": 0.0, "mean_conf": 0.0,
                "gold_anger_rate": 0.0, "fp_count": 0, "fn_count": 0, "accuracy": 0.0, "examples": []}
    key = -qctx["conf"][idxs] if high_conf else qctx["conf"][idxs]
    order = idxs[np.argsort(key)[:3]]
    y_sub, pr_sub = qctx["y"][idxs], qctx["pred"][idxs]
    return {
        "count": int(len(idxs)), "share_pct": round(100.0 * len(idxs) / max(qctx["total"], 1), 1),
        "mean_score": round(float(np.mean(qctx["s"][idxs])), 4),
        "mean_conf": round(float(np.mean(qctx["conf"][idxs])), 4),
        "gold_anger_rate": round(float(np.mean(y_sub)), 4),
        "fp_count": int(np.sum((y_sub == 0) & (pr_sub == 1))),
        "fn_count": int(np.sum((y_sub == 1) & (pr_sub == 0))),
        "accuracy": round(float(np.mean(y_sub == pr_sub)), 4),
        "examples": [_format_quad_example(int(i), qctx) for i in order],
    }


def _split_high_low_conf(side_idxs: np.ndarray, conf_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(side_idxs) == 0:
        return side_idxs, side_idxs
    cut = float(np.median(conf_te[side_idxs]))
    hi = side_idxs[conf_te[side_idxs] >= cut]
    lo = side_idxs[conf_te[side_idxs] < cut]
    if len(lo) == 0 and len(hi) > 1:
        half = len(side_idxs) // 2
        order = side_idxs[np.argsort(conf_te[side_idxs])]
        return order[half:], order[:half]
    return hi, lo


def _build_quadrants(
    s_te: np.ndarray, mid: float, conf_te: np.ndarray, qctx: Mapping[str, Any],
) -> dict[str, Any]:
    pos_hi, pos_lo = _split_high_low_conf(np.flatnonzero(s_te >= mid), conf_te)
    neg_hi, neg_lo = _split_high_low_conf(np.flatnonzero(s_te < mid), conf_te)
    return {
        "pos_high_conf": _summarize_quadrant(pos_hi, qctx, True),
        "pos_low_conf": _summarize_quadrant(pos_lo, qctx, False),
        "neg_high_conf": _summarize_quadrant(neg_hi, qctx, True),
        "neg_low_conf": _summarize_quadrant(neg_lo, qctx, False),
    }


def diagnose_one_node(
    nid: str, node: Mapping[str, Any], col_all: np.ndarray,
    p_te: np.ndarray, pred_te: np.ndarray, ctx: Mapping[str, Any],
) -> dict[str, Any]:
    """Build 2x2 (Choice + / Choice -) x (High Conf / Low Conf) diagnostic for one node."""
    tr, te = ctx["sp"] == 0, ctx["sp"] == 2
    s_te = col_all[te]
    mid, conf_te = _node_midpoint_and_conf(col_all[tr], s_te)
    pos_lbl, neg_lbl = _node_choice_labels(node)
    qctx = {"total": len(s_te), "s": s_te, "conf": conf_te, "y": ctx["y"][te],
            "p": p_te, "pred": pred_te, "texts": ctx["texts_test"], "l28": ctx["l28"][te], "names": ctx["label_names"]}
    return {
        "node_id": nid, "kind": node["kind"], "dimension": node.get("dimension", nid),
        "question": node.get("question", ""), "midpoint": mid,
        "choice_pos_label": pos_lbl, "choice_neg_label": neg_lbl,
        "quadrants": _build_quadrants(s_te, mid, conf_te, qctx),
    }


def build_all_node_diagnostics(
    pol: Mapping[str, Any], soa_cols: Mapping[str, np.ndarray],
    p_te: np.ndarray, pred_te: np.ndarray, ctx: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Compute 2x2 Choice x Confidence diagnostics for every judgment node in `pol`."""
    return [
        diagnose_one_node(nid, pol["judgments"][nid], soa_cols[nid], p_te, pred_te, ctx)
        for nid in pol["decisions"]["features"]
        if nid in pol["judgments"] and nid in soa_cols
    ]
