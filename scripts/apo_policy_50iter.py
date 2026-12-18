"""50-iteration First-Principles GoEmotions Anger Policy APO + Speed Benchmark.

Separates judgments (zero-negation positive descriptions + train-only
contrastive heads + nested rubrics) from decisions (calibrated shallow decision
tree + confidence-gated modes). Evaluates via Struct-of-Arrays (SoA) with
pure-function memoization, overweights hard-to-flip training samples, records
exact policy diffs, flips, unflipped examples, and exports a deterministic
replay log.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from gemma_decision.policy import (
    apply_decision_mode,
    diff_policies,
    evaluate_policy_soa,
    update_hard_sample_weights,
    validate_policy,
)
from scripts._apo_goemotions_helpers import (
    GOEMOTIONS_LABELS,
    compute_flips,
    compute_split_metrics,
    serialize_tree,
)
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._policy_apo_pool import (
    HEAD_BOUNDARY_SPECS,
    build_v0_policy,
    propose_candidates,
)
from scripts.apo_goemotions_audit import (
    load_aligned_goemotions,
    load_prompt_lookup,
)

DATA_ROOT = _ROOT / "data/full_256d_int8"
PROMPT_PATHS = (
    DATA_ROOT / "goemotions/prompt_embs_256d_int8.npz",
    DATA_ROOT / "goemotions/loss_apo_prompts_256d_int8.npz",
    DATA_ROOT / "apo_v2_prompts_256d_int8.npz",
    DATA_ROOT / "apo_v2_all_prompts_256d_int8.npz",
    DATA_ROOT / "align_prompts_256d_int8.npz",
)
OUT_DIR_POLICIES = _ROOT / "policies"
OUT_REPLAY = _ROOT / "results/goemotions_policy_apo_50iter_replay.json"


def _fit_one_head(
    X_tr: np.ndarray, y_tr: np.ndarray, l28_tr: np.ndarray,
    neg_cols: tuple[int, ...] | None,
) -> dict[str, Any]:
    if neg_cols is None:
        sib = (l28_tr[:, 3] > 0) | (l28_tr[:, 10] > 0) | (l28_tr[:, 11] > 0)
        mask = (y_tr == 1) | ((y_tr == 0) & (~sib))
    elif len(neg_cols) == 0:
        mask = np.ones(len(y_tr), dtype=bool)
    else:
        neg_m = np.zeros(len(y_tr), dtype=bool)
        for c in neg_cols:
            neg_m |= l28_tr[:, c] > 0
        mask = (y_tr == 1) | ((y_tr == 0) & neg_m)
    clf = LogisticRegression(alpha=1.0, max_iter=500, random_state=42)
    clf.fit(X_tr[mask], y_tr[mask])
    w = normalize_l2(np.asarray(clf.coef_[0], np.float32)[None, :])[0]
    b = float(clf.intercept_[0] / max(float(np.linalg.norm(clf.coef_[0])), 1e-8))
    return {"w": w.astype(np.float32), "b": b}


def fit_train_contrastive_heads(
    X: np.ndarray, y: np.ndarray, l28: np.ndarray, sp: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Fit all candidate contrastive heads strictly on train split (sp == 0)."""
    tr = sp == 0
    return {
        hid: _fit_one_head(X[tr], y[tr], l28[tr], cols)
        for hid, _, _, cols in HEAD_BOUNDARY_SPECS
    }


def _calibrated_leaf_map(clf: DecisionTreeClassifier, X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    leaf_ids = clf.apply(X_tr)
    n_nodes = clf.tree_.node_count
    p_map = np.zeros(n_nodes, dtype=np.float32)
    for lid in np.unique(leaf_ids):
        m = leaf_ids == lid
        p_map[lid] = float((np.sum(y_tr[m]) + 0.5) / (np.sum(m) + 1.0))
    return p_map


def _tune_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_tau, best_f1 = 0.25, -1.0
    for tau in np.linspace(0.05, 0.70, 66):
        pred = (p_val >= tau).astype(np.int64)
        tp = int(np.sum((y_val == 1) & (pred == 1)))
        fp = int(np.sum((y_val == 0) & (pred == 1)))
        fn = int(np.sum((y_val == 1) & (pred == 0)))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return round(best_tau, 4)


def _eval_split_summary(y: np.ndarray, p: np.ndarray, tau: float) -> dict[str, Any]:
    return compute_split_metrics(y, p, tau)


def _fit_calibrated_tree(
    F: np.ndarray, y: np.ndarray, tr: np.ndarray, tc: Mapping[str, Any],
    train_weights: np.ndarray,
) -> tuple[DecisionTreeClassifier, np.ndarray]:
    clf = DecisionTreeClassifier(
        max_depth=int(tc.get("max_depth", 4)),
        min_samples_leaf=int(tc.get("min_samples_leaf", 25)),
        random_state=42,
    )
    clf.fit(F[tr], y[tr], sample_weight=train_weights)
    p_map = _calibrated_leaf_map(clf, F[tr], y[tr])
    return clf, p_map[clf.apply(F)].astype(np.float32)


def _evaluate_policy_tree(
    pol: Mapping[str, Any], X: np.ndarray, y: np.ndarray, sp: np.ndarray,
    prompts: Mapping[str, np.ndarray], heads: Mapping[str, Mapping[str, Any]],
    memo: dict[str, np.ndarray], train_weights: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    soa = evaluate_policy_soa(pol, X, prompts, heads, memo=memo, dataset_tag="goemo_256d")
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([soa["columns"][f] for f in feats]).astype(np.float32)
    tr, va, te = sp == 0, sp == 1, sp == 2
    clf, p_all = _fit_calibrated_tree(F, y, tr, pol["decisions"]["tree"], train_weights)
    tau = _tune_f1_threshold(y[va], p_all[va])
    fit_ms = max(0.0, round((time.perf_counter() - t0) * 1000.0 - soa["eval_ms"], 3))
    metrics = {"train": _eval_split_summary(y[tr], p_all[tr], tau),
               "val": _eval_split_summary(y[va], p_all[va], tau),
               "test": _eval_split_summary(y[te], p_all[te], tau)}
    return {"soa": soa, "clf": clf, "feats": feats, "F": F, "p_all": p_all,
            "tau": tau, "fit_ms": fit_ms, "metrics": metrics}


def _attach_tree_and_modes(
    pol: dict[str, Any], ev: Mapping[str, Any], sp: np.ndarray, y: np.ndarray,
) -> dict[str, Any]:
    nxt = copy.deepcopy(pol)
    tr = sp == 0
    active = [
        {"name": f, "dimension": nxt["judgments"][f].get("dimension", f),
         "kind": nxt["judgments"][f].get("kind", "rubric")}
        for f in ev["feats"]
    ]
    nxt["decisions"]["tree"]["nodes"] = serialize_tree(ev["clf"], ev["F"][tr], y[tr], active)
    tau = ev["tau"]
    nxt["decisions"]["modes"]["balanced"]["threshold"] = tau
    nxt["decisions"]["modes"]["high_precision"]["threshold"] = round(min(0.85, tau + 0.18), 4)
    nxt["decisions"]["modes"]["high_recall"]["threshold"] = round(max(0.05, tau * 0.55), 4)
    return nxt


def _eval_modes_on_test(
    modes: Mapping[str, Mapping[str, Any]], p_te: np.ndarray, y_te: np.ndarray,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, spec in modes.items():
        res = apply_decision_mode(p_te, spec, y_te)
        out[name] = {k: v for k, v in res.items() if k not in ("decisions", "confidence", "accepted_mask")}
    return out


def _lint_policy_prompts(pol: Mapping[str, Any]) -> None:
    for nid, node in pol["judgments"].items():
        if node["kind"] == "positive_description":
            for txt in list(node["pos"]) + list(node["neg"]):
                chk = check_positive_choice_lint(txt)
                if not chk["ok"]:
                    raise ValueError(f"Lint violation on {nid}: {chk}")


def _benchmark_cold_vs_warm(
    pol: Mapping[str, Any], X: np.ndarray, prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]], warm_ev: Mapping[str, Any],
) -> dict[str, Any]:
    cold = evaluate_policy_soa(pol, X, prompts, heads, memo=None, dataset_tag="goemo_256d")
    warm_ms = max(float(warm_ev["soa"]["eval_ms"]), 0.01)
    return {
        "cold_soa_ms": cold["eval_ms"], "warm_soa_ms": warm_ev["soa"]["eval_ms"],
        "cache_hits": warm_ev["soa"]["hits"], "cache_misses": warm_ev["soa"]["misses"],
        "soa_speedup": round(float(cold["eval_ms"]) / warm_ms, 2),
        "tree_fit_ms": warm_ev["fit_ms"],
    }


def _run_one_iteration(
    it: int, cur_pol: dict[str, Any], cur_ev: dict[str, Any],
    tried_sigs: set[str], ctx: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t_iter = time.perf_counter()
    y, sp = ctx["y"], ctx["sp"]
    tr = sp == 0
    p_tr = cur_ev["p_all"][tr]
    pred_tr = (p_tr >= cur_ev["tau"]).astype(np.int64)
    ctx["streaks"], tr_w = update_hard_sample_weights(y[tr], p_tr, pred_tr, ctx["streaks"])
    cands = propose_candidates(cur_pol, tried_sigs, max_cands=4)
    if not cands:
        raise RuntimeError(f"Candidate pool exhausted at iteration {it}")
    best_c, best_ev = _pick_best_candidate(cands, tried_sigs, ctx, tr_w)
    cand_pol = _attach_tree_and_modes(best_c["policy"], best_ev, sp, y)
    cand_pol["parent_version"], cand_pol["version"] = cur_pol["version"], it
    accepted = _should_accept(cur_ev["metrics"]["val"], best_ev["metrics"]["val"])
    return _finalize_iteration(
        it, cur_pol, cur_ev, cand_pol, best_c, best_ev, accepted, tr_w, ctx, t_iter,
    )


def _pick_best_candidate(
    cands: Sequence[dict[str, Any]], tried_sigs: set[str],
    ctx: dict[str, Any], tr_w: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    best_c, best_ev, best_score = None, None, (1e9, -1.0)
    for c in cands:
        _lint_policy_prompts(c["policy"])
        ev = _evaluate_policy_tree(
            c["policy"], ctx["X"], ctx["y"], ctx["sp"],
            ctx["prompts"], ctx["heads"], ctx["memo"], tr_w,
        )
        key = (ev["metrics"]["val"]["log_loss"], -ev["metrics"]["val"]["roc_auc"])
        if key < best_score:
            best_c, best_ev, best_score = c, ev, key
    assert best_c is not None and best_ev is not None
    tried_sigs.add(best_c["sig"])
    return best_c, best_ev


def _should_accept(cur_va: Mapping[str, Any], cand_va: Mapping[str, Any]) -> bool:
    d_ll = float(cand_va["log_loss"]) - float(cur_va["log_loss"])
    d_auc = float(cand_va["roc_auc"]) - float(cur_va["roc_auc"])
    return (d_ll < -1e-5) or (d_ll <= 5e-4 and d_auc > 1e-4)


def _weight_stats(tr_w: np.ndarray) -> dict[str, float]:
    return {
        "max": round(float(np.max(tr_w)), 3),
        "p95": round(float(np.percentile(tr_w, 95)), 3),
        "pct_boosted": round(float(np.mean(tr_w > 1.05)) * 100.0, 2),
    }


def _finalize_iteration(
    it: int, cur_pol: dict[str, Any], cur_ev: dict[str, Any],
    cand_pol: dict[str, Any], best_c: Mapping[str, Any], best_ev: dict[str, Any],
    accepted: bool, tr_w: np.ndarray, ctx: dict[str, Any], t_iter: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    te = ctx["sp"] == 2
    y_te = ctx["y"][te]
    prev_p = (cur_ev["p_all"][te] >= cur_ev["tau"]).astype(np.int64)
    cand_p = (best_ev["p_all"][te] >= best_ev["tau"]).astype(np.int64)
    att_flips = compute_flips(y_te, prev_p, cand_p)
    next_pol = cand_pol if accepted else {**copy.deepcopy(cur_pol), "parent_version": cur_pol["version"], "version": it}
    next_ev = best_ev if accepted else cur_ev
    flips = att_flips if accepted else compute_flips(y_te, prev_p, prev_p)
    timing = _benchmark_cold_vs_warm(cand_pol, ctx["X"], ctx["prompts"], ctx["heads"], best_ev)
    timing["total_iter_ms"] = round((time.perf_counter() - t_iter) * 1000.0, 2)
    rec = _build_iter_record(
        it, cur_pol, next_pol, cand_pol, best_c, accepted, next_ev, best_ev,
        flips, att_flips, timing, tr_w, y_te, cand_p if accepted else prev_p, cand_p,
    )
    return next_pol, next_ev, rec


def _build_iter_record(
    it: int, cur_pol: Mapping[str, Any], next_pol: Mapping[str, Any],
    cand_pol: Mapping[str, Any], best_c: Mapping[str, Any], accepted: bool,
    next_ev: Mapping[str, Any], best_ev: Mapping[str, Any],
    flips: Mapping[str, Any], att_flips: Mapping[str, Any], timing: Mapping[str, Any],
    tr_w: np.ndarray, y_te: np.ndarray, act_pred: np.ndarray, cand_pred: np.ndarray,
) -> dict[str, Any]:
    p_te = next_ev["p_all"][-len(y_te):]
    return {
        "iteration": it, "accepted": accepted,
        "operation": {"op": best_c["op"], "target": best_c["target"], "sig": best_c["sig"]},
        "diff": diff_policies(cur_pol, next_pol),
        "attempted_diff": diff_policies(cur_pol, cand_pol) if not accepted else None,
        "n_judgments": len(next_pol["judgments"]), "metrics": next_ev["metrics"],
        "attempted_val": best_ev["metrics"]["val"], "flips_test": flips,
        "attempted_flips_test": att_flips, "timing": timing,
        "modes_test": _eval_modes_on_test(next_pol["decisions"]["modes"], p_te, y_te),
        "hard_weight_stats": _weight_stats(tr_w),
        "_p_te": p_te, "_pred_te": act_pred, "_cand_pred_te": cand_pred,
    }


def _summarize_persistent_examples(
    records: Sequence[dict[str, Any]], y_te: np.ndarray,
    te_texts: Sequence[str], l28_te: np.ndarray, label_names: Sequence[str],
) -> list[dict[str, Any]]:
    probs = np.stack([r["_p_te"] for r in records], axis=1)
    preds = np.stack([r["_pred_te"] for r in records], axis=1)
    cpreds = np.stack([r["_cand_pred_te"] for r in records], axis=1)
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    losses = -(y_te[:, None] * np.log(p_clip) + (1 - y_te[:, None]) * np.log(1.0 - p_clip))
    flips = np.sum(preds[:, 1:] != preds[:, :-1], axis=1)
    cand_flips = np.sum(cpreds[:, 1:] != preds[:, :-1], axis=1)
    always_wrong = np.all(preds != y_te[:, None], axis=1) & (flips == 0)
    mean_ll = np.mean(losses, axis=1)
    return _collect_top_unflippable(
        always_wrong, y_te, mean_ll, probs, flips, cand_flips, te_texts, l28_te, label_names,
    )


def _collect_top_unflippable(
    always_wrong: np.ndarray, y_te: np.ndarray, mean_ll: np.ndarray,
    probs: np.ndarray, flips: np.ndarray, cand_flips: np.ndarray,
    te_texts: Sequence[str], l28_te: np.ndarray, label_names: Sequence[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for kind, target_y in (("fp", 0), ("fn", 1)):
        idxs = np.flatnonzero(always_wrong & (y_te == target_y))
        order = idxs[np.argsort(-mean_ll[idxs])[:25]]
        for i in order:
            emos = [label_names[c] for c in np.flatnonzero(l28_te[i] > 0)]
            out.append({
                "test_idx": int(i), "kind": kind, "y_true": int(y_te[i]),
                "emotions": emos, "text": str(te_texts[i]),
                "mean_log_loss": round(float(mean_ll[i]), 4),
                "final_prob": round(float(probs[i, -1]), 4),
                "flip_count": int(flips[i]),
                "attempted_flips_across_50": int(cand_flips[i]),
            })
    return out


def _speed_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    cold = [r["timing"]["cold_soa_ms"] for r in records[1:]]
    warm = [r["timing"]["warm_soa_ms"] for r in records[1:]]
    tot = [r["timing"]["total_iter_ms"] for r in records[1:]]
    hits = sum(r["timing"]["cache_hits"] for r in records[1:])
    misses = sum(r["timing"]["cache_misses"] for r in records[1:])
    return {
        "n_iters": len(records) - 1,
        "mean_cold_soa_ms": round(float(np.mean(cold)), 3),
        "mean_warm_soa_ms": round(float(np.mean(warm)), 3),
        "median_soa_speedup": round(float(np.median([c / max(w, 0.01) for c, w in zip(cold, warm)])), 2),
        "mean_total_iter_ms": round(float(np.mean(tot)), 2),
        "total_cache_hits": int(hits), "total_cache_misses": int(misses),
        "cache_hit_rate": round(hits / max(hits + misses, 1), 4),
    }


def _bootstrap_v0(
    data: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]], memo: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    X, y, sp = data["X"], data["y"], data["splits"]
    pol0 = build_v0_policy()
    assert validate_policy(pol0)["ok"]
    _lint_policy_prompts(pol0)
    tr = sp == 0
    ev0 = _evaluate_policy_tree(pol0, X, y, sp, prompts, heads, memo, np.ones(int(np.sum(tr)), np.float32))
    return _attach_tree_and_modes(pol0, ev0, sp, y), ev0


def run_50_iter_apo(n_iters: int = 50) -> dict[str, Any]:
    """Execute full 50-iteration GoEmotions Anger first-principles Policy APO."""
    data = load_aligned_goemotions()
    X, y, sp, l28 = data["X"], data["y"], data["splits"], data["labels_28"]
    prompts = load_prompt_lookup(PROMPT_PATHS)
    heads = fit_train_contrastive_heads(X, y, l28, sp)
    memo: dict[str, np.ndarray] = {}
    pol0, ev0 = _bootstrap_v0(data, prompts, heads, memo)
    records = [_init_v0_record(pol0, ev0, X, prompts, heads, y[sp == 2])]
    ctx = {"X": X, "y": y, "sp": sp, "prompts": prompts, "heads": heads,
           "memo": memo, "streaks": np.zeros(int(np.sum(sp == 0)), dtype=np.int32)}
    cur_pol, cur_ev, tried = pol0, ev0, set()
    for it in range(1, n_iters + 1):
        cur_pol, cur_ev, rec = _run_one_iteration(it, cur_pol, cur_ev, tried, ctx)
        records.append(rec)
    return _assemble_replay_bundle(pol0, cur_pol, records, data)


def _init_v0_record(
    pol0: Mapping[str, Any], ev0: Mapping[str, Any], X: np.ndarray,
    prompts: Mapping[str, np.ndarray], heads: Mapping[str, Mapping[str, Any]],
    y_te: np.ndarray,
) -> dict[str, Any]:
    p_te = ev0["p_all"][-len(y_te):]
    pred_te = (p_te >= ev0["tau"]).astype(np.int64)
    return {
        "iteration": 0, "accepted": True,
        "operation": {"op": "init_draft", "target": "v0", "sig": "init_v0"},
        "diff": None, "attempted_diff": None, "n_judgments": len(pol0["judgments"]),
        "metrics": ev0["metrics"], "attempted_val": ev0["metrics"]["val"],
        "flips_test": compute_flips(y_te, pred_te, pred_te),
        "attempted_flips_test": compute_flips(y_te, pred_te, pred_te),
        "modes_test": _eval_modes_on_test(pol0["decisions"]["modes"], p_te, y_te),
        "timing": _benchmark_cold_vs_warm(pol0, X, prompts, heads, ev0),
        "hard_weight_stats": {"max": 1.0, "p95": 1.0, "pct_boosted": 0.0},
        "_p_te": p_te, "_pred_te": pred_te, "_cand_pred_te": pred_te,
    }


def _assemble_replay_bundle(
    pol0: Mapping[str, Any], pol_final: Mapping[str, Any],
    records: list[dict[str, Any]], data: Mapping[str, Any],
) -> dict[str, Any]:
    sp = data["splits"]
    te = sp == 2
    unflipped = _summarize_persistent_examples(
        records, data["y"][te], data["texts_test"], data["labels_28"][te], GOEMOTIONS_LABELS,
    )
    clean_recs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    meta = {
        "dataset": "goemotions_anger", "model_id": "embeddinggemma-2-256d-int8",
        "n_train": int(np.sum(sp == 0)), "n_val": int(np.sum(sp == 1)), "n_test": int(np.sum(te)),
        "n_iterations": len(records) - 1,
        "n_accepted": sum(1 for r in records[1:] if r["accepted"]),
    }
    return {"meta": meta, "speed_benchmark": _speed_summary(records),
            "v0_policy": pol0, "final_policy": pol_final,
            "iterations": clean_recs, "unflipped_examples": unflipped}


def main() -> None:
    bundle = run_50_iter_apo(n_iters=50)
    OUT_DIR_POLICIES.mkdir(parents=True, exist_ok=True)
    OUT_REPLAY.parent.mkdir(parents=True, exist_ok=True)
    (OUT_DIR_POLICIES / "goemotions_anger_v0.json").write_text(
        json.dumps(bundle["v0_policy"], indent=2), encoding="utf-8",
    )
    (OUT_DIR_POLICIES / "goemotions_anger_v50.json").write_text(
        json.dumps(bundle["final_policy"], indent=2), encoding="utf-8",
    )
    OUT_REPLAY.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    sp = bundle["speed_benchmark"]
    m0 = bundle["iterations"][0]["metrics"]["test"]
    mf = bundle["iterations"][-1]["metrics"]["test"]
    print(f"50-iter APO done: accepted={bundle['meta']['n_accepted']}/50")
    print(f"Test log_loss: {m0['log_loss']:.5f} -> {mf['log_loss']:.5f} | ROC-AUC: {m0['roc_auc']:.5f} -> {mf['roc_auc']:.5f} | F1: {m0['f1']:.4f} -> {mf['f1']:.4f}")
    print(f"SoA Speed: cold={sp['mean_cold_soa_ms']}ms vs warm={sp['mean_warm_soa_ms']}ms ({sp['median_soa_speedup']}x speedup, hit_rate={sp['cache_hit_rate']:.1%})")


if __name__ == "__main__":
    main()
