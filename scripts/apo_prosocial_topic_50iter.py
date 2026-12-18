"""50-iteration Prosocial/Topic/Swear-Intensifier & 10-Iter FN/FP Cluster APO.

Starts from the latest policy schema (`policies/goemotions_anger_v50.json`) and
evolves it over 50 iterations using:
- Main discussion topic prototypes & sub-questions
- Societally favored (e.g., condemning antisemitism/genocide/injustice) vs
  discouraged intent & nested prosocial-vs-antisocial rubrics
- Swear-word + following adjective amplitude & contextual polarity sub-questions
- Spherical K-Means FN/FP topic clustering & snapshotting every 10 iterations
  (0, 10, 20, 30, 40, 50), feeding train-only cluster-guided orthogonal heads
- Newton-damped stability-preserving shallow residual trees + SoA memoization.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from datasets import load_dataset

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from gemma_decision.policy import (
    diff_policies,
    evaluate_policy_soa,
    update_hard_sample_weights,
    validate_policy,
)
from scripts._apo_goemotions_helpers import (
    GOEMOTIONS_LABELS,
    compute_flips,
    compute_split_metrics,
)
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._error_cluster_snapshots import snapshot_fn_fp_clusters
from scripts._orth_residual_apo import (
    compute_stability_metrics,
    fit_orthogonal_residual_head,
    fit_stability_residual_step,
    orthogonal_residual_direction,
    orthonormal_basis,
    sample_orthogonality_and_res_corr,
)
from scripts._prosocial_apo_candidates import (
    build_semantic_audit_slices,
    fit_cluster_guided_heads,
    prepare_v0_from_latest,
    propose_prosocial_candidates,
)
from scripts._prosocial_topic_prompts import (
    TOPIC_PROTOTYPES,
    build_new_strategy_judgments,
    build_new_strategy_rubrics,
)
from scripts.apo_goemotions_audit import load_aligned_goemotions, load_prompt_lookup
from scripts.apo_policy_50iter import (
    _attach_tree_and_modes,
    _benchmark_cold_vs_warm,
    _eval_modes_on_test,
    _evaluate_policy_tree,
    _lint_policy_prompts,
    _speed_summary,
    _summarize_persistent_examples,
    _tune_f1_threshold,
    _weight_stats,
    fit_train_contrastive_heads,
)

DATA_BASE = _ROOT / "data/full_256d_int8"
DATA_ROOT = DATA_BASE / "goemotions"
DOMAIN_PROMPT_PATHS = (
    DATA_ROOT / "prosocial_topic_prompts_256d_int8.npz",
    DATA_ROOT / "prompt_embs_256d_int8.npz",
    DATA_ROOT / "loss_apo_prompts_256d_int8.npz",
)
ALL_PROMPT_PATHS = DOMAIN_PROMPT_PATHS + (
    DATA_BASE / "apo_v2_prompts_256d_int8.npz",
    DATA_BASE / "align_prompts_256d_int8.npz",
)
BASE_POLICY_PATH = _ROOT / "policies/goemotions_anger_v50.json"
OUT_POLICY = _ROOT / "policies/goemotions_anger_prosocial_v50.json"
OUT_RESULT = _ROOT / "results/goemotions_prosocial_topic_50iter.json"
WEBAPP_OUT = _ROOT / "webapp/public/data/goemotions_prosocial_topic_50iter.json"
SNAPSHOT_ITERS = frozenset({0, 10, 20, 30, 40, 50})


def load_goemotions_with_train_texts() -> dict[str, Any]:
    """Load 256d GoEmotions data + aligned train & test texts (zero leakage)."""
    data = load_aligned_goemotions()
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    tr_texts = [str(t) for t in ds["train"]["text"]]
    tr_mask = data["splits"] == 0
    assert len(tr_texts) == int(np.sum(tr_mask)), "Train text count mismatch"
    data["texts_train"] = tr_texts
    return data


def _policy_emb_basis(
    pol: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    vecs: list[np.ndarray] = []
    for nid, node in pol["judgments"].items():
        if node["kind"] == "contrastive_head" and nid in heads:
            vecs.append(np.asarray(heads[nid]["w"], dtype=np.float32))
        elif node["kind"] == "positive_description":
            vp = np.mean([prompts[t] for t in node["pos"] if t in prompts], axis=0)
            vn = np.mean([prompts[t] for t in node["neg"] if t in prompts], axis=0)
            vecs.append(normalize_l2((vp - vn)[None, :].astype(np.float32))[0])
    return orthonormal_basis(vecs)


def _strip_snap_centroids(snap: Mapping[str, Any]) -> dict[str, Any]:
    clean = copy.deepcopy(dict(snap))
    for k in ("fp_clusters", "fn_clusters"):
        clean[k] = [{fk: fv for fk, fv in c.items() if not fk.startswith("_")} for c in clean[k]]
    return clean


def _take_dual_cluster_snapshot(
    it: int, p_all: np.ndarray, tau: float, ctx: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    tr, te = ctx["sp"] == 0, ctx["sp"] == 2
    pred = (p_all >= tau).astype(np.int64)
    snap_tr = snapshot_fn_fp_clusters(
        it, "train", ctx["X"][tr], ctx["y"][tr], p_all[tr], pred[tr],
        ctx["texts_train"], ctx["l28"][tr], GOEMOTIONS_LABELS,
        ctx["topic_vecs"], max_k=5, keep_centroids=True,
    )
    snap_te = snapshot_fn_fp_clusters(
        it, "test", ctx["X"][te], ctx["y"][te], p_all[te], pred[te],
        ctx["texts_test"], ctx["l28"][te], GOEMOTIONS_LABELS,
        ctx["topic_vecs"], max_k=5, keep_centroids=False,
    )
    return snap_tr, {"iteration": it, "train": _strip_snap_centroids(snap_tr), "test": snap_te}


def _eval_candidate_step(
    cand: Mapping[str, Any], p_prev: np.ndarray, ctx: Mapping[str, Any],
    active_tr_cols: Sequence[np.ndarray],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pol = cand["policy"]
    _lint_policy_prompts(pol)
    soa = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([soa["columns"][f] for f in feats]).astype(np.float32)
    tr, va, te = ctx["sp"] == 0, ctx["sp"] == 1, ctx["sp"] == 2
    step = fit_stability_residual_step(F[tr], ctx["y"][tr], p_prev, F, tr, max_depth=3, min_leaf=35, eta=0.30)
    p_new = step["p_new"]
    tau = _tune_f1_threshold(ctx["y"][va], p_new[va])
    fit_ms = max(0.0, round((time.perf_counter() - t0) * 1000.0 - soa["eval_ms"], 3))
    orth, rcorr = sample_orthogonality_and_res_corr(soa["columns"][cand["target"]][tr], active_tr_cols, ctx["y"][tr] - p_prev[tr])
    metrics = {s: compute_split_metrics(ctx["y"][m], p_new[m], tau) for s, m in (("train", tr), ("val", va), ("test", te))}
    return {"soa": soa, "F": F, "feats": feats, "p_all": p_new, "tau": tau, "fit_ms": fit_ms,
            "metrics": metrics, "sample_orth": orth, "residual_corr": rcorr}


def _should_accept_prosocial(cur_va: Mapping[str, Any], cand_va: Mapping[str, Any]) -> bool:
    d_ll = float(cand_va["log_loss"]) - float(cur_va["log_loss"])
    d_auc = float(cand_va["roc_auc"]) - float(cur_va["roc_auc"])
    return (d_ll < -1e-5) or (d_ll <= 2e-4 and d_auc > 5e-5)


def _register_temp_heads(cands: Sequence[Mapping[str, Any]], heads: dict[str, dict[str, Any]]) -> None:
    for c in cands:
        if "cluster_head" in c:
            hid, hdict = c["cluster_head"]
            heads[hid] = hdict


def _maybe_add_orth_res_head(
    it: int, cur_pol: Mapping[str, Any], p_cur: np.ndarray,
    emb_basis: np.ndarray, ctx: dict[str, Any], tried: set[str],
) -> list[dict[str, Any]]:
    hid = f"ch_orth_res_r{it}"
    sig = f"add_orth_head:{hid}"
    if it % 5 != 0 or hid in cur_pol["judgments"] or sig in tried:
        return []
    tr = ctx["sp"] == 0
    head, orth = fit_orthogonal_residual_head(ctx["X"][tr], ctx["y"][tr], p_cur[tr], emb_basis)
    ctx["heads"][hid] = head
    nxt = copy.deepcopy(dict(cur_pol))
    nxt["judgments"][hid] = {
        "kind": "contrastive_head", "dimension": f"orth_residual_r{it}",
        "question": f"Orthogonal residual anger contrast at iter {it} (orth={orth:.3f})?",
        "pos_label": "anger", "neg_label": "residual_non_anger",
        "chunk_agg": {"op": "max", "params": {}},
    }
    nxt["decisions"]["features"].append(hid)
    return [{"op": "add_orth_residual_head", "target": hid, "sig": sig, "policy": nxt}]


def _pick_best_prosocial_cand(
    cands: Sequence[dict[str, Any]], p_cur: np.ndarray,
    active_tr_cols: Sequence[np.ndarray], ctx: dict[str, Any], tried: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    _register_temp_heads(cands, ctx["heads"])
    best_c, best_ev, best_key = None, None, (1e9, -1.0)
    for c in cands:
        ev = _eval_candidate_step(c, p_cur, ctx, active_tr_cols)
        key = (ev["metrics"]["val"]["log_loss"], -ev["metrics"]["val"]["roc_auc"])
        if key < best_key:
            best_c, best_ev, best_key = c, ev, key
    assert best_c is not None and best_ev is not None
    tried.add(best_c["sig"])
    if "pair" in best_c:
        ctx["used_pairs"].add(best_c["pair"])
    return best_c, best_ev


def _test_transition_stats(
    cur_ev: Mapping[str, Any], best_ev: Mapping[str, Any], accepted: bool, ctx: Mapping[str, Any],
) -> dict[str, Any]:
    te = ctx["sp"] == 2
    y_te, p_prev_te = ctx["y"][te], cur_ev["p_all"][te]
    prev_pred = (p_prev_te >= cur_ev["tau"]).astype(np.int64)
    cand_pred = (best_ev["p_all"][te] >= best_ev["tau"]).astype(np.int64)
    next_ev = best_ev if accepted else cur_ev
    act_pred = cand_pred if accepted else prev_pred
    p_act_te = next_ev["p_all"][te]
    return {
        "y_te": y_te, "p_act_te": p_act_te, "act_pred": act_pred, "cand_pred": cand_pred,
        "flips": compute_flips(y_te, prev_pred, act_pred),
        "att_flips": compute_flips(y_te, prev_pred, cand_pred),
        "stability": compute_stability_metrics(y_te, prev_pred, act_pred, p_prev_te, p_act_te),
    }


def _build_iter_record(
    it: int, cur_pol: Mapping[str, Any], next_pol: Mapping[str, Any],
    cand_pol: Mapping[str, Any], best_c: Mapping[str, Any], accepted: bool,
    cur_ev: Mapping[str, Any], best_ev: Mapping[str, Any],
    timing: Mapping[str, Any], tr_w: np.ndarray, ctx: Mapping[str, Any],
) -> dict[str, Any]:
    tr_s, next_ev = _test_transition_stats(cur_ev, best_ev, accepted, ctx), (best_ev if accepted else cur_ev)
    return {
        "iteration": it, "accepted": accepted,
        "operation": {"op": best_c["op"], "target": best_c["target"], "sig": best_c["sig"]},
        "diff": diff_policies(cur_pol, next_pol),
        "attempted_diff": diff_policies(cur_pol, cand_pol) if not accepted else None,
        "n_judgments": len(next_pol["judgments"]), "metrics": next_ev["metrics"],
        "attempted_val": best_ev["metrics"]["val"], "flips_test": tr_s["flips"],
        "attempted_flips_test": tr_s["att_flips"], "stability_test": tr_s["stability"],
        "sample_orth": best_ev["sample_orth"], "residual_corr": best_ev["residual_corr"],
        "timing": timing, "hard_weight_stats": _weight_stats(tr_w),
        "modes_test": _eval_modes_on_test(next_pol["decisions"]["modes"], tr_s["p_act_te"], tr_s["y_te"]),
        "_p_te": tr_s["p_act_te"], "_pred_te": tr_s["act_pred"], "_cand_pred_te": tr_s["cand_pred"],
    }


def _update_policy_modes(pol: dict[str, Any], tau: float, n_steps: int) -> dict[str, Any]:
    nxt = copy.deepcopy(pol)
    nxt["decisions"]["tree"]["n_residual_steps"] = n_steps
    nxt["decisions"]["modes"]["balanced"]["threshold"] = tau
    nxt["decisions"]["modes"]["high_precision"]["threshold"] = round(min(0.85, tau + 0.18), 4)
    nxt["decisions"]["modes"]["high_recall"]["threshold"] = round(max(0.05, tau * 0.55), 4)
    return nxt


def _build_iter_candidates(
    it: int, cur_pol: Mapping[str, Any], cur_ev: Mapping[str, Any],
    tried: set[str], cluster_specs: Sequence[dict[str, Any]], ctx: dict[str, Any],
) -> list[dict[str, Any]]:
    tr = ctx["sp"] == 0
    emb_basis = _policy_emb_basis(cur_pol, ctx["prompts"], ctx["heads"])
    d_perp, _ = orthogonal_residual_direction(ctx["X"][tr], ctx["y"][tr], cur_ev["p_all"][tr], emb_basis)
    base = propose_prosocial_candidates(
        cur_pol, it, tried, cluster_specs, d_perp, ctx["dom_keys"], ctx["dom_mat"], ctx["used_pairs"], max_cands=5,
    )
    return base + _maybe_add_orth_res_head(it, cur_pol, cur_ev["p_all"], emb_basis, ctx, tried)


def _run_one_iter(
    it: int, cur_pol: dict[str, Any], cur_ev: dict[str, Any], n_steps: int,
    tried: set[str], cluster_specs: Sequence[dict[str, Any]], ctx: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], int, dict[str, Any]]:
    t0, tr = time.perf_counter(), ctx["sp"] == 0
    pred_tr = (cur_ev["p_all"][tr] >= cur_ev["tau"]).astype(np.int64)
    ctx["streaks"], tr_w = update_hard_sample_weights(ctx["y"][tr], cur_ev["p_all"][tr], pred_tr, ctx["streaks"])
    cands = _build_iter_candidates(it, cur_pol, cur_ev, tried, cluster_specs, ctx)
    active_tr = [cur_ev["soa"]["columns"][f][tr] for f in cur_pol["decisions"]["features"]]
    best_c, best_ev = _pick_best_prosocial_cand(cands, cur_ev["p_all"], active_tr, ctx, tried)
    accepted = _should_accept_prosocial(cur_ev["metrics"]["val"], best_ev["metrics"]["val"])
    cand_pol = _update_policy_modes(best_c["policy"], best_ev["tau"], n_steps + 1)
    cand_pol["parent_version"], cand_pol["version"] = cur_pol["version"], it
    next_pol = cand_pol if accepted else {**copy.deepcopy(cur_pol), "parent_version": cur_pol["version"], "version": it}
    timing = _benchmark_cold_vs_warm(cand_pol, ctx["X"], ctx["prompts"], ctx["heads"], best_ev)
    timing["total_iter_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    rec = _build_iter_record(it, cur_pol, next_pol, cand_pol, best_c, accepted, cur_ev, best_ev, timing, tr_w, ctx)
    return next_pol, (best_ev if accepted else cur_ev), (n_steps + 1 if accepted else n_steps), rec


def _diagnostic_full_strategy_soa(
    pol_final: Mapping[str, Any], ctx: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Evaluate all strategy sub-questions & rubrics on locked test for semantic audit."""
    probe = copy.deepcopy(dict(pol_final))
    for jid, node in build_new_strategy_judgments() + build_new_strategy_rubrics():
        probe["judgments"].setdefault(jid, node)
    te = ctx["sp"] == 2
    soa = evaluate_policy_soa(probe, ctx["X"][te], ctx["prompts"], ctx["heads"], memo=None, dataset_tag="goemo_te_audit")
    return soa["columns"]


def _build_ctx_dict(
    data: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    dom_prompts: Mapping[str, np.ndarray],
    heads: dict[str, dict[str, Any]], memo: dict[str, np.ndarray],
) -> dict[str, Any]:
    dom_keys = sorted(k for k in dom_prompts.keys() if check_positive_choice_lint(k)["ok"])
    dom_mat = np.stack([dom_prompts[k] for k in dom_keys], axis=0).astype(np.float32)
    return {
        "X": data["X"], "y": data["y"], "sp": data["splits"], "l28": data["labels_28"],
        "texts_train": data["texts_train"], "texts_test": data["texts_test"],
        "prompts": prompts, "heads": heads, "memo": memo,
        "topic_vecs": {tid: prompts[txt] for tid, txt in TOPIC_PROTOTYPES.items()},
        "dom_keys": dom_keys, "dom_mat": dom_mat, "used_pairs": set(),
        "streaks": np.zeros(int(np.sum(data["splits"] == 0)), dtype=np.int32),
    }


def _init_context(data: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prompts = load_prompt_lookup(ALL_PROMPT_PATHS)
    dom_prompts = load_prompt_lookup(DOMAIN_PROMPT_PATHS)
    heads = fit_train_contrastive_heads(data["X"], data["y"], data["labels_28"], data["splits"])
    memo: dict[str, np.ndarray] = {}
    pol0 = prepare_v0_from_latest(json.loads(BASE_POLICY_PATH.read_text(encoding="utf-8")))
    assert validate_policy(pol0)["ok"]
    tr = data["splits"] == 0
    ev0 = _evaluate_policy_tree(pol0, data["X"], data["y"], data["splits"], prompts, heads, memo, np.ones(int(np.sum(tr)), np.float32))
    pol0 = _attach_tree_and_modes(pol0, ev0, data["splits"], data["y"])
    return pol0, ev0, _build_ctx_dict(data, prompts, dom_prompts, heads, memo)


def _init_v0_rec(pol0: Mapping[str, Any], ev0: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
    te = ctx["sp"] == 2
    y_te, p_te = ctx["y"][te], ev0["p_all"][te]
    pred_te = (p_te >= ev0["tau"]).astype(np.int64)
    return {
        "iteration": 0, "accepted": True,
        "operation": {"op": "init_from_v50", "target": "v0", "sig": "init_from_v50"},
        "diff": None, "attempted_diff": None, "n_judgments": len(pol0["judgments"]),
        "metrics": ev0["metrics"], "attempted_val": ev0["metrics"]["val"],
        "flips_test": compute_flips(y_te, pred_te, pred_te),
        "attempted_flips_test": compute_flips(y_te, pred_te, pred_te),
        "stability_test": compute_stability_metrics(y_te, pred_te, pred_te, p_te, p_te),
        "sample_orth": 1.0, "residual_corr": 0.0,
        "modes_test": _eval_modes_on_test(pol0["decisions"]["modes"], p_te, y_te),
        "timing": _benchmark_cold_vs_warm(pol0, ctx["X"], ctx["prompts"], ctx["heads"], ev0),
        "hard_weight_stats": {"max": 1.0, "p95": 1.0, "pct_boosted": 0.0},
        "_p_te": p_te, "_pred_te": pred_te, "_cand_pred_te": pred_te,
    }


def _snapshot_and_refresh_heads(
    it: int, n_iters: int, cur_pol: Mapping[str, Any], cur_ev: Mapping[str, Any],
    ctx: Mapping[str, Any], snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    snap_tr, snap_pub = _take_dual_cluster_snapshot(it, cur_ev["p_all"], cur_ev["tau"], ctx)
    snapshots.append(snap_pub)
    if it >= n_iters:
        return []
    tr = ctx["sp"] == 0
    basis = _policy_emb_basis(cur_pol, ctx["prompts"], ctx["heads"])
    return fit_cluster_guided_heads(it, snap_tr, ctx["X"][tr], ctx["y"][tr], basis)


def run_prosocial_50_iter_apo(n_iters: int = 50) -> dict[str, Any]:
    """Execute 50-iter Prosocial/Topic/Swear APO with 10-iter FN/FP cluster snapshots."""
    pol0, ev0, ctx = _init_context(load_goemotions_with_train_texts())
    cur_pol, cur_ev, n_steps, tried = pol0, ev0, 1, set()
    records, snapshots = [_init_v0_rec(pol0, ev0, ctx)], []
    cluster_specs = _snapshot_and_refresh_heads(0, n_iters, cur_pol, cur_ev, ctx, snapshots)
    for it in range(1, n_iters + 1):
        cur_pol, cur_ev, n_steps, rec = _run_one_iter(it, cur_pol, cur_ev, n_steps, tried, cluster_specs, ctx)
        records.append(rec)
        if it in SNAPSHOT_ITERS:
            cluster_specs = _snapshot_and_refresh_heads(it, n_iters, cur_pol, cur_ev, ctx, snapshots)
    return _assemble_prosocial_bundle(pol0, cur_pol, cur_ev, records, snapshots, ctx)


def _prosocial_meta(records: Sequence[Mapping[str, Any]], snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "dataset": "goemotions_anger", "strategy": "topic_prosocial_swear_cluster_apo",
        "base_policy": "policies/goemotions_anger_v50.json",
        "model_id": "embeddinggemma-2-256d-int8", "n_iterations": len(records) - 1,
        "n_accepted": sum(1 for r in records[1:] if r["accepted"]),
        "snapshot_iterations": [s["iteration"] for s in snapshots],
    }


def _assemble_prosocial_bundle(
    pol0: Mapping[str, Any], pol_final: Mapping[str, Any], final_ev: Mapping[str, Any],
    records: list[dict[str, Any]], snapshots: list[dict[str, Any]], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    te = ctx["sp"] == 2
    y_te, p_te = ctx["y"][te], final_ev["p_all"][te]
    unflipped = _summarize_persistent_examples(records, y_te, ctx["texts_test"], ctx["l28"][te], GOEMOTIONS_LABELS)
    slices = build_semantic_audit_slices(
        _diagnostic_full_strategy_soa(pol_final, ctx), y_te, p_te, ctx["texts_test"], ctx["l28"][te], GOEMOTIONS_LABELS,
    )
    strat_ids = [j for j, _ in build_new_strategy_judgments() + build_new_strategy_rubrics()]
    slices["accepted_strategy_dimensions"] = [j for j in strat_ids if j in pol_final["judgments"]]
    return {
        "meta": _prosocial_meta(records, snapshots), "speed_benchmark": _speed_summary(records),
        "v0_policy": pol0, "final_policy": pol_final,
        "iterations": [{k: v for k, v in r.items() if not k.startswith("_")} for r in records],
        "unflipped_examples": unflipped, "error_cluster_snapshots": snapshots,
        "semantic_audit_slices": slices,
    }


def main() -> None:
    bundle = run_prosocial_50_iter_apo(n_iters=50)
    for out_p in (OUT_POLICY, OUT_RESULT, WEBAPP_OUT):
        out_p.parent.mkdir(parents=True, exist_ok=True)
    OUT_POLICY.write_text(json.dumps(bundle["final_policy"], indent=2), encoding="utf-8")
    payload = json.dumps(bundle, indent=2)
    OUT_RESULT.write_text(payload, encoding="utf-8")
    WEBAPP_OUT.write_text(payload, encoding="utf-8")
    m0, mf = bundle["iterations"][0]["metrics"]["test"], bundle["iterations"][-1]["metrics"]["test"]
    sp = bundle["speed_benchmark"]
    print(f"Prosocial/Topic/Swear 50-iter APO done: accepted={bundle['meta']['n_accepted']}/50")
    print(f"Test log_loss: {m0['log_loss']:.5f} -> {mf['log_loss']:.5f} | ROC-AUC: {m0['roc_auc']:.5f} -> {mf['roc_auc']:.5f} | F1: {m0['f1']:.4f} -> {mf['f1']:.4f}")
    print(f"Snapshots: {bundle['meta']['snapshot_iterations']} | Accepted strategy dims: {bundle['semantic_audit_slices']['accepted_strategy_dimensions']}")
    print(f"SoA Speed: cold={sp['mean_cold_soa_ms']}ms vs warm={sp['mean_warm_soa_ms']}ms ({sp['median_soa_speedup']}x speedup, hit_rate={sp['cache_hit_rate']:.1%})")


if __name__ == "__main__":
    main()
