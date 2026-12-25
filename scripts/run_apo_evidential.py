"""Run Evidential (p_j, r_j, u_j) FP/FN Policy-Review APO across 3 datasets.

Exercises the merged evidential stack end-to-end:
- 3-way Subjective Logic (b_j, d_j, u_j) <-> (p_j, r_j, u_j) scoring using
  cached out-of-domain google/embeddinggemma-2 `irrel` anchors.
- Relevance-weighted rubric aggregators (`rel_mean`, `rel_noisy_or`) wired into
  SoA evaluation and APO mutations.
- Hash-verified train-only 20 FP + 20 FN review packets via Mistral Vibe.
- Malli-valid audit bundles written to `results/apo_evidential/`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import validate_policy
from scripts._apo_3ds_audit import (
    build_sample_explanations, compile_and_verify_cel,
    compute_node_2x2_diagnostics, run_loo_audit,
)
from scripts._apo_3ds_common import (
    _make_prompt_cand, compute_metrics, compute_stability,
    fit_newton_residual_step, load_cached_dataset, load_prompt_lookup,
    tune_f1_threshold,
)
from scripts._apo_3ds_evolve import (
    _prior_preserving_subset, is_better_ll_auc, newton_step_cfg, val_ll_auc,
)
from scripts._apo_3ds_prompts import get_prompt_bank
from scripts._apo_3ds_specs import DATASET_META, build_v0_bundle
from scripts._apo_evidential import (
    EVIDENTIAL_AGG_OPS, attach_evidential_to_policy,
    enrich_explanations_evidential, eval_evidential_columns,
    eval_evidential_newton_step, evidential_node_formula,
    irrel_anchors_for_dataset, summarize_evidential_stats,
)
from scripts._apo_human_review import (
    collect_human_fp_fn_packet, invoke_human_policy_reviewer,
)
from scripts._apo_vibe_judge import audit_policy_lint
from scripts.run_apo_10iter_vibe import (
    _apply_rubric_agg as _mutate_rubric_agg, _attach_to_rubric, _eval_modes_test,
)
from scripts.run_apo_3ds import _fit_stack_with_trees
from scripts.run_apo_human_review import (
    _apply_prune_node, _apply_rewire_rubric, _pack_iter_rec,
)

OUT_DIR = _ROOT / "results" / "apo_evidential"
POL_DIR = _ROOT / "policies"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
MAX_TREES = 6


def _apply_evid_temp_edit(pol: Mapping[str, Any], nid: str, temp: float) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][nid]
    nd["temperature"] = float(temp)
    nd["formula"] = evidential_node_formula(str(nd.get("modality", "mm")), float(temp))
    return nxt


def _attach_evid_prompt(
    pol: Mapping[str, Any], spec: Mapping[str, Any], it: int,
    tr: str, ds_id: str, q_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    cand = _make_prompt_cand(spec, 1.0, it)
    nd = cand["node"]
    nd["irrel"] = irrel_anchors_for_dataset(ds_id)
    nd["irrel_provenance"] = "cross_domain_cached_eg2"
    nd["source"] = "vibe_evidential_prompt"
    if q_override:
        nd["question"] = q_override
    temp = float(nd.get("temperature", 0.05))
    nd["formula"] = evidential_node_formula(str(nd.get("modality", "mm")), temp)
    return cand["id"], _attach_to_rubric(pol, cand["id"], nd, tr)


def _eval_evid_candidate(
    pol: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]], step_cfgs: Sequence[Mapping[str, Any]],
    ds: Mapping[str, Any], memo: dict[str, tuple[np.ndarray, np.ndarray]], prompt_embs: Mapping[str, np.ndarray],
    prev_p: np.ndarray | None = None, prev_tau: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cols, rels, uncs, stats = eval_evidential_columns(pol, ds, heads, memo, prompt_embs)
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    base, trees, p_all = _fit_stack_with_trees(F, ds, feats, step_cfgs)
    va, te = ds["va"], ds["te"]
    tau = tune_f1_threshold(ds["y"][va], p_all[va])
    pp, pt = (p_all[te] if prev_p is None else prev_p[te]), (tau if prev_tau is None else prev_tau)
    return {
        "cols": cols, "rels": rels, "uncs": uncs, "stats": stats, "base": base, "trees": trees,
        "p": p_all, "tau": tau, "stab": compute_stability(ds["y"][te], pp >= pt, p_all[te] >= tau, pp, p_all[te]),
        "m_va": compute_metrics(ds["y"][va], p_all[va], tau), "m_te": compute_metrics(ds["y"][te], p_all[te], tau),
        "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _fast_evid_val_score(
    cand_pol: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]],
    step_cfgs: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
    memo: dict[str, tuple[np.ndarray, np.ndarray]], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[float, float]:
    cols, _, _, _ = eval_evidential_columns(cand_pol, ds, heads, memo, prompt_embs)
    feats = list(cand_pol["decisions"]["features"])
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    tr_s, sw = _prior_preserving_subset(ds["tr"], ds["y"][ds["tr"]])
    clf = LogisticRegression(alpha=1.0, max_iter=100, random_state=42)
    clf.fit(F[tr_s], ds["y"][tr_s], sample_weight=sw)
    p_cur = clf.predict_proba(F)[:, 1].astype(np.float32)
    for sc in step_cfgs:
        p_cur = fit_newton_residual_step(
            F, ds["y"][tr_s], p_cur, tr_s, sc["max_depth"],
            sc["min_leaf"], sc["eta"], sc.get("reg_lambda", 15.0),
        )["p_new"]
    return val_ll_auc(ds["y"][ds["va"]], p_cur[ds["va"]])


def _primary_evid_prop(
    it: int, ref: Mapping[str, Any], pol: Mapping[str, Any],
    by_id: Mapping[str, Any], ds_id: str,
) -> tuple[str, str, dict[str, Any]] | None:
    act, tr, tn = ref["action"], ref["target_rubric"], ref["target_node"]
    if act == "add_prompt_question" and ref["prompt_pair_id"] in by_id:
        cid, cp = _attach_evid_prompt(pol, by_id[ref["prompt_pair_id"]], it, tr, ds_id, ref.get("refined_question"))
        return ("evid_add_prompt", cid, cp)
    if act == "tune_question_temperature" and pol["judgments"].get(tn, {}).get("kind") == "positive_description":
        return ("evid_tune_temp", f"{tn}@T={ref['temperature']}", _apply_evid_temp_edit(pol, tn, ref["temperature"]))
    if act == "rewire_rubric_children":
        rw = _apply_rewire_rubric(pol, tr, ref["child_to_add"], ref["child_to_remove"])
        return ("evid_rewire_rubric", tr, rw) if rw is not None else None
    if act == "refine_rubric_agg" and tr in pol["judgments"]:
        op = ref["agg_op"] if ref["agg_op"] in EVIDENTIAL_AGG_OPS else "rel_mean"
        return ("evid_refine_agg", f"{tr}->{op}", _mutate_rubric_agg(pol, tr, op))
    if act == "prune_misfiring_node":
        pr = _apply_prune_node(pol, tn)
        return ("evid_prune_node", tn, pr) if pr is not None else None
    return None


def _build_evid_proposals(
    it: int, ref: Mapping[str, Any], pol: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], ds_id: str,
) -> list[tuple[str, str, dict[str, Any]]]:
    p0 = _primary_evid_prop(it, ref, pol, {str(p["id"]): p for p in unused}, ds_id)
    props = [p0] if p0 is not None else []
    tr = ref["target_rubric"]
    if not props and unused:
        cid, cp = _attach_evid_prompt(pol, unused[0], it, tr, ds_id)
        props.append(("evid_add_prompt", cid, cp))
    if tr in pol["judgments"] and pol["judgments"][tr].get("kind") == "rubric":
        ev_op = ("rel_mean", "rel_noisy_or")[it % 2]
        props.append(("evid_switch_rel_agg", f"{tr}->{ev_op}", _mutate_rubric_agg(pol, tr, ev_op)))
    return props


def _maybe_evid_tree_step(
    it: int, pol: Mapping[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ds: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    if it % 2 != 0 or len(step_cfgs) >= MAX_TREES:
        return step_cfgs, ev_cur, False
    cfg = newton_step_cfg(len(step_cfgs), it)
    cfg["max_depth"] = min(int(cfg["max_depth"]), 3)
    ev_t = eval_evidential_newton_step(pol, ev_cur, ds, cfg)
    if is_better_ll_auc(ev_t["m_va"]["log_loss"], ev_t["m_va"]["roc_auc"], ev_cur["m_va"]):
        return [*step_cfgs, cfg], ev_t, True
    return step_cfgs, ev_cur, False


def _log_iter(ds_id: str, it: int, op: str, tgt: str, acc: bool, fb: bool, ev: Mapping[str, Any], n_trees: int) -> None:
    print(
        f"  [{ds_id}] iter {it:02d} | op={op} tgt={tgt} acc={acc} fb={fb} "
        f"| val_ll={ev['m_va']['log_loss']:.5f} test_auc={ev['m_te']['roc_auc']:.5f} "
        f"test_f1={ev['m_te']['f1']:.5f} trees={n_trees}", flush=True,
    )


def _step_evidential(
    it: int, pol: dict[str, Any], heads: dict[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    ds = ctx["ds"]
    unused = [p for p in ctx["prompt_pool"] if p["id"] not in pol["judgments"]]
    pkt = collect_human_fp_fn_packet(ds, pol, ev_cur["cols"], ev_cur["p"], ev_cur["tau"], ctx["k_each"])
    analysis = invoke_human_policy_reviewer(ds["dataset_id"], it, pol, pkt, unused, ctx["use_vibe"])
    props = _build_evid_proposals(it, analysis["vibe_diagnosis"]["proposed_refinement"], pol, unused, ds["dataset_id"])
    (ll, auc), op, tgt, cp = min(
        ((_fast_evid_val_score(c, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"]), o, t, c) for o, t, c in props),
        key=lambda x: x[0][0],
    )
    acc, prev_p, prev_tau, pol_prev = is_better_ll_auc(ll, auc, ev_cur["m_va"]), ev_cur["p"], ev_cur["tau"], pol
    if acc:
        pol, ev_cur = cp, _eval_evid_candidate(cp, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"], prev_p, prev_tau)
    step_cfgs, ev_cur, tree_acc = _maybe_evid_tree_step(it, pol, step_cfgs, ev_cur, ds)
    rec = _pack_iter_rec(it, op, tgt, acc or tree_acc, pol_prev, cp, ev_cur, prev_p, prev_tau, ds, analysis, tree_acc)
    _log_iter(ds["dataset_id"], it, op, tgt, acc or tree_acc, analysis["fallback_used"], ev_cur, len(step_cfgs))
    return pol, step_cfgs, ev_cur, rec


def _build_evid_meta(
    ds_id: str, ds: Mapping[str, Any], iters: Sequence[Mapping[str, Any]],
    max_diff: float, lint_n: int, n_iters: int, elapsed: float, evid_stats: Mapping[str, Any],
) -> dict[str, Any]:
    te = ds["te"]
    return {
        **DATASET_META[ds_id], "dataset_id": ds_id, "elapsed_sec": round(elapsed, 2),
        "title": f"{DATASET_META[ds_id]['title']} (Evidential p/r/u {n_iters}-iter)",
        "n_iters": int(n_iters), "n_total": len(ds["y"]),
        "n_train": len(ds["tr"]), "n_val": len(ds["va"]), "n_test": len(te),
        "n_pos_train": int(ds["y"][ds["tr"]].sum()), "n_pos_val": int(ds["y"][ds["va"]].sum()),
        "n_pos_test": int(ds["y"][te].sum()), "pos_rate_test": round(float(ds["y"][te].mean()), 4),
        "embedding_model": "google/embeddinggemma-2 (vt=140, 256d int8)",
        "modalities": ["img", "txt", "mm"], "replay_max_diff": max_diff,
        "lint_violations": lint_n, "reviewer_ready": bool(max_diff < 5e-5 and lint_n == 0),
        "n_accepted_iters": sum(1 for r in iters[1:] if r["accepted"]),
        "policy_mode": "evidential_pru_rel_agg",
        "irrel_provenance": "cross_domain_cached_eg2", "evidential_summary": evid_stats,
    }


def _write_evid_outputs(ds_id: str, bundle: Mapping[str, Any], pol: Mapping[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POL_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{ds_id}_audit_bundle.json").write_text(json.dumps(bundle, indent=2))
    (POL_DIR / f"{ds_id}_apo_evidential.json").write_text(json.dumps(pol, indent=2))


def _pack_evid_bundle(
    meta: Mapping[str, Any], v0_pol: dict[str, Any], pol: dict[str, Any],
    ev: dict[str, Any], cel_info: dict[str, Any], iters: list[dict[str, Any]],
    step_cfgs: list[dict[str, Any]], ds: Mapping[str, Any], explanations: list[dict[str, Any]],
    hits: int, misses: int,
) -> dict[str, Any]:
    return {
        "meta": meta, "v0_policy": v0_pol, "final_policy": pol, "base_model": ev["base"],
        "residual_trees": ev["trees"], "cel": cel_info, "modes_test": _eval_modes_test(pol, ev, ds),
        "iterations": iters, "cluster_snapshots": [], "orth_log": [],
        "cache_summary": {"hits": hits, "misses": misses, "hit_rate": round(hits / max(hits + misses, 1), 4)},
        "node_2x2": compute_node_2x2_diagnostics(pol, ev["cols"], ds),
        "loo_audit": run_loo_audit(pol, ev["cols"], step_cfgs, ds), "sample_explanations": explanations,
    }


def _finalize_evid_bundle(
    ds_id: str, ds: Mapping[str, Any], v0_pol: dict[str, Any], pol: dict[str, Any],
    step_cfgs: list[dict[str, Any]], ev: dict[str, Any], iters: list[dict[str, Any]],
    hits: int, misses: int, n_iters: int, elapsed: float,
) -> dict[str, Any]:
    assert validate_policy(pol)["ok"], f"Invalid policy for {ds_id}"
    lint_res = audit_policy_lint(pol)
    assert lint_res["ok"], f"Lint violations in {ds_id}: {lint_res['violations'][:3]}"
    cel_info = compile_and_verify_cel(pol, ev["cols"], ds)
    explanations, max_diff = build_sample_explanations(pol, ev["cols"], ds, ev["base"], ev["trees"], ev["tau"], 0.15, cel_info)
    enrich_explanations_evidential(explanations, pol, ev["cols"], ev["rels"], ds)
    evid_stats = summarize_evidential_stats(pol, ev["rels"], ds["te"])
    meta = _build_evid_meta(ds_id, ds, iters, max_diff, lint_res["n_violations"], n_iters, elapsed, evid_stats)
    bundle = _pack_evid_bundle(meta, v0_pol, pol, ev, cel_info, iters, step_cfgs, ds, explanations, hits, misses)
    _write_evid_outputs(ds_id, bundle, pol)
    return {
        "dataset_id": ds_id, "v0_test": iters[0]["metrics"]["test"], "final_test": iters[-1]["metrics"]["test"],
        "accepted": meta["n_accepted_iters"], "trees": len(ev["trees"]), "cel_diff": cel_info["verify_exact_diff"],
        "lint": lint_res["n_violations"], "elapsed_sec": meta["elapsed_sec"], "evidential_summary": evid_stats,
    }


def run_dataset(ds_id: str, n_iters: int = 15, use_vibe: bool = True, k_each: int = 20) -> dict[str, Any]:
    """Run Evidential (p_j, r_j, u_j) APO for one dataset."""
    t0, prompt_embs, ds = time.perf_counter(), load_prompt_lookup(), load_cached_dataset(ds_id)
    base_pol, heads = build_v0_bundle(ds)
    pol = attach_evidential_to_policy(base_pol, ds_id)
    v0_pol, memo, step_cfgs = copy.deepcopy(pol), {}, []
    ev_cur = _eval_evid_candidate(pol, heads, step_cfgs, ds, memo, prompt_embs)
    iters = [_pack_iter_rec(0, "init_v0_evid", pol["policy_id"], True, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)]
    ctx = {"ds": ds, "memo": memo, "prompt_embs": prompt_embs, "use_vibe": use_vibe,
           "k_each": k_each, "prompt_pool": list(get_prompt_bank(ds_id))}
    hits, misses = ev_cur["stats"]["hits"], ev_cur["stats"]["misses"]
    for it in range(1, n_iters + 1):
        pol, step_cfgs, ev_cur, rec = _step_evidential(it, pol, heads, step_cfgs, ev_cur, ctx)
        hits, misses = hits + rec["cache"]["hits"], misses + rec["cache"]["misses"]
        iters.append(rec)
    return _finalize_evid_bundle(ds_id, ds, v0_pol, pol, step_cfgs, ev_cur, iters, hits, misses, n_iters, time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Evidential (p/r/u) APO.")
    ap.add_argument("--n-iters", type=int, default=15)
    ap.add_argument("--k-each", type=int, default=20)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--no-vibe", action="store_true")
    args = ap.parse_args()
    rows = [run_dataset(d, n_iters=args.n_iters, use_vibe=not args.no_vibe, k_each=args.k_each) for d in args.datasets]
    for r in rows:
        print(
            f"[OK] {r['dataset_id']}: AUC {r['v0_test']['roc_auc']}->{r['final_test']['roc_auc']} "
            f"| F1 {r['v0_test']['f1']}->{r['final_test']['f1']} "
            f"| LL {r['v0_test']['log_loss']}->{r['final_test']['log_loss']} "
            f"| acc={r['accepted']}/{args.n_iters} | trees={r['trees']} "
            f"| CEL={r['cel_diff']} | lint={r['lint']} | t={r['elapsed_sec']}s"
        )


if __name__ == "__main__":
    main()
