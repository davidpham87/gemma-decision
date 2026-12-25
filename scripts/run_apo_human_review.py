"""Run Human-Understandable False-Prediction Policy-Review APO (zero opaque heads).

At each iteration `t = 1..N`:
1. Retrieves hash-verified train-only (`sp == 0`) False Positives and False
   Negatives via `RowKeyMap` + `retrieve_original_records` with the exact
   human-readable questions and +/- criteria that fired on them.
2. Invokes Mistral Vibe (`vibe -p`) to review the current human-readable policy,
   questions, and criteria against those false predictions and propose ONLY
   human-understandable edits (`add_prompt_question`, `tune_question_temperature`,
   `rewire_rubric_children`, `refine_rubric_agg`, `prune_misfiring_node`).
3. Evaluates shallow interpretable Newton residual decision trees over the
   human-readable rubric & question scores, validates strictly on `val` (`sp == 1`),
   verifies `CEL diff == 0`, `0` negation tokens, and writes Malli-valid bundles
   to `results/apo_human_review/<ds>_audit_bundle.json`.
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

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import diff_policies, validate_policy
from scripts._apo_3ds_audit import (
    build_sample_explanations, compile_and_verify_cel,
    compute_node_2x2_diagnostics, run_loo_audit,
)
from scripts._apo_3ds_common import (
    _make_prompt_cand, compute_flips, load_cached_dataset, load_prompt_lookup,
)
from scripts._apo_3ds_evolve import (
    eval_incremental_newton_step, fast_candidate_val_score,
    is_better_ll_auc, newton_step_cfg,
)
from scripts._apo_3ds_prompts import get_prompt_bank
from scripts._apo_3ds_specs import DATASET_META, build_v0_bundle
from scripts._apo_human_review import (
    VALID_AGG_OPS, collect_human_fp_fn_packet, invoke_human_policy_reviewer,
)
from scripts._apo_vibe_judge import audit_policy_lint
from scripts.run_apo_10iter_vibe import _apply_rubric_agg as _mutate_rubric_agg, _attach_to_rubric, _eval_modes_test
from scripts.run_apo_3ds import _eval_candidate, _init_v0_eval

OUT_DIR = _ROOT / "results" / "apo_human_review"
POL_DIR = _ROOT / "policies"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
MAX_TREES = 6


def _apply_temp_edit(pol: Mapping[str, Any], nid: str, temp: float) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][nid]
    mod = str(nd.get("modality", "mm"))
    nd["temperature"] = float(temp)
    nd["formula"] = f"softmax([mean(x_{mod} · v_pos), mean(x_{mod} · v_neg)] / {temp})[0]"
    return nxt


def _apply_rewire_rubric(pol: Mapping[str, Any], tr: str, add_c: str, rem_c: str) -> dict[str, Any] | None:
    if tr not in pol["judgments"] or pol["judgments"][tr].get("kind") != "rubric":
        return None
    nxt = copy.deepcopy(dict(pol))
    kids = list(nxt["judgments"][tr].get("children", []))
    if add_c and add_c in nxt["judgments"] and add_c != tr and add_c not in kids and nxt["judgments"][add_c].get("kind") != "rubric":
        kids.append(add_c)
    if rem_c and rem_c in kids and len(kids) > 2:
        kids.remove(rem_c)
    if kids == list(pol["judgments"][tr].get("children", [])):
        return None
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nxt["judgments"][tr]["children"] = kids
    return nxt


def _apply_prune_node(pol: Mapping[str, Any], nid: str) -> dict[str, Any] | None:
    nd = pol["judgments"].get(nid)
    if not nd or nd.get("kind") == "rubric" or len(pol["decisions"]["features"]) <= 8:
        return None
    if any(nid in v.get("children", []) and len(v.get("children", [])) <= 1 for v in pol["judgments"].values()):
        return None
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    del nxt["judgments"][nid]
    for v in nxt["judgments"].values():
        if v.get("kind") == "rubric" and nid in v.get("children", []):
            v["children"] = [c for c in v["children"] if c != nid]
    nxt["decisions"]["features"] = [f for f in nxt["decisions"]["features"] if f != nid]
    return nxt


def _primary_human_prop(
    it: int, ref: Mapping[str, Any], pol: Mapping[str, Any], by_id: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]] | None:
    act, tr, tn = ref["action"], ref["target_rubric"], ref["target_node"]
    if act == "add_prompt_question" and ref["prompt_pair_id"] in by_id:
        cand = _make_prompt_cand(by_id[ref["prompt_pair_id"]], 1.0, it)
        cand["node"]["question"], cand["node"]["source"] = ref["refined_question"], "vibe_human_review_prompt"
        return ("human_add_prompt", cand["id"], _attach_to_rubric(pol, cand["id"], cand["node"], tr))
    if act == "tune_question_temperature" and pol["judgments"].get(tn, {}).get("kind") == "positive_description":
        return ("human_tune_temp", f"{tn}@T={ref['temperature']}", _apply_temp_edit(pol, tn, ref["temperature"]))
    if act == "rewire_rubric_children":
        rw = _apply_rewire_rubric(pol, tr, ref["child_to_add"], ref["child_to_remove"])
        return ("human_rewire_rubric", tr, rw) if rw is not None else None
    if act == "refine_rubric_agg" and tr in pol["judgments"]:
        return ("human_refine_agg", f"{tr}->{ref['agg_op']}", _mutate_rubric_agg(pol, tr, ref["agg_op"]))
    if act == "prune_misfiring_node":
        pr = _apply_prune_node(pol, tn)
        return ("human_prune_node", tn, pr) if pr is not None else None
    return None


def _build_human_proposals(
    it: int, ref: Mapping[str, Any], pol: Mapping[str, Any], unused_prompts: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, dict[str, Any]]]:
    p0 = _primary_human_prop(it, ref, pol, {str(p["id"]): p for p in unused_prompts})
    if p0 is not None:
        return [p0]
    tr = ref["target_rubric"]
    if unused_prompts:
        cand = _make_prompt_cand(unused_prompts[0], 1.0, it)
        return [("human_add_prompt", cand["id"], _attach_to_rubric(pol, cand["id"], cand["node"], tr))]
    op = VALID_AGG_OPS[it % len(VALID_AGG_OPS)]
    return [("human_refine_agg", f"{tr}->{op}", _mutate_rubric_agg(pol, tr, op))]


def _pack_iter_rec(
    it: int, op: str, target: str, acc: bool, pol_prev: Mapping[str, Any], pol_new: Mapping[str, Any],
    ev: Mapping[str, Any], prev_p: np.ndarray, prev_tau: float, ds: Mapping[str, Any],
    analysis: Mapping[str, Any] | None = None, tree_acc: bool = False,
) -> dict[str, Any]:
    te = ds["te"]
    rec: dict[str, Any] = {
        "iteration": it, "op": op, "target": target, "accepted": acc, "tree_step_accepted": tree_acc,
        "version": int(pol_new["version"] if acc else pol_prev["version"]),
        "metrics": {"val": ev["m_va"], "test": ev["m_te"]}, "tau": ev["tau"],
        "flips_test": compute_flips(ds["y"][te], (prev_p[te] >= prev_tau), (ev["p"][te] >= ev["tau"])),
        "stability_test": ev["stab"], "cache": ev["stats"], "eval_ms": ev["eval_ms"],
        "diff": diff_policies(pol_prev, pol_new) if acc else None,
        "attempted_diff": None if acc else diff_policies(pol_prev, pol_new),
    }
    if analysis is not None:
        rec["fp_fn_analysis"] = analysis
    return rec


def _maybe_tree_step(
    it: int, pol: Mapping[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ds: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    if it % 2 != 0 or len(step_cfgs) >= MAX_TREES:
        return step_cfgs, ev_cur, False
    cfg = newton_step_cfg(len(step_cfgs), it)
    cfg["max_depth"] = min(int(cfg["max_depth"]), 3)
    ev_t = eval_incremental_newton_step(pol, ev_cur, ds, cfg)
    if is_better_ll_auc(ev_t["m_va"]["log_loss"], ev_t["m_va"]["roc_auc"], ev_cur["m_va"]):
        return [*step_cfgs, cfg], ev_t, True
    return step_cfgs, ev_cur, False


def _step_human_review(
    it: int, pol: dict[str, Any], heads: dict[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    ds, unused = ctx["ds"], [p for p in ctx["prompt_pool"] if p["id"] not in pol["judgments"]]
    pkt = collect_human_fp_fn_packet(ds, pol, ev_cur["cols"], ev_cur["p"], ev_cur["tau"], k_each=int(ctx.get("k_each", 20)))
    analysis = invoke_human_policy_reviewer(ds["dataset_id"], it, pol, pkt, unused, use_vibe=ctx["use_vibe"])
    props = _build_human_proposals(it, analysis["vibe_diagnosis"]["proposed_refinement"], pol, unused)
    (ll, auc, _, _), op, tgt, cp = min(
        ((fast_candidate_val_score(c, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"]), o, t, c) for o, t, c in props),
        key=lambda x: x[0][0],
    )
    acc, prev_p, prev_tau, pol_prev = is_better_ll_auc(ll, auc, ev_cur["m_va"]), ev_cur["p"], ev_cur["tau"], pol
    if acc:
        pol, ev_cur = cp, _eval_candidate(cp, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"], prev_p, prev_tau)
    step_cfgs, ev_cur, tree_acc = _maybe_tree_step(it, pol, step_cfgs, ev_cur, ds)
    rec = _pack_iter_rec(it, op, tgt, acc or tree_acc, pol_prev, cp, ev_cur, prev_p, prev_tau, ds, analysis, tree_acc)
    print(f"  [{ds['dataset_id']}] iter {it} | op={op} tgt={tgt} acc={acc or tree_acc} tree={tree_acc} fb={analysis['fallback_used']} "
          f"| val_ll={ev_cur['m_va']['log_loss']:.5f} test_auc={ev_cur['m_te']['roc_auc']:.5f} test_f1={ev_cur['m_te']['f1']:.5f} trees={len(step_cfgs)}", flush=True)
    return pol, step_cfgs, ev_cur, rec


def _build_meta(
    ds_id: str, ds: Mapping[str, Any], iters: Sequence[Mapping[str, Any]],
    max_diff: float, lint_n: int, n_iters: int, elapsed: float,
) -> dict[str, Any]:
    te = ds["te"]
    return {
        **DATASET_META[ds_id], "dataset_id": ds_id, "elapsed_sec": round(elapsed, 2), "n_iters": int(n_iters),
        "n_total": len(ds["y"]), "n_train": len(ds["tr"]), "n_val": len(ds["va"]), "n_test": len(te),
        "n_pos_train": int(ds["y"][ds["tr"]].sum()), "n_pos_val": int(ds["y"][ds["va"]].sum()),
        "n_pos_test": int(ds["y"][te].sum()), "pos_rate_test": round(float(ds["y"][te].mean()), 4),
        "embedding_model": "google/embeddinggemma-2 (vt=140, 256d int8)", "modalities": ["img", "txt", "mm"],
        "replay_max_diff": max_diff, "lint_violations": lint_n, "reviewer_ready": bool(max_diff < 5e-5 and lint_n == 0),
        "n_accepted_iters": sum(1 for r in iters[1:] if r["accepted"]),
        "policy_mode": "human_understandable_zero_blackbox_heads",
    }


def _write_human_bundle(ds_id: str, bundle: Mapping[str, Any], pol: Mapping[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POL_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{ds_id}_audit_bundle.json").write_text(json.dumps(bundle, indent=2))
    (POL_DIR / f"{ds_id}_apo_human_review.json").write_text(json.dumps(pol, indent=2))


def _finalize_bundle(
    ds_id: str, ds: Mapping[str, Any], v0_pol: dict[str, Any], pol: dict[str, Any],
    step_cfgs: list[dict[str, Any]], ev: dict[str, Any], iters: list[dict[str, Any]],
    hits: int, misses: int, n_iters: int, elapsed: float,
) -> dict[str, Any]:
    assert validate_policy(pol)["ok"], f"Invalid policy for {ds_id}"
    lint_res = audit_policy_lint(pol)
    assert lint_res["ok"], f"Lint violations in {ds_id}: {lint_res['violations'][:3]}"
    cel_info = compile_and_verify_cel(pol, ev["cols"], ds)
    explanations, max_diff = build_sample_explanations(pol, ev["cols"], ds, ev["base"], ev["trees"], ev["tau"], 0.15, cel_info)
    meta = _build_meta(ds_id, ds, iters, max_diff, lint_res["n_violations"], n_iters, elapsed)
    bundle = {
        "meta": meta, "v0_policy": v0_pol, "final_policy": pol, "base_model": ev["base"], "residual_trees": ev["trees"],
        "cel": cel_info, "modes_test": _eval_modes_test(pol, ev, ds), "iterations": iters, "cluster_snapshots": [], "orth_log": [],
        "cache_summary": {"hits": hits, "misses": misses, "hit_rate": round(hits / max(hits + misses, 1), 4)},
        "node_2x2": compute_node_2x2_diagnostics(pol, ev["cols"], ds), "loo_audit": run_loo_audit(pol, ev["cols"], step_cfgs, ds),
        "sample_explanations": explanations}
    _write_human_bundle(ds_id, bundle, pol)
    return {"dataset_id": ds_id, "v0_test": iters[0]["metrics"]["test"], "final_test": iters[-1]["metrics"]["test"], "accepted": meta["n_accepted_iters"],
            "trees": len(ev["trees"]), "cel_diff": cel_info["verify_exact_diff"], "lint": lint_res["n_violations"], "elapsed_sec": meta["elapsed_sec"]}


def run_dataset(ds_id: str, n_iters: int = 12, use_vibe: bool = True, k_each: int = 20) -> dict[str, Any]:
    """Run human-understandable FP/FN policy-review APO for one dataset."""
    t0, prompt_embs, ds = time.perf_counter(), load_prompt_lookup(), load_cached_dataset(ds_id)
    pol, heads = build_v0_bundle(ds)
    v0_pol, memo, step_cfgs = copy.deepcopy(pol), {}, []
    ev_cur = _init_v0_eval(pol, heads, ds, memo, prompt_embs)
    iters = [_pack_iter_rec(0, "init_v0", pol["policy_id"], True, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)]
    ctx = {"ds": ds, "memo": memo, "prompt_embs": prompt_embs, "use_vibe": use_vibe,
           "k_each": k_each, "prompt_pool": list(get_prompt_bank(ds_id))}
    hits, misses = ev_cur["stats"]["hits"], ev_cur["stats"]["misses"]
    for it in range(1, n_iters + 1):
        pol, step_cfgs, ev_cur, rec = _step_human_review(it, pol, heads, step_cfgs, ev_cur, ctx)
        hits, misses = hits + rec["cache"]["hits"], misses + rec["cache"]["misses"]
        iters.append(rec)
    return _finalize_bundle(ds_id, ds, v0_pol, pol, step_cfgs, ev_cur, iters, hits, misses, n_iters, time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run human-understandable FP/FN policy-review APO.")
    ap.add_argument("--n-iters", type=int, default=12)
    ap.add_argument("--k-each", type=int, default=20, help="Top-K train FPs and FNs per iteration (default: 20)")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--no-vibe", action="store_true")
    args = ap.parse_args()
    rows = [run_dataset(d, n_iters=args.n_iters, use_vibe=not args.no_vibe, k_each=args.k_each) for d in args.datasets]
    for r in rows:
        print(f"[OK] {r['dataset_id']}: AUC {r['v0_test']['roc_auc']}->{r['final_test']['roc_auc']} "
              f"| F1 {r['v0_test']['f1']}->{r['final_test']['f1']} | LL {r['v0_test']['log_loss']}->{r['final_test']['log_loss']} "
              f"| acc={r['accepted']}/{args.n_iters} | trees={r['trees']} | CEL={r['cel_diff']} | lint={r['lint']} | t={r['elapsed_sec']}s")


if __name__ == "__main__":
    main()
