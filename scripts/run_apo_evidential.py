"""Run Evidential (p_j, r_j, u_j) FP/FN Policy-Review APO with async Vibe & caching.

Supports:
- Layer 1 provider KV prefix caching (`--system-prompt-file` invariant per
  dataset + canonically sorted policy prefix; no `iter` inside prompt text).
- Layer 2 content-addressed local exact disk cache (0 ms hit, $0 cost).
- Double-buffered asynchronous Vibe review (`--async-vibe`, default True) that
  overlaps local SoA candidate screening & Newton trees with live Vibe calls.
- Fine-grained per-iteration speed & cache telemetry benchmarks.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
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
    fit_newton_residual_step, load_cached_dataset, tune_f1_threshold,
)
from scripts._apo_3ds_evolve import (
    _prior_preserving_subset, is_better_ll_auc, newton_step_cfg, val_ll_auc,
)
from scripts._apo_all10_data import ALL10_DATASETS, load_any_dataset
from scripts._apo_all10_specs import (
    ALL10_META, any_irrel_anchors, any_irrel_provenance, build_any_v0_bundle,
    get_any_prompt_bank, load_any_prompt_lookup,
)
from scripts._apo_evidential import (
    EVIDENTIAL_AGG_OPS, enrich_explanations_evidential, eval_evidential_columns,
    eval_evidential_newton_step, evidential_node_formula,
    summarize_evidential_stats, summarize_speed_benchmark,
)
from scripts._apo_human_review import (
    collect_human_fp_fn_packet, finalize_human_review_result,
    invoke_human_policy_reviewer, prepare_human_review_job,
)
from scripts._apo_vibe_cache import (
    AsyncVibeReviewer, DEFAULT_CACHE_DIR, empty_usage_telemetry,
    summarize_vibe_telemetry,
)
from scripts._apo_vibe_judge import audit_policy_lint
from scripts._apo_xgb_bench import run_dual_xgb_benchmarks
from scripts._reviewer_backend import (
    REVIEWER_PRESETS, load_reviewer_spec, reviewer_available,
    reviewer_meta_summary, run_reviewer_cmd,
)
from scripts.run_apo_10iter_vibe import (
    _apply_rubric_agg as _mutate_rubric_agg, _attach_to_rubric, _eval_modes_test,
)
from scripts.run_apo_3ds import _fit_stack_with_trees
from scripts.run_apo_human_review import (
    _apply_prune_node, _apply_rewire_rubric, _pack_iter_rec,
)

DEFAULT_OUT_DIR = _ROOT / "results" / "apo_evidential_50iter"
POL_DIR = _ROOT / "policies"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
MAX_TREES = 10


def _apply_evid_temp_edit(pol: Mapping[str, Any], nid: str, temp: float) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][nid]
    nd["temperature"] = float(temp)
    nd["formula"] = evidential_node_formula(str(nd.get("modality", "mm")), float(temp))
    return nxt


def _attach_evid_prompt(
    pol: Mapping[str, Any], spec: Mapping[str, Any], it: int,
    tr: str, ds_id: str, irrel_mode: str, q_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    cand = _make_prompt_cand(spec, 1.0, it)
    nd = cand["node"]
    nd["irrel"] = any_irrel_anchors(ds_id, irrel_mode)
    nd["irrel_provenance"] = any_irrel_provenance(ds_id, irrel_mode)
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
    by_id: Mapping[str, Any], ds_id: str, irrel_mode: str,
) -> tuple[str, str, dict[str, Any]] | None:
    act, tr, tn = ref["action"], ref["target_rubric"], ref["target_node"]
    if act == "add_prompt_question" and ref["prompt_pair_id"] in by_id:
        cid, cp = _attach_evid_prompt(pol, by_id[ref["prompt_pair_id"]], it, tr, ds_id, irrel_mode, ref.get("refined_question"))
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


def _local_explore_props(it: int, pol: Mapping[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    rubs = [k for k, v in pol["judgments"].items() if v.get("kind") == "rubric"]
    props: list[tuple[str, str, dict[str, Any]]] = []
    if rubs:
        tr = rubs[it % len(rubs)]
        op = EVIDENTIAL_AGG_OPS[it % len(EVIDENTIAL_AGG_OPS)]
        props.append(("local_rel_agg", f"{tr}->{op}", _mutate_rubric_agg(pol, tr, op)))
    return props


def _build_evid_proposals(
    it: int, ref: Mapping[str, Any] | None, pol: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], ds_id: str, irrel_mode: str,
) -> list[tuple[str, str, dict[str, Any]]]:
    if ref is None:
        return _local_explore_props(it, pol)
    p0 = _primary_evid_prop(it, ref, pol, {str(p["id"]): p for p in unused}, ds_id, irrel_mode)
    props = [p0] if p0 is not None else []
    tr = ref["target_rubric"]
    if not props and unused:
        cid, cp = _attach_evid_prompt(pol, unused[0], it, tr, ds_id, irrel_mode)
        props.append(("evid_add_prompt", cid, cp))
    if tr in pol["judgments"] and pol["judgments"][tr].get("kind") == "rubric":
        ev_op = ("rel_mean", "rel_noisy_or")[it % 2]
        props.append(("evid_switch_rel_agg", f"{tr}->{ev_op}", _mutate_rubric_agg(pol, tr, ev_op)))
    return props


def _maybe_evid_tree_step(
    it: int, pol: Mapping[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ds: Mapping[str, Any], tree_every: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    if it % max(1, tree_every) != 0 or len(step_cfgs) >= MAX_TREES:
        return step_cfgs, ev_cur, False
    cfg = newton_step_cfg(len(step_cfgs), it)
    cfg["max_depth"] = min(int(cfg["max_depth"]), 3)
    ev_t = eval_evidential_newton_step(pol, ev_cur, ds, cfg)
    if is_better_ll_auc(ev_t["m_va"]["log_loss"], ev_t["m_va"]["roc_auc"], ev_cur["m_va"]):
        return [*step_cfgs, cfg], ev_t, True
    return step_cfgs, ev_cur, False


def _screen_props(
    props: Sequence[tuple[str, str, dict[str, Any]]], heads: Mapping[str, Any],
    step_cfgs: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
) -> tuple[tuple[float, float], str, str, dict[str, Any], float]:
    t0 = time.perf_counter()
    best = min(
        ((_fast_evid_val_score(c, heads, step_cfgs, ctx["ds"], ctx["memo"], ctx["prompt_embs"]), o, t, c) for o, t, c in props),
        key=lambda x: x[0][0],
    )
    return (*best, round((time.perf_counter() - t0) * 1000.0, 2))


def _submit_async_review(
    reviewer: AsyncVibeReviewer, job: Mapping[str, Any], ctx: Mapping[str, Any],
) -> dict[str, Any] | None:
    spec = ctx["reviewer_spec"]
    ok, reason = reviewer_available(spec) if ctx["use_vibe"] else (False, "reviewer_disabled")
    if not ok:
        return finalize_human_review_result(job, None, reason, empty_usage_telemetry(), "disabled", False, False, 0.0)
    status, immediate = reviewer.submit(
        job["cache_key"], {"job": job},
        lambda: run_reviewer_cmd(spec, job["sys_prompt"], job["user_prompt"], ctx["vibe_timeout"], ctx["cache_dir"]),
        max_pending=1,
    )
    if status == "hit" and immediate is not None:
        return finalize_human_review_result(job, immediate["raw"], immediate["reason"], immediate["usage"], immediate["cache_source"], immediate["local_cache_hit"], False, 0.0)
    return None


def _harvest_review(reviewer: AsyncVibeReviewer, job: Mapping[str, Any], ctx: Mapping[str, Any], wait_last: bool) -> tuple[dict[str, Any] | None, float]:
    t0 = time.perf_counter()
    if ctx["async_vibe"]:
        ready = reviewer.collect_ready()
        if ready:
            item = ready[0]
            return finalize_human_review_result(item["meta"]["job"], item["raw"], item["reason"], item["usage"], item["cache_source"], item["local_cache_hit"], item["dedup_hit"], item["elapsed_ms"] / 1000.0), round((time.perf_counter() - t0) * 1000.0, 2)
        if wait_last and reviewer.pending_count() > 0:
            item = reviewer.wait_one(timeout=ctx["vibe_timeout"] + 25)
            if item:
                return finalize_human_review_result(item["meta"]["job"], item["raw"], item["reason"], item["usage"], item["cache_source"], item["local_cache_hit"], item["dedup_hit"], item["elapsed_ms"] / 1000.0), round((time.perf_counter() - t0) * 1000.0, 2)
        return None, 0.0
    res = invoke_human_policy_reviewer(job["ds_id"], job["it"], job["pol_snapshot"], job["packet"], ctx["unused_cur"], ctx["use_vibe"], ctx["vibe_timeout"], ctx["prompt_pool"], ctx["cache_dir"], ctx["reviewer_spec"])
    return res, round((time.perf_counter() - t0) * 1000.0, 2)


def count_vibe_reviews(iters: Sequence[Mapping[str, Any]]) -> int:
    """Count distinct completed non-fallback Vibe reviews by cache_key."""
    keys: set[str] = set()
    for rec in iters[1:]:
        an = rec.get("fp_fn_analysis") or {}
        rows = an.get("round_reviews") or [an.get("vibe_telemetry") or {}]
        for tel in rows:
            if isinstance(tel, Mapping) and tel.get("cache_source") in ("live_vibe", "local_exact") and tel.get("cache_key"):
                keys.add(str(tel["cache_key"]))
    return len(keys)


def should_continue_evid(
    it: int, n_iters: int, use_vibe: bool, vibe_done: int,
    min_vibe_reviews: int, max_iters: int,
) -> bool:
    """Return True until both n_iters and min_vibe_reviews gates are satisfied."""
    if it <= n_iters:
        return True
    return bool(use_vibe and vibe_done < min_vibe_reviews and it <= max_iters)


def _log_iter(ds_id: str, it: int, op: str, tgt: str, acc: bool, analysis: Mapping[str, Any] | None, ev: Mapping[str, Any], tm: Mapping[str, float], n_trees: int) -> None:
    tel = (analysis or {}).get("vibe_telemetry") or {}
    src = tel.get("cache_source", "in_flight")
    kv = f"{tel.get('cached_input_tokens', 0)}/{tel.get('input_tokens', 0)}"
    print(f"  [{ds_id}] it={it:02d} op={op} tgt={tgt} acc={acc} src={src} kv={kv} | ll={ev['m_va']['log_loss']:.5f} auc={ev['m_te']['roc_auc']:.5f} f1={ev['m_te']['f1']:.5f} t={n_trees} | ms(pkt={tm['packet_ms']:.0f} wait={tm['vibe_ms']:.0f} scr={tm['screen_ms']:.0f} tot={tm['total_ms']:.0f})", flush=True)


def _apply_screen_and_tree(
    it: int, pol: dict[str, Any], heads: dict[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], props: Sequence[tuple[str, str, dict[str, Any]]], ctx: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], str, str, bool, bool, dict[str, Any], float, float, float]:
    (ll, auc), op, tgt, cp, scr_ms = _screen_props(props, heads, step_cfgs, ctx)
    acc = is_better_ll_auc(ll, auc, ev_cur["m_va"])
    t2 = time.perf_counter()
    if acc:
        pol, ev_cur = cp, _eval_evid_candidate(cp, heads, step_cfgs, ctx["ds"], ctx["memo"], ctx["prompt_embs"], ev_cur["p"], ev_cur["tau"])
    eval_ms, t3 = (round((time.perf_counter() - t2) * 1000.0, 2) if acc else 0.0), time.perf_counter()
    step_cfgs, ev_cur, tree_acc = _maybe_evid_tree_step(it, pol, step_cfgs, ev_cur, ctx["ds"], int(ctx.get("tree_every", 4)))
    return pol, step_cfgs, ev_cur, op, tgt, acc, tree_acc, cp, scr_ms, eval_ms, round((time.perf_counter() - t3) * 1000.0, 2)


def _record_rejection(ctx: dict[str, Any], analysis: Any, accepted: bool, op: str, tgt: str) -> None:
    if analysis is not None and not accepted:
        ctx["n_rejected"] = int(ctx.get("n_rejected", 0)) + 1
        ctx["rejected_notes"] = [*ctx["rejected_notes"], f"#{ctx['n_rejected']} {op}:{tgt}"][-12:]


def _maybe_prepare_and_submit(
    it: int, pol: Mapping[str, Any], ev_cur: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any], reviewer: AsyncVibeReviewer,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float]:
    if ctx["async_vibe"] and reviewer.pending_count() >= 1:
        return None, None, 0.0
    t0, ds = time.perf_counter(), ctx["ds"]
    pkt = collect_human_fp_fn_packet(ds, pol, ev_cur["cols"], ev_cur["p"], ev_cur["tau"], ctx["k_each"])
    pkt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    job = prepare_human_review_job(ds["dataset_id"], it, pol, pkt, unused, ctx["prompt_pool"], reviewer_spec=ctx["reviewer_spec"], rejected_notes=ctx["rejected_notes"])
    analysis = _submit_async_review(reviewer, job, ctx) if ctx["async_vibe"] else None
    return job, analysis, pkt_ms


def _step_evidential(
    it: int, pol: dict[str, Any], heads: dict[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any], reviewer: AsyncVibeReviewer, wait_last: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    t_all, ds, pol_prev, prev_p, prev_tau = time.perf_counter(), ctx["ds"], pol, ev_cur["p"], ev_cur["tau"]
    unused = [p for p in ctx["prompt_pool"] if p["id"] not in pol["judgments"]]
    ctx["unused_cur"] = unused
    job, analysis, pkt_ms = _maybe_prepare_and_submit(it, pol, ev_cur, unused, ctx, reviewer)
    analysis, vibe_ms = _harvest_review(reviewer, job or {}, ctx, wait_last) if analysis is None else (analysis, 0.0)
    props = _build_evid_proposals(it, analysis["vibe_diagnosis"]["proposed_refinement"] if analysis else None, pol, unused, ds["dataset_id"], ctx["irrel_mode"])
    pol, step_cfgs, ev_cur, op, tgt, acc, tree_acc, cp, scr_ms, eval_ms, tree_ms = _apply_screen_and_tree(it, pol, heads, step_cfgs, ev_cur, props, ctx)
    _record_rejection(ctx, analysis, acc or tree_acc, op, tgt)
    tm = {"packet_ms": pkt_ms, "vibe_ms": vibe_ms, "screen_ms": scr_ms, "eval_ms": eval_ms, "tree_ms": tree_ms, "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2)}
    rec = {**_pack_iter_rec(it, op, tgt, acc or tree_acc, pol_prev, cp, ev_cur, prev_p, prev_tau, ds, analysis, tree_acc), "iter_timing_ms": tm}
    _log_iter(ds["dataset_id"], it, op, tgt, acc or tree_acc, analysis, ev_cur, tm, len(step_cfgs))
    return pol, step_cfgs, ev_cur, rec


def _save_ckpt(out_dir: Path, ds_id: str, v0_pol: dict[str, Any], pol: dict[str, Any], step_cfgs: list[dict[str, Any]], iters: list[dict[str, Any]], hits: int, misses: int, elapsed: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {"v0_policy": v0_pol, "pol": pol, "step_cfgs": step_cfgs, "iters": iters, "hits": hits, "misses": misses, "elapsed": round(elapsed, 2)}
    (out_dir / f"{ds_id}_ckpt.json").write_text(json.dumps(ckpt))


def _load_or_init(out_dir: Path, ds_id: str, ds: Mapping[str, Any], v0_default: dict[str, Any], heads: Mapping[str, Any], memo: dict[str, Any], prompt_embs: Mapping[str, np.ndarray], resume: bool) -> tuple[Any, ...]:
    ckpt_p = out_dir / f"{ds_id}_ckpt.json"
    if resume and ckpt_p.exists():
        ck = json.loads(ckpt_p.read_text())
        ev_cur = _eval_evid_candidate(ck["pol"], heads, ck["step_cfgs"], ds, memo, prompt_embs)
        return ck["v0_policy"], ck["pol"], ck["step_cfgs"], ev_cur, ck["iters"], int(ck["hits"]), int(ck["misses"]), float(ck["elapsed"])
    pol = copy.deepcopy(v0_default)
    ev_cur = _eval_evid_candidate(pol, heads, [], ds, memo, prompt_embs)
    iters = [_pack_iter_rec(0, "init_v0_evid", pol["policy_id"], True, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)]
    return copy.deepcopy(pol), pol, [], ev_cur, iters, ev_cur["stats"]["hits"], ev_cur["stats"]["misses"], 0.0


def _obs_verify_stats(iters: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    total, verified = 0, 0
    for rec in iters[1:]:
        an = rec.get("fp_fn_analysis") or {}
        for s in (*(an.get("fp_samples") or ()), *(an.get("fn_samples") or ())):
            total += 1
            verified += int(bool(s.get("hash_verified")))
    return {"reviewed_obs_total": total, "reviewed_obs_hash_verified": verified}


def _build_evid_meta(ds_id: str, ds: Mapping[str, Any], iters: Sequence[Mapping[str, Any]], max_diff: float, lint_n: int, n_iters: int, elapsed: float, evid_stats: Mapping[str, Any], irrel_mode: str, async_vibe: bool, reviewer_spec: Mapping[str, Any] | None = None, min_vibe_reviews: int = 0) -> dict[str, Any]:
    te, tag, dmeta = ds["te"], ("in-domain" if irrel_mode == "in_domain" else "cross-domain"), ALL10_META[ds_id]
    return {
        **dmeta, "dataset_id": ds_id, "elapsed_sec": round(elapsed, 2),
        "title": f"{dmeta['title']} (Evidential {tag} {n_iters}-iter)",
        "n_iters": int(len(iters) - 1), "target_iters": int(n_iters), "min_vibe_reviews": int(min_vibe_reviews),
        "vibe_reviews_completed": count_vibe_reviews(iters), "obs_verification": _obs_verify_stats(iters),
        "n_total": len(ds["y"]), "n_train": len(ds["tr"]), "n_val": len(ds["va"]), "n_test": len(te),
        "n_pos_train": int(ds["y"][ds["tr"]].sum()), "n_pos_val": int(ds["y"][ds["va"]].sum()), "n_pos_test": int(ds["y"][te].sum()),
        "pos_rate_test": round(float(ds["y"][te].mean()), 4), "embedding_model": "google/embeddinggemma-2 (256d int8)",
        "modalities": sorted(ds["modalities"].keys()), "replay_max_diff": max_diff, "lint_violations": lint_n,
        "reviewer_ready": bool(max_diff < 5e-5 and lint_n == 0), "n_accepted_iters": sum(1 for r in iters[1:] if r["accepted"]),
        "policy_mode": f"evidential_pru_{irrel_mode}", "irrel_provenance": any_irrel_provenance(ds_id, irrel_mode),
        "async_vibe": bool(async_vibe), "evidential_summary": evid_stats,
        "reviewer": reviewer_meta_summary(reviewer_spec or load_reviewer_spec()),
        "speed_benchmark": summarize_speed_benchmark(iters), "vibe_cache_summary": summarize_vibe_telemetry(iters),
    }


def _pack_evid_bundle(meta: Mapping[str, Any], v0_pol: dict[str, Any], pol: dict[str, Any], ev: dict[str, Any], cel_info: dict[str, Any], iters: list[dict[str, Any]], step_cfgs: list[dict[str, Any]], ds: Mapping[str, Any], explanations: list[dict[str, Any]], hits: int, misses: int, xgb_bench: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "meta": meta, "v0_policy": v0_pol, "final_policy": pol, "base_model": ev["base"], "residual_trees": ev["trees"],
        "cel": cel_info, "modes_test": _eval_modes_test(pol, ev, ds), "xgb_benchmarks": dict(xgb_bench),
        "iterations": iters, "cluster_snapshots": [], "orth_log": [],
        "cache_summary": {"hits": hits, "misses": misses, "hit_rate": round(hits / max(hits + misses, 1), 4)},
        "node_2x2": compute_node_2x2_diagnostics(pol, ev["cols"], ds), "loo_audit": run_loo_audit(pol, ev["cols"], step_cfgs, ds),
        "sample_explanations": explanations,
    }


def _finalize_evid_bundle(out_dir: Path, ds_id: str, ds: Mapping[str, Any], v0_pol: dict[str, Any], pol: dict[str, Any], step_cfgs: list[dict[str, Any]], ev: dict[str, Any], iters: list[dict[str, Any]], hits: int, misses: int, n_iters: int, elapsed: float, irrel_mode: str, async_vibe: bool, reviewer_spec: Mapping[str, Any] | None = None, min_vibe_reviews: int = 0) -> dict[str, Any]:
    assert validate_policy(pol)["ok"], f"Invalid policy for {ds_id}"
    lint_res = audit_policy_lint(pol)
    assert lint_res["ok"], f"Lint violations in {ds_id}: {lint_res['violations'][:3]}"
    cel_info = compile_and_verify_cel(pol, ev["cols"], ds)
    explanations, max_diff = build_sample_explanations(pol, ev["cols"], ds, ev["base"], ev["trees"], ev["tau"], 0.15, cel_info)
    enrich_explanations_evidential(explanations, pol, ev["cols"], ev["rels"], ds)
    xgb_bench = run_dual_xgb_benchmarks(pol, ev["cols"], ev["rels"], ds)
    meta = _build_evid_meta(ds_id, ds, iters, max_diff, lint_res["n_violations"], n_iters, elapsed, summarize_evidential_stats(pol, ev["rels"], ds["te"]), irrel_mode, async_vibe, reviewer_spec, min_vibe_reviews)
    out_dir.mkdir(parents=True, exist_ok=True)
    POL_DIR.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{ds_id}_audit_bundle.json").write_text(json.dumps(_pack_evid_bundle(meta, v0_pol, pol, ev, cel_info, iters, step_cfgs, ds, explanations, hits, misses, xgb_bench), indent=2))
    (POL_DIR / f"{ds_id}_apo_evidential_{irrel_mode}_{n_iters}.json").write_text(json.dumps(pol, indent=2))
    return {"dataset_id": ds_id, "v0_test": iters[0]["metrics"]["test"], "final_test": iters[-1]["metrics"]["test"], "xgb_benchmarks": xgb_bench, "accepted": meta["n_accepted_iters"], "trees": len(ev["trees"]), "cel_diff": cel_info["verify_exact_diff"], "lint": lint_res["n_violations"], "elapsed_sec": meta["elapsed_sec"], "vibe_reviews_completed": meta["vibe_reviews_completed"], "speed_benchmark": meta["speed_benchmark"], "vibe_cache_summary": meta["vibe_cache_summary"]}


def _run_loop(
    out_dir: Path, ds_id: str, v0_pol: dict[str, Any], pol: dict[str, Any], heads: dict[str, Any],
    step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any], iters: list[dict[str, Any]],
    hits: int, misses: int, prev_el: float, t0: float, ctx: dict[str, Any],
    n_iters: int, eff_min: int, max_iters: int, chunk_iters: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], int, int, int]:
    from scripts._apo_vibe_rounds import step_vibe_round
    it, chunk_end = len(iters), ((len(iters) + chunk_iters - 1) if chunk_iters > 0 else max_iters)
    hooks = {"build_props": _build_evid_proposals, "apply_screen": _apply_screen_and_tree, "pack_rec": _pack_iter_rec}
    with AsyncVibeReviewer(cache_dir=ctx["cache_dir"], max_workers=1) as reviewer:
        while it <= chunk_end and should_continue_evid(it, n_iters, ctx["use_vibe"], count_vibe_reviews(iters), eff_min, max_iters):
            if int(ctx.get("reviews_per_round", 1)) > 1:
                pol, step_cfgs, ev_cur, rec = step_vibe_round(it, pol, heads, step_cfgs, ev_cur, ctx, hooks)
            else:
                pol, step_cfgs, ev_cur, rec = _step_evidential(it, pol, heads, step_cfgs, ev_cur, ctx, reviewer, wait_last=(it > n_iters) or (chunk_iters > 0 and it == chunk_end))
            hits, misses, it = hits + rec["cache"]["hits"], misses + rec["cache"]["misses"], it + 1
            iters.append(rec)
            _save_ckpt(out_dir, ds_id, v0_pol, pol, step_cfgs, iters, hits, misses, prev_el + (time.perf_counter() - t0))
    return pol, step_cfgs, ev_cur, hits, misses, it


def run_dataset(ds_id: str, n_iters: int, use_vibe: bool, k_each: int, irrel_mode: str, out_dir: Path, resume: bool, chunk_iters: int, vibe_timeout: int, async_vibe: bool = True, cache_dir: Path = DEFAULT_CACHE_DIR, reviewer_spec: Mapping[str, Any] | None = None, min_vibe_reviews: int = 20, reviews_per_round: int = 1, round_workers: int = 10, retry_failed: int = 1) -> dict[str, Any]:
    """Run resumable Evidential APO + Dual-XGBoost benchmark on any of the 10 datasets."""
    t0, prompt_embs, ds = time.perf_counter(), load_any_prompt_lookup(ds_id, irrel_mode), load_any_dataset(ds_id)
    v0_default, heads = build_any_v0_bundle(ds, irrel_mode)
    spec, memo, eff_min = dict(reviewer_spec or load_reviewer_spec()), {}, (min_vibe_reviews if use_vibe else 0)
    v0_pol, pol, step_cfgs, ev_cur, iters, hits, misses, prev_el = _load_or_init(out_dir, ds_id, ds, v0_default, heads, memo, prompt_embs, resume)
    rpr = max(1, int(reviews_per_round))
    max_iters = (n_iters + max(5, eff_min // rpr)) if rpr > 1 else (n_iters + max(eff_min * 3, 20))
    ctx = {"ds": ds, "memo": memo, "prompt_embs": prompt_embs, "use_vibe": use_vibe, "k_each": k_each, "irrel_mode": irrel_mode, "vibe_timeout": vibe_timeout, "async_vibe": async_vibe, "cache_dir": cache_dir, "reviewer_spec": spec, "prompt_pool": get_any_prompt_bank(ds_id), "rejected_notes": [], "n_rejected": len(iters), "reviews_per_round": rpr, "round_workers": max(1, int(round_workers)), "retry_failed": max(0, int(retry_failed)), "tree_every": (2 if rpr > 1 else 4)}
    pol, step_cfgs, ev_cur, hits, misses, it = _run_loop(out_dir, ds_id, v0_pol, pol, heads, step_cfgs, ev_cur, iters, hits, misses, prev_el, t0, ctx, n_iters, eff_min, max_iters, chunk_iters)
    if should_continue_evid(it, n_iters, use_vibe, count_vibe_reviews(iters), eff_min, max_iters):
        return {"dataset_id": ds_id, "partial": True, "done_iters": len(iters) - 1, "n_iters": n_iters, "vibe_reviews_completed": count_vibe_reviews(iters)}
    return _finalize_evid_bundle(out_dir, ds_id, ds, v0_pol, pol, step_cfgs, ev_cur, iters, hits, misses, n_iters, prev_el + (time.perf_counter() - t0), irrel_mode, async_vibe, spec, eff_min)


def _add_reviewer_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--reviewer-preset", choices=tuple(REVIEWER_PRESETS), default="vibe")
    ap.add_argument("--reviewer-cmd", type=str, default=None, help="Custom headless binary template.")
    ap.add_argument("--reviewer-spec", type=Path, default=None, help="JSON file defining ReviewerSpec.")
    ap.add_argument("--reviewer-model", type=str, default=None)
    ap.add_argument("--reviewer-thinking", type=str, default=None)
    ap.add_argument("--reviews-per-round", type=int, default=1)
    ap.add_argument("--round-workers", type=int, default=10)
    ap.add_argument("--retry-failed", type=int, default=1)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Evidential APO with pluggable headless reviewer.")
    ap.add_argument("--n-iters", type=int, default=50)
    ap.add_argument("--min-vibe-reviews", type=int, default=20)
    ap.add_argument("--k-each", type=int, default=20)
    ap.add_argument("--irrel-mode", choices=("in_domain", "cross_domain"), default="in_domain")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--vibe-cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--chunk-iters", type=int, default=0)
    ap.add_argument("--vibe-timeout", type=int, default=60)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sync-vibe", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--no-vibe", action="store_true")
    _add_reviewer_args(ap)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    ds_list = list(ALL10_DATASETS) if args.datasets == ["all"] else args.datasets
    spec = load_reviewer_spec(args.reviewer_spec, args.reviewer_preset, args.reviewer_cmd, args.reviewer_model, args.reviewer_thinking)
    for d in ds_list:
        r = run_dataset(d, args.n_iters, not args.no_vibe, args.k_each, args.irrel_mode, args.out_dir, args.resume, args.chunk_iters, args.vibe_timeout, not args.sync_vibe, args.vibe_cache_dir, spec, args.min_vibe_reviews, args.reviews_per_round, args.round_workers, args.retry_failed)
        if r.get("partial"):
            print(f"[PARTIAL] {d}: saved it={r['done_iters']} reviews={r['vibe_reviews_completed']}", flush=True)
            continue
        xb = r["xgb_benchmarks"]
        xe, xq = xb["xgb_embeddings"]["test"], xb["xgb_questions"]["test"]
        print(f"[OK] {d}: APO(AUC={r['final_test']['roc_auc']} F1={r['final_test']['f1']}) XGB-Emb(AUC={xe['roc_auc']} F1={xe['f1']}) XGB-Q(AUC={xq['roc_auc']} F1={xq['f1']}) t={r['elapsed_sec']}s rev={r['vibe_reviews_completed']} kv={r['vibe_cache_summary']['provider_cache_hit_pct']}%", flush=True)


if __name__ == "__main__":
    main()
