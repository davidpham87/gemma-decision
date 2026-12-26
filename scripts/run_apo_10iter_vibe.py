"""Run 10-iteration Vibe-judged FP/FN-driven APO across 3 cached datasets.

At each iteration `t = 1..10`:
1. Evaluates current policy + decision trees on train (`sp == 0`), extracting
   top-K FP and FN examples with full RowKeyMap + sidecar context.
2. Invokes Mistral Vibe (`vibe -p --thinking high`, read-only tools) to
   diagnose FP/FN root causes and propose a strictly-affirmative refinement.
3. Evaluates the proposed refinement + Newton residual tree step strictly on
   `val` (`sp == 1`), preserving zero split leakage and zero negation tokens.
4. Saves complete audit bundles (with `fp_fn_analysis` on every iteration)
   under `/home/antigravity/davidpham87/gemma-decision/results/apo_10iter_vibe/`
   and policies under `policies/<ds>_apo_10iter_vibe.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

import scripts._apo_3ds_common as _common
import scripts._apo_3ds_sidecar as _sidecar
from gemma_decision.policy import apply_decision_mode, diff_policies, validate_policy
from scripts._apo_3ds_audit import (
    build_sample_explanations,
    compile_and_verify_cel,
    compute_node_2x2_diagnostics,
    run_loo_audit,
)
from scripts._apo_3ds_common import (
    _make_prompt_cand,
    compute_flips,
    compute_metrics,
    compute_stability,
    eval_policy_columns,
    fit_modality_head,
    load_cached_dataset,
    load_prompt_lookup,
    orthonormal_basis,
    prompt_pair_direction,
    sample_orth_and_res_corr,
    tune_f1_threshold,
)
from scripts._apo_3ds_evolve import (
    MAX_RESIDUAL_TREES,
    _stratified_head_subset,
    eval_incremental_newton_step,
    fast_candidate_val_score,
    is_better_ll_auc,
    newton_step_cfg,
)
from scripts._apo_3ds_prompts import get_prompt_bank
from scripts._apo_3ds_specs import DATASET_META, build_v0_bundle
from scripts._apo_vibe_judge import (
    assert_train_only,
    audit_policy_lint,
    collect_train_fp_fn_samples,
    invoke_vibe_judge,
)
from scripts.run_apo_3ds import (
    _eval_candidate,
    _init_v0_eval,
    _update_emb_basis,
)

import os
MAIN_REPO = Path("/home/antigravity/davidpham87/gemma-decision")
MAIN_DATA_DIR = MAIN_REPO / "data" / "embed_vt140"
DATA_DIR = (_ROOT / "data" / "embed_vt140") if (_ROOT / "data" / "embed_vt140").exists() else MAIN_DATA_DIR
OUT_DIR = Path(os.environ.get("APO_VIBE_OUT_DIR", str(MAIN_REPO / "results" / "apo_10iter_vibe")))
POL_DIR = _ROOT / "policies"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")


def _configure_data_paths() -> Path:
    _common.DATA_DIR = DATA_DIR
    _common.PROMPT_NPZ_PATH = DATA_DIR / "apo_3ds_prompts_256d_int8.npz"
    _sidecar.DATA_DIR = DATA_DIR
    return _common.PROMPT_NPZ_PATH


def _attach_to_rubric(
    pol: Mapping[str, Any], cid: str, node: Mapping[str, Any], target_rubric: str,
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    rubrics = [k for k, v in nxt["judgments"].items() if v.get("kind") == "rubric"]
    rid = target_rubric if target_rubric in rubrics else (rubrics[-1] if rubrics else None)
    saved_r = {r: nxt["judgments"].pop(r) for r in rubrics}
    nxt["judgments"][cid] = copy.deepcopy(dict(node))
    for r, r_nd in saved_r.items():
        if r == rid and cid not in r_nd["children"]:
            r_nd["children"].append(cid)
        nxt["judgments"][r] = r_nd
    if cid not in nxt["decisions"]["features"]:
        nxt["decisions"]["features"].append(cid)
    return nxt


def _apply_rubric_agg(pol: Mapping[str, Any], target_rubric: str, agg_op: str) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][target_rubric]
    params = {"tau": 0.25} if agg_op == "logsumexp" else ({"k": 2} if agg_op == "top_k_mean" else {})
    nd["child_agg"] = {"op": agg_op, "params": params}
    nd["formula"] = f"{agg_op}(children)" + (f" [{params}]" if params else "")
    return nxt


def _error_slice_weights(
    y_sub: np.ndarray, p_sub: np.ndarray, tau: float, focus: str,
) -> np.ndarray:
    res_abs = np.abs(y_sub.astype(np.float64) - p_sub.astype(np.float64))
    pred = (p_sub >= tau).astype(np.int64)
    fp_m = (y_sub == 0) & (pred == 1)
    fn_m = (y_sub == 1) & (pred == 0)
    boost = np.zeros_like(res_abs)
    if focus in ("fp", "both"):
        boost = boost + np.where(fp_m, 4.0, 0.0)
    if focus in ("fn", "both"):
        boost = boost + np.where(fn_m, 4.0, 0.0)
    return (1.0 + 3.0 * res_abs + boost).astype(np.float32)


def _vibe_head_node(mod: str, it: int, ref: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "modality": mod, "dimension": f"vibe_err_{mod}_it{it}",
        "semantic_label": ref["semantic_label"], "question": ref["question"],
        "pos_label": ref["pos_label"], "neg_label": ref["neg_label"],
        "formula": f"sigmoid(scale * (w_vibe_{mod} · x_{mod} + b))",
        "chunk_agg": {"op": "mean", "params": {}}, "source": "vibe_fp_fn_head",
    }


def _fit_vibe_error_head(
    ds: Mapping[str, Any], ev_cur: Mapping[str, Any],
    basis: Mapping[str, np.ndarray], ref: Mapping[str, Any], it: int,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    assert_train_only(ds, tr)
    loc = _stratified_head_subset(tr, y_tr, 700 + it)
    sw = _error_slice_weights(y_tr[loc], ev_cur["p"][tr[loc]], ev_cur["tau"], ref["error_focus"])
    mod, reg_c = str(ref["modality"]), (0.5, 1.5, 3.0, 5.0)[it % 4]
    hd = fit_modality_head(
        ds["modalities"][mod][tr[loc]], y_tr[loc], mod, reg_c=reg_c, sample_weight=sw,
        emb_basis=basis.get(mod), fit_scope=f"train_vibe_err_it{it}_{ref['error_focus']}",
    )
    return f"h_vibe_{mod}_it{it}", _vibe_head_node(mod, it, ref), hd


def _build_vibe_proposals(
    it: int, ref: Mapping[str, Any], pol: Mapping[str, Any],
    ev_cur: Mapping[str, Any], basis: Mapping[str, np.ndarray],
    unused_prompts: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
) -> list[tuple[str, str, dict[str, Any], dict[str, Any] | None]]:
    props: list[tuple[str, str, dict[str, Any], dict[str, Any] | None]] = []
    if ref["action"] == "select_prompt_pair" and ref["prompt_pair_id"]:
        match = next((p for p in unused_prompts if str(p["id"]) == ref["prompt_pair_id"]), None)
        if match is not None:
            cand = _make_prompt_cand(match, 1.0, it)
            cp = _attach_to_rubric(pol, cand["id"], cand["node"], ref["target_rubric"])
            props.append(("vibe_select_prompt_pair", cand["id"], cp, None))
    if ref["action"] == "refine_rubric_agg" and ref["target_rubric"] in pol["judgments"]:
        cp = _apply_rubric_agg(pol, ref["target_rubric"], ref["agg_op"])
        props.append(("vibe_refine_rubric_agg", f"{ref['target_rubric']}:{ref['agg_op']}", cp, None))
    cid, node, hd = _fit_vibe_error_head(ds, ev_cur, basis, ref, it)
    cp_h = _attach_to_rubric(pol, cid, node, ref["target_rubric"])
    props.append(("vibe_add_error_slice_head", cid, cp_h, {cid: hd}))
    return props


def _screen_vibe_proposals(
    props: Sequence[tuple[str, str, dict[str, Any], dict[str, Any] | None]],
    heads: Mapping[str, Any], step_cfgs: Sequence[Mapping[str, Any]],
    ds: Mapping[str, Any], memo: dict[str, np.ndarray], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[float, float, str, str, dict[str, Any], dict[str, Any] | None, dict[str, int]]:
    scored = []
    for op_name, target, cp, hd_upd in props:
        ch = {**heads, **hd_upd} if hd_upd else heads
        ll, auc, _, st = fast_candidate_val_score(cp, ch, step_cfgs, ds, memo, prompt_embs)
        scored.append((ll, auc, op_name, target, cp, hd_upd, st))
    return min(scored, key=lambda x: x[0])


def _pack_iter_record(
    it: int, op_name: str, target: str, accepted: bool,
    pol_prev: Mapping[str, Any], pol_new: Mapping[str, Any],
    ev: Mapping[str, Any], prev_p: np.ndarray, prev_tau: float,
    ds: Mapping[str, Any], extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    te = ds["te"]
    flips = compute_flips(ds["y"][te], (prev_p[te] >= prev_tau), (ev["p"][te] >= ev["tau"]))
    rec = {
        "iteration": it, "op": op_name, "target": target, "accepted": accepted,
        "version": int(pol_new["version"] if accepted else pol_prev["version"]),
        "metrics": {"val": ev["m_va"], "test": ev["m_te"]},
        "tau": ev["tau"], "flips_test": flips, "stability_test": ev["stab"],
        "cache": ev["stats"], "eval_ms": ev["eval_ms"],
        "diff": diff_policies(pol_prev, pol_new) if accepted else None,
        "attempted_diff": None if accepted else diff_policies(pol_prev, pol_new),
    }
    if extra:
        rec.update(extra)
    return rec


def _maybe_add_tree_step(
    it: int, pol: Mapping[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ds: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    if it % 2 != 0 or len(step_cfgs) >= MAX_RESIDUAL_TREES:
        return step_cfgs, ev_cur, False
    cfg = newton_step_cfg(it * 2, len(ds["tr"]))
    ev_b = eval_incremental_newton_step(pol, ev_cur, ds, cfg)
    ok = (
        is_better_ll_auc(ev_b["m_va"]["log_loss"], ev_b["m_va"]["roc_auc"], ev_cur["m_va"])
        and ev_b["stab"]["correct_preserved_rate"] >= 0.95
    )
    return ([*step_cfgs, cfg] if ok else step_cfgs), (ev_b if ok else ev_cur), ok


def _compute_orth_extra(
    it: int, target: str, pol_prev: Mapping[str, Any],
    ev_prev: Mapping[str, Any], ev_new: Mapping[str, Any], ds: Mapping[str, Any],
    orth_log: list[dict[str, Any]],
) -> dict[str, Any]:
    if target not in ev_new["cols"]:
        return {}
    tr = ds["tr"]
    act = [ev_prev["cols"][f][tr] for f in pol_prev["decisions"]["features"]]
    res_tr = ds["y"][tr].astype(np.float64) - ev_prev["p"][tr].astype(np.float64)
    orth, rcorr = sample_orth_and_res_corr(ev_new["cols"][target][tr], act, res_tr)
    orth_log.append({"iter": it, "candidate": target, "sample_orth": orth,
                     "res_corr": rcorr, "val_ll": ev_new["m_va"]["log_loss"]})
    return {"sample_orth": orth, "res_corr": rcorr}


def _finalize_vibe_step(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]],
    step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any],
    ctx: dict[str, Any], screened: tuple[Any, ...], analysis: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    ll_b, auc_b, op_b, tgt_b, pol_b, hd_b, st_b = screened
    ds, accepted = ctx["ds"], is_better_ll_auc(ll_b, auc_b, ev_cur["m_va"])
    ev_next, pol_next = ({**ev_cur, "stats": st_b, "eval_ms": 0.0}, pol)
    if accepted:
        if hd_b:
            heads.update(hd_b)
        ev_next = _eval_candidate(pol_b, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"], ev_cur["p"], ev_cur["tau"])
        pol_next = pol_b
    sc_next, ev_final, tree_ok = _maybe_add_tree_step(it, pol_next, step_cfgs, ev_next if accepted else ev_cur, ds)
    extra = {"fp_fn_analysis": analysis, "tree_step_accepted": tree_ok, "n_trees": len(sc_next)}
    if accepted:
        extra.update(_compute_orth_extra(it, tgt_b, pol, ev_cur, ev_next, ds, ctx["orth_log"]))
    ev_out = ev_final if (accepted or tree_ok) else ev_next
    rec = _pack_iter_record(it, op_b, tgt_b, accepted or tree_ok, pol, pol_next, ev_out, ev_cur["p"], ev_cur["tau"], ds, extra)
    return pol_next, sc_next, (ev_final if (accepted or tree_ok) else ev_cur), rec


def _apply_vibe_step(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]],
    step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    ds = ctx["ds"]
    fp_fn = collect_train_fp_fn_samples(ds, pol, ev_cur["cols"], ev_cur["base"], ev_cur["trees"], ev_cur["p"], ev_cur["tau"], top_k=20)
    unused = [p for p in ctx["prompt_pool"] if str(p["id"]) not in pol["judgments"]]
    analysis = invoke_vibe_judge(ds["dataset_id"], DATASET_META[ds["dataset_id"]], it, pol, fp_fn, unused, use_vibe=ctx["use_vibe"], cwd=str(_ROOT))
    basis = _update_emb_basis(pol, heads, ctx["prompt_embs"])
    props = _build_vibe_proposals(it, analysis["vibe_diagnosis"]["proposed_refinement"], pol, ev_cur, basis, unused, ds)
    screened = _screen_vibe_proposals(props, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"])
    return _finalize_vibe_step(it, pol, heads, step_cfgs, ev_cur, ctx, screened, analysis)


def _log_iter_progress(ds_id: str, it: int, n_iters: int, rec: Mapping[str, Any], ev: Mapping[str, Any], n_trees: int) -> None:
    fb = rec["fp_fn_analysis"]["fallback_used"]
    print(f"  [{ds_id}] iter {it}/{n_iters} | op={rec['op']} acc={rec['accepted']} "
          f"tree={rec['tree_step_accepted']} fb={fb} | val_ll={ev['m_va']['log_loss']:.5f} "
          f"test_auc={ev['m_te']['roc_auc']:.5f} test_f1={ev['m_te']['f1']:.5f} trees={n_trees}")


def _ckpt_path(ds_id: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / f".ckpt_{ds_id}.pkl"


def _load_or_init_loop(
    ds: Mapping[str, Any], prompt_embs: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    import pickle
    cp = _ckpt_path(ds["dataset_id"])
    if os.environ.get("APO_VIBE_RESUME") == "1" and cp.exists():
        st = pickle.loads(cp.read_bytes())
        print(f"  [{ds['dataset_id']}] Resumed checkpoint at iter {len(st['iters']) - 1}", flush=True)
        return st
    pol, heads = build_v0_bundle(ds)
    memo, v0_pol = {}, copy.deepcopy(pol)
    ev_cur = _init_v0_eval(pol, heads, ds, memo, prompt_embs)
    it0 = _pack_iter_record(0, "init_v0", pol["policy_id"], True, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)
    return {"v0_pol": v0_pol, "pol": pol, "heads": heads, "step_cfgs": [], "ev": ev_cur,
            "iters": [it0], "orth_log": [], "hits": ev_cur["stats"]["hits"], "misses": ev_cur["stats"]["misses"]}


def _save_ckpt(ds_id: str, st: Mapping[str, Any]) -> None:
    import pickle
    _ckpt_path(ds_id).write_bytes(pickle.dumps(st))


def _run_vibe_loop(
    ds: Mapping[str, Any], prompt_embs: Mapping[str, np.ndarray],
    n_iters: int = 10, use_vibe: bool = True,
) -> dict[str, Any]:
    st = _load_or_init_loop(ds, prompt_embs)
    pol, heads, step_cfgs, ev_cur = st["pol"], st["heads"], st["step_cfgs"], st["ev"]
    iters, hits, misses = st["iters"], st["hits"], st["misses"]
    ctx = {"ds": ds, "memo": {}, "prompt_embs": prompt_embs, "use_vibe": use_vibe,
           "prompt_pool": list(get_prompt_bank(ds["dataset_id"])), "orth_log": st["orth_log"]}
    start_it, wave_cap = len(iters), int(os.environ.get("APO_VIBE_WAVE_STEPS", "0") or 0)
    end_it = min(n_iters, start_it + wave_cap - 1) if wave_cap > 0 else n_iters
    for it in range(start_it, end_it + 1):
        pol, step_cfgs, ev_cur, rec = _apply_vibe_step(it, pol, heads, step_cfgs, ev_cur, ctx)
        hits, misses = hits + rec["cache"]["hits"], misses + rec["cache"]["misses"]
        iters.append(rec)
        _log_iter_progress(ds["dataset_id"], it, n_iters, rec, ev_cur, len(step_cfgs))
        _save_ckpt(ds["dataset_id"], {"v0_pol": st["v0_pol"], "pol": pol, "heads": heads, "step_cfgs": step_cfgs,
                                      "ev": ev_cur, "iters": iters, "orth_log": ctx["orth_log"], "hits": hits, "misses": misses})
    return {"v0_policy": st["v0_pol"], "final_policy": pol, "heads": heads, "step_cfgs": step_cfgs, "ev": ev_cur,
            "iterations": iters, "orth_log": ctx["orth_log"], "cache_summary": {"hits": hits, "misses": misses, "hit_rate": round(hits / max(hits + misses, 1), 4)}}


def _build_meta(
    ds_id: str, ds: Mapping[str, Any], run: Mapping[str, Any],
    max_diff: float, lint_n: int, elapsed: float, n_iters: int,
) -> dict[str, Any]:
    te = ds["te"]
    n_pd = lambda p: sum(1 for nd in p["judgments"].values() if nd.get("kind") == "positive_description")
    return {
        **DATASET_META[ds_id], "dataset_id": ds_id, "elapsed_sec": elapsed, "n_iters": int(n_iters),
        "n_total": len(ds["y"]), "n_train": len(ds["tr"]), "n_val": len(ds["va"]), "n_test": len(te),
        "n_pos_train": int(ds["y"][ds["tr"]].sum()), "n_pos_val": int(ds["y"][ds["va"]].sum()),
        "n_pos_test": int(ds["y"][te].sum()), "pos_rate_test": round(float(ds["y"][te].mean()), 4),
        "embedding_model": "google/embeddinggemma-2 (vt=140, 256d int8)",
        "modalities": ["img", "txt", "mm"], "replay_max_diff": max_diff, "lint_violations": lint_n,
        "reviewer_ready": bool(max_diff < 5e-5 and lint_n == 0),
        "n_accepted_iters": sum(1 for r in run["iterations"][1:] if r["accepted"]),
        "n_positive_desc_v0": n_pd(run["v0_policy"]), "n_positive_desc_final": n_pd(run["final_policy"]),
    }


_DEFAULT_DECISION_MODES = {
    "balanced": {"threshold": 0.5, "confidence_threshold": 0.15, "on_low_confidence": "abstain"},
    "high_precision": {"threshold": 0.75, "confidence_threshold": 0.25, "on_low_confidence": "escalate"},
    "high_recall": {"threshold": 0.25, "confidence_threshold": 0.10, "on_low_confidence": "escalate"},
}


def _eval_modes_test(pol: Mapping[str, Any], ev: Mapping[str, Any], ds: Mapping[str, Any]) -> dict[str, Any]:
    te, skip = ds["te"], ("decisions", "confidence", "accepted_mask")
    modes = pol["decisions"].get("modes") or _DEFAULT_DECISION_MODES
    return {
        mk: {k: v for k, v in apply_decision_mode(
            ev["p"][te], {**ms, "threshold": ev["tau"] if mk == "balanced" else ms["threshold"]}, ds["y"][te],
        ).items() if k not in skip}
        for mk, ms in modes.items()
    }


def _write_outputs(ds_id: str, bundle: Mapping[str, Any], pol: Mapping[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POL_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{ds_id}_audit_bundle.json").write_text(json.dumps(bundle, indent=2))
    pol_text = json.dumps(pol, indent=2)
    (POL_DIR / f"{ds_id}_apo_10iter_vibe.json").write_text(pol_text)
    main_pol_dir = MAIN_REPO / "policies"
    if main_pol_dir.resolve() != POL_DIR.resolve():
        main_pol_dir.mkdir(parents=True, exist_ok=True)
        (main_pol_dir / f"{ds_id}_apo_10iter_vibe.json").write_text(pol_text)


def _summary_row(b: Mapping[str, Any]) -> dict[str, Any]:
    m, it0, itf = b["meta"], b["iterations"][0], b["iterations"][-1]
    n_vibe = sum(1 for r in b["iterations"][1:] if not r["fp_fn_analysis"]["fallback_used"])
    return {
        "dataset_id": m["dataset_id"], "title": m["title"], "n_iters": m["n_iters"],
        "accepted_iters": m["n_accepted_iters"], "vibe_live_iters": n_vibe,
        "elapsed_sec": m["elapsed_sec"], "n_trees": len(b["residual_trees"]),
        "v0_test": it0["metrics"]["test"], "final_test": itf["metrics"]["test"],
        "cel_verify_diff": b["cel"]["verify_exact_diff"], "replay_max_diff": m["replay_max_diff"],
        "lint_violations": m["lint_violations"], "cache_hit_rate": b["cache_summary"]["hit_rate"],
    }


def _assemble_audit_bundle(
    ds_id: str, ds: Mapping[str, Any], run: Mapping[str, Any],
    lint_n: int, elapsed: float, n_iters: int,
) -> dict[str, Any]:
    pol, ev = run["final_policy"], run["ev"]
    cel_info = compile_and_verify_cel(pol, ev["cols"], ds)
    explanations, max_diff = build_sample_explanations(pol, ev["cols"], ds, ev["base"], ev["trees"], ev["tau"], 0.15, cel_info)
    base_path = MAIN_REPO / "results" / "apo_3ds" / "baselines_xgb_logreg.json"
    baselines = json.loads(base_path.read_text()).get(ds_id, {}) if base_path.exists() else {}
    return {
        "meta": _build_meta(ds_id, ds, run, max_diff, lint_n, elapsed, n_iters),
        "baselines": baselines, "v0_policy": run["v0_policy"], "final_policy": pol,
        "base_model": ev["base"], "residual_trees": ev["trees"], "cel": cel_info,
        "modes_test": _eval_modes_test(pol, ev, ds), "cache_summary": run["cache_summary"],
        "iterations": run["iterations"], "cluster_snapshots": [], "orth_log": run["orth_log"],
        "node_2x2": compute_node_2x2_diagnostics(pol, ev["cols"], ds),
        "loo_audit": run_loo_audit(pol, ev["cols"], run["step_cfgs"], ds), "sample_explanations": explanations,
    }


def run_dataset(ds_id: str, n_iters: int = 10, use_vibe: bool = True) -> dict[str, Any]:
    """Run full 10-iter Vibe APO for one dataset and save audit bundle + policy."""
    t0 = time.perf_counter()
    prompt_npz = _configure_data_paths()
    prompt_embs = load_prompt_lookup(prompt_npz) if prompt_npz.exists() else {}
    ds = load_cached_dataset(ds_id)
    run = _run_vibe_loop(ds, prompt_embs, n_iters=n_iters, use_vibe=use_vibe)
    pol = run["final_policy"]
    assert validate_policy(pol)["ok"], f"Invalid policy for {ds_id}"
    lint_res = audit_policy_lint(pol)
    assert lint_res["ok"], f"Lint violations in {ds_id}: {lint_res['violations'][:3]}"
    bundle = _assemble_audit_bundle(ds_id, ds, run, lint_res["n_violations"], round(time.perf_counter() - t0, 2), n_iters)
    _write_outputs(ds_id, bundle, pol)
    return _summary_row(bundle)


def _run_dataset_star(args_tuple: tuple[str, int, bool]) -> dict[str, Any]:
    return run_dataset(*args_tuple)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run 10-iteration Vibe-judged FP/FN APO.")
    ap.add_argument("--n-iters", type=int, default=10, help="Iterations per dataset (default: 10)")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), help="Dataset IDs")
    ap.add_argument("--no-vibe", action="store_true", help="Use deterministic fallback instead of Vibe CLI")
    ap.add_argument("--workers", type=int, default=3, help="Parallel dataset workers (default: 3)")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    use_vibe = not args.no_vibe
    jobs = [(ds_id, args.n_iters, use_vibe) for ds_id in args.datasets]
    print(f"[INIT] 10-iter Vibe APO | datasets={args.datasets} n_iters={args.n_iters} use_vibe={use_vibe}")
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            summaries = list(pool.map(_run_dataset_star, jobs))
    else:
        summaries = [run_dataset(*j) for j in jobs]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps({"datasets": summaries}, indent=2))
    for r in summaries:
        print(f"[OK] {r['dataset_id']}: AUC {r['v0_test']['roc_auc']}->{r['final_test']['roc_auc']} "
              f"| F1 {r['v0_test']['f1']}->{r['final_test']['f1']} | LL {r['v0_test']['log_loss']}->{r['final_test']['log_loss']} "
              f"| acc={r['accepted_iters']}/{r['n_iters']} vibe={r['vibe_live_iters']}/{r['n_iters']} "
              f"| trees={r['n_trees']} | CEL={r['cel_verify_diff']} | replay={r['replay_max_diff']} | lint={r['lint_violations']} | t={r['elapsed_sec']}s")


if __name__ == "__main__":
    main()
