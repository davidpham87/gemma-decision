"""Run Strategy A+B APO across 3 cached multimodal datasets (up to 500 iters).

Datasets (cached 256d int8 Google EmbeddingGemma 2 vt=140 from Google Drive):
1. thruvislies_covid19 (2,336 rows, balanced 50%, chart misinformation)
2. crisismmd (18,082 rows, 38.6% pos, humanitarian crisis triage)
3. shopify_product_catalogue (48,289 rows, 0.75% rare, secondhand condition)

Writes reviewer-ready audit JSON bundles under results/apo_3ds/ and policies/.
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

from gemma_decision.policy import apply_decision_mode, diff_policies, validate_policy
from scripts._apo_3ds_audit import (
    build_sample_explanations,
    compile_and_verify_cel,
    compute_node_2x2_diagnostics,
    run_loo_audit,
    serialize_tree_dict,
)
from scripts._apo_3ds_common import (
    PROMPT_NPZ_PATH,
    compute_flips,
    compute_metrics,
    compute_stability,
    eval_policy_columns,
    fit_error_cluster_heads,
    fit_newton_residual_step,
    load_cached_dataset,
    load_prompt_lookup,
    mine_domain_prompt_pairs,
    orthonormal_basis,
    prompt_pair_direction,
    sample_orth_and_res_corr,
    tune_f1_threshold,
)
from scripts._apo_3ds_evolve import (
    MAX_ACTIVE_FEATURES,
    MAX_RESIDUAL_TREES,
    TEMP_GRID_500,
    compact_iter_record,
    drop_node_from_policy,
    eval_incremental_newton_step,
    fast_candidate_val_score,
    is_better_ll_auc,
    newton_step_cfg,
    propose_fast_orth_heads,
    propose_prunable_leaves,
)
from scripts._apo_3ds_specs import (
    DATASET_META,
    build_v0_bundle,
    propose_agg_mutations,
    propose_shopify_sibling_candidates,
)

OUT_DIR = _ROOT / "results" / "apo_3ds"
POL_DIR = _ROOT / "policies"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")


def _fit_base_logistic(
    F: np.ndarray, y_tr: np.ndarray, tr: np.ndarray, feats: Sequence[str],
) -> tuple[dict[str, Any], np.ndarray]:
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42)
    clf.fit(F[tr], y_tr)
    p_all = clf.predict_proba(F)[:, 1].astype(np.float32)
    meds = np.median(F[tr], axis=0).astype(np.float32)
    base = {
        "feature_ids": list(feats),
        "coefficients": [round(float(c), 6) for c in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
        "train_medians": [round(float(m), 6) for m in meds],
        "fit_formula": "sigmoid(intercept + sum(coef_j * score_j))",
    }
    return base, p_all


def _update_emb_basis(
    pol: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]], prompt_embs: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    by_mod: dict[str, list[np.ndarray]] = {}
    for nid in pol["decisions"]["features"]:
        nd = pol["judgments"].get(nid, {})
        mod = str(nd.get("modality", ""))
        if mod not in ("img", "txt", "mm"):
            continue
        if nd.get("kind") == "positive_description":
            vec = prompt_pair_direction(nd, prompt_embs)
            if vec is not None:
                by_mod.setdefault(mod, []).append(vec)
        elif nid in heads:
            by_mod.setdefault(mod, []).append(np.asarray(heads[nid]["w"], np.float32))
    return {m: orthonormal_basis(vs) for m, vs in by_mod.items()}


def _fit_stack_with_trees(
    F: np.ndarray, ds: Mapping[str, Any], feats: Sequence[str], step_cfgs: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    tr = ds["tr"]
    base, p_cur = _fit_base_logistic(F, ds["y"][tr], tr, feats)
    trees = []
    for sc in step_cfgs:
        res = fit_newton_residual_step(
            F, ds["y"][tr], p_cur, tr, max_depth=sc["max_depth"],
            min_leaf=sc["min_leaf"], eta=sc["eta"], reg_lambda=sc.get("reg_lambda", 15.0),
        )
        p_cur = res["p_new"]
        trees.append(serialize_tree_dict(res, feats))
    return base, trees, p_cur


def _eval_candidate(
    cand_pol: Mapping[str, Any], cand_heads: Mapping[str, Mapping[str, Any]],
    step_cfgs: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
    memo: dict[str, np.ndarray], prompt_embs: Mapping[str, np.ndarray],
    prev_p: np.ndarray, prev_tau: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cols, stats = eval_policy_columns(cand_pol, ds, cand_heads, memo, prompt_embs)
    feats = list(cand_pol["decisions"]["features"])
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    base, trees, p_cur = _fit_stack_with_trees(F, ds, feats, step_cfgs)
    va, te = ds["va"], ds["te"]
    tau = tune_f1_threshold(ds["y"][va], p_cur[va])
    stab = compute_stability(ds["y"][te], (prev_p[te] >= prev_tau), (p_cur[te] >= tau), prev_p[te], p_cur[te])
    return {
        "cols": cols, "stats": stats, "base": base, "trees": trees, "p": p_cur, "tau": tau,
        "m_va": compute_metrics(ds["y"][va], p_cur[va], tau),
        "m_te": compute_metrics(ds["y"][te], p_cur[te], tau),
        "stab": stab, "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _attach_node_to_policy(pol: Mapping[str, Any], cid: str, node: Mapping[str, Any]) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    rubrics = [k for k, v in nxt["judgments"].items() if v.get("kind") == "rubric"]
    top_rid = rubrics[-1] if rubrics else None
    top_nd = nxt["judgments"].pop(top_rid) if top_rid else None
    nxt["judgments"][cid] = copy.deepcopy(dict(node))
    if top_nd is not None:
        if node.get("source") == "row_indexed_error_cluster" and cid not in top_nd["children"]:
            top_nd["children"].append(cid)
        nxt["judgments"][top_rid] = top_nd
    feats = list(nxt["decisions"]["features"])
    if cid not in feats:
        feats.append(cid)
    nxt["decisions"]["features"] = feats
    return nxt


def _apply_agg_mut(pol: Mapping[str, Any], mut: Mapping[str, Any]) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][mut["target"]]
    op, params = mut["op"], mut["params"]
    nd["child_agg"] = {"op": op, "params": dict(params)}
    nd["formula"] = f"{op}(children)" + (f" [{params}]" if params else "")
    return nxt


def _apply_temp_mut(pol: Mapping[str, Any], nid: str, temp: float) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nd = nxt["judgments"][nid]
    mod = str(nd.get("modality", "mm"))
    nd["temperature"] = float(temp)
    nd["formula"] = f"softmax([mean(x_{mod} · v_pos), mean(x_{mod} · v_neg)] / {temp})[0]"
    return nxt


def _propose_temp_mutations(pol: Mapping[str, Any], it: int) -> list[tuple[str, float]]:
    pds = [nid for nid, nd in pol["judgments"].items() if nd.get("kind") == "positive_description"]
    if not pds:
        return []
    nid = pds[it % len(pds)]
    cur_t = float(pol["judgments"][nid].get("temperature", 0.05))
    return [(nid, t) for t in TEMP_GRID_500 if abs(t - cur_t) > 1e-6]


def _pack_iter_rec(
    it: int, op_name: str, target: str, accepted: bool, pol_prev: Mapping[str, Any],
    pol_new: Mapping[str, Any], ev: Mapping[str, Any], prev_p: np.ndarray,
    prev_tau: float, ds: Mapping[str, Any], extra: Mapping[str, Any] | None = None,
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


def _load_domain_prompt_pool(ds_id: str) -> list[dict[str, Any]]:
    from scripts import _apo_3ds_prompts as mod
    return list(mod.get_prompt_bank(ds_id))


def _init_v0_eval(
    pol: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]],
    ds: Mapping[str, Any], memo: dict[str, np.ndarray], prompt_embs: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    cols0, stats0 = eval_policy_columns(pol, ds, heads, memo, prompt_embs)
    feats0 = list(pol["decisions"]["features"])
    F0 = np.column_stack([cols0[f] for f in feats0]).astype(np.float32)
    base0, p0 = _fit_base_logistic(F0, ds["y"][ds["tr"]], ds["tr"], feats0)
    va, te = ds["va"], ds["te"]
    tau0 = tune_f1_threshold(ds["y"][va], p0[va])
    pred0 = p0[te] >= tau0
    return {
        "cols": cols0, "stats": stats0, "base": base0, "trees": [], "p": p0, "tau": tau0,
        "m_va": compute_metrics(ds["y"][va], p0[va], tau0),
        "m_te": compute_metrics(ds["y"][te], p0[te], tau0),
        "stab": compute_stability(ds["y"][te], pred0, pred0, p0[te], p0[te]), "eval_ms": 0.0,
    }


def _run_apo_loop(ds: Mapping[str, Any], prompt_embs: Mapping[str, np.ndarray], n_iters: int = 500) -> dict[str, Any]:
    pol, heads = build_v0_bundle(ds)
    memo, step_cfgs = {}, []
    ev_cur = _init_v0_eval(pol, heads, ds, memo, prompt_embs)
    v0_pol = copy.deepcopy(pol)
    iters = [_pack_iter_rec(0, "init_v0", pol["policy_id"], True, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)]
    ctx = {"ds": ds, "memo": memo, "prompt_embs": prompt_embs, "n_iters": n_iters,
           "prompt_pool": _load_domain_prompt_pool(ds["dataset_id"]),
           "sib_pool": propose_shopify_sibling_candidates(ds, _update_emb_basis(pol, heads, prompt_embs)),
           "snaps": [], "orth_log": []}
    hits, misses = ev_cur["stats"]["hits"], ev_cur["stats"]["misses"]
    for it in range(1, n_iters + 1):
        pol, step_cfgs, ev_cur, rec = _step_once(it, pol, heads, step_cfgs, ev_cur, ctx)
        hits, misses = hits + rec["cache"]["hits"], misses + rec["cache"]["misses"]
        iters.append(compact_iter_record(rec, keep_full_diff=(n_iters <= 50)))
        if it % 100 == 0 or it == n_iters:
            print(f"  [{ds['dataset_id']}] iter {it}/{n_iters} | val_ll={ev_cur['m_va']['log_loss']:.5f} test_auc={ev_cur['m_te']['roc_auc']:.5f} feats={len(pol['decisions']['features'])} trees={len(step_cfgs)}")
    return {"v0_policy": v0_pol, "final_policy": pol, "heads": heads, "memo": memo, "step_cfgs": step_cfgs,
            "ev": ev_cur, "iterations": iters, "cluster_snapshots": ctx["snaps"], "orth_log": ctx["orth_log"][-200:],
            "cache_summary": {"hits": hits, "misses": misses, "hit_rate": round(hits / max(hits + misses, 1), 4)}}


def _select_node_cands(
    it: int, pol: Mapping[str, Any], ev_cur: Mapping[str, Any],
    basis: Mapping[str, np.ndarray], ctx: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    ds, p_tr = ctx["ds"], ev_cur["p"][ctx["ds"]["tr"]]
    if len(pol["decisions"]["features"]) >= MAX_ACTIVE_FEATURES:
        return "add_orth_residual_head", []
    if it % 10 == 1 and ctx["prompt_pool"] and ctx["prompt_embs"]:
        cands = mine_domain_prompt_pairs(ds, p_tr, basis, ctx["prompt_embs"], ctx["prompt_pool"], set(pol["judgments"]), it, top_k=2)
        if cands:
            return "add_positive_prompt", cands
    if it in (3, 23) and ctx["sib_pool"]:
        unused = [c for c in ctx["sib_pool"] if c["id"] not in pol["judgments"]]
        if unused:
            return "add_sibling_head", unused
    if it % 25 == 5:
        cands, snap = fit_error_cluster_heads(ds, p_tr, ev_cur["tau"], basis, f"r{it}", n_clusters=2)
        ctx["snaps"].append(snap)
        return "add_error_cluster_head", cands[:2]
    return "add_orth_residual_head", propose_fast_orth_heads(ds, p_tr, basis, it)


def _step_once(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]],
    step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if it % 12 == 0 and len(step_cfgs) < MAX_RESIDUAL_TREES:
        return _try_newton_tree_step(it, pol, step_cfgs, ev_cur, ctx["ds"])
    if it % 10 == 2:
        return _try_temp_mutation(it, pol, heads, step_cfgs, ev_cur, ctx)
    if it % 10 == 6:
        return _try_agg_mutation(it, pol, heads, step_cfgs, ev_cur, ctx)
    if it % 10 == 9 or len(pol["decisions"]["features"]) >= MAX_ACTIVE_FEATURES:
        return _try_prune_node(it, pol, heads, step_cfgs, ev_cur, ctx)
    basis = _update_emb_basis(pol, heads, ctx["prompt_embs"])
    op_name, cands = _select_node_cands(it, pol, ev_cur, basis, ctx)
    return _pick_best_node_cand(it, op_name, cands, pol, heads, step_cfgs, ev_cur, ctx)


def _best_screened(
    proposals: Sequence[tuple[str, dict[str, Any], dict[str, Any] | None]],
    heads: Mapping[str, Any], step_cfgs: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
) -> tuple[float, float, str, dict[str, Any], dict[str, Any] | None, dict[str, int]]:
    scored = []
    for target, cp, hd_upd in proposals:
        ch = {**heads, **hd_upd} if hd_upd else heads
        ll, auc, _, st = fast_candidate_val_score(cp, ch, step_cfgs, ctx["ds"], ctx["memo"], ctx["prompt_embs"])
        scored.append((ll, auc, target, cp, hd_upd, st))
    return min(scored, key=lambda x: x[0])


def _screen_and_finalize(
    it: int, op_name: str, proposals: Sequence[tuple[str, dict[str, Any], dict[str, Any] | None]],
    pol: dict[str, Any], heads: dict[str, dict[str, Any]], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    ds = ctx["ds"]
    if not proposals:
        return pol, step_cfgs, ev_cur, _pack_iter_rec(it, op_name, "none", False, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ds)
    ll_b, auc_b, target_b, pol_b, hd_b, st_b = _best_screened(proposals, heads, step_cfgs, ctx)
    if not is_better_ll_auc(ll_b, auc_b, ev_cur["m_va"]):
        ev_rej = {**ev_cur, "stats": st_b, "eval_ms": 0.0}
        return pol, step_cfgs, ev_cur, _pack_iter_rec(it, op_name, target_b, False, pol, pol_b, ev_rej, ev_cur["p"], ev_cur["tau"], ds)
    if hd_b:
        heads.update(hd_b)
    ev_b = _eval_candidate(pol_b, heads, step_cfgs, ds, ctx["memo"], ctx["prompt_embs"], ev_cur["p"], ev_cur["tau"])
    return pol_b, step_cfgs, ev_b, _pack_iter_rec(it, op_name, target_b, True, pol, pol_b, ev_b, ev_cur["p"], ev_cur["tau"], ds)


def _pick_best_node_cand(
    it: int, op_name: str, cands: Sequence[Mapping[str, Any]], pol: dict[str, Any],
    heads: dict[str, dict[str, Any]], step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    props = [(c["id"], _attach_node_to_policy(pol, c["id"], c["node"]),
              ({c["id"]: c["head"]} if c.get("head") is not None else None)) for c in cands]
    pol_n, sc_n, ev_n, rec = _screen_and_finalize(it, op_name, props, pol, heads, step_cfgs, ev_cur, ctx)
    if rec["accepted"]:
        tr = ctx["ds"]["tr"]
        act = [ev_cur["cols"][f][tr] for f in pol["decisions"]["features"]]
        res_tr = ctx["ds"]["y"][tr].astype(np.float64) - ev_cur["p"][tr].astype(np.float64)
        orth, rcorr = sample_orth_and_res_corr(ev_n["cols"][rec["target"]][tr], act, res_tr)
        rec.update({"sample_orth": orth, "res_corr": rcorr})
        ctx["orth_log"].append({"iter": it, "candidate": rec["target"], "sample_orth": orth, "res_corr": rcorr, "val_ll": ev_n["m_va"]["log_loss"]})
    return pol_n, sc_n, ev_n, rec


def _try_temp_mutation(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    muts = _propose_temp_mutations(pol, it)
    sel = [muts[(it // 10) % len(muts)]] if muts else []
    props = [(f"{nid}:T={t}", _apply_temp_mut(pol, nid, t), None) for nid, t in sel]
    return _screen_and_finalize(it, "tune_prompt_temp", props, pol, heads, step_cfgs, ev_cur, ctx)


def _try_agg_mutation(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    muts = propose_agg_mutations(pol)
    sel = [muts[(it // 10) % len(muts)]] if muts else []
    props = [(f"{m['target']}:{m['op']}", _apply_agg_mut(pol, m), None) for m in sel]
    return _screen_and_finalize(it, "change_child_agg", props, pol, heads, step_cfgs, ev_cur, ctx)


def _try_prune_node(
    it: int, pol: dict[str, Any], heads: dict[str, dict[str, Any]], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cands = propose_prunable_leaves(pol)
    if not cands:
        return pol, step_cfgs, ev_cur, _pack_iter_rec(it, "prune_node", "none", False, pol, pol, ev_cur, ev_cur["p"], ev_cur["tau"], ctx["ds"])
    nid = cands[(it // 10) % len(cands)]
    return _screen_and_finalize(it, "prune_node", [(nid, drop_node_from_policy(pol, nid), None)], pol, heads, step_cfgs, ev_cur, ctx)


def _try_newton_tree_step(
    it: int, pol: dict[str, Any], step_cfgs: list[dict[str, Any]], ev_cur: dict[str, Any], ds: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cfg = newton_step_cfg(it, len(ds["tr"]))
    ev_b = eval_incremental_newton_step(pol, ev_cur, ds, cfg)
    ok = is_better_ll_auc(ev_b["m_va"]["log_loss"], ev_b["m_va"]["roc_auc"], ev_cur["m_va"]) and ev_b["stab"]["correct_preserved_rate"] >= 0.95
    rec = _pack_iter_rec(it, "newton_residual_tree", f"d{cfg['max_depth']}_eta{cfg['eta']}", ok, pol, pol, ev_b, ev_cur["p"], ev_cur["tau"], ds)
    return pol, ([*step_cfgs, cfg] if ok else step_cfgs), (ev_b if ok else ev_cur), rec


def _count_prompt_nodes(pol: Mapping[str, Any]) -> int:
    return sum(1 for nd in pol["judgments"].values() if nd.get("kind") == "positive_description")


def _build_bundle_meta(
    ds_id: str, ds: Mapping[str, Any], run: Mapping[str, Any], max_diff: float, elapsed: float, n_iters: int,
) -> dict[str, Any]:
    te = ds["te"]
    return {
        **DATASET_META[ds_id], "dataset_id": ds_id, "elapsed_sec": elapsed, "n_iters": int(n_iters),
        "n_total": len(ds["y"]), "n_train": len(ds["tr"]), "n_val": len(ds["va"]), "n_test": len(te),
        "n_pos_train": int(ds["y"][ds["tr"]].sum()), "n_pos_val": int(ds["y"][ds["va"]].sum()),
        "n_pos_test": int(ds["y"][te].sum()), "pos_rate_test": round(float(ds["y"][te].mean()), 4),
        "embedding_model": "google/embeddinggemma-2 (vt=140, 256d int8)",
        "modalities": ["img", "txt", "mm"], "replay_max_diff": max_diff, "reviewer_ready": bool(max_diff < 5e-5),
        "n_accepted_iters": sum(1 for r in run["iterations"][1:] if r["accepted"]),
        "n_positive_desc_v0": _count_prompt_nodes(run["v0_policy"]),
        "n_positive_desc_final": _count_prompt_nodes(run["final_policy"]),
    }


def _eval_modes_test(pol: Mapping[str, Any], ev: Mapping[str, Any], ds: Mapping[str, Any]) -> dict[str, Any]:
    te, skip = ds["te"], ("decisions", "confidence", "accepted_mask")
    return {
        mk: {k: v for k, v in apply_decision_mode(
            ev["p"][te], {**ms, "threshold": ev["tau"] if mk == "balanced" else ms["threshold"]}, ds["y"][te],
        ).items() if k not in skip}
        for mk, ms in pol["decisions"]["modes"].items()
    }


def _load_baselines(ds_id: str) -> dict[str, Any]:
    p = OUT_DIR / "baselines_xgb_logreg.json"
    return json.loads(p.read_text()).get(ds_id, {}) if p.exists() else {}


def _run_dataset(ds_id: str, prompt_embs: Mapping[str, np.ndarray], n_iters: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds = load_cached_dataset(ds_id)
    run = _run_apo_loop(ds, prompt_embs, n_iters=n_iters)
    pol, ev = run["final_policy"], run["ev"]
    assert validate_policy(pol)["ok"], f"Invalid policy for {ds_id}"
    cel_info = compile_and_verify_cel(pol, ev["cols"], ds)
    explanations, max_diff = build_sample_explanations(pol, ev["cols"], ds, ev["base"], ev["trees"], ev["tau"], 0.15, cel_info)
    bundle = {
        "meta": _build_bundle_meta(ds_id, ds, run, max_diff, round(time.perf_counter() - t0, 2), n_iters),
        "baselines": _load_baselines(ds_id), "v0_policy": run["v0_policy"], "final_policy": pol,
        "base_model": ev["base"], "residual_trees": ev["trees"], "cel": cel_info,
        "modes_test": _eval_modes_test(pol, ev, ds), "cache_summary": run["cache_summary"],
        "iterations": run["iterations"], "cluster_snapshots": run["cluster_snapshots"], "orth_log": run["orth_log"],
        "node_2x2": compute_node_2x2_diagnostics(pol, ev["cols"], ds),
        "loo_audit": run_loo_audit(pol, ev["cols"], run["step_cfgs"], ds), "sample_explanations": explanations,
    }
    (OUT_DIR / f"{ds_id}_audit_bundle.json").write_text(json.dumps(bundle, indent=2))
    (POL_DIR / f"{ds_id}_apo_final.json").write_text(json.dumps(pol, indent=2))
    return _summary_row(bundle)


def _summary_row(b: Mapping[str, Any]) -> dict[str, Any]:
    m, it0, itf = b["meta"], b["iterations"][0], b["iterations"][-1]
    return {
        "dataset_id": m["dataset_id"], "title": m["title"], "license": m["license"],
        "n_total": m["n_total"], "n_iters": m["n_iters"], "pos_rate_test": m["pos_rate_test"],
        "accepted_iters": m["n_accepted_iters"], "elapsed_sec": m["elapsed_sec"],
        "n_positive_desc_v0": m["n_positive_desc_v0"], "n_positive_desc_final": m["n_positive_desc_final"],
        "v0_test": it0["metrics"]["test"], "final_test": itf["metrics"]["test"],
        "cel_verify_diff": b["cel"]["verify_exact_diff"], "replay_max_diff": m["replay_max_diff"],
        "cache_hit_rate": b["cache_summary"]["hit_rate"],
        "top_loo_nodes": [r["node_id"] for r in b["loo_audit"][:3]],
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run 3-dataset APO policy evolution.")
    ap.add_argument("--n-iters", type=int, default=500, help="APO iterations per dataset (default: 500)")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), help="Subset of dataset IDs")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POL_DIR.mkdir(parents=True, exist_ok=True)
    prompt_embs = load_prompt_lookup(PROMPT_NPZ_PATH) if PROMPT_NPZ_PATH.exists() else {}
    print(f"[INIT] Loaded {len(prompt_embs)} prompt embeddings | n_iters={args.n_iters}")
    summaries = []
    for ds_id in args.datasets:
        print(f"[RUN] {ds_id} ({args.n_iters} iters) ...")
        row = _run_dataset(ds_id, prompt_embs, args.n_iters)
        summaries.append(row)
        print(f"[OK] {ds_id}: v0 AUC={row['v0_test']['roc_auc']} -> final AUC={row['final_test']['roc_auc']} "
              f"| PR-AUC {row['v0_test']['pr_auc']} -> {row['final_test']['pr_auc']} "
              f"| LL {row['v0_test']['log_loss']} -> {row['final_test']['log_loss']} "
              f"| F1 {row['v0_test']['f1']} -> {row['final_test']['f1']} "
              f"| pd={row['n_positive_desc_v0']}->{row['n_positive_desc_final']} "
              f"| acc={row['accepted_iters']}/{args.n_iters} | t={row['elapsed_sec']}s | CEL={row['cel_verify_diff']} | replay={row['replay_max_diff']}")
    (OUT_DIR / "summary.json").write_text(json.dumps({"datasets": summaries}, indent=2))


if __name__ == "__main__":
    main()
