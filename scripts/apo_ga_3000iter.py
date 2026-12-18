"""2,000-Iteration Continuation (`v1000 -> v3000`) from `goemotions_anger_1000iter.json`.

Builds on the empirical findings from `v50 -> v1000`:
- Uses fast Extra-Trees (`splitter='random'`) Newton-damped residual steps
  (`reg_lambda=25.0`, smooth `eta: 0.08 -> 0.01`) over a 16-bin zero-copy SoA
  store to evaluate 8,000 parallel GA genomes (`2,000 iters x pop_size=4`).
- Applies an Anti-Goodhart Rotating Validation Guard (4 rotating val subfolds
  + full-val non-regression check) to curb adaptive validation overfitting.
- Every 250 iterations (`1000, 1250, ..., 3000`), snapshots dual FN/FP topic
  clusters, refreshes train-only cluster heads + domain-orthogonal prompts +
  prune edits, AND evaluates a decoupled `XGB-Exact` combiner over the active
  schema to measure pure schema evolution without residual-stack drift.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import evaluate_policy_soa, validate_policy
from scripts._apo_goemotions_helpers import GOEMOTIONS_LABELS, compute_flips
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._ga_policy_engine import (
    apply_genome_to_policy,
    propose_generation_population,
    random_genome,
)
from scripts._node_diagnostics_and_loo import (
    build_all_node_diagnostics,
    run_loo_counterfactual_audit,
)
from scripts._orth_residual_apo import (
    _logit,
    _newton_leaf_deltas,
    _sigmoid,
    compute_stability_metrics,
)
from scripts._prosocial_apo_candidates import fit_cluster_guided_heads
from scripts._prosocial_topic_prompts import TOPIC_PROTOTYPES
from scripts.apo_ga_1000iter import (
    _peaks_dict,
    _rebin_store,
    _refresh_domain_orth_prompts,
    _refresh_prune_candidates,
    tune_smooth_f1_fast,
)
from scripts.apo_ga_200iter import (
    _build_initial_catalog,
    _prewarm_catalog_store,
    _split_metrics_all,
    _warm_cluster_heads,
    eta_for_iteration,
    genome_feature_keys,
)
from scripts.apo_ga_continuation import _reconstruct_missing_v50_heads
from scripts.apo_goemotions_audit import load_prompt_lookup
from scripts.apo_policy_50iter import fit_train_contrastive_heads
from scripts.apo_prosocial_topic_50iter import (
    ALL_PROMPT_PATHS,
    DOMAIN_PROMPT_PATHS,
    _policy_emb_basis,
    _take_dual_cluster_snapshot,
    _update_policy_modes,
    load_goemotions_with_train_texts,
)
from scripts.compare_latest_vs_fitted_heads import fit_xgb_exact_probs

V1000_POLICY = _ROOT / "policies/goemotions_anger_1000iter.json"
OUT_POLICY = _ROOT / "policies/goemotions_anger_3000iter.json"
OUT_JSON = _ROOT / "results/goemotions_3000iter_evolution.json"
START_VER, N_ITERS, FINAL_VER = 1000, 2000, 3000
POP_SIZE, ETA_START, ETA_END, REG_LAMBDA = 4, 0.08, 0.01, 25.0
TREE_DEPTHS, TREE_LEAVES, ETA_MULTS = (3, 4), (50, 80, 110), (0.85, 1.0, 1.15)
CHECKPOINT_VERS = frozenset({1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000})
WORKERS = min(POP_SIZE, os.cpu_count() or 4)


def make_rotating_val_masks(n_val: int, n_folds: int = 4, seed: int = 2026) -> list[np.ndarray]:
    """Create `n_folds` deterministic 75%-overlap rotating boolean masks over `val`."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, n_folds, size=n_val)
    return [folds != k for k in range(n_folds)]


def _load_v1000_context() -> tuple[dict[str, Any], np.ndarray, float, dict[str, Any], dict[str, Any]]:
    data = load_goemotions_with_train_texts()
    prompts, dom_p = load_prompt_lookup(ALL_PROMPT_PATHS), load_prompt_lookup(DOMAIN_PROMPT_PATHS)
    heads = fit_train_contrastive_heads(data["X"], data["y"], data["labels_28"], data["splits"])
    pol = json.loads(V1000_POLICY.read_text(encoding="utf-8"))
    tr = data["splits"] == 0
    _reconstruct_missing_v50_heads(pol, heads, data["X"][tr], data["y"][tr], prompts)
    dom_keys = sorted(k for k in dom_p.keys() if check_positive_choice_lint(k)["ok"])
    ctx = {
        "X": data["X"], "y": data["y"], "sp": data["splits"], "l28": data["labels_28"],
        "texts_train": data["texts_train"], "texts_test": data["texts_test"],
        "label_names": GOEMOTIONS_LABELS, "prompts": prompts, "heads": heads, "memo": {},
        "topic_vecs": {tid: prompts[txt] for tid, txt in TOPIC_PROTOTYPES.items()},
        "dom_keys": dom_keys, "dom_mat": np.stack([dom_p[k] for k in dom_keys], axis=0).astype(np.float32),
    }
    p0, tau0, base_m = _fit_v1000_anchor(pol, ctx)
    return pol, p0, tau0, base_m, ctx


def _fit_v1000_anchor(pol: Mapping[str, Any], ctx: Mapping[str, Any]) -> tuple[np.ndarray, float, dict[str, Any]]:
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    soa = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    F = np.column_stack([soa["columns"][f] for f in pol["decisions"]["features"]]).astype(np.float32)
    p0 = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(F[tr], ctx["y"][tr]).predict_proba(F)[:, 1].astype(np.float32)
    tau0 = tune_smooth_f1_fast(ctx["y"][va], p0[va])
    return p0, tau0, _split_metrics_all(p0, tau0, ctx)


def _propose_3k_pop(
    elites: Sequence[Mapping[str, Any]], cids: Sequence[str],
    eta_base: float, rng: np.random.Generator,
) -> list[dict[str, Any]]:
    raw = propose_generation_population(elites, cids, POP_SIZE, rng) if elites else [
        random_genome(cids, rng, k_min=1, k_max=3) for _ in range(POP_SIZE)
    ]
    return [
        {
            "edits": tuple(g["edits"]),
            "max_depth": int(TREE_DEPTHS[int(rng.integers(len(TREE_DEPTHS)))]),
            "min_leaf": int(TREE_LEAVES[int(rng.integers(len(TREE_LEAVES)))]),
            "eta": round(float(np.clip(eta_base * ETA_MULTS[int(rng.integers(len(ETA_MULTS)))], ETA_END, ETA_START)), 5),
        }
        for g in raw
    ]


def _eval_one_3k(g: Mapping[str, Any], env: Mapping[str, Any]) -> dict[str, Any]:
    feats, cmap = genome_feature_keys(env["feats"], env["cmap"], env["uch"], g, env["cat"])
    keys = [cmap[f] for f in feats]
    fq_tr = np.column_stack([env["store"]["qtr"][k] for k in keys])
    fq_all = np.column_stack([env["store"]["qall"][k] for k in keys])
    ctx = env["ctx"]
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    p_tr = env["p"][tr]
    tree = DecisionTreeRegressor(
        splitter="random", max_depth=int(g["max_depth"]),
        min_samples_leaf=int(g["min_leaf"]), max_features=0.25, random_state=env["seed"],
    )
    tree.fit(fq_tr, (ctx["y"][tr].astype(np.float32) - p_tr).astype(np.float32))
    deltas = _newton_leaf_deltas(tree.apply(fq_tr), ctx["y"][tr], p_tr, tree.tree_.node_count, REG_LAMBDA)
    p_new = _sigmoid(_logit(env["p"]) + float(g["eta"]) * deltas[tree.apply(fq_all)])
    return _score_rotating_val(g, env["p"], p_new, env["va"], env["tau"], ctx["y"][va], va, env["rot_m"], len(keys))


def _score_rotating_val(
    g: Mapping[str, Any], p_prev: np.ndarray, p_new: np.ndarray,
    prev_va: Mapping[str, Any], prev_tau: float, y_va: np.ndarray,
    va: np.ndarray, rot_m: np.ndarray, n_cols: int,
) -> dict[str, Any]:
    p_va, p_pva = p_new[va], p_prev[va]
    tau = tune_smooth_f1_fast(y_va, p_va)
    v_ll = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6)))
    v_auc = float(roc_auc_score(y_va, p_va))
    rot_ll_prev = float(log_loss(y_va[rot_m], np.clip(p_pva[rot_m], 1e-6, 1.0 - 1e-6)))
    rot_ll_new = float(log_loss(y_va[rot_m], np.clip(p_va[rot_m], 1e-6, 1.0 - 1e-6)))
    ok = y_va == (p_pva >= prev_tau).astype(np.int64)
    pres = float(np.mean(y_va[ok] == (p_va[ok] >= tau).astype(np.int64))) if np.any(ok) else 1.0
    fit = (rot_ll_prev - rot_ll_new) + 0.20 * (v_auc - float(prev_va["roc_auc"])) - 4e-5 * len(g["edits"])
    return {
        "genome": dict(g), "p_new": p_new, "tau": tau, "val_ll": round(v_ll, 6), "val_auc": round(v_auc, 6),
        "rot_d_ll": round(rot_ll_new - rot_ll_prev, 6), "val_preserved": round(pres, 5),
        "fitness": round(fit, 6), "soa_hits": n_cols,
    }


def _eval_pop_3k(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    evs = list(pool.map(lambda g: _eval_one_3k(g, env), pop))
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    evs.sort(key=lambda r: -r["fitness"])
    return evs, ms


def _reduce_winner_3k(winner: Mapping[str, Any], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[dict[str, Any], list[str]]:
    cur, pruned = dict(winner), []
    while len(cur["genome"]["edits"]) > 1:
        eds = list(cur["genome"]["edits"])
        sub_g = [{**cur["genome"], "edits": tuple(e for e in eds if e != rm)} for rm in eds]
        sub_evs, _ = _eval_pop_3k(sub_g, env, pool)
        elig = [e for e in sub_evs if e["val_ll"] <= cur["val_ll"] + 1.5e-5 and e["val_auc"] >= cur["val_auc"] - 5e-5]
        if not elig:
            break
        pruned.append((set(eds) - set(elig[0]["genome"]["edits"])).pop())
        cur = dict(elig[0])
    return cur, pruned


def _apply_accepted_3k(
    st: dict[str, Any], cur_pol: Mapping[str, Any], rev: Mapping[str, Any],
    cat: dict[str, dict[str, Any]], ctx: Mapping[str, Any], ver: int,
) -> tuple[int, float]:
    nxt = _update_policy_modes(apply_genome_to_policy(cur_pol, rev["genome"], cat), rev["tau"], len(st["steps"]) + 1)
    nxt["parent_version"], nxt["version"] = int(cur_pol["version"]), ver
    te = ctx["sp"] == 2
    pr0, pr1 = (st["p"][te] >= st["tau"]).astype(np.int64), (rev["p_new"][te] >= rev["tau"]).astype(np.int64)
    fl = compute_flips(ctx["y"][te], pr0, pr1)
    pres = float(compute_stability_metrics(ctx["y"][te], pr0, pr1, st["p"][te], rev["p_new"][te])["correct_preserved_rate"])
    nfl = int(fl["fp_to_tn"] + fl["fn_to_tp"] + fl["tp_to_fn"] + fl["tn_to_fp"])
    _, cmap = genome_feature_keys(cur_pol["decisions"]["features"], st["col_map"], st["used_ch"], rev["genome"], cat)
    uch = frozenset(c for n in nxt["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    st.update({"pol": nxt, "col_map": cmap, "used_ch": uch, "elites": [], "p": rev["p_new"], "tau": rev["tau"],
               "m": _split_metrics_all(rev["p_new"], rev["tau"], ctx)})
    st["flips"] += nfl
    st["steps"].append({k: rev["genome"][k] for k in ("max_depth", "min_leaf", "eta")})
    [cat.pop(eid, None) for eid in rev["genome"]["edits"] if len(cat) > 14]
    return nfl, pres


def _is_accepted_3k(best: Mapping[str, Any], cur_va: Mapping[str, Any]) -> bool:
    full_d_ll = float(best["val_ll"]) - float(cur_va["log_loss"])
    d_auc = float(best["val_auc"]) - float(cur_va["roc_auc"])
    rot_ok = float(best["rot_d_ll"]) < -8e-6 or (float(best["rot_d_ll"]) <= 2e-5 and d_auc > 1e-4)
    return float(best["val_preserved"]) >= 0.990 and rot_ok and full_d_ll <= 1.5e-5


def _bench_gen1_3k(
    pop: Sequence[Mapping[str, Any]],
    env: Mapping[str, Any],
    par_ms: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    for g in pop:
        _eval_one_3k(g, env)
    seq_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "pop_size": len(pop),
        "parallel_wall_ms": par_ms,
        "estimated_sequential_ms": seq_ms,
        "parallel_speedup_x": round(seq_ms / max(par_ms, 0.1), 2),
    }


def _build_3k_env(
    gen: int, run: Mapping[str, Any], cur_pol: Mapping[str, Any],
) -> dict[str, Any]:
    st = run["state"]
    rot_masks = run["rot_masks"]
    return {
        "feats": cur_pol["decisions"]["features"],
        "cmap": st["col_map"],
        "uch": st["used_ch"],
        "cat": run["cat"],
        "store": run["store"],
        "p": st["p"],
        "va": st["m"]["val"],
        "tau": st["tau"],
        "ctx": run["ctx"],
        "rot_m": rot_masks[gen % len(rot_masks)],
        "seed": 1000 + gen,
    }


def _commit_3k_step(
    acc: bool, run: dict[str, Any], cur_pol: Mapping[str, Any],
    best: Mapping[str, Any], env: Mapping[str, Any],
    ver: int, pool: ThreadPoolExecutor,
) -> tuple[dict[str, Any] | None, list[str], int, float]:
    st, cat = run["state"], run["cat"]
    if acc:
        rev, pruned = _reduce_winner_3k(best, env, pool)
        nfl, pres = _apply_accepted_3k(st, cur_pol, rev, cat, run["ctx"], ver)
        st["pruned_total"] += len(pruned)
        return rev, pruned, nfl, pres
    st["pol"] = {
        **copy.deepcopy(cur_pol),
        "parent_version": int(cur_pol["version"]),
        "version": ver,
    }
    return None, [], 0, 1.0


def _run_one_3k_iter(
    gen: int, run: dict[str, Any],
    rng: np.random.Generator, pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    st, ver = run["state"], START_VER + gen
    cur_pol = st["pol"]
    eta_b = eta_for_iteration(ver, 1001, FINAL_VER, ETA_START, ETA_END)
    pop = _propose_3k_pop(st["elites"], sorted(run["cat"]), eta_b, rng)
    env = _build_3k_env(gen, run, cur_pol)
    evs, par_ms = _eval_pop_3k(pop, env, pool)
    st["soa_hits"] += sum(e["soa_hits"] for e in evs)
    if gen == 1:
        run["bench"] = _bench_gen1_3k(pop, env, par_ms)
    acc = _is_accepted_3k(evs[0], st["m"]["val"])
    st["elites"] = [e["genome"] for e in evs[:2]]
    rev, pruned, nfl, pres = _commit_3k_step(
        acc, run, cur_pol, evs[0], env, ver, pool,
    )
    return _pack_3k_rec(gen, ver, eta_b, acc, par_ms, evs[0], rev, pruned, nfl, pres, st)


def _pack_3k_rec(
    gen: int, ver: int, eta_b: float, acc: bool, par_ms: float,
    winner: Mapping[str, Any], rev: Mapping[str, Any] | None, pruned: list[str],
    nfl: int, pres: float, st: Mapping[str, Any],
) -> dict[str, Any]:
    tm, vm = st["m"]["test"], st["m"]["val"]
    return {
        "gen": gen, "ver": ver, "eta": eta_b, "accepted": acc, "par_ms": par_ms,
        "raw_k": len(winner["genome"]["edits"]), "min_edits": list(rev["genome"]["edits"]) if (acc and rev) else [],
        "pruned": pruned, "n_flips": nfl, "cum_flips": st["flips"], "n_nodes": len(st["pol"]["judgments"]),
        "pres_test": round(pres, 5), "val_ll": vm["log_loss"], "val_auc": vm["roc_auc"],
        "test_ll": tm["log_loss"], "test_auc": tm["roc_auc"], "test_pr": tm["pr_auc"], "test_f1": tm["f1"],
    }


def _eval_checkpoint_xgb(pol: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
    soa = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    F = np.column_stack([soa["columns"][f] for f in pol["decisions"]["features"]]).astype(np.float32)
    p_xgb = fit_xgb_exact_probs(F, ctx["y"], ctx["sp"] == 0)
    tau = tune_smooth_f1_fast(ctx["y"][ctx["sp"] == 1], p_xgb[ctx["sp"] == 1])
    return _split_metrics_all(p_xgb, tau, ctx)


def _checkpoint_250(ver: int, run: dict[str, Any]) -> None:
    st, ctx = run["state"], run["ctx"]
    snap_tr, snap_pub = _take_dual_cluster_snapshot(ver, st["p"], st["tau"], ctx)
    run["snaps"].append(snap_pub)
    xgb_m = _eval_checkpoint_xgb(st["pol"], ctx)
    if ver < FINAL_VER:
        tr = ctx["sp"] == 0
        basis = _policy_emb_basis(st["pol"], ctx["prompts"], ctx["heads"])
        specs = fit_cluster_guided_heads(ver, snap_tr, ctx["X"][tr], ctx["y"][tr], basis)
        st["soa_misses"] += _warm_cluster_heads(specs, run["cat"], run["store"], ctx)
        st["soa_misses"] += _refresh_domain_orth_prompts(ver, run, top_k=8)
        _refresh_prune_candidates(run)
    mt, mv, xt, el = st["m"]["test"], st["m"]["val"], xgb_m["test"], round(time.perf_counter() - run["t0"], 1)
    run["ms"][f"v{ver}"] = {"version": ver, "n_judgments": len(st["pol"]["judgments"]), "cumulative_test_flips": st["flips"],
                            "elapsed_s": el, "residual_val": mv, "residual_test": mt, "xgb_exact_val": xgb_m["val"], "xgb_exact_test": xt}
    print(f"[v{ver:4d} | {el:5.1f}s] Res(Val LL={mv['log_loss']:.5f}, Te AUC={mt['roc_auc']:.5f} PR={mt['pr_auc']:.5f} LL={mt['log_loss']:.5f}) | XGB(Te AUC={xt['roc_auc']:.5f} PR={xt['pr_auc']:.5f} LL={xt['log_loss']:.5f} F1={xt['f1']:.4f}) | n={len(st['pol']['judgments'])} fl={st['flips']}", flush=True)


def _init_3k_run() -> dict[str, Any]:
    t0 = time.perf_counter()
    pol1k, p0, tau0, base_m, ctx = _load_v1000_context()
    cat = _build_initial_catalog(pol1k, p0, ctx)
    store, pw = _prewarm_catalog_store(pol1k, cat, ctx)
    _rebin_store(store, ctx["sp"] == 0)
    uch = frozenset(c for n in pol1k["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    st = {"pol": copy.deepcopy(pol1k), "p": p0, "tau": tau0, "m": base_m, "elites": [], "steps": [], "flips": 0,
          "col_map": {f: f for f in pol1k["decisions"]["features"]}, "used_ch": uch,
          "soa_hits": pw["hits"], "soa_misses": pw["misses"], "pruned_total": 0}
    rot_masks = make_rotating_val_masks(int(np.sum(ctx["sp"] == 1)), n_folds=4, seed=2026)
    return {"t0": t0, "pol1k": pol1k, "base_m": base_m, "cat": cat, "store": store, "pw": pw,
            "state": st, "ctx": ctx, "rot_masks": rot_masks, "recs": [], "snaps": [], "ms": {}, "used_pairs": set(), "bench": {}}


def _meta_and_bench_3k(run: Mapping[str, Any], pol_f: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    st, recs = run["state"], run["recs"]
    tot_g, tot_ms = len(recs) * POP_SIZE, sum(r["par_ms"] for r in recs)
    meta = {
        "base_policy": "policies/goemotions_anger_1000iter.json", "start_version": START_VER,
        "final_version": int(pol_f["version"]), "n_generations": len(recs),
        "n_accepted_generations": sum(1 for r in recs if r["accepted"]), "pop_size": POP_SIZE,
        "total_genomes_evaluated": tot_g, "cumulative_test_flips": st["flips"],
        "hitchhikers_pruned": st["pruned_total"], "n_final_judgments": len(pol_f["judgments"]),
        "checkpoint_versions": [s["iteration"] for s in run["snaps"]],
        "total_wall_seconds": round(time.perf_counter() - run["t0"], 2),
    }
    tb = {**run["bench"], "total_parallel_eval_ms": round(tot_ms, 2),
          "overall_genomes_per_sec": round(tot_g / max(tot_ms / 1000.0, 1e-4), 2),
          "soa_total_hits": st["soa_hits"], "soa_total_misses": st["soa_misses"]}
    return meta, tb


def _finalize_3k(run: Mapping[str, Any]) -> dict[str, Any]:
    st, ctx, recs = run["state"], run["ctx"], run["recs"]
    pol_f, p_f, tau_f, steps = st["pol"], st["p"], st["tau"], st["steps"]
    assert validate_policy(pol_f)["ok"]
    soa_f = evaluate_policy_soa(pol_f, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    rep = [dict(steps[0]), dict(steps[len(steps) // 2]), dict(steps[-1])] if len(steps) >= 3 else [dict(s) for s in steps]
    loo_f = run_loo_counterfactual_audit(pol_f, rep, ctx, N_ITERS, st["flips"], max_workers=WORKERS)
    te = ctx["sp"] == 2
    diags = build_all_node_diagnostics(pol_f, soa_f["columns"], p_f[te], (p_f[te] >= tau_f).astype(np.int64), ctx)
    meta, tb = _meta_and_bench_3k(run, pol_f)
    return {
        "meta": meta, "throughput_benchmark": tb, "peaks_locked_test_residual": _peaks_dict(recs),
        "milestone_metrics": run["ms"], "final_v3000_residual_metrics": st["m"],
        "final_v3000_xgb_exact_metrics": run["ms"]["v3000"]["xgb_exact_test"],
        "final_policy": pol_f, "generations_every_10": [r for r in recs if r["gen"] % 10 == 0 or r["accepted"]],
        "error_cluster_snapshots": run["snaps"], "loo_audit_top25": {**loo_f, "nodes": loo_f["nodes"][:25]},
        "node_diagnostics_count": len(diags), "node_diagnostics_top25": diags[:25],
    }


def run_evolution_3000iter() -> dict[str, Any]:
    """Execute 2,000-iteration continuation (`v1000 -> v3000`)."""
    run, rng = _init_3k_run(), np.random.default_rng(3000)
    _checkpoint_250(1000, run)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for gen in range(1, N_ITERS + 1):
            rec = _run_one_3k_iter(gen, run, rng, pool)
            run["recs"].append(rec)
            ver = START_VER + gen
            if ver in CHECKPOINT_VERS:
                _checkpoint_250(ver, run)
    return _finalize_3k(run)


def main() -> None:
    bundle = run_evolution_3000iter()
    OUT_POLICY.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_POLICY.write_text(json.dumps(bundle["final_policy"], indent=2), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    m, tb = bundle["meta"], bundle["throughput_benchmark"]
    rf, xf = bundle["final_v3000_residual_metrics"]["test"], bundle["final_v3000_xgb_exact_metrics"]
    print(f"\nDONE v1000->v3000 in {m['total_wall_seconds']}s | acc={m['n_accepted_generations']}/{m['n_generations']} | genomes={m['total_genomes_evaluated']} ({tb['overall_genomes_per_sec']} g/s, {tb['parallel_speedup_x']}x par) | flips={m['cumulative_test_flips']} | nodes={m['n_final_judgments']}", flush=True)
    print(f"v3000 Residual Test:  AUC={rf['roc_auc']:.5f} PR={rf['pr_auc']:.5f} LL={rf['log_loss']:.5f} F1={rf['f1']:.4f}", flush=True)
    print(f"v3000 XGB-Exact Test: AUC={xf['roc_auc']:.5f} PR={xf['pr_auc']:.5f} LL={xf['log_loss']:.5f} F1={xf['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
