"""1,000-Iteration Hybrid GA + Orthogonal Residual Policy Evolution (`v50 -> v1000`).

Continues from `policies/goemotions_anger_prosocial_v50.json` for 950 generations
(reaching iteration 1,000) using:
- Pre-warmed zero-copy SoA + 16-bin train-quantile feature store
- Ex-ante GA populations (`pop_size=6`, 5,700 genomes in parallel via ThreadPool)
- 1-minimal delta-debugging subset reduction + hitchhiker pruning
- Smooth exponential `eta` decay (`0.25 -> 0.015`, `reg_lambda=20.0`)
- Every-100-iteration dual FN/FP cluster snapshots (`50, 100, ..., 1000`) refreshing
  train-only cluster-guided orthogonal heads, fresh domain-orthogonal prompts,
  and safe node prune candidates
- Post-run `v1000` exact XGBoost head-to-head comparison against `v62` and fitted
  heads, plus top-25 LOO counterfactuals & 2x2 node diagnostics.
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
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import evaluate_policy_soa, validate_policy
from scripts._apo_goemotions_helpers import compute_flips, compute_split_metrics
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
    mine_orthogonal_prompt_pairs,
    orthogonal_residual_direction,
)
from scripts._prosocial_apo_candidates import fit_cluster_guided_heads
from scripts._prosocial_topic_prompts import TOPIC_PROTOTYPES
from scripts.apo_ga_200iter import (
    _build_initial_catalog,
    _prewarm_catalog_store,
    _split_metrics_all,
    _warm_cluster_heads,
    eta_for_iteration,
    genome_feature_keys,
)
from scripts.apo_ga_continuation import _init_ga_state
from scripts.apo_prosocial_topic_50iter import (
    _policy_emb_basis,
    _take_dual_cluster_snapshot,
    _update_policy_modes,
)
from scripts.compare_latest_vs_fitted_heads import fit_xgb_exact_probs

OUT_POLICY = _ROOT / "policies/goemotions_anger_1000iter.json"
OUT_JSON = _ROOT / "results/goemotions_1000iter_evolution.json"
START_VER, N_ITERS, FINAL_VER = 50, 950, 1000
POP_SIZE, ETA_START, ETA_END, REG_LAMBDA = 6, 0.25, 0.015, 20.0
N_BINS = 16
TREE_DEPTHS, TREE_LEAVES, ETA_MULTS = (3, 4), (40, 60, 80), (0.85, 1.0, 1.15)
SNAPSHOT_VERS = frozenset({50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000})
WORKERS = min(POP_SIZE, os.cpu_count() or 4)


def tune_smooth_f1_fast(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Vectorized O(N log N) 3-point smoothed F1 threshold search on val."""
    grid = np.linspace(0.10, 0.58, 49, dtype=np.float32)
    order = np.argsort(p_val)
    ps, ys = p_val[order], y_val[order].astype(np.int64)
    cum_pos = np.cumsum(ys[::-1])[::-1]
    n_tot, total_pos = len(ps), int(cum_pos[0]) if len(ps) else 0
    idxs = np.searchsorted(ps, grid, side="left")
    pred_pos = n_tot - idxs
    tp = np.where(idxs < n_tot, cum_pos[np.minimum(idxs, n_tot - 1)], 0)
    den = pred_pos + total_pos
    f1s = np.where(den > 0, (2.0 * tp) / np.maximum(den, 1), 0.0)
    sm = np.convolve(np.pad(f1s, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return round(float(grid[int(np.argmax(sm))]), 4)


def _rebin_store(store: dict[str, dict[str, np.ndarray]], tr: np.ndarray) -> None:
    qs = np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]
    for key, col in list(store["col"].items()):
        edges = np.quantile(col[tr], qs).astype(np.float32)
        q_all = np.searchsorted(edges, col).astype(np.float32)
        store["qtr"][key] = np.ascontiguousarray(q_all[tr])
        store["qall"][key] = np.ascontiguousarray(q_all)


def _register_16bin(store: dict[str, dict[str, np.ndarray]], key: str, col: np.ndarray, tr: np.ndarray) -> None:
    if key in store["col"]:
        return
    edges = np.quantile(col[tr], np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]).astype(np.float32)
    q_all = np.searchsorted(edges, col).astype(np.float32)
    store["col"][key], store["qtr"][key], store["qall"][key] = col, np.ascontiguousarray(q_all[tr]), np.ascontiguousarray(q_all)


def _make_orth_prompt_node(ver: int, k: int, pr: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    jid = f"q_ga1k_v{ver}_o{k}"
    node = {"kind": "positive_description", "dimension": f"ga1k_v{ver}_o{k}",
            "question": f"v{ver} orth contrast (cos={pr['cos_d_perp']}): {pr['pos'][:56]}?",
            "pos": [pr["pos"]], "neg": [pr["neg"]], "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}}}
    return jid, node


def _refresh_domain_orth_prompts(ver: int, run: dict[str, Any], top_k: int = 8) -> int:
    st, ctx, tr = run["state"], run["ctx"], run["ctx"]["sp"] == 0
    basis = _policy_emb_basis(st["pol"], ctx["prompts"], ctx["heads"])
    d_perp, _ = orthogonal_residual_direction(ctx["X"][tr], ctx["y"][tr], st["p"][tr], basis)
    pairs = mine_orthogonal_prompt_pairs(d_perp, ctx["dom_keys"], ctx["dom_mat"], run["used_pairs"], top_k=top_k)
    added = {}
    for k, pr in enumerate(pairs):
        run["used_pairs"].add((pr["pos"], pr["neg"]))
        jid, node = _make_orth_prompt_node(ver, k, pr)
        run["cat"][f"add:{jid}"] = {"kind": "add_node", "target": jid, "node": node}
        added[jid] = node
    if not added:
        return 0
    mini = {"policy_id": "orth_probe", "judgments": added, "decisions": {"features": list(added), "modes": {}}}
    soa = evaluate_policy_soa(mini, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    for jid, arr in soa["columns"].items():
        _register_16bin(run["store"], jid, arr, tr)
    return int(soa["misses"])


def _refresh_prune_candidates(run: dict[str, Any]) -> None:
    pol, uch = run["state"]["pol"], run["state"]["used_ch"]
    for nid in pol["decisions"]["features"]:
        if nid not in uch and nid.startswith(("q_ga", "q_orth_", "ch_cl_")):
            run["cat"].setdefault(f"drop:{nid}", {"kind": "drop_node", "target": nid})


def _propose_1k_pop(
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


def _eval_one_1k(g: Mapping[str, Any], env: Mapping[str, Any]) -> dict[str, Any]:
    feats, cmap = genome_feature_keys(env["feats"], env["cmap"], env["uch"], g, env["cat"])
    keys = [cmap[f] for f in feats]
    fq_tr = np.column_stack([env["store"]["qtr"][k] for k in keys])
    fq_all = np.column_stack([env["store"]["qall"][k] for k in keys])
    ctx = env["ctx"]
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    p_tr = env["p"][tr]
    tree = DecisionTreeRegressor(
        max_depth=int(g["max_depth"]), min_samples_leaf=int(g["min_leaf"]),
        max_features=0.25, random_state=env["seed"],
    )
    tree.fit(fq_tr, (ctx["y"][tr].astype(np.float32) - p_tr).astype(np.float32))
    deltas = _newton_leaf_deltas(tree.apply(fq_tr), ctx["y"][tr], p_tr, tree.tree_.node_count, REG_LAMBDA)
    p_new = _sigmoid(_logit(env["p"]) + float(g["eta"]) * deltas[tree.apply(fq_all)])
    return _score_val_1k(g, env["p"], p_new, env["va"], env["tau"], ctx["y"][va], va, len(keys))


def _score_val_1k(
    g: Mapping[str, Any], p_prev: np.ndarray, p_new: np.ndarray,
    prev_va: Mapping[str, Any], prev_tau: float, y_va: np.ndarray, va: np.ndarray, n_cols: int,
) -> dict[str, Any]:
    p_va = p_new[va]
    tau = tune_smooth_f1_fast(y_va, p_va)
    v_ll = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6)))
    v_auc = float(roc_auc_score(y_va, p_va))
    ok = y_va == (p_prev[va] >= prev_tau).astype(np.int64)
    pres = float(np.mean(y_va[ok] == (p_va[ok] >= tau).astype(np.int64))) if np.any(ok) else 1.0
    fit = (float(prev_va["log_loss"]) - v_ll) + 0.25 * (v_auc - float(prev_va["roc_auc"])) - 4e-5 * len(g["edits"])
    return {
        "genome": dict(g), "p_new": p_new, "tau": tau, "val_ll": round(v_ll, 6),
        "val_auc": round(v_auc, 6), "val_preserved": round(pres, 5),
        "fitness": round(fit, 6), "soa_hits": n_cols,
    }


def _eval_pop_1k(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    evs = list(pool.map(lambda g: _eval_one_1k(g, env), pop))
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    evs.sort(key=lambda r: -r["fitness"])
    return evs, ms


def _reduce_winner_1k(winner: Mapping[str, Any], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[dict[str, Any], list[str]]:
    cur, pruned = dict(winner), []
    while len(cur["genome"]["edits"]) > 1:
        eds = list(cur["genome"]["edits"])
        sub_g = [{**cur["genome"], "edits": tuple(e for e in eds if e != rm)} for rm in eds]
        sub_evs, _ = _eval_pop_1k(sub_g, env, pool)
        elig = [e for e in sub_evs if e["val_ll"] <= cur["val_ll"] + 1.5e-5 and e["val_auc"] >= cur["val_auc"] - 5e-5]
        if not elig:
            break
        pruned.append((set(eds) - set(elig[0]["genome"]["edits"])).pop())
        cur = dict(elig[0])
    return cur, pruned


def _apply_accepted_1k(
    state: dict[str, Any], cur_pol: Mapping[str, Any], rev: Mapping[str, Any],
    cat: dict[str, dict[str, Any]], ctx: Mapping[str, Any], ver: int,
) -> tuple[dict[str, Any], int, float]:
    nxt = _update_policy_modes(apply_genome_to_policy(cur_pol, rev["genome"], cat), rev["tau"], len(state["steps"]) + 1)
    nxt["parent_version"], nxt["version"] = int(cur_pol["version"]), ver
    te = ctx["sp"] == 2
    pr0, pr1 = (state["p"][te] >= state["tau"]).astype(np.int64), (rev["p_new"][te] >= rev["tau"]).astype(np.int64)
    fl = compute_flips(ctx["y"][te], pr0, pr1)
    pres = float(compute_stability_metrics(ctx["y"][te], pr0, pr1, state["p"][te], rev["p_new"][te])["correct_preserved_rate"])
    nfl = int(fl["fp_to_tn"] + fl["fn_to_tp"] + fl["tp_to_fn"] + fl["tn_to_fp"])
    _, cmap = genome_feature_keys(cur_pol["decisions"]["features"], state["col_map"], state["used_ch"], rev["genome"], cat)
    uch = frozenset(c for n in nxt["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    state.update({"pol": nxt, "col_map": cmap, "used_ch": uch, "elites": [], "p": rev["p_new"], "tau": rev["tau"],
                  "m": _split_metrics_all(rev["p_new"], rev["tau"], ctx)})
    state["flips"] += nfl
    state["steps"].append({k: rev["genome"][k] for k in ("max_depth", "min_leaf", "eta")})
    [cat.pop(eid, None) for eid in rev["genome"]["edits"] if len(cat) > 12]
    return nxt, nfl, pres


def _compact_gen_rec(
    gen: int, ver: int, eta_b: float, acc: bool, par_ms: float,
    winner: Mapping[str, Any], rev: Mapping[str, Any] | None, pruned: list[str],
    nfl: int, pres: float, st: Mapping[str, Any],
) -> dict[str, Any]:
    tm, vm = st["m"]["test"], st["m"]["val"]
    return {
        "gen": gen, "ver": ver, "eta": eta_b, "accepted": acc, "par_ms": par_ms,
        "raw_k": len(winner["genome"]["edits"]), "min_edits": list(rev["genome"]["edits"]) if (acc and rev) else [],
        "pruned": pruned, "n_flips": nfl, "cum_flips": st["flips"],
        "n_nodes": len(st["pol"]["judgments"]), "pres_test": round(pres, 5),
        "val_ll": vm["log_loss"], "val_auc": vm["roc_auc"],
        "test_ll": tm["log_loss"], "test_auc": tm["roc_auc"], "test_pr": tm["pr_auc"], "test_f1": tm["f1"],
    }


def _bench_gen1_seq(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any], par_ms: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    for g in pop:
        _eval_one_1k(g, env)
    seq_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"pop_size": len(pop), "parallel_wall_ms": par_ms, "estimated_sequential_ms": seq_ms,
            "parallel_speedup_x": round(seq_ms / max(par_ms, 0.1), 2)}


def _is_accepted_1k(best: Mapping[str, Any], cur_va: Mapping[str, Any]) -> bool:
    d_ll = float(best["val_ll"]) - float(cur_va["log_loss"])
    d_auc = float(best["val_auc"]) - float(cur_va["roc_auc"])
    return float(best["val_preserved"]) >= 0.985 and ((d_ll < -1e-5) or (d_ll <= 4e-5 and d_auc > 1.2e-4))


def _run_one_1k_iter(gen: int, run: dict[str, Any], rng: np.random.Generator, pool: ThreadPoolExecutor) -> dict[str, Any]:
    st, cat, ver = run["state"], run["cat"], START_VER + gen
    cur_pol, eta_b = st["pol"], eta_for_iteration(ver, 51, FINAL_VER, ETA_START, ETA_END)
    pop = _propose_1k_pop(st["elites"], sorted(cat.keys()), eta_b, rng)
    env = {"feats": cur_pol["decisions"]["features"], "cmap": st["col_map"], "uch": st["used_ch"],
           "cat": cat, "store": run["store"], "p": st["p"], "va": st["m"]["val"], "tau": st["tau"], "ctx": run["ctx"], "seed": 42 + gen}
    evs, par_ms = _eval_pop_1k(pop, env, pool)
    st["soa_hits"] += sum(e["soa_hits"] for e in evs)
    if gen == 1:
        run["bench"] = _bench_gen1_seq(pop, env, par_ms)
    acc = _is_accepted_1k(evs[0], st["m"]["val"])
    st["elites"] = [e["genome"] for e in evs[:3]]
    rev, pruned, nfl, pres = None, [], 0, 1.0
    if acc:
        rev, pruned = _reduce_winner_1k(evs[0], env, pool)
        _, nfl, pres = _apply_accepted_1k(st, cur_pol, rev, cat, run["ctx"], ver)
        st["pruned_total"] += len(pruned)
    else:
        st["pol"] = {**copy.deepcopy(cur_pol), "parent_version": int(cur_pol["version"]), "version": ver}
    return _compact_gen_rec(gen, ver, eta_b, acc, par_ms, evs[0], rev, pruned, nfl, pres, st)


def _milestone_snapshot(ver: int, run: dict[str, Any]) -> None:
    st, ctx = run["state"], run["ctx"]
    snap_tr, snap_pub = _take_dual_cluster_snapshot(ver, st["p"], st["tau"], ctx)
    run["snaps"].append(snap_pub)
    if ver < FINAL_VER:
        tr = ctx["sp"] == 0
        basis = _policy_emb_basis(st["pol"], ctx["prompts"], ctx["heads"])
        specs = fit_cluster_guided_heads(ver, snap_tr, ctx["X"][tr], ctx["y"][tr], basis)
        st["soa_misses"] += _warm_cluster_heads(specs, run["cat"], run["store"], ctx)
        st["soa_misses"] += _refresh_domain_orth_prompts(ver, run, top_k=8)
        _refresh_prune_candidates(run)
    mt, mv, el = st["m"]["test"], st["m"]["val"], round(time.perf_counter() - run["t0"], 1)
    run["ms"][f"v{ver}"] = {"version": ver, "n_judgments": len(st["pol"]["judgments"]),
                            "cumulative_test_flips": st["flips"], "elapsed_s": el,
                            "val": mv, "test": mt, "train": st["m"]["train"]}
    print(f"[v{ver:4d} | {el:5.1f}s] Val LL={mv['log_loss']:.5f} AUC={mv['roc_auc']:.5f} | Test AUC={mt['roc_auc']:.5f} PR={mt['pr_auc']:.5f} LL={mt['log_loss']:.5f} F1={mt['f1']:.4f} | flips={st['flips']} nodes={len(st['pol']['judgments'])}", flush=True)


def _init_1k_run() -> dict[str, Any]:
    t0 = time.perf_counter()
    pol50, p0, _, _, ctx = _init_ga_state()
    ctx["topic_vecs"] = {tid: ctx["prompts"][txt] for tid, txt in TOPIC_PROTOTYPES.items()}
    tau0 = tune_smooth_f1_fast(ctx["y"][ctx["sp"] == 1], p0[ctx["sp"] == 1])
    base_m = _split_metrics_all(p0, tau0, ctx)
    cat = _build_initial_catalog(pol50, p0, ctx)
    store, pw = _prewarm_catalog_store(pol50, cat, ctx)
    _rebin_store(store, ctx["sp"] == 0)
    uch = frozenset(c for n in pol50["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    st = {"pol": copy.deepcopy(pol50), "p": p0, "tau": tau0, "m": base_m, "elites": [], "steps": [], "flips": 0,
          "col_map": {f: f for f in pol50["decisions"]["features"]}, "used_ch": uch,
          "soa_hits": pw["hits"], "soa_misses": pw["misses"], "pruned_total": 0}
    return {"t0": t0, "pol50": pol50, "base_m": base_m, "cat": cat, "store": store, "pw": pw,
            "state": st, "ctx": ctx, "recs": [], "snaps": [], "ms": {}, "used_pairs": set(), "bench": {}}


def _eval_v1000_xgb(pol_f: Mapping[str, Any], soa_cols: Mapping[str, np.ndarray], ctx: Mapping[str, Any]) -> dict[str, Any]:
    F = np.column_stack([soa_cols[f] for f in pol_f["decisions"]["features"]]).astype(np.float32)
    p_xgb = fit_xgb_exact_probs(F, ctx["y"], ctx["sp"] == 0)
    tau = tune_smooth_f1_fast(ctx["y"][ctx["sp"] == 1], p_xgb[ctx["sp"] == 1])
    return _split_metrics_all(p_xgb, tau, ctx)


def _meta_and_bench_1k(run: Mapping[str, Any], pol_f: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    st, recs = run["state"], run["recs"]
    tot_g, tot_ms = len(recs) * POP_SIZE, sum(r["par_ms"] for r in recs)
    meta = {
        "start_version": START_VER, "final_version": int(pol_f["version"]), "n_generations": len(recs),
        "n_accepted_generations": sum(1 for r in recs if r["accepted"]), "pop_size": POP_SIZE,
        "total_genomes_evaluated": tot_g, "cumulative_test_flips": st["flips"],
        "hitchhikers_pruned": st["pruned_total"], "n_final_judgments": len(pol_f["judgments"]),
        "snapshot_versions": [s["iteration"] for s in run["snaps"]],
        "total_wall_seconds": round(time.perf_counter() - run["t0"], 2),
    }
    tb = {**run["bench"], "total_parallel_eval_ms": round(tot_ms, 2),
          "overall_genomes_per_sec": round(tot_g / max(tot_ms / 1000.0, 1e-4), 2),
          "soa_total_hits": st["soa_hits"], "soa_total_misses": st["soa_misses"]}
    return meta, tb


def _peaks_dict(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "best_roc_auc": max(recs, key=lambda r: r["test_auc"]),
        "best_pr_auc": max(recs, key=lambda r: r["test_pr"]),
        "best_log_loss": min(recs, key=lambda r: r["test_ll"]),
    }


def _finalize_1k(run: Mapping[str, Any]) -> dict[str, Any]:
    st, ctx, recs = run["state"], run["ctx"], run["recs"]
    pol_f, p_f, tau_f, steps = st["pol"], st["p"], st["tau"], st["steps"]
    assert validate_policy(pol_f)["ok"]
    soa_f = evaluate_policy_soa(pol_f, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    xgb_m = _eval_v1000_xgb(pol_f, soa_f["columns"], ctx)
    rep = [dict(steps[0]), dict(steps[len(steps) // 2]), dict(steps[-1])] if len(steps) >= 3 else [dict(s) for s in steps]
    loo_f = run_loo_counterfactual_audit(pol_f, rep, ctx, N_ITERS, st["flips"], max_workers=WORKERS)
    te = ctx["sp"] == 2
    diags = build_all_node_diagnostics(pol_f, soa_f["columns"], p_f[te], (p_f[te] >= tau_f).astype(np.int64), ctx)
    meta, tb = _meta_and_bench_1k(run, pol_f)
    return {
        "meta": meta, "throughput_benchmark": tb, "peaks_locked_test": _peaks_dict(recs),
        "baseline_v50_metrics": run["base_m"], "milestone_metrics": run["ms"],
        "final_v1000_residual_metrics": st["m"], "final_v1000_xgb_exact_metrics": xgb_m,
        "final_policy": pol_f, "generations": recs, "error_cluster_snapshots": run["snaps"],
        "loo_audit_top25": {**loo_f, "nodes": loo_f["nodes"][:25]},
        "node_diagnostics_count": len(diags), "node_diagnostics_top25": diags[:25],
    }


def run_evolution_1000iter() -> dict[str, Any]:
    """Execute 1,000-iteration GA + Orthogonal Residual evolution (`v50 -> v1000`)."""
    run, rng = _init_1k_run(), np.random.default_rng(2026)
    _milestone_snapshot(50, run)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for gen in range(1, N_ITERS + 1):
            rec = _run_one_1k_iter(gen, run, rng, pool)
            run["recs"].append(rec)
            ver = START_VER + gen
            if ver in SNAPSHOT_VERS:
                _milestone_snapshot(ver, run)
    return _finalize_1k(run)


def main() -> None:
    bundle = run_evolution_1000iter()
    OUT_POLICY.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_POLICY.write_text(json.dumps(bundle["final_policy"], indent=2), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    m, tb = bundle["meta"], bundle["throughput_benchmark"]
    rf, xf = bundle["final_v1000_residual_metrics"]["test"], bundle["final_v1000_xgb_exact_metrics"]["test"]
    print(f"\nDONE v50->v1000 in {m['total_wall_seconds']}s | acc={m['n_accepted_generations']}/{m['n_generations']} | genomes={m['total_genomes_evaluated']} ({tb['overall_genomes_per_sec']} g/s, {tb['parallel_speedup_x']}x par) | flips={m['cumulative_test_flips']} | nodes={m['n_final_judgments']}", flush=True)
    print(f"v1000 Residual Test: AUC={rf['roc_auc']:.5f} PR={rf['pr_auc']:.5f} LL={rf['log_loss']:.5f} F1={rf['f1']:.4f}", flush=True)
    print(f"v1000 XGB-Exact Test: AUC={xf['roc_auc']:.5f} PR={xf['pr_auc']:.5f} LL={xf['log_loss']:.5f} F1={xf['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
