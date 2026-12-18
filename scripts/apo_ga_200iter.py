"""200-Iteration Hybrid Policy Evolution (`v50 -> v200`) on GoEmotions Anger.

Combines Strategy A (Gram-Schmidt domain-scoped orthogonal prompts, 25-iter
FN/FP cluster-guided heads, decaying Newton-damped residual trees eta 0.25->0.06
with reg_lambda=15.0) and Strategy B (GA pop_size=8 x 150 iters = 1,200 genomes,
pre-warmed zero-copy SoA + train-quantile store, ThreadPoolExecutor parallelism,
1-minimal delta-debugging reduction, LOO counterfactuals, and 2x2 diagnostics).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import diff_policies, evaluate_policy_soa, validate_policy
from scripts._apo_goemotions_helpers import compute_flips, compute_split_metrics
from scripts._ga_policy_engine import apply_genome_to_policy, propose_generation_population, random_genome
from scripts._node_diagnostics_and_loo import build_all_node_diagnostics, run_loo_counterfactual_audit
from scripts._orth_residual_apo import (
    _logit, _newton_leaf_deltas, _sigmoid, compute_stability_metrics,
    mine_orthogonal_prompt_pairs, orthogonal_residual_direction, orthonormal_basis,
)
from scripts._prosocial_apo_candidates import fit_cluster_guided_heads
from scripts._prosocial_topic_prompts import TOPIC_PROTOTYPES
from scripts.apo_ga_continuation import _add_strategy_and_head_edits, _init_ga_state
from scripts.apo_prosocial_topic_50iter import _policy_emb_basis, _take_dual_cluster_snapshot, _update_policy_modes

OUT_POLICY = _ROOT / "policies/goemotions_anger_200iter.json"
OUT_JSON = _ROOT / "results/goemotions_200iter_evolution.json"
WEBAPP_JSON = _ROOT / "webapp/public/data/goemotions_200iter_evolution.json"
START_VERSION, N_ITERS, POP_SIZE, FINAL_VERSION = 50, 150, 8, 200
ETA_START, ETA_END, REG_LAMBDA, N_BINS = 0.25, 0.06, 15.0, 32
TREE_DEPTHS, TREE_LEAVES, ETA_MULTS = (3, 4), (35, 50, 70), (0.85, 1.0, 1.15)
SNAPSHOT_ITERS = frozenset({50, 75, 100, 125, 150, 175, 200})
ZERO_FLIPS = {"fp_to_tn": 0, "fn_to_tp": 0, "tp_to_fn": 0, "tn_to_fp": 0, "net_correct_gain": 0}
UNIT_STAB = {"correct_preserved_rate": 1.0, "regressions": 0, "gains": 0, "correct_prob_drift": 0.0}


def eta_for_iteration(
    iteration: int, start_it: int = 51, end_it: int = 200,
    eta_hi: float = ETA_START, eta_lo: float = ETA_END,
) -> float:
    """Smooth exponential decay of Newton step size `eta` from 0.25 -> 0.06."""
    frac = float(np.clip((iteration - start_it) / max(end_it - start_it, 1), 0.0, 1.0))
    return round(float(np.clip(eta_hi * ((eta_lo / eta_hi) ** frac), eta_lo, eta_hi)), 5)


def tune_smooth_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Tune binary decision threshold strictly on val via 3-point smoothed F1."""
    grid = np.linspace(0.10, 0.58, 49)
    yv = np.asarray(y_val, dtype=np.int64)
    f1s = np.zeros(len(grid), dtype=np.float64)
    for i, tau in enumerate(grid):
        pr = (p_val >= tau).astype(np.int64)
        tp = int(np.sum((yv == 1) & (pr == 1)))
        den = int(2 * tp + np.sum((yv == 0) & (pr == 1)) + np.sum((yv == 1) & (pr == 0)))
        f1s[i] = (2.0 * tp / den) if den else 0.0
    sm = np.convolve(np.pad(f1s, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return round(float(grid[int(np.argmax(sm))]), 4)


def _register_store_col(store: dict[str, dict[str, np.ndarray]], key: str, col: np.ndarray, tr: np.ndarray) -> None:
    if key in store["col"]:
        return
    edges = np.quantile(col[tr], np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]).astype(np.float32)
    q_all = np.searchsorted(edges, col).astype(np.float32)
    store["col"][key], store["qtr"][key], store["qall"][key] = col, np.ascontiguousarray(q_all[tr]), np.ascontiguousarray(q_all)


def _mine_domain_orth_pairs(pol: Mapping[str, Any], p0: np.ndarray, ctx: Mapping[str, Any], n_each: int = 18) -> list[dict[str, Any]]:
    tr = ctx["sp"] == 0
    X_tr, y_tr, p_tr = ctx["X"][tr], ctx["y"][tr], p0[tr]
    b1 = _policy_emb_basis(pol, ctx["prompts"], ctx["heads"])
    d1, _ = orthogonal_residual_direction(X_tr, y_tr, p_tr, b1)
    p1 = mine_orthogonal_prompt_pairs(d1, ctx["dom_keys"], ctx["dom_mat"], set(), top_k=n_each)
    used = {(x["pos"], x["neg"]) for x in p1}
    b2 = orthonormal_basis(list(b1) + [d1])
    hard = np.abs(y_tr - p_tr) >= float(np.percentile(np.abs(y_tr - p_tr), 75))
    d2, _ = orthogonal_residual_direction(X_tr[hard], y_tr[hard], p_tr[hard], b2)
    return p1 + mine_orthogonal_prompt_pairs(d2, ctx["dom_keys"], ctx["dom_mat"], used, top_k=n_each)


def _build_initial_catalog(pol: Mapping[str, Any], p0: np.ndarray, ctx: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    cat: dict[str, dict[str, Any]] = {}
    _add_strategy_and_head_edits(pol, cat)
    for k, pr in enumerate(_mine_domain_orth_pairs(pol, p0, ctx, n_each=18)):
        jid = f"q_ga200_orth_{k:02d}"
        node = {"kind": "positive_description", "dimension": f"ga200_orth_{k:02d}",
                "question": f"Domain-orth contrast (cos={pr['cos_d_perp']}): {pr['pos'][:60]}?",
                "pos": [pr["pos"]], "neg": [pr["neg"]], "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}}}
        cat[f"add:{jid}"] = {"kind": "add_node", "target": jid, "node": node}
    _add_safe_variants(pol, cat)
    return cat


def _add_safe_variants(pol: Mapping[str, Any], cat: dict[str, dict[str, Any]]) -> None:
    uch = {c for n in pol["judgments"].values() if n["kind"] == "rubric" for c in n["children"]}
    for nid, node in pol["judgments"].items():
        if node["kind"] == "positive_description" and nid not in uch:
            nt = 0.03 if float(node.get("temperature", 0.05)) >= 0.05 else 0.07
            cat[f"temp:{nid}:{nt}"] = {"kind": "tune_temp", "target": nid, "value": nt, "col_key": f"{nid}__t{nt}"}
        elif node["kind"] == "rubric":
            op = "logsumexp" if node["child_agg"]["op"] != "logsumexp" else "mean"
            pms = {"tau": 0.25} if op == "logsumexp" else {}
            cat[f"agg:{nid}:{op}"] = {"kind": "tune_agg", "target": nid, "value": {"op": op, "params": pms}, "col_key": f"{nid}__a{op}"}
        if nid not in uch and nid.startswith(("q_orth_", "ch_cl_")):
            cat[f"drop:{nid}"] = {"kind": "drop_node", "target": nid}


def _build_prewarm_probe(pol50: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    probe = copy.deepcopy(dict(pol50))
    for ed in cat.values():
        k, t = ed["kind"], ed["target"]
        if k == "add_node":
            for cid, cn in ed.get("extra_children", []):
                probe["judgments"].setdefault(cid, copy.deepcopy(cn))
            probe["judgments"].setdefault(t, copy.deepcopy(ed["node"]))
        elif k in ("tune_temp", "tune_agg"):
            n = copy.deepcopy(pol50["judgments"][t])
            n["temperature" if k == "tune_temp" else "child_agg"] = copy.deepcopy(ed["value"])
            probe["judgments"][ed["col_key"]] = n
    return probe


def _prewarm_catalog_store(pol50: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]], ctx: Mapping[str, Any]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    t0 = time.perf_counter()
    soa = evaluate_policy_soa(_build_prewarm_probe(pol50, cat), ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    store: dict[str, dict[str, np.ndarray]] = {"col": {}, "qtr": {}, "qall": {}}
    tr = ctx["sp"] == 0
    for key, arr in soa["columns"].items():
        _register_store_col(store, key, arr, tr)
    return store, {"catalog_prewarm_ms": round((time.perf_counter() - t0) * 1000.0, 2), "catalog_size": len(cat),
                   "prewarm_columns": len(store["col"]), "hits": int(soa["hits"]), "misses": int(soa["misses"])}


def _warm_cluster_heads(specs: Sequence[Mapping[str, Any]], cat: dict[str, dict[str, Any]], store: dict[str, dict[str, np.ndarray]], ctx: dict[str, Any]) -> int:
    added = {}
    for sp in specs:
        hid = sp["id"]
        if hid not in store["col"]:
            ctx["heads"][hid] = sp["head"]
            cat[f"add:{hid}"] = {"kind": "add_node", "target": hid, "node": sp["node"]}
            added[hid] = sp["node"]
    if not added:
        return 0
    mini = {"policy_id": "cluster_probe", "judgments": added, "decisions": {"features": list(added), "modes": {}}}
    soa = evaluate_policy_soa(mini, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    tr = ctx["sp"] == 0
    for hid, arr in soa["columns"].items():
        _register_store_col(store, hid, arr, tr)
    return int(soa["misses"])


def genome_feature_keys(
    base_feats: Sequence[str], base_cmap: Mapping[str, str], uch: frozenset[str],
    genome: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], dict[str, str]]:
    """Resolve active feature list & pre-warmed store keys without policy deepcopy."""
    feats, cmap = list(base_feats), dict(base_cmap)
    for eid in genome["edits"]:
        ed = cat.get(eid)
        if ed is not None:
            _apply_edit_key(feats, cmap, uch, ed)
    return feats, cmap


def _apply_edit_key(
    feats: list[str], cmap: dict[str, str], uch: frozenset[str], ed: Mapping[str, Any],
) -> None:
    k, tgt = ed["kind"], ed["target"]
    if k == "add_node":
        for cid, _ in ed.get("extra_children", []):
            if cid not in cmap:
                feats.append(cid)
                cmap[cid] = cid
        if tgt not in cmap:
            feats.append(tgt)
            cmap[tgt] = tgt
    elif k in ("tune_temp", "tune_agg") and tgt in cmap:
        cmap[tgt] = ed["col_key"]
    elif k == "drop_node" and tgt in cmap and tgt not in uch and len(feats) > 4:
        feats.remove(tgt)
        cmap.pop(tgt, None)


def propose_decay_population(
    elites: Sequence[Mapping[str, Any]], cids: Sequence[str],
    pop_size: int, eta_base: float, rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Propose `pop_size` ex-ante GA genomes bound to the decaying `eta` schedule."""
    raw = propose_generation_population(elites, cids, pop_size, rng) if elites else [
        random_genome(cids, rng, k_min=1, k_max=4) for _ in range(pop_size)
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


def _fit_quant_newton(
    fq_tr: np.ndarray, fq_all: np.ndarray, y_tr: np.ndarray,
    p_prev: np.ndarray, tr: np.ndarray, g: Mapping[str, Any], seed: int,
) -> np.ndarray:
    p_tr = p_prev[tr]
    tree = DecisionTreeRegressor(
        max_depth=int(g["max_depth"]), min_samples_leaf=int(g["min_leaf"]),
        max_features=0.45, random_state=seed,
    )
    tree.fit(fq_tr, (y_tr.astype(np.float32) - p_tr).astype(np.float32))
    deltas = _newton_leaf_deltas(tree.apply(fq_tr), y_tr, p_tr, tree.tree_.node_count, REG_LAMBDA)
    return _sigmoid(_logit(p_prev) + float(g["eta"]) * deltas[tree.apply(fq_all)])


def _eval_genome_fast(genome: Mapping[str, Any], env: Mapping[str, Any]) -> dict[str, Any]:
    feats, cmap = genome_feature_keys(env["feats"], env["cmap"], env["uch"], genome, env["cat"])
    keys = [cmap[f] for f in feats]
    fq_tr = np.column_stack([env["store"]["qtr"][k] for k in keys])
    fq_all = np.column_stack([env["store"]["qall"][k] for k in keys])
    ctx = env["ctx"]
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    p_new = _fit_quant_newton(fq_tr, fq_all, ctx["y"][tr], env["p"], tr, genome, env["seed"])
    return _score_val(genome, env["p"], p_new, env["va"], env["tau"], ctx["y"][va], va, len(keys))


def _score_val(
    g: Mapping[str, Any], p_prev: np.ndarray, p_new: np.ndarray,
    prev_va: Mapping[str, Any], prev_tau: float, y_va: np.ndarray, va: np.ndarray, n_cols: int,
) -> dict[str, Any]:
    p_va = p_new[va]
    tau = tune_smooth_f1_threshold(y_va, p_va)
    v_ll = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6)))
    v_auc = float(roc_auc_score(y_va, p_va))
    ok = y_va == (p_prev[va] >= prev_tau).astype(np.int64)
    pres = float(np.mean(y_va[ok] == (p_va[ok] >= tau).astype(np.int64))) if np.any(ok) else 1.0
    fit = (float(prev_va["log_loss"]) - v_ll) + 0.25 * (v_auc - float(prev_va["roc_auc"])) - 5e-5 * len(g["edits"])
    return {
        "genome": dict(g), "p_new": p_new, "tau": tau, "val_ll": round(v_ll, 6),
        "val_auc": round(v_auc, 6), "val_preserved": round(pres, 5),
        "fitness": round(fit, 6), "soa_hits": n_cols,
    }


def _eval_pop_par(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        evs = list(pool.map(lambda g: _eval_genome_fast(g, env), pop))
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    evs.sort(key=lambda r: -r["fitness"])
    return evs, ms


def _bench_seq_vs_par(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any], par_ms: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    for g in pop:
        _eval_genome_fast(g, env)
    seq_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"pop_size": len(pop), "parallel_wall_ms": par_ms, "estimated_sequential_ms": seq_ms,
            "parallel_speedup_x": round(seq_ms / max(par_ms, 0.1), 2), "genomes_per_sec": round(len(pop) / max(par_ms / 1000.0, 1e-4), 2)}


def _reduce_winner(winner: Mapping[str, Any], env: Mapping[str, Any]) -> dict[str, Any]:
    cur, pruned = dict(winner), []
    while len(cur["genome"]["edits"]) > 1:
        eds = list(cur["genome"]["edits"])
        sub_g = [{**cur["genome"], "edits": tuple(e for e in eds if e != rm)} for rm in eds]
        sub_evs, _ = _eval_pop_par(sub_g, env)
        elig = [e for e in sub_evs if e["val_ll"] <= cur["val_ll"] + 1.5e-5 and e["val_auc"] >= cur["val_auc"] - 5e-5]
        if not elig:
            break
        pruned.append((set(eds) - set(elig[0]["genome"]["edits"])).pop())
        cur = dict(elig[0])
    return {"reduced_ev": cur, "pruned_hitchhikers": pruned, "causal_attribution": _attribute_edits(cur, env)}


def _attribute_edits(red_ev: Mapping[str, Any], env: Mapping[str, Any]) -> list[dict[str, Any]]:
    eds, ctx = list(red_ev["genome"]["edits"]), env["ctx"]
    te = ctx["sp"] == 2
    pf = (red_ev["p_new"][te] >= red_ev["tau"]).astype(np.int64)
    if len(eds) <= 1:
        pp = (env["p"][te] >= env["tau"]).astype(np.int64)
        return [{"edit_id": eds[0], "val_ll_impact": round(float(env["va"]["log_loss"]) - red_ev["val_ll"], 6),
                 "causal_test_flips": int(np.sum(pf != pp)), "flips_test": compute_flips(ctx["y"][te], pp, pf)}] if eds else []
    sub_g = [{**red_ev["genome"], "edits": tuple(e for e in eds if e != rm)} for rm in eds]
    sub_evs, _ = _eval_pop_par(sub_g, env)
    by_rm = {(set(eds) - set(e["genome"]["edits"])).pop(): e for e in sub_evs}
    return [
        {"edit_id": eid, "val_ll_impact": round(float(by_rm[eid]["val_ll"]) - float(red_ev["val_ll"]), 6),
         "causal_test_flips": int(np.sum(pf != (by_rm[eid]["p_new"][te] >= by_rm[eid]["tau"]).astype(np.int64))),
         "flips_test": compute_flips(ctx["y"][te], (by_rm[eid]["p_new"][te] >= by_rm[eid]["tau"]).astype(np.int64), pf)}
        for eid in eds
    ]


def _split_metrics_all(p_all: np.ndarray, tau: float, ctx: Mapping[str, Any]) -> dict[str, Any]:
    return {s: compute_split_metrics(ctx["y"][ctx["sp"] == i], p_all[ctx["sp"] == i], tau) for s, i in (("train", 0), ("val", 1), ("test", 2))}


def _snapshot_and_refresh(it: int, run: dict[str, Any]) -> int:
    st, ctx = run["state"], run["ctx"]
    snap_tr, snap_pub = _take_dual_cluster_snapshot(it, st["p"], st["tau"], ctx)
    run["snaps"].append(snap_pub)
    if it >= FINAL_VERSION:
        return 0
    tr = ctx["sp"] == 0
    basis = _policy_emb_basis(st["pol"], ctx["prompts"], ctx["heads"])
    specs = fit_cluster_guided_heads(it, snap_tr, ctx["X"][tr], ctx["y"][tr], basis)
    return _warm_cluster_heads(specs, run["cat"], run["store"], ctx)


def _apply_accepted_state(state: dict[str, Any], cur_pol: Mapping[str, Any], red: Mapping[str, Any], cat: dict[str, dict[str, Any]], ctx: Mapping[str, Any], ver: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    rev = red["reduced_ev"]
    nxt = _update_policy_modes(apply_genome_to_policy(cur_pol, rev["genome"], cat), rev["tau"], len(state["steps"]) + 1)
    nxt["parent_version"], nxt["version"] = int(cur_pol["version"]), ver
    assert validate_policy(nxt)["ok"], f"Invalid policy at v{ver}"
    te = ctx["sp"] == 2
    pr0, pr1 = (state["p"][te] >= state["tau"]).astype(np.int64), (rev["p_new"][te] >= rev["tau"]).astype(np.int64)
    fl, st = compute_flips(ctx["y"][te], pr0, pr1), compute_stability_metrics(ctx["y"][te], pr0, pr1, state["p"][te], rev["p_new"][te])
    nfl = int(fl["fp_to_tn"] + fl["fn_to_tp"] + fl["tp_to_fn"] + fl["tn_to_fp"])
    _, cmap = genome_feature_keys(cur_pol["decisions"]["features"], state["col_map"], state["used_ch"], rev["genome"], cat)
    uch = frozenset(c for n in nxt["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    state.update({"pol": nxt, "col_map": cmap, "used_ch": uch, "elites": [], "p": rev["p_new"], "tau": rev["tau"], "m": _split_metrics_all(rev["p_new"], rev["tau"], ctx)})
    state["flips"] += nfl
    state["steps"].append({k: rev["genome"][k] for k in ("max_depth", "min_leaf", "eta")})
    for eid in rev["genome"]["edits"]:
        if len(cat) > 8:
            cat.pop(eid, None)
    return nxt, fl, st, nfl


def _pack_gen(
    meta_g: Mapping[str, Any], winner: Mapping[str, Any], red: Mapping[str, Any] | None,
    cur_pol: Mapping[str, Any], nxt_pol: Mapping[str, Any],
    fl: Mapping[str, Any], st: Mapping[str, Any], nfl: int, state: Mapping[str, Any],
) -> dict[str, Any]:
    acc = bool(meta_g["accepted"])
    ev = red["reduced_ev"] if (acc and red) else winner
    return {
        **meta_g, "genomes_per_sec": round(meta_g["pop_size"] / max(meta_g["parallel_eval_ms"] / 1000.0, 1e-4), 2),
        "raw_winner_edits": list(winner["genome"]["edits"]), "reduced_edits": list(ev["genome"]["edits"]) if acc else [],
        "pruned_hitchhikers": red["pruned_hitchhikers"] if (acc and red) else [],
        "causal_attribution": red["causal_attribution"] if (acc and red) else [],
        "tree_genes": {k: ev["genome"][k] for k in ("max_depth", "min_leaf", "eta")},
        "metrics": state["m"], "flips_test": fl, "stability_test": st,
        "n_test_flips": nfl if acc else 0, "cumulative_test_flips": state["flips"],
        "n_judgments": len(nxt_pol["judgments"]), "diff": diff_policies(cur_pol, nxt_pol) if acc else None,
    }


def _run_one_iter(gen: int, run: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any] | None]:
    state, cat, ver = run["state"], run["cat"], START_VERSION + gen
    cur_pol, eta_b = state["pol"], eta_for_iteration(ver)
    pop = propose_decay_population(state["elites"], sorted(cat.keys()), POP_SIZE, eta_b, rng)
    env = {"feats": cur_pol["decisions"]["features"], "cmap": state["col_map"], "uch": state["used_ch"],
           "cat": cat, "store": run["store"], "p": state["p"], "va": state["m"]["val"], "tau": state["tau"], "ctx": run["ctx"], "seed": 42 + gen}
    evs, par_ms = _eval_pop_par(pop, env)
    state["soa_hits"] += sum(e["soa_hits"] for e in evs)
    bench = _bench_seq_vs_par(pop, env, par_ms) if gen == 1 else None
    d_ll, d_auc = float(evs[0]["val_ll"]) - float(state["m"]["val"]["log_loss"]), float(evs[0]["val_auc"]) - float(state["m"]["val"]["roc_auc"])
    acc = float(evs[0]["val_preserved"]) >= 0.985 and ((d_ll < -1.5e-5) or (d_ll <= 5e-5 and d_auc > 1.5e-4))
    state["elites"] = [e["genome"] for e in evs[:4 if acc else 3]]
    red = _reduce_winner(evs[0], env) if acc else None
    if acc and red:
        nxt, fl, st, nfl = _apply_accepted_state(state, cur_pol, red, cat, run["ctx"], ver)
    else:
        nxt, fl, st, nfl = {**copy.deepcopy(cur_pol), "parent_version": int(cur_pol["version"]), "version": ver}, dict(ZERO_FLIPS), dict(UNIT_STAB), 0
        state["pol"] = nxt
    mg = {"generation": gen, "version": ver, "eta_schedule": eta_b, "accepted": acc, "pop_size": len(pop), "parallel_eval_ms": par_ms}
    return _pack_gen(mg, evs[0], red, cur_pol, nxt, fl, st, nfl, state), bench


def _log_milestone(ver: int, run: dict[str, Any]) -> None:
    st = run["state"]
    mt, el = st["m"]["test"], round(time.perf_counter() - run["t0"], 1)
    run["ms"][f"v{ver}"] = {"version": ver, "n_judgments": len(st["pol"]["judgments"]),
                            "cumulative_test_flips": st["flips"], "eta": eta_for_iteration(max(ver, 51)),
                            "elapsed_s": el, "metrics": st["m"]}
    print(f"[v{ver:3d} | {el:5.1f}s] Test AUC={mt['roc_auc']:.5f} LL={mt['log_loss']:.5f} F1={mt['f1']:.4f} flips={st['flips']} nodes={len(st['pol']['judgments'])}", flush=True)


def _init_run() -> dict[str, Any]:
    t0 = time.perf_counter()
    pol50, p0, _, _, ctx = _init_ga_state()
    ctx["topic_vecs"] = {tid: ctx["prompts"][txt] for tid, txt in TOPIC_PROTOTYPES.items()}
    tau0 = tune_smooth_f1_threshold(ctx["y"][ctx["sp"] == 1], p0[ctx["sp"] == 1])
    base_m = _split_metrics_all(p0, tau0, ctx)
    cat = _build_initial_catalog(pol50, p0, ctx)
    store, pw = _prewarm_catalog_store(pol50, cat, ctx)
    uch = frozenset(c for n in pol50["judgments"].values() if n["kind"] == "rubric" for c in n["children"])
    state = {"pol": copy.deepcopy(pol50), "p": p0, "tau": tau0, "m": base_m, "elites": [], "steps": [], "flips": 0,
             "col_map": {f: f for f in pol50["decisions"]["features"]}, "used_ch": uch, "soa_hits": pw["hits"], "soa_misses": pw["misses"]}
    return {"t0": t0, "pol50": pol50, "base_m": base_m, "cat": cat, "store": store, "pw": pw,
            "state": state, "ctx": ctx, "recs": [], "snaps": [], "ms": {}, "loo_25": None, "bench": {}}


def _meta_and_bench(run: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    st, recs, pw, loo = run["state"], run["recs"], run["pw"], run["loo_25"]
    tot_g, tot_ms = sum(r["pop_size"] for r in recs), sum(r["parallel_eval_ms"] for r in recs)
    trig = loo["trigger_generation"] if loo else None
    meta = {
        "base_policy": "policies/goemotions_anger_prosocial_v50.json", "start_version": int(run["pol50"]["version"]),
        "final_version": int(st["pol"]["version"]), "n_generations": len(recs),
        "n_accepted_generations": sum(1 for r in recs if r["accepted"]), "pop_size": POP_SIZE,
        "total_genomes_evaluated": tot_g, "eta_schedule": {"start": ETA_START, "end": ETA_END, "reg_lambda": REG_LAMBDA},
        "snapshot_iterations": [s["iteration"] for s in run["snaps"]], "cumulative_test_flips": st["flips"],
        "flip_audit_triggered": loo is not None, "flip_audit_trigger_gen": trig,
        "flip_audit_trigger_version": (START_VERSION + trig) if trig is not None else None,
        "total_wall_seconds": round(time.perf_counter() - run["t0"], 2),
    }
    tb = {**run["bench"], "catalog_prewarm_ms": pw["catalog_prewarm_ms"], "catalog_size": pw["catalog_size"],
          "total_parallel_eval_ms": round(tot_ms, 2), "overall_genomes_per_sec": round(tot_g / max(tot_ms / 1000.0, 1e-4), 2),
          "soa_total_hits": st["soa_hits"], "soa_total_misses": st["soa_misses"]}
    return meta, tb


def _finalize_bundle(run: Mapping[str, Any]) -> dict[str, Any]:
    st, ctx = run["state"], run["ctx"]
    pol_f, p_f, tau_f, steps = st["pol"], st["p"], st["tau"], st["steps"]
    rep = [dict(s) for s in steps] if len(steps) <= 3 else [dict(steps[0]), dict(steps[len(steps) // 2]), dict(steps[-1])]
    loo_f = run_loo_counterfactual_audit(pol_f, rep, ctx, N_ITERS, st["flips"], max_workers=4)
    soa_f = evaluate_policy_soa(pol_f, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    te = ctx["sp"] == 2
    diags = build_all_node_diagnostics(pol_f, soa_f["columns"], p_f[te], (p_f[te] >= tau_f).astype(np.int64), ctx)
    meta, tb = _meta_and_bench(run)
    return {
        "meta": meta, "throughput_benchmark": tb, "baseline_v50_metrics": run["base_m"],
        "milestone_metrics": dict(run["ms"]), "final_ga_metrics": st["m"],
        "v50_policy": run["pol50"], "final_policy": pol_f, "generations": list(run["recs"]),
        "error_cluster_snapshots": list(run["snaps"]), "loo_audit_at_25_flips": run["loo_25"] or loo_f,
        "loo_audit_final": loo_f, "node_diagnostics": diags,
    }


def run_evolution_200iter() -> dict[str, Any]:
    """Execute full 200-iteration hybrid evolution (`v50 -> v200`)."""
    run, rng = _init_run(), np.random.default_rng(2026)
    st = run["state"]
    st["soa_misses"] += _snapshot_and_refresh(50, run)
    _log_milestone(50, run)
    for gen in range(1, N_ITERS + 1):
        rec, maybe_b = _run_one_iter(gen, run, rng)
        run["recs"].append(rec)
        if maybe_b is not None:
            run["bench"] = maybe_b
        ver = START_VERSION + gen
        if run["loo_25"] is None and st["flips"] >= 25:
            steps = st["steps"]
            rep = [dict(s) for s in steps] if len(steps) <= 3 else [dict(steps[0]), dict(steps[len(steps) // 2]), dict(steps[-1])]
            run["loo_25"] = run_loo_counterfactual_audit(st["pol"], rep, run["ctx"], gen, st["flips"], max_workers=4)
        if ver in SNAPSHOT_ITERS:
            st["soa_misses"] += _snapshot_and_refresh(ver, run)
            _log_milestone(ver, run)
    return _finalize_bundle(run)


def main() -> None:
    bundle = run_evolution_200iter()
    for path in (OUT_POLICY, OUT_JSON, WEBAPP_JSON):
        path.parent.mkdir(parents=True, exist_ok=True)
    OUT_POLICY.write_text(json.dumps(bundle["final_policy"], indent=2), encoding="utf-8")
    raw = json.dumps(bundle, indent=2)
    OUT_JSON.write_text(raw, encoding="utf-8")
    WEBAPP_JSON.write_text(raw, encoding="utf-8")
    tb, m = bundle["throughput_benchmark"], bundle["meta"]
    print(f"DONE v{m['start_version']}->v{m['final_version']} in {m['total_wall_seconds']}s | acc={m['n_accepted_generations']}/{m['n_generations']} | genomes={m['total_genomes_evaluated']} ({tb['overall_genomes_per_sec']} g/s, {tb['parallel_speedup_x']}x par) | flips={m['cumulative_test_flips']} (25-flip@v{m['flip_audit_trigger_version']})", flush=True)


if __name__ == "__main__":
    main()
