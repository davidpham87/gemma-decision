"""Genetic Algorithm Ex-Ante Multi-Mutation Engine + Parallel Subset Reduction.

Pure functional genome operators paired with ThreadPoolExecutor parallel
evaluation over a shared zero-copy Struct-of-Arrays (SoA) memo cache and
1-minimal delta-debugging reduction to isolate causal flip-producing edits.
All functions <= 20 lines.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np

from gemma_decision.policy import evaluate_policy_soa, validate_policy
from scripts._apo_goemotions_helpers import compute_flips, compute_split_metrics
from scripts._orth_residual_apo import (
    compute_stability_metrics,
    fit_stability_residual_step,
)
from scripts.apo_policy_50iter import _tune_f1_threshold

TREE_DEPTHS = (3, 4)
TREE_ETAS = (0.22, 0.30, 0.40)
TREE_MIN_LEAVES = (25, 35, 50)


def apply_single_edit(
    pol: dict[str, Any], edit: Mapping[str, Any],
) -> None:
    """Mutate a cloned policy dict in-place with one atomic edit spec."""
    kind, target = edit["kind"], edit["target"]
    if kind == "add_node":
        for cid, cnode in edit.get("extra_children", []):
            pol["judgments"].setdefault(cid, copy.deepcopy(cnode))
            if cid not in pol["decisions"]["features"]:
                pol["decisions"]["features"].append(cid)
        pol["judgments"][target] = copy.deepcopy(edit["node"])
        if target not in pol["decisions"]["features"]:
            pol["decisions"]["features"].append(target)
    elif kind == "tune_temp" and target in pol["judgments"]:
        pol["judgments"][target]["temperature"] = float(edit["value"])
    elif kind == "tune_agg" and target in pol["judgments"]:
        pol["judgments"][target]["child_agg"] = copy.deepcopy(edit["value"])
    elif kind == "drop_node":
        _safe_drop_node(pol, target)


def _safe_drop_node(pol: dict[str, Any], target: str) -> None:
    if target not in pol["judgments"] or len(pol["decisions"]["features"]) <= 4:
        return
    used_by_rubric = any(
        target in node.get("children", [])
        for node in pol["judgments"].values()
        if node.get("kind") == "rubric"
    )
    if not used_by_rubric:
        pol["judgments"].pop(target, None)
        pol["decisions"]["features"] = [f for f in pol["decisions"]["features"] if f != target]


def apply_genome_to_policy(
    base_pol: Mapping[str, Any], genome: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Purely apply a genome's bundle of edits + tree genes to `base_pol`."""
    nxt = copy.deepcopy(dict(base_pol))
    for eid in genome["edits"]:
        if eid in catalog:
            apply_single_edit(nxt, catalog[eid])
    nxt["decisions"]["tree"]["max_depth"] = int(genome["max_depth"])
    nxt["decisions"]["tree"]["min_samples_leaf"] = int(genome["min_leaf"])
    nxt["decisions"]["tree"]["eta"] = float(genome["eta"])
    return nxt


def random_genome(
    catalog_ids: Sequence[str], rng: np.random.Generator, k_min: int = 1, k_max: int = 4,
) -> dict[str, Any]:
    """Sample an ex-ante multi-mutation genome uniformly from the edit catalog."""
    k = int(rng.integers(k_min, min(k_max, len(catalog_ids)) + 1))
    chosen = tuple(sorted(str(x) for x in rng.choice(catalog_ids, size=k, replace=False)))
    return {
        "edits": chosen,
        "max_depth": int(TREE_DEPTHS[int(rng.integers(len(TREE_DEPTHS)))]),
        "min_leaf": int(TREE_MIN_LEAVES[int(rng.integers(len(TREE_MIN_LEAVES)))]),
        "eta": float(TREE_ETAS[int(rng.integers(len(TREE_ETAS)))]),
    }


def crossover_genomes(
    parent_a: Mapping[str, Any], parent_b: Mapping[str, Any], rng: np.random.Generator,
) -> dict[str, Any]:
    """Uniform crossover of two parent genomes' edit sets and tree genes."""
    union = sorted(set(parent_a["edits"]) | set(parent_b["edits"]))
    kept = [e for e in union if float(rng.random()) < 0.55]
    if not kept and union:
        kept = [union[int(rng.integers(len(union)))]]
    return {
        "edits": tuple(kept[:5]),
        "max_depth": int(parent_a["max_depth"] if rng.random() < 0.5 else parent_b["max_depth"]),
        "min_leaf": int(parent_a["min_leaf"] if rng.random() < 0.5 else parent_b["min_leaf"]),
        "eta": float(parent_a["eta"] if rng.random() < 0.5 else parent_b["eta"]),
    }


def mutate_genome(
    genome: Mapping[str, Any], catalog_ids: Sequence[str], rng: np.random.Generator,
) -> dict[str, Any]:
    """Apply multi-point add/swap/drop + tree-gene mutation to a genome."""
    edits = set(genome["edits"])
    avail = [e for e in catalog_ids if e not in edits]
    roll = float(rng.random())
    if avail and (roll < 0.55 or len(edits) == 0):
        edits.add(avail[int(rng.integers(len(avail)))])
    if len(edits) > 1 and roll > 0.35:
        edits.remove(sorted(edits)[int(rng.integers(len(edits)))])
    if avail and roll > 0.72 and len(edits) < 5:
        edits.add(avail[int(rng.integers(len(avail)))])
    return {
        "edits": tuple(sorted(edits)),
        "max_depth": int(TREE_DEPTHS[int(rng.integers(len(TREE_DEPTHS)))] if rng.random() < 0.3 else genome["max_depth"]),
        "min_leaf": int(TREE_MIN_LEAVES[int(rng.integers(len(TREE_MIN_LEAVES)))] if rng.random() < 0.3 else genome["min_leaf"]),
        "eta": float(TREE_ETAS[int(rng.integers(len(TREE_ETAS)))] if rng.random() < 0.35 else genome["eta"]),
    }


def genome_signature(genome: Mapping[str, Any]) -> str:
    return f"{'|'.join(genome['edits'])}@d{genome['max_depth']}l{genome['min_leaf']}e{genome['eta']:.2f}"


def propose_generation_population(
    elites: Sequence[Mapping[str, Any]], catalog_ids: Sequence[str],
    pop_size: int, rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build `pop_size` deduplicated ex-ante genomes via elitism, crossover, and mutation."""
    pop, seen = [], set()
    for g in elites[:2]:
        sig = genome_signature(g)
        if sig not in seen and g["edits"]:
            pop.append(dict(g))
            seen.add(sig)
    attempts = 0
    while len(pop) < pop_size and attempts < pop_size * 12:
        attempts += 1
        cand = _sample_child_genome(elites, catalog_ids, rng)
        sig = genome_signature(cand)
        if cand["edits"] and sig not in seen:
            pop.append(cand)
            seen.add(sig)
    return pop


def _sample_child_genome(
    elites: Sequence[Mapping[str, Any]], catalog_ids: Sequence[str], rng: np.random.Generator,
) -> dict[str, Any]:
    if len(elites) >= 2 and float(rng.random()) < 0.65:
        i, j = rng.choice(len(elites), size=2, replace=False)
        return mutate_genome(crossover_genomes(elites[int(i)], elites[int(j)], rng), catalog_ids, rng)
    if len(elites) >= 1 and float(rng.random()) < 0.45:
        return mutate_genome(elites[int(rng.integers(len(elites)))], catalog_ids, rng)
    return random_genome(catalog_ids, rng, k_min=1, k_max=4)


def prewarm_generation_soa(
    base_pol: Mapping[str, Any], genomes: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, Mapping[str, Any]], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate union of all unseen SoA judgment columns once for the whole generation."""
    t0 = time.perf_counter()
    hits, misses = 0, 0
    resolved: dict[str, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}
    for g in genomes:
        pol = apply_genome_to_policy(base_pol, g, catalog)
        if not validate_policy(pol)["ok"]:
            continue
        res = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
        hits += int(res["hits"])
        misses += int(res["misses"])
        resolved[genome_signature(g)] = (pol, res["columns"])
    return {"prewarm_ms": round((time.perf_counter() - t0) * 1000.0, 2), "hits": hits, "misses": misses, "resolved": resolved}


def _resolve_genome_cols(
    base_pol: Mapping[str, Any], genome: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]], ctx: Mapping[str, Any],
    resolved: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sig = genome_signature(genome)
    if resolved and sig in resolved:
        return resolved[sig]
    pol = apply_genome_to_policy(base_pol, genome, catalog)
    cols = evaluate_policy_soa(pol, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")["columns"]
    return pol, cols


def evaluate_one_genome(
    base_pol: Mapping[str, Any], genome: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]], p_prev: np.ndarray,
    prev_val_ll: float, prev_val_auc: float, prev_tau: float,
    ctx: Mapping[str, Any], resolved: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one multi-mutation genome using pre-resolved zero-copy SoA columns."""
    pol, cols = _resolve_genome_cols(base_pol, genome, catalog, ctx, resolved)
    F = np.column_stack([cols[f] for f in pol["decisions"]["features"]]).astype(np.float32)
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    step = fit_stability_residual_step(
        F[tr], ctx["y"][tr], p_prev, F, tr,
        max_depth=int(genome["max_depth"]), min_leaf=int(genome["min_leaf"]), eta=float(genome["eta"]),
    )
    tau = _tune_f1_threshold(ctx["y"][va], step["p_new"][va])
    return _pack_genome_eval(genome, pol, p_prev, step["p_new"], prev_tau, tau, prev_val_ll, prev_val_auc, ctx)


def _pack_genome_eval(
    genome: Mapping[str, Any], pol: Mapping[str, Any], p_prev: np.ndarray,
    p_new: np.ndarray, prev_tau: float, tau: float, prev_val_ll: float,
    prev_val_auc: float, ctx: Mapping[str, Any],
) -> dict[str, Any]:
    tr, va, te = ctx["sp"] == 0, ctx["sp"] == 1, ctx["sp"] == 2
    metrics = {s: compute_split_metrics(ctx["y"][m], p_new[m], tau) for s, m in (("train", tr), ("val", va), ("test", te))}
    d_ll = prev_val_ll - float(metrics["val"]["log_loss"])
    d_auc = float(metrics["val"]["roc_auc"]) - prev_val_auc
    fitness = d_ll + 0.25 * d_auc - 0.00005 * len(genome["edits"])
    prev_te = (p_prev[te] >= prev_tau).astype(np.int64)
    new_te = (p_new[te] >= tau).astype(np.int64)
    flips_te = compute_flips(ctx["y"][te], prev_te, new_te)
    stab_te = compute_stability_metrics(ctx["y"][te], prev_te, new_te, p_prev[te], p_new[te])
    return {
        "genome": dict(genome), "policy": pol, "p_new": p_new, "tau": tau,
        "metrics": metrics, "fitness": round(float(fitness), 6),
        "flips_test": flips_te, "stability_test": stab_te,
        "n_test_flips": int(flips_te["fp_to_tn"] + flips_te["fn_to_tp"] + flips_te["tp_to_fn"] + flips_te["tn_to_fp"]),
    }


def evaluate_population_parallel(
    base_pol: Mapping[str, Any], genomes: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, Mapping[str, Any]], p_prev: np.ndarray,
    prev_val_ll: float, prev_val_auc: float, prev_tau: float,
    ctx: Mapping[str, Any], max_workers: int | None = None,
    resolved: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate all genomes in parallel using ThreadPoolExecutor over shared SoA cache."""
    workers = max_workers or min(8, os.cpu_count() or 4)
    t0 = time.perf_counter()
    fn = lambda g: evaluate_one_genome(base_pol, g, catalog, p_prev, prev_val_ll, prev_val_auc, prev_tau, ctx, resolved)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fn, genomes))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    results.sort(key=lambda r: -r["fitness"])
    return results, wall_ms


def reduce_winning_genome_parallel(
    base_pol: Mapping[str, Any], winner_ev: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]], p_prev: np.ndarray,
    prev_val_ll: float, prev_val_auc: float, prev_tau: float,
    ctx: Mapping[str, Any],
) -> dict[str, Any]:
    """1-minimal delta-debugging reduction to prune hitchhiker edits & attribute flips."""
    cur_ev, pruned = dict(winner_ev), []
    while len(cur_ev["genome"]["edits"]) > 1:
        edits = list(cur_ev["genome"]["edits"])
        sub_g = [{**cur_ev["genome"], "edits": tuple(e for e in edits if e != rm)} for rm in edits]
        sub_evs, _ = evaluate_population_parallel(base_pol, sub_g, catalog, p_prev, prev_val_ll, prev_val_auc, prev_tau, ctx)
        best_sub = _best_non_degrading_sub(cur_ev, sub_evs)
        if best_sub is None:
            break
        pruned.append((set(edits) - set(best_sub["genome"]["edits"])).pop())
        cur_ev = best_sub
    attr = _attribute_causal_edits(base_pol, cur_ev, catalog, p_prev, prev_val_ll, prev_val_auc, prev_tau, ctx)
    return {"reduced_ev": cur_ev, "pruned_hitchhikers": pruned, "causal_attribution": attr}


def _best_non_degrading_sub(
    cur_ev: Mapping[str, Any], sub_evs: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    cur_ll = float(cur_ev["metrics"]["val"]["log_loss"])
    cur_auc = float(cur_ev["metrics"]["val"]["roc_auc"])
    eligible = [
        ev for ev in sub_evs
        if float(ev["metrics"]["val"]["log_loss"]) <= cur_ll + 1.5e-5
        and float(ev["metrics"]["val"]["roc_auc"]) >= cur_auc - 5e-5
    ]
    return dict(eligible[0]) if eligible else None


def _attribute_causal_edits(
    base_pol: Mapping[str, Any], reduced_ev: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]], p_prev: np.ndarray,
    prev_val_ll: float, prev_val_auc: float, prev_tau: float, ctx: Mapping[str, Any],
) -> list[dict[str, Any]]:
    edits = list(reduced_ev["genome"]["edits"])
    if len(edits) <= 1:
        return [{
            "edit_id": edits[0], "val_ll_impact": round(prev_val_ll - reduced_ev["metrics"]["val"]["log_loss"], 6),
            "causal_test_flips": reduced_ev["n_test_flips"], "flips_test": reduced_ev["flips_test"],
        }] if edits else []
    sub_g = [{**reduced_ev["genome"], "edits": tuple(e for e in edits if e != rm)} for rm in edits]
    sub_evs, _ = evaluate_population_parallel(base_pol, sub_g, catalog, p_prev, prev_val_ll, prev_val_auc, prev_tau, ctx)
    by_rm = { (set(edits) - set(ev["genome"]["edits"])).pop(): ev for ev in sub_evs }
    return [_edit_flip_diff(eid, reduced_ev, by_rm[eid], ctx) for eid in edits]


def _edit_flip_diff(
    eid: str, full_ev: Mapping[str, Any], without_ev: Mapping[str, Any], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    te = ctx["sp"] == 2
    pf = (full_ev["p_new"][te] >= full_ev["tau"]).astype(np.int64)
    pw = (without_ev["p_new"][te] >= without_ev["tau"]).astype(np.int64)
    diff_flips = compute_flips(ctx["y"][te], pw, pf)
    return {
        "edit_id": eid,
        "val_ll_impact": round(float(without_ev["metrics"]["val"]["log_loss"] - full_ev["metrics"]["val"]["log_loss"]), 6),
        "causal_test_flips": int(np.sum(pf != pw)),
        "flips_test": diff_flips,
    }
