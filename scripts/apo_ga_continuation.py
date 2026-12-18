"""Genetic Algorithm Continuation from Iteration 50 (`v50 -> GA Generations`).

Strategy:
1. Start from `policies/goemotions_anger_prosocial_v50.json` (22 judgments).
2. Ex-ante GA proposes `pop_size=16` multi-mutation genomes per generation
   (crossover + multi-point mutations over add_node, rubrics, sibling heads,
   domain-orthogonal prompts, temperature/aggregator tweaks, and node pruning).
3. Pre-warm shared SoA column cache once per generation, then evaluate all
   genomes in parallel (`ThreadPoolExecutor`) with zero-copy cache sharing.
4. Apply 1-minimal delta-debugging reduction in parallel on every winning
   bundle to prune hitchhikers and attribute exact causal flips per edit.
5. Trigger Parallel Leave-One-Node-Out (LOO) Node Importance & Counterfactual
   Flip Audit as soon as cumulative test flips >= 25, plus compute the 2x2
   (Choice + / Choice -) x (High Confidence / Low Confidence) diagnostic matrix
   for every active node.
"""

from __future__ import annotations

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

from gemma_decision.policy import diff_policies, evaluate_policy_soa, validate_policy
from scripts._apo_goemotions_helpers import GOEMOTIONS_LABELS, compute_split_metrics
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._ga_policy_engine import (
    evaluate_one_genome,
    evaluate_population_parallel,
    prewarm_generation_soa,
    propose_generation_population,
    random_genome,
    reduce_winning_genome_parallel,
)
from scripts._node_diagnostics_and_loo import (
    build_all_node_diagnostics,
    run_loo_counterfactual_audit,
)
from scripts._orth_residual_apo import (
    fit_orthogonal_residual_head,
    gram_schmidt_residualize,
    mine_orthogonal_prompt_pairs,
    orthogonal_residual_direction,
)
from scripts._policy_apo_pool import HEAD_BOUNDARY_SPECS
from scripts._prosocial_topic_prompts import (
    TOPIC_PROTOTYPES,
    build_new_strategy_judgments,
    build_new_strategy_rubrics,
)
from scripts.apo_goemotions_audit import load_prompt_lookup
from scripts.apo_policy_50iter import _tune_f1_threshold, fit_train_contrastive_heads
from scripts.apo_prosocial_topic_50iter import (
    ALL_PROMPT_PATHS,
    DOMAIN_PROMPT_PATHS,
    _policy_emb_basis,
    load_goemotions_with_train_texts,
)

V50_POLICY_PATH = _ROOT / "policies/goemotions_anger_prosocial_v50.json"
OUT_POLICY = _ROOT / "policies/goemotions_anger_ga_final.json"
OUT_JSON = _ROOT / "results/goemotions_ga_continuation.json"
WEBAPP_JSON = _ROOT / "webapp/public/data/goemotions_ga_continuation.json"


def _fit_topic_contrast_head(
    X_tr: np.ndarray, y_tr: np.ndarray, topic_vec: np.ndarray,
    is_fp: bool, emb_basis: np.ndarray,
) -> dict[str, Any]:
    sims = X_tr @ topic_vec
    near = sims >= float(np.percentile(sims, 90))
    pos_m = (y_tr == 1) if is_fp else ((y_tr == 1) & near)
    neg_m = ((y_tr == 0) & near) if is_fp else (y_tr == 0)
    mask = pos_m | neg_m
    clf = LogisticRegression(alpha=1.0, max_iter=250, random_state=42)
    clf.fit(X_tr[mask], pos_m[mask].astype(np.int64))
    w_perp, _ = gram_schmidt_residualize(np.asarray(clf.coef_[0], np.float32), emb_basis)
    return {"w": w_perp, "b": float(-np.median(X_tr @ w_perp))}


def _reconstruct_missing_v50_heads(
    pol: Mapping[str, Any], heads: dict[str, dict[str, Any]],
    X_tr: np.ndarray, y_tr: np.ndarray, prompts: Mapping[str, np.ndarray],
) -> None:
    """Deterministically reconstruct train-only weights for dynamic v50 heads."""
    topic_map = {k.replace("topic_", ""): prompts[v] for k, v in TOPIC_PROTOTYPES.items()}
    p_base = np.full(len(y_tr), float(np.mean(y_tr)), dtype=np.float32)
    for nid, node in pol["judgments"].items():
        if node["kind"] != "contrastive_head" or nid in heads:
            continue
        basis = _policy_emb_basis(pol, prompts, heads)
        if "orth_res" in nid:
            heads[nid], _ = fit_orthogonal_residual_head(X_tr, y_tr, p_base, basis)
        else:
            t_vec = next((v for tk, v in topic_map.items() if tk[:8] in nid), topic_map["direct_personal_feud"])
            heads[nid] = _fit_topic_contrast_head(X_tr, y_tr, t_vec, "_fp" in nid, basis)


def _add_strategy_and_head_edits(
    pol: Mapping[str, Any], catalog: dict[str, dict[str, Any]],
) -> None:
    jmap = dict(build_new_strategy_judgments())
    for jid, node in build_new_strategy_judgments():
        if jid not in pol["judgments"]:
            catalog[f"add:{jid}"] = {"kind": "add_node", "target": jid, "node": node}
    for rid, rnode in build_new_strategy_rubrics():
        if rid not in pol["judgments"]:
            extra = [(c, jmap[c]) for c in rnode["children"] if c not in pol["judgments"] and c in jmap]
            catalog[f"add:{rid}"] = {"kind": "add_node", "target": rid, "node": rnode, "extra_children": extra}
    for hid, pos_l, neg_l, _ in HEAD_BOUNDARY_SPECS:
        if hid not in pol["judgments"]:
            catalog[f"add:{hid}"] = {
                "kind": "add_node", "target": hid,
                "node": {"kind": "contrastive_head", "dimension": f"{pos_l}_vs_{neg_l}",
                         "question": f"{pos_l} vs {neg_l} boundary (train-only linear head)?",
                         "pos_label": pos_l, "neg_label": neg_l, "chunk_agg": {"op": "max", "params": {}}},
            }


def _add_orth_and_tuning_edits(
    pol: Mapping[str, Any], p_cur: np.ndarray, ctx: Mapping[str, Any],
    catalog: dict[str, dict[str, Any]],
) -> None:
    tr = ctx["sp"] == 0
    basis = _policy_emb_basis(pol, ctx["prompts"], ctx["heads"])
    d_perp, _ = orthogonal_residual_direction(ctx["X"][tr], ctx["y"][tr], p_cur[tr], basis)
    pairs = mine_orthogonal_prompt_pairs(d_perp, ctx["dom_keys"], ctx["dom_mat"], set(), top_k=6)
    for k, pr in enumerate(pairs):
        jid = f"q_ga_orth_{k}"
        catalog[f"add:{jid}"] = {
            "kind": "add_node", "target": jid,
            "node": {"kind": "positive_description", "dimension": f"ga_orth_{k}",
                     "question": f"GA orthogonal contrast (cos={pr['cos_d_perp']}): {pr['pos'][:64]}?",
                     "pos": [pr["pos"]], "neg": [pr["neg"]],
                     "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}}},
        }
    _add_tune_and_prune_edits(pol, catalog)


def _add_tune_and_prune_edits(
    pol: Mapping[str, Any], catalog: dict[str, dict[str, Any]],
) -> None:
    used_children = {c for n in pol["judgments"].values() if n["kind"] == "rubric" for c in n["children"]}
    for nid, node in pol["judgments"].items():
        if node["kind"] == "positive_description":
            cur_t = float(node.get("temperature", 0.05))
            nt = 0.03 if cur_t >= 0.05 else 0.07
            catalog[f"temp:{nid}:{nt}"] = {"kind": "tune_temp", "target": nid, "value": nt}
        elif node["kind"] == "rubric":
            nxt_op = "logsumexp" if node["child_agg"]["op"] != "logsumexp" else "mean"
            params = {"tau": 0.25} if nxt_op == "logsumexp" else {}
            catalog[f"agg:{nid}:{nxt_op}"] = {"kind": "tune_agg", "target": nid, "value": {"op": nxt_op, "params": params}}
        if nid not in used_children and nid.startswith(("q_orth_", "ch_cl_")):
            catalog[f"drop:{nid}"] = {"kind": "drop_node", "target": nid}


def _fit_v50_baseline(
    pol50: Mapping[str, Any], ctx: Mapping[str, Any],
) -> tuple[np.ndarray, float, dict[str, Any]]:
    tr, va, te = ctx["sp"] == 0, ctx["sp"] == 1, ctx["sp"] == 2
    soa = evaluate_policy_soa(pol50, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    F = np.column_stack([soa["columns"][f] for f in pol50["decisions"]["features"]]).astype(np.float32)
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(F[tr], ctx["y"][tr])
    p0 = clf.predict_proba(F)[:, 1].astype(np.float32)
    tau0 = _tune_f1_threshold(ctx["y"][va], p0[va])
    base_m = {s: compute_split_metrics(ctx["y"][m], p0[m], tau0) for s, m in (("train", tr), ("val", va), ("test", te))}
    return p0, tau0, base_m


def _init_ga_state() -> tuple[dict[str, Any], np.ndarray, float, dict[str, Any], dict[str, Any]]:
    data = load_goemotions_with_train_texts()
    prompts, dom_prompts = load_prompt_lookup(ALL_PROMPT_PATHS), load_prompt_lookup(DOMAIN_PROMPT_PATHS)
    heads = fit_train_contrastive_heads(data["X"], data["y"], data["labels_28"], data["splits"])
    pol50 = json.loads(V50_POLICY_PATH.read_text(encoding="utf-8"))
    tr = data["splits"] == 0
    _reconstruct_missing_v50_heads(pol50, heads, data["X"][tr], data["y"][tr], prompts)
    dom_keys = sorted(k for k in dom_prompts.keys() if check_positive_choice_lint(k)["ok"])
    ctx = {
        "X": data["X"], "y": data["y"], "sp": data["splits"], "l28": data["labels_28"],
        "texts_train": data["texts_train"], "texts_test": data["texts_test"],
        "label_names": GOEMOTIONS_LABELS, "prompts": prompts, "heads": heads,
        "memo": {}, "dom_keys": dom_keys,
        "dom_mat": np.stack([dom_prompts[k] for k in dom_keys], axis=0).astype(np.float32),
    }
    p0, tau0, base_m = _fit_v50_baseline(pol50, ctx)
    return pol50, p0, tau0, base_m, ctx


def _benchmark_seq_vs_parallel(
    pol: Mapping[str, Any], pop: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, Mapping[str, Any]], p_cur: np.ndarray,
    val_ll: float, val_auc: float, tau: float, ctx: Mapping[str, Any],
    par_ms: float, resolved: Mapping[str, Any],
) -> dict[str, Any]:
    sample = pop[:min(6, len(pop))]
    t0 = time.perf_counter()
    for g in sample:
        evaluate_one_genome(pol, g, catalog, p_cur, val_ll, val_auc, tau, ctx, resolved)
    seq_est_ms = (time.perf_counter() - t0) * 1000.0 * (len(pop) / max(len(sample), 1))
    return {
        "pop_size": len(pop), "parallel_wall_ms": par_ms,
        "estimated_sequential_ms": round(seq_est_ms, 2),
        "parallel_speedup_x": round(seq_est_ms / max(par_ms, 0.1), 2),
        "genomes_per_sec": round(len(pop) / max(par_ms / 1000.0, 1e-4), 2),
    }


def _record_generation(
    gen: int, pop_size: int, prewarm: Mapping[str, Any], par_ms: float,
    winner: Mapping[str, Any], red: Mapping[str, Any] | None, accepted: bool,
    cur_pol: Mapping[str, Any], next_pol: Mapping[str, Any], cum_flips: int,
) -> dict[str, Any]:
    ev = red["reduced_ev"] if (accepted and red) else winner
    pw_pub = {k: v for k, v in prewarm.items() if k != "resolved"}
    return {
        "generation": gen, "version": int(next_pol["version"]), "accepted": accepted,
        "pop_size": pop_size, "prewarm": pw_pub, "parallel_eval_ms": par_ms,
        "genomes_per_sec": round(pop_size / max(par_ms / 1000.0, 1e-4), 2),
        "raw_winner_edits": list(winner["genome"]["edits"]),
        "reduced_edits": list(ev["genome"]["edits"]) if accepted else [],
        "pruned_hitchhikers": red["pruned_hitchhikers"] if (accepted and red) else [],
        "causal_attribution": red["causal_attribution"] if (accepted and red) else [],
        "tree_genes": {k: ev["genome"][k] for k in ("max_depth", "min_leaf", "eta")},
        "metrics": ev["metrics"], "flips_test": ev["flips_test"], "stability_test": ev["stability_test"],
        "n_test_flips": ev["n_test_flips"] if accepted else 0, "cumulative_test_flips": cum_flips,
        "diff": diff_policies(cur_pol, next_pol) if accepted else None,
    }


def _should_accept_ga(cur_va: Mapping[str, Any], cand_va: Mapping[str, Any]) -> bool:
    d_ll = float(cand_va["log_loss"]) - float(cur_va["log_loss"])
    d_auc = float(cand_va["roc_auc"]) - float(cur_va["roc_auc"])
    return (d_ll < -2e-5) or (d_ll <= 1.5e-4 and d_auc > 1e-4)


def _build_gen_catalog(pol: Mapping[str, Any], p_cur: np.ndarray, ctx: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    _add_strategy_and_head_edits(pol, catalog)
    _add_orth_and_tuning_edits(pol, p_cur, ctx, catalog)
    return catalog


def _run_one_ga_gen(
    gen: int, state: dict[str, Any], pop_size: int, rng: np.random.Generator, ctx: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    cur_pol, p_cur, tau_cur, cur_m = state["pol"], state["p"], state["tau"], state["m"]
    catalog = _build_gen_catalog(cur_pol, p_cur, ctx)
    cids = sorted(catalog.keys())
    pop = propose_generation_population(state["elites"], cids, pop_size, rng) if state["elites"] else [random_genome(cids, rng) for _ in range(pop_size)]
    pw = prewarm_generation_soa(cur_pol, pop, catalog, ctx)
    evs, par_ms = evaluate_population_parallel(cur_pol, pop, catalog, p_cur, cur_m["val"]["log_loss"], cur_m["val"]["roc_auc"], tau_cur, ctx, resolved=pw["resolved"])
    bench = _benchmark_seq_vs_parallel(cur_pol, pop, catalog, p_cur, cur_m["val"]["log_loss"], cur_m["val"]["roc_auc"], tau_cur, ctx, par_ms, pw["resolved"]) if gen == 1 else None
    winner = evs[0]
    acc = _should_accept_ga(cur_m["val"], winner["metrics"]["val"])
    red = reduce_winning_genome_parallel(cur_pol, winner, catalog, p_cur, cur_m["val"]["log_loss"], cur_m["val"]["roc_auc"], tau_cur, ctx) if acc else None
    nxt_pol = copy.deepcopy(red["reduced_ev"]["policy"] if (acc and red) else cur_pol)
    nxt_pol["parent_version"], nxt_pol["version"] = cur_pol["version"], int(cur_pol["version"]) + 1
    _apply_gen_state_update(state, nxt_pol, evs, red, acc)
    print(f"[GA gen {gen:2d}] acc={acc} par={par_ms:.0f}ms cum_flips={state['flips']} te_auc={state['m']['test']['roc_auc']:.5f}", flush=True)
    return _record_generation(gen, len(pop), pw, par_ms, winner, red, acc, cur_pol, nxt_pol, state["flips"]), bench


def _apply_gen_state_update(
    state: dict[str, Any], nxt_pol: dict[str, Any], evs: Sequence[Mapping[str, Any]],
    red: Mapping[str, Any] | None, acc: bool,
) -> None:
    state["pol"] = nxt_pol
    state["elites"] = [e["genome"] for e in evs[:4 if acc else 3]]
    if acc and red:
        rev = red["reduced_ev"]
        state["p"], state["tau"], state["m"] = rev["p_new"], rev["tau"], rev["metrics"]
        state["flips"] += int(rev["n_test_flips"])
        state["steps"].append({k: rev["genome"][k] for k in ("max_depth", "min_leaf", "eta")})


def _run_ga_loop(
    pol0: dict[str, Any], p0: np.ndarray, tau0: float, base_m: dict[str, Any],
    ctx: dict[str, Any], n_gens: int = 12, pop_size: int = 16, flip_trigger: int = 25,
) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    state = {"pol": copy.deepcopy(pol0), "p": p0, "tau": tau0, "m": base_m, "elites": [], "steps": [], "flips": 0}
    gen_recs, loo_25, bench = [], None, {}
    for gen in range(1, n_gens + 1):
        rec, maybe_bench = _run_one_ga_gen(gen, state, pop_size, rng, ctx)
        gen_recs.append(rec)
        if maybe_bench is not None:
            bench = maybe_bench
        if loo_25 is None and state["flips"] >= flip_trigger:
            loo_25 = run_loo_counterfactual_audit(state["pol"], state["steps"], ctx, gen, state["flips"])
    return _finalize_ga_bundle(pol0, state, base_m, gen_recs, loo_25, bench, ctx)


def _ga_meta_and_bench(
    pol0: Mapping[str, Any], state: Mapping[str, Any], gen_recs: Sequence[Mapping[str, Any]],
    loo_25: Mapping[str, Any] | None, bench: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    total_evals = sum(r["pop_size"] for r in gen_recs)
    total_ms = sum(r["parallel_eval_ms"] for r in gen_recs)
    meta = {
        "base_policy": "policies/goemotions_anger_prosocial_v50.json",
        "start_version": int(pol0["version"]), "final_version": int(state["pol"]["version"]),
        "n_generations": len(gen_recs), "n_accepted_generations": sum(1 for r in gen_recs if r["accepted"]),
        "total_genomes_evaluated": total_evals, "cumulative_test_flips": state["flips"],
        "flip_audit_triggered": loo_25 is not None,
        "flip_audit_trigger_gen": loo_25["trigger_generation"] if loo_25 else None,
    }
    tb = {**bench, "total_parallel_eval_ms": round(total_ms, 2),
          "overall_genomes_per_sec": round(total_evals / max(total_ms / 1000.0, 1e-4), 2),
          "soa_total_hits": sum(r["prewarm"]["hits"] for r in gen_recs),
          "soa_total_misses": sum(r["prewarm"]["misses"] for r in gen_recs)}
    return meta, tb


def _finalize_ga_bundle(
    pol0: Mapping[str, Any], state: Mapping[str, Any], base_m: Mapping[str, Any],
    gen_recs: Sequence[Mapping[str, Any]], loo_25: dict[str, Any] | None,
    bench: Mapping[str, Any], ctx: Mapping[str, Any],
) -> dict[str, Any]:
    pol_f, p_f, tau_f = state["pol"], state["p"], state["tau"]
    loo_final = run_loo_counterfactual_audit(pol_f, state["steps"], ctx, len(gen_recs), state["flips"])
    soa_f = evaluate_policy_soa(pol_f, ctx["X"], ctx["prompts"], ctx["heads"], memo=ctx["memo"], dataset_tag="goemo_256d")
    te = ctx["sp"] == 2
    node_diags = build_all_node_diagnostics(pol_f, soa_f["columns"], p_f[te], (p_f[te] >= tau_f).astype(np.int64), ctx)
    meta, tb = _ga_meta_and_bench(pol0, state, gen_recs, loo_25, bench)
    return {
        "meta": meta, "throughput_benchmark": tb,
        "baseline_v50_metrics": base_m, "final_ga_metrics": state["m"],
        "v50_policy": pol0, "final_policy": pol_f, "generations": list(gen_recs),
        "loo_audit_at_25_flips": loo_25 or loo_final,
        "loo_audit_final": loo_final, "node_diagnostics": node_diags,
    }


def main() -> None:
    pol0, p0, tau0, base_m, ctx = _init_ga_state()
    bundle = _run_ga_loop(pol0, p0, tau0, base_m, ctx, n_gens=12, pop_size=16, flip_trigger=25)
    for p in (OUT_POLICY, OUT_JSON, WEBAPP_JSON):
        p.parent.mkdir(parents=True, exist_ok=True)
    OUT_POLICY.write_text(json.dumps(bundle["final_policy"], indent=2), encoding="utf-8")
    raw = json.dumps(bundle, indent=2)
    OUT_JSON.write_text(raw, encoding="utf-8")
    WEBAPP_JSON.write_text(raw, encoding="utf-8")
    m0, mf, tb = bundle["baseline_v50_metrics"]["test"], bundle["final_ga_metrics"]["test"], bundle["throughput_benchmark"]
    print(f"GA v{bundle['meta']['start_version']}->v{bundle['meta']['final_version']}: accepted={bundle['meta']['n_accepted_generations']}/{bundle['meta']['n_generations']}, flips={bundle['meta']['cumulative_test_flips']} (25-flip trigger gen={bundle['meta']['flip_audit_trigger_gen']})")
    print(f"Test log_loss: {m0['log_loss']:.5f} -> {mf['log_loss']:.5f} | ROC-AUC: {m0['roc_auc']:.5f} -> {mf['roc_auc']:.5f} | F1: {m0['f1']:.4f} -> {mf['f1']:.4f}")
    print(f"Throughput: {tb['overall_genomes_per_sec']} genomes/s | Parallel speedup: {tb['parallel_speedup_x']}x | Nodes diagnosed: {len(bundle['node_diagnostics'])}")


if __name__ == "__main__":
    main()
