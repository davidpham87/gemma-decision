"""50-Iteration Orthogonal Residual APO: Train-Overfit vs Val-Gated vs Unconstrained.

Tests three regimes on GoEmotions Anger (43,410 train / 5,426 val / 5,427 test):
1. `train_overfit_orth_stable`: Disregards val completely; each iteration mines
   the highest-orthogonality residual dimension (zero-negation positive prompt
   pair OR orthogonal train residual head) and applies a Newton-damped shallow
   residual decision tree step gated on preserving >=99.2% of prior correct calls.
2. `val_gated_orth_stable`: Exact same orthogonal residual + stability step,
   but additionally gated on validation log-likelihood loss improvement.
3. `train_overfit_unconstrained`: Control ablation disregarding val AND without
   damped stability preservation (refits unconstrained depth-6 tree each step).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from gemma_decision.policy import (
    diff_policies,
    evaluate_policy_soa,
    validate_policy,
)
from scripts._apo_goemotions_helpers import compute_flips, compute_split_metrics
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._orth_residual_apo import (
    compute_stability_metrics,
    fit_orthogonal_residual_head,
    fit_stability_residual_step,
    mine_orthogonal_prompt_pairs,
    orthogonal_residual_direction,
    orthonormal_basis,
    sample_orthogonality_and_res_corr,
)
from scripts._policy_apo_pool import build_v0_policy
from scripts.apo_goemotions_audit import load_aligned_goemotions, load_prompt_lookup
from scripts.apo_policy_50iter import (
    PROMPT_PATHS,
    _calibrated_leaf_map,
    _tune_f1_threshold,
    fit_train_contrastive_heads,
)

OUT_JSON = _ROOT / "results/goemotions_orth_overfit_50iter.json"
OUT_POL_OVERFIT = _ROOT / "policies/goemotions_anger_orth_overfit_v50.json"
OUT_POL_VAL = _ROOT / "policies/goemotions_anger_orth_val_v50.json"


def _clean_prompt_bank(
    prompts: Mapping[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    keys = [k for k in sorted(prompts.keys()) if check_positive_choice_lint(k)["ok"]]
    mat = normalize_l2(np.stack([prompts[k] for k in keys], axis=0))
    return keys, np.ascontiguousarray(mat, dtype=np.float32)


def _node_direction(
    nid: str, node: Mapping[str, Any],
    prompts: Mapping[str, np.ndarray], heads: Mapping[str, Mapping[str, Any]],
) -> np.ndarray | None:
    if node["kind"] == "contrastive_head" and nid in heads:
        return np.asarray(heads[nid]["w"], dtype=np.float32)
    if node["kind"] == "positive_description":
        mp = np.mean(np.stack([prompts[s] for s in node["pos"]], axis=0), axis=0)
        mn = np.mean(np.stack([prompts[s] for s in node["neg"]], axis=0), axis=0)
        return normalize_l2((mp - mn).astype(np.float32)[None, :])[0]
    return None


def _active_emb_basis(
    pol: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    dirs = [
        d for nid, node in pol["judgments"].items()
        if (d := _node_direction(nid, node, prompts, heads)) is not None
    ]
    return orthonormal_basis(dirs)


def _bootstrap_state(
    data: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    base_heads: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    X, y, sp = data["X"], data["y"], data["splits"]
    tr, va = sp == 0, sp == 1
    pol0 = build_v0_policy()
    memo: dict[str, np.ndarray] = {}
    heads = copy.deepcopy(dict(base_heads))
    soa = evaluate_policy_soa(pol0, X, prompts, heads, memo=memo, dataset_tag="orth_256d")
    feats = list(pol0["decisions"]["features"])
    F = np.column_stack([soa["columns"][f] for f in feats]).astype(np.float32)
    clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=42).fit(F[tr], y[tr])
    p0 = _calibrated_leaf_map(clf, F[tr], y[tr])[clf.apply(F)].astype(np.float32)
    tau = _tune_f1_threshold(y[va], p0[va])
    return {"pol": pol0, "heads": heads, "memo": memo, "p_all": p0, "tau": tau,
            "soa": soa, "used_pairs": set(), "res_tree_count": 0}


def _prompt_cand(it: int, k_i: int, pr: Mapping[str, Any], emb_orth: float) -> dict[str, Any]:
    jid = f"q_orth_r{it}_{k_i}"
    node = {
        "kind": "positive_description", "dimension": f"orth_res_r{it}_{k_i}",
        "question": f"Orthogonal residual prompt dimension (iter {it})?",
        "pos": [pr["pos"]], "neg": [pr["neg"]], "temperature": 0.05,
        "chunk_agg": {"op": "max", "params": {}},
    }
    return {"jid": jid, "node": node, "head": None, "pair": (pr["pos"], pr["neg"]), "emb_orth": emb_orth}


def _make_orth_candidates(
    it: int, st: Mapping[str, Any], ctx: Mapping[str, Any],
) -> list[dict[str, Any]]:
    tr = ctx["sp"] == 0
    X_tr, y_tr, p_tr = ctx["X"][tr], ctx["y"][tr], st["p_all"][tr]
    basis = _active_emb_basis(st["pol"], ctx["prompts"], st["heads"])
    d_perp, emb_orth = orthogonal_residual_direction(X_tr, y_tr, p_tr, basis)
    pairs = mine_orthogonal_prompt_pairs(d_perp, ctx["p_keys"], ctx["p_mat"], st["used_pairs"], top_k=2)
    cands = [_prompt_cand(it, k_i, pr, emb_orth) for k_i, pr in enumerate(pairs)]
    hd, h_orth = fit_orthogonal_residual_head(X_tr, y_tr, p_tr, basis, alpha=1.0)
    hid = f"ch_orth_r{it}"
    hnode = {"kind": "contrastive_head", "dimension": f"orth_head_r{it}",
             "question": f"Orthogonal residual contrastive boundary (iter {it})?",
             "pos_label": "anger_residual_pos", "neg_label": "anger_residual_neg",
             "chunk_agg": {"op": "max", "params": {}}}
    cands.append({"jid": hid, "node": hnode, "head": hd, "pair": None, "emb_orth": h_orth})
    return cands


def _score_candidate_stable(
    cand: Mapping[str, Any], st: Mapping[str, Any], ctx: Mapping[str, Any],
    mode: str,
) -> dict[str, Any]:
    tr = ctx["sp"] == 0
    pol_c = copy.deepcopy(st["pol"])
    pol_c["judgments"][cand["jid"]] = cand["node"]
    pol_c["decisions"]["features"].append(cand["jid"])
    heads_c = dict(st["heads"])
    if cand["head"] is not None:
        heads_c[cand["jid"]] = cand["head"]
    soa = evaluate_policy_soa(pol_c, ctx["X"], ctx["prompts"], heads_c, memo=st["memo"], dataset_tag="orth_256d")
    active_tr = [st["soa"]["columns"][f][tr] for f in st["pol"]["decisions"]["features"]]
    s_orth, res_corr = sample_orthogonality_and_res_corr(
        soa["columns"][cand["jid"]][tr], active_tr, ctx["y"][tr] - st["p_all"][tr],
    )
    return _fit_cand_step(cand, pol_c, heads_c, soa, st, ctx, mode, s_orth, res_corr)


def _predict_step(
    cand: Mapping[str, Any], pol_c: Mapping[str, Any], soa: Mapping[str, Any],
    st: Mapping[str, Any], ctx: Mapping[str, Any], mode: str,
) -> np.ndarray:
    tr, y = ctx["sp"] == 0, ctx["y"]
    if mode == "train_overfit_unconstrained":
        F = np.column_stack([soa["columns"][f] for f in pol_c["decisions"]["features"]]).astype(np.float32)
        clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42).fit(F[tr], y[tr])
        return _calibrated_leaf_map(clf, F[tr], y[tr])[clf.apply(F)].astype(np.float32)
    F = np.column_stack([soa["columns"][cand["jid"]], st["p_all"]]).astype(np.float32)
    return fit_stability_residual_step(F[tr], y[tr], st["p_all"], F, tr, max_depth=3, min_leaf=40, eta=0.25)["p_new"]


def _fit_cand_step(
    cand: Mapping[str, Any], pol_c: dict[str, Any], heads_c: dict[str, Any],
    soa: dict[str, Any], st: Mapping[str, Any], ctx: Mapping[str, Any],
    mode: str, s_orth: float, res_corr: float,
) -> dict[str, Any]:
    tr, va, te = ctx["sp"] == 0, ctx["sp"] == 1, ctx["sp"] == 2
    y, tau = ctx["y"], st["tau"]
    p_new = _predict_step(cand, pol_c, soa, st, ctx, mode)
    metrics = {"train": compute_split_metrics(y[tr], p_new[tr], tau),
               "val": compute_split_metrics(y[va], p_new[va], tau),
               "test": compute_split_metrics(y[te], p_new[te], tau)}
    return {"cand": cand, "pol": pol_c, "heads": heads_c, "soa": soa, "p_new": p_new,
            "tau": tau, "sample_orth": s_orth, "res_corr": res_corr, "metrics": metrics}


def _check_accept(
    mode: str, cur_m: Mapping[str, Any], cand_res: Mapping[str, Any],
    stab_tr: Mapping[str, Any],
) -> bool:
    tr_ok = cand_res["metrics"]["train"]["log_loss"] < cur_m["train"]["log_loss"] - 1e-6
    va_ok = cand_res["metrics"]["val"]["log_loss"] < cur_m["val"]["log_loss"] - 1e-6
    if mode == "train_overfit_unconstrained":
        return tr_ok
    stable_ok = stab_tr["correct_preserved_rate"] >= 0.992
    if mode == "train_overfit_orth_stable":
        return tr_ok and stable_ok and cand_res["sample_orth"] >= 0.15
    return tr_ok and va_ok and stable_ok and cand_res["sample_orth"] >= 0.15


def _select_best_orth(
    scored: Sequence[dict[str, Any]], mode: str,
) -> dict[str, Any]:
    if mode == "val_gated_orth_stable":
        return min(scored, key=lambda r: (r["metrics"]["val"]["log_loss"], -r["sample_orth"] * r["res_corr"]))
    return min(scored, key=lambda r: (r["metrics"]["train"]["log_loss"], -r["sample_orth"] * r["res_corr"]))


def _pack_step(
    it: int, accepted: bool, best: Mapping[str, Any], prev_pol: Mapping[str, Any],
    next_pol: Mapping[str, Any], cur_m: Mapping[str, Any],
    stab_tr: Mapping[str, Any], stab_te: Mapping[str, Any],
    flips_te: Mapping[str, Any], elapsed_ms: float,
) -> dict[str, Any]:
    m = best["metrics"] if accepted else cur_m
    return {
        "iteration": it, "accepted": accepted,
        "added_id": best["cand"]["jid"], "kind": best["cand"]["node"]["kind"],
        "n_judgments": len(next_pol["judgments"]),
        "emb_orth": best["cand"]["emb_orth"], "sample_orth": best["sample_orth"],
        "res_corr": best["res_corr"], "metrics": m,
        "overfit_gap_ll": round(float(m["test"]["log_loss"]) - float(m["train"]["log_loss"]), 6),
        "overfit_gap_roc": round(float(m["train"]["roc_auc"]) - float(m["test"]["roc_auc"]), 5),
        "stability_train": stab_tr, "stability_test": stab_te, "flips_test": flips_te,
        "soa_hits": best["soa"]["hits"], "soa_misses": best["soa"]["misses"],
        "soa_ms": best["soa"]["eval_ms"], "iter_ms": round(elapsed_ms, 2),
        "diff": diff_policies(prev_pol, next_pol),
    }


def _apply_step_update(
    it: int, accepted: bool, best: Mapping[str, Any], st: dict[str, Any],
    cur_m: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prev_pol = st["pol"]
    next_pol = copy.deepcopy(best["pol"] if accepted else prev_pol)
    next_pol["parent_version"], next_pol["version"] = prev_pol["version"], it
    if best["cand"]["pair"] is not None:
        st["used_pairs"].add(best["cand"]["pair"])
    if accepted:
        st["pol"], st["heads"], st["soa"] = next_pol, best["heads"], best["soa"]
        st["p_all"], st["tau"], st["res_tree_count"] = best["p_new"], best["tau"], st["res_tree_count"] + 1
        return prev_pol, next_pol, best["metrics"]
    st["pol"] = next_pol
    return prev_pol, next_pol, cur_m


def _step_regime(
    it: int, st: dict[str, Any], cur_m: dict[str, Any], ctx: Mapping[str, Any], mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    best = _select_best_orth([_score_candidate_stable(c, st, ctx, mode) for c in _make_orth_candidates(it, st, ctx)], mode)
    tr, te, y = ctx["sp"] == 0, ctx["sp"] == 2, ctx["y"]
    stab_tr = compute_stability_metrics(
        y[tr], (st["p_all"][tr] >= st["tau"]).astype(int),
        (best["p_new"][tr] >= best["tau"]).astype(int), st["p_all"][tr], best["p_new"][tr],
    )
    accepted = _check_accept(mode, cur_m, best, stab_tr)
    p_fin, tau_fin = (best["p_new"], best["tau"]) if accepted else (st["p_all"], st["tau"])
    prev_te, fin_te = (st["p_all"][te] >= st["tau"]).astype(int), (p_fin[te] >= tau_fin).astype(int)
    stab_te = compute_stability_metrics(y[te], prev_te, fin_te, st["p_all"][te], p_fin[te])
    flips_te = compute_flips(y[te], prev_te, fin_te)
    prev_pol, next_pol, next_m = _apply_step_update(it, accepted, best, st, cur_m)
    rec = _pack_step(it, accepted, best, prev_pol, next_pol, next_m, stab_tr, stab_te,
                     flips_te, (time.perf_counter() - t0) * 1000.0)
    return next_m, rec


def _init_v0_rec(st: Mapping[str, Any], cur_m: Mapping[str, Any], y_te: np.ndarray, p_te: np.ndarray) -> dict[str, Any]:
    return {
        "iteration": 0, "accepted": True, "added_id": "v0_draft", "kind": "draft",
        "n_judgments": len(st["pol"]["judgments"]), "emb_orth": 1.0, "sample_orth": 1.0,
        "res_corr": 0.0, "metrics": cur_m,
        "overfit_gap_ll": round(float(cur_m["test"]["log_loss"]) - float(cur_m["train"]["log_loss"]), 6),
        "overfit_gap_roc": round(float(cur_m["train"]["roc_auc"]) - float(cur_m["test"]["roc_auc"]), 5),
        "stability_train": {"correct_preserved_rate": 1.0, "regressions": 0, "gains": 0},
        "stability_test": {"correct_preserved_rate": 1.0, "regressions": 0, "gains": 0},
        "flips_test": compute_flips(y_te, None, (p_te >= st["tau"]).astype(int)),
        "soa_hits": 0, "soa_misses": 3, "soa_ms": st["soa"]["eval_ms"], "iter_ms": 0.0, "diff": None,
    }


def run_regime(mode: str, n_iters: int, data: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Run one 50-iteration orthogonal residual APO regime end-to-end."""
    st = _bootstrap_state(data, ctx["prompts"], ctx["base_heads"])
    tr, va, te, y = ctx["sp"] == 0, ctx["sp"] == 1, ctx["sp"] == 2, ctx["y"]
    cur_m = {
        "train": compute_split_metrics(y[tr], st["p_all"][tr], st["tau"]),
        "val": compute_split_metrics(y[va], st["p_all"][va], st["tau"]),
        "test": compute_split_metrics(y[te], st["p_all"][te], st["tau"]),
    }
    recs = [_init_v0_rec(st, cur_m, y[te], st["p_all"][te])]
    for it in range(1, n_iters + 1):
        cur_m, rec = _step_regime(it, st, cur_m, ctx, mode)
        recs.append(rec)
    return _summarize_regime(mode, st["pol"], recs)


def _summarize_regime(mode: str, final_pol: Mapping[str, Any], recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    acc = [r for r in recs[1:] if r["accepted"]]
    best_te_roc = max(recs, key=lambda r: r["metrics"]["test"]["roc_auc"])
    best_te_ll = min(recs, key=lambda r: r["metrics"]["test"]["log_loss"])
    tot_hits = sum(r["soa_hits"] for r in recs[1:])
    tot_misses = sum(r["soa_misses"] for r in recs[1:])
    return {
        "mode": mode, "n_accepted": len(acc), "final_n_judgments": len(final_pol["judgments"]),
        "v0_test": recs[0]["metrics"]["test"], "final_train": recs[-1]["metrics"]["train"],
        "final_val": recs[-1]["metrics"]["val"], "final_test": recs[-1]["metrics"]["test"],
        "best_test_roc": {"iter": best_te_roc["iteration"], **best_te_roc["metrics"]["test"]},
        "best_test_ll": {"iter": best_te_ll["iteration"], **best_te_ll["metrics"]["test"]},
        "mean_accepted_sample_orth": round(float(np.mean([r["sample_orth"] for r in acc])), 4) if acc else 0.0,
        "min_test_preserved_rate": round(min(r["stability_test"]["correct_preserved_rate"] for r in recs[1:]), 5),
        "total_test_regressions": sum(r["stability_test"]["regressions"] for r in recs[1:]),
        "total_test_gains": sum(r["stability_test"]["gains"] for r in recs[1:]),
        "soa_cache_hit_rate": round(tot_hits / max(tot_hits + tot_misses, 1), 4),
        "mean_iter_ms": round(float(np.mean([r["iter_ms"] for r in recs[1:]])), 2),
        "final_policy": final_pol, "iterations": list(recs),
    }


def main() -> None:
    data = load_aligned_goemotions()
    prompts = load_prompt_lookup(PROMPT_PATHS)
    p_keys, p_mat = _clean_prompt_bank(prompts)
    base_heads = fit_train_contrastive_heads(data["X"], data["y"], data["labels_28"], data["splits"])
    ctx = {"X": data["X"], "y": data["y"], "sp": data["splits"],
           "prompts": prompts, "p_keys": p_keys, "p_mat": p_mat, "base_heads": base_heads}
    regimes = {
        m: run_regime(m, 50, data, ctx)
        for m in ("train_overfit_orth_stable", "val_gated_orth_stable", "train_overfit_unconstrained")
    }
    OUT_POL_OVERFIT.write_text(json.dumps(regimes["train_overfit_orth_stable"]["final_policy"], indent=2), encoding="utf-8")
    OUT_POL_VAL.write_text(json.dumps(regimes["val_gated_orth_stable"]["final_policy"], indent=2), encoding="utf-8")
    export = {k: {fk: fv for fk, fv in v.items() if fk != "final_policy"} for k, v in regimes.items()}
    OUT_JSON.write_text(json.dumps(export, indent=2), encoding="utf-8")
    for name, r in regimes.items():
        ft, ftr = r["final_test"], r["final_train"]
        print(f"[{name:28s}] acc={r['n_accepted']:2d}/50 | tr_ll={ftr['log_loss']:.5f} te_ll={ft['log_loss']:.5f} | tr_roc={ftr['roc_auc']:.5f} te_roc={ft['roc_auc']:.5f} (best={r['best_test_roc']['roc_auc']:.5f}@r{r['best_test_roc']['iter']}) | te_f1={ft['f1']:.4f} | min_pres={r['min_test_preserved_rate']:.4f} reg={r['total_test_regressions']} gains={r['total_test_gains']} | hit={r['soa_cache_hit_rate']:.1%}")


if __name__ == "__main__":
    main()
