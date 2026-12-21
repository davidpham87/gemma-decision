"""Crash-resilient Multi-Dataset 1,000-Iteration APO CLI (all 6 datasets)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from gemma_decision.policy import aggregate_matrix, diff_policies, evaluate_policy_soa, validate_policy
from scripts._all6_apo_helpers import banking77_top10_binary, carve_train_val, carve_train_val_test, goemotions_targets, load_dataset_bundle, load_review_texts, verify_split_disjointness
from scripts._all_datasets_policy import get_policy
from scripts._apo_goemotions_helpers import compute_flips
from scripts._apo_reviewer import (
    clean_text, learned_head_question, make_initial_stack,
    reviewer_question, serialize_tree, validate_reviewer_policy,
)
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._ga_policy_engine import apply_genome_to_policy, propose_generation_population, random_genome
from scripts._orth_residual_apo import _logit, _sigmoid, compute_stability_metrics, mine_orthogonal_prompt_pairs, orthogonal_residual_direction, orthonormal_basis
from scripts._prosocial_apo_candidates import _fit_cluster_contrast_vec
from scripts._resilient_checkpoint import (
    ITER_JSONL_NAME, append_jsonl_record, dataset_ckpt_dir, finalize_dataset_report,
    graceful_shutdown_guard, load_checkpoint, make_run_envelope, make_run_state,
    pack_iter_record, restore_run_from_ckpt, rewrite_jsonl_atomic, save_run_ckpt,
    should_skip_completed, update_summary_atomic,
)
from scripts.apo_ga_200iter import _add_safe_variants, _build_prewarm_probe, _split_metrics_all, eta_for_iteration, genome_feature_keys
from scripts.apo_ga_3000iter import _is_accepted_3k, make_rotating_val_masks
from scripts.compare_latest_vs_fitted_heads import fit_xgb_exact_probs

ALL_DATASETS = ("ag_news", "banking77", "goemotions", "jigsaw", "scienceqa_mm", "sst2")
ETA_START, ETA_END, REG_LAMBDA, N_BINS, MAX_TREE_ROWS = 0.22, 0.015, 20.0, 16, 24000
TREE_DEPTHS, TREE_LEAVES, ETA_MULTS = (3,), (40, 60, 80), (0.85, 1.0, 1.15)


def tune_smooth_f1_wide(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Vectorized O(N log N) 3-point smoothed F1 threshold search."""
    grid = np.linspace(0.05, 0.90, 86, dtype=np.float32)
    order = np.argsort(p_val)
    ps, ys = p_val[order], y_val[order].astype(np.int64)
    cum = np.cumsum(ys[::-1])[::-1]
    n_tot, tot_pos = len(ps), int(cum[0]) if len(ps) else 0
    idxs = np.searchsorted(ps, grid, side="left")
    tp = np.where(idxs < n_tot, cum[np.minimum(idxs, n_tot - 1)], 0)
    den = (n_tot - idxs) + tot_pos
    f1s = np.where(den > 0, (2.0 * tp) / np.maximum(den, 1), 0.0)
    sm = np.convolve(np.pad(f1s, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    return round(float(grid[int(np.argmax(sm))]), 4)


def _newton_deltas_fast(lid: np.ndarray, y_s: np.ndarray, p_s: np.ndarray, n_nodes: int) -> np.ndarray:
    pf = np.asarray(p_s, dtype=np.float64)
    g = np.bincount(lid, weights=np.asarray(y_s, dtype=np.float64) - pf, minlength=n_nodes)
    h = np.bincount(lid, weights=np.maximum(pf * (1.0 - pf), 1e-4), minlength=n_nodes)
    return np.clip(g / (h + REG_LAMBDA), -2.0, 2.0).astype(np.float32)


def _resolve_split_target(ds: str, b: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    if ds == "ag_news":
        return (b["labels"] == 3).astype(np.int64), carve_train_val(b["splits"], b["labels"], 0.10, 42), "sci_tech"
    if ds == "banking77":
        sp = carve_train_val(b["splits"], b["labels"], 0.15, 42)
        return banking77_top10_binary(b["labels"], sp)[0], sp, "top10_intents"
    if ds == "goemotions":
        return goemotions_targets(b["labels_28"])[1], b["splits"].astype(np.int8), "anger"
    if ds == "jigsaw":
        return (b["labels"] > 0).astype(np.int64), carve_train_val_test(b["labels"], 0.10, 0.10, 42), "toxic"
    if ds == "scienceqa_mm":
        return (b["labels"] == 0).astype(np.int64), b["splits"].astype(np.int8), "natural_science"
    return (b["labels"] > 0).astype(np.int64), carve_train_val(b["splits"], b["labels"], 0.10, 42, 1), "positive"


def load_canonical_dataset(ds: str, data_root: Path, load_texts: bool = False) -> dict[str, Any]:
    """Load dataset, enforce disjoint splits, and lint-filter domain prompts."""
    b = load_dataset_bundle(ds, data_root)
    if load_texts and not b.get("texts"):
        b["texts"] = load_review_texts(ds, b)
    y, sp, target_name = _resolve_split_target(ds, b)
    splits = verify_split_disjointness(sp)
    mods = {"mm": b["mm"], "txt": b["txt"], "img": b["img"]} if ds == "scienceqa_mm" else {"txt": b["txt"]}
    dm = "mm" if ds == "scienceqa_mm" else "txt"
    dom_keys = sorted(k for k in b["prompts"] if check_positive_choice_lint(k)["ok"])
    dom_mat = np.stack([b["prompts"][k] for k in dom_keys], axis=0).astype(np.float32)
    return {
        "dataset": ds, "target_name": target_name, "X": mods[dm], "y": y, "sp": sp,
        "splits": splits, "modalities": mods, "default_mod": dm, "prompts": b["prompts"],
        "dom_keys": dom_keys, "dom_mat": dom_mat, "heads": {}, "memo": {},
        "texts": b.get("texts"),
    }


def _eval_policy_columns(pol: Mapping[str, Any], ctx: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], int, int]:
    val = validate_policy(pol)
    assert val["ok"], f"Invalid policy: {val['errors']}"
    if not ctx.get("allow_legacy_reviewer"):
        review = validate_reviewer_policy(pol)
        assert review["ok"], f"Policy is not reviewer-ready: {review['errors']}"
    by_mod: dict[str, dict[str, Any]] = {}
    for nid, node in pol["judgments"].items():
        if node["kind"] != "rubric":
            by_mod.setdefault(str(node.get("modality", ctx["default_mod"])), {})[nid] = node
    cols, hits, misses = {}, 0, 0
    for mod, jmap in by_mod.items():
        res = evaluate_policy_soa(
            {"policy_id": pol["policy_id"], "judgments": jmap, "decisions": {}},
            ctx["modalities"][mod], ctx["prompts"], ctx["heads"], ctx["memo"], f"{ctx['dataset']}_{mod}",
        )
        cols.update(res["columns"])
        hits, misses = hits + int(res["hits"]), misses + int(res["misses"])
    for nid in val["order"]:
        node = pol["judgments"][nid]
        if node["kind"] == "rubric":
            cols[nid] = aggregate_matrix(np.column_stack([cols[c] for c in node["children"]]), node.get("child_agg"))
    return cols, hits, misses


def _prompt_node(nid: str, pos: str, neg: str, mod: str) -> dict[str, Any]:
    return {
        "kind": "positive_description", "dimension": nid, "modality": mod,
        "question": reviewer_question(pos, neg), "semantic_label": clean_text(pos),
        "pos": [pos], "neg": [neg], "temperature": 0.05,
        "chunk_agg": {"op": "max", "params": {}},
    }


def _base_head_node(nid: str, target_name: str, mod: str) -> dict[str, Any]:
    target = clean_text(target_name.replace("_", " "))
    return {
        "kind": "contrastive_head", "dimension": nid, "modality": mod,
        "question": f"Does the comment match the learned general {target} pattern rather than the general non-{target} pattern?",
        "semantic_label": f"General {target} versus non-{target} embedding head",
        "pos_label": f"{target} pattern", "neg_label": f"Non-{target} pattern",
        "chunk_agg": {"op": "max", "params": {}},
    }


def _add_clean_subq(name: str, entry: Mapping[str, Any], ctx: Mapping[str, Any], judg: dict[str, Any], feats: list[str]) -> None:
    dm = ctx["default_mod"]
    if entry.get("kind") == "rubric":
        clean = [s for s in entry["rubric"] if check_positive_choice_lint(s)["ok"]]
        if len(clean) >= 2:
            cids = [f"{name}_lvl{i}" for i in range(1, len(clean))]
            for cid, txt in zip(cids, clean[1:]):
                judg[cid] = _prompt_node(cid, txt, clean[0], dm)
            label = clean_text(name.replace("_", " "))
            judg[name] = {
                "kind": "rubric", "dimension": name, "semantic_label": f"Overall {label} judgment",
                "question": f"How should the child judgments be combined into the overall {label} score?",
                "children": cids, "child_agg": {"op": "mean", "params": {}},
            }
            feats.extend(cids + [name])
        return
    p, n = entry["positive"], entry["negative"]
    if check_positive_choice_lint(p)["ok"] and check_positive_choice_lint(n)["ok"]:
        judg[name] = _prompt_node(name, p, n, dm)
        feats.append(name)
        if "txt" in ctx["modalities"] and dm != "txt":
            judg[f"txt_{name}"] = _prompt_node(f"txt_{name}", p, n, "txt")
            feats.append(f"txt_{name}")


def _build_v0_and_baselines(ctx: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    judg, feats, tr, va, y, baselines = {}, [], ctx["sp"] == 0, ctx["sp"] == 1, ctx["y"], {}
    for name, entry in get_policy(ctx["dataset"])["base_subquestions"].items():
        _add_clean_subq(name, entry, ctx, judg, feats)
    for mod, mat in ctx["modalities"].items():
        clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(mat[tr], y[tr])
        if mod == ctx["default_mod"]:
            p_b = clf.predict_proba(mat)[:, 1].astype(np.float32)
            baselines["fitted_head_single_256d"] = _split_metrics_all(p_b, tune_smooth_f1_wide(y[va], p_b[va]), ctx)
        w = clf.coef_[0].astype(np.float32)
        hid = f"ch_base_{mod}"
        ctx["heads"][hid] = {"w": w, "b": float(clf.intercept_[0]), "modality": mod}
        judg[hid] = _base_head_node(hid, ctx["target_name"], mod)
        feats.append(hid)
    if len(ctx["modalities"]) > 1:
        Xc = np.hstack([ctx["modalities"][k] for k in ("txt", "img", "mm")])
        pm = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(Xc[tr], y[tr]).predict_proba(Xc)[:, 1].astype(np.float32)
        baselines["fitted_head_multimodal_768d"] = _split_metrics_all(pm, tune_smooth_f1_wide(y[va], pm[va]), ctx)
    pol = {"policy_id": f"{ctx['dataset']}_{ctx['target_name']}_apo1k", "version": 0, "parent_version": None, "judgments": judg, "decisions": {"features": feats, "tree": {"max_depth": 3, "min_samples_leaf": 60, "eta": ETA_START}, "modes": {"balanced": {"threshold": 0.5, "confidence_threshold": 0.0}}}}
    return pol, baselines


def _policy_emb_basis(pol: Mapping[str, Any], ctx: Mapping[str, Any], mod: str) -> np.ndarray:
    vecs = []
    for nid, node in pol["judgments"].items():
        if node.get("modality", ctx["default_mod"]) != mod:
            continue
        if node["kind"] == "positive_description":
            vecs.append((np.mean([ctx["prompts"][s] for s in node["pos"]], 0) - np.mean([ctx["prompts"][s] for s in node["neg"]], 0)).astype(np.float32))
        elif node["kind"] == "contrastive_head" and nid in ctx["heads"]:
            vecs.append(ctx["heads"][nid]["w"])
    return orthonormal_basis(vecs)


def _mine_orth_edits(tag: str, pol: Mapping[str, Any], p_cur: np.ndarray, ctx: Mapping[str, Any], used: set[tuple[str, str]], top_k: int = 12) -> dict[str, dict[str, Any]]:
    tr, mod = ctx["sp"] == 0, ctx["default_mod"]
    d_perp, _ = orthogonal_residual_direction(ctx["X"][tr], ctx["y"][tr], p_cur[tr], _policy_emb_basis(pol, ctx, mod))
    pairs = mine_orthogonal_prompt_pairs(d_perp, ctx["dom_keys"], ctx["dom_mat"], used, top_k=top_k)
    edits: dict[str, dict[str, Any]] = {}
    for k, pr in enumerate(pairs):
        used.add((pr["pos"], pr["neg"]))
        jid = f"q_{tag}_o{k:02d}"
        edits[f"add:{jid}"] = {"kind": "add_node", "target": jid, "node": _prompt_node(jid, pr["pos"], pr["neg"], mod)}
    return edits


def _build_initial_catalog(pol: Mapping[str, Any], p0: np.ndarray, ctx: Mapping[str, Any], used: set[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    cat: dict[str, dict[str, Any]] = {}
    for name, entry in get_policy(ctx["dataset"])["apo_candidates"].items():
        pos, neg = entry["positive"], entry["negative"]
        if check_positive_choice_lint(pos)["ok"] and check_positive_choice_lint(neg)["ok"]:
            cat[f"add:{name}"] = {"kind": "add_node", "target": name, "node": _prompt_node(name, pos, neg, ctx["default_mod"])}
            used.add((pos, neg))
    cat.update(_mine_orth_edits("init", pol, p0, ctx, used, top_k=16))
    _add_safe_variants(pol, cat)
    return cat


def _register_16bin(store: dict[str, dict[str, Any]], key: str, col: np.ndarray, tr: np.ndarray, va: np.ndarray) -> None:
    if key in store["col"]:
        return
    edges = np.quantile(col[tr], np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]).astype(np.float32)
    q_all = np.searchsorted(edges, col).astype(np.float32)
    store["col"][key], store["qtr"][key] = col, np.ascontiguousarray(q_all[tr])
    store["qva"][key], store["qall"][key] = np.ascontiguousarray(q_all[va]), np.ascontiguousarray(q_all)
    store["edges"][key] = edges
    store["references"][key] = float(np.median(col[tr]))


def _prewarm_store(pol: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]], ctx: Mapping[str, Any]) -> tuple[dict[str, dict[str, np.ndarray]], int, int]:
    safe = {k: v for k, v in cat.items() if v["kind"] not in ("tune_temp", "tune_agg") or v["target"] in pol["judgments"]}
    cols, hits, misses = _eval_policy_columns(_build_prewarm_probe(pol, safe), ctx)
    store: dict[str, dict[str, Any]] = {"col": {}, "qtr": {}, "qva": {}, "qall": {}, "edges": {}, "references": {}}
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    for key, arr in cols.items():
        _register_16bin(store, key, arr, tr, va)
    return store, hits, misses


def _learned_head_node(hid: str, kind: str, cid: int, c_rows: np.ndarray, cen: np.ndarray, X_tr: np.ndarray, ctx: Mapping[str, Any]) -> dict[str, Any]:
    error_kind = "false_positive" if kind == "fp" else "false_negative"
    train_rows = np.flatnonzero(ctx["sp"] == 0)
    nearest = c_rows[np.argsort(-(X_tr[c_rows] @ cen))[:3]]
    evidence_rows = [int(train_rows[i]) for i in nearest]
    texts = ctx.get("texts")
    evidence_texts = [clean_text(texts[i]) for i in evidence_rows] if texts is not None else []
    return {
        "kind": "contrastive_head", "dimension": hid, "modality": ctx["default_mod"],
        "question": learned_head_question(kind, cid),
        "semantic_label": f"Learned {error_kind.replace('_', ' ')} cluster {cid} toxic-versus-clean pattern",
        "pos_label": "Toxic pattern" if kind == "fp" else "Missed-toxic pattern",
        "neg_label": "Clean pattern near the error cluster" if kind == "fp" else "Clean comment pattern",
        "training_evidence": {
            "error_kind": error_kind, "cluster_id": int(cid),
            "row_indices": evidence_rows, "texts": evidence_texts,
        },
        "chunk_agg": {"op": "max", "params": {}},
    }


def _cluster_heads_for(it: int, kind: str, err_idx: np.ndarray, X_tr: np.ndarray, y_tr: np.ndarray, basis: np.ndarray, ctx: Mapping[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    if len(err_idx) < 20:
        return []
    sub, k = err_idx[:4096], min(3, max(1, min(len(err_idx), 4096) // 20))
    km = KMeans(n_clusters=k, n_init=3, random_state=42).fit(X_tr[sub])
    out, mod = [], ctx["default_mod"]
    for cid in range(min(2, k)):
        c_rows = sub[km.labels_ == cid]
        if len(c_rows) < 12:
            continue
        cen = normalize_l2(np.mean(X_tr[c_rows], axis=0, keepdims=True))[0]
        near = (X_tr @ cen) >= float(np.percentile(X_tr @ cen, 92))
        pm, nm = ((y_tr == 1), (y_tr == 0) & near) if kind == "fp" else ((y_tr == 1) & near, (y_tr == 0))
        if int(np.sum(pm)) >= 5 and int(np.sum(nm)) >= 5:
            hd, _ = _fit_cluster_contrast_vec(X_tr, pm, nm, basis)
            hid = f"ch_cl_i{it}_{kind}{cid}"
            node = _learned_head_node(hid, kind, cid, c_rows, cen, X_tr, ctx)
            out.append((hid, {**hd, "modality": mod}, node))
    return out


def _refresh_candidates(it: int, run: dict[str, Any], add_clusters: bool) -> None:
    st, ctx, cat, tr, va = run["state"], run["ctx"], run["cat"], run["ctx"]["sp"] == 0, run["ctx"]["sp"] == 1
    added: dict[str, Any] = {}
    for eid, ed in _mine_orth_edits(f"i{it}", st["pol"], st["p"], ctx, run["used_pairs"], 8).items():
        cat[eid], added[ed["target"]] = ed, ed["node"]
    if add_clusters:
        X_tr, y_tr, pr = ctx["X"][tr], ctx["y"][tr], (st["p"][tr] >= st["tau"]).astype(int)
        basis = _policy_emb_basis(st["pol"], ctx, ctx["default_mod"])
        for kind, idx in (("fp", np.flatnonzero((y_tr == 0) & (pr == 1))), ("fn", np.flatnonzero((y_tr == 1) & (pr == 0)))):
            for hid, hd, node in _cluster_heads_for(it, kind, idx, X_tr, y_tr, basis, ctx):
                if hid not in run["store"]["col"]:
                    ctx["heads"][hid], added[hid], cat[f"add:{hid}"] = hd, node, {"kind": "add_node", "target": hid, "node": node}
    if added:
        cols, _, misses = _eval_policy_columns({"policy_id": "p", "judgments": added, "decisions": {}}, ctx)
        st["soa_misses"] += misses
        for k, arr in cols.items():
            _register_16bin(run["store"], k, arr, tr, va)
    for nid in st["pol"]["decisions"]["features"]:
        if nid not in st["used_ch"] and nid.startswith(("q_", "ch_cl_")):
            cat.setdefault(f"drop:{nid}", {"kind": "drop_node", "target": nid})


def _propose_pop(elites: Sequence[Mapping[str, Any]], cids: Sequence[str], eta_b: float, pop_size: int, min_cap: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    raw = propose_generation_population(elites, cids, pop_size, rng) if elites else [random_genome(cids, rng, 1, 3) for _ in range(pop_size)]
    leaves = tuple(min(v, min_cap) for v in TREE_LEAVES)
    return [
        {
            "edits": tuple(g["edits"]), "max_depth": int(TREE_DEPTHS[int(rng.integers(len(TREE_DEPTHS)))]),
            "min_leaf": int(leaves[int(rng.integers(len(leaves)))]),
            "eta": round(float(np.clip(eta_b * ETA_MULTS[int(rng.integers(len(ETA_MULTS)))], ETA_END, ETA_START)), 5),
        }
        for g in raw
    ]


def _score_val_only(g: Mapping[str, Any], p_prev: np.ndarray, p_new: np.ndarray, va_m: Mapping[str, Any], prev_tau: float, y_va: np.ndarray, rot_m: np.ndarray, n_cols: int) -> dict[str, Any]:
    tau = tune_smooth_f1_wide(y_va, p_new)
    v_ll, v_auc = float(log_loss(y_va, np.clip(p_new, 1e-6, 1.0 - 1e-6))), float(roc_auc_score(y_va, p_new))
    rp = float(log_loss(y_va[rot_m], np.clip(p_prev[rot_m], 1e-6, 1.0 - 1e-6)))
    rn = float(log_loss(y_va[rot_m], np.clip(p_new[rot_m], 1e-6, 1.0 - 1e-6)))
    ok = y_va == (p_prev >= prev_tau).astype(np.int64)
    pres = float(np.mean(y_va[ok] == (p_new[ok] >= tau).astype(np.int64))) if np.any(ok) else 1.0
    fit = (rp - rn) + 0.20 * (v_auc - float(va_m["roc_auc"])) - 4e-5 * len(g["edits"])
    return {
        "genome": dict(g), "tau": tau, "val_ll": round(v_ll, 6), "val_auc": round(v_auc, 6),
        "rot_d_ll": round(rn - rp, 6), "val_preserved": round(pres, 5), "fitness": round(fit, 6), "soa_hits": n_cols,
    }


def _eval_one_genome(g: Mapping[str, Any], env: Mapping[str, Any]) -> dict[str, Any]:
    feats, cmap = genome_feature_keys(env["feats"], env["cmap"], env["uch"], g, env["cat"])
    keys, sub, qtr, qva = [cmap[f] for f in feats], env["sub"], env["store"]["qtr"], env["store"]["qva"]
    fq_s = np.column_stack([qtr[k][sub] if sub is not None else qtr[k] for k in keys])
    fq_va = np.column_stack([qva[k] for k in keys])
    tree = DecisionTreeRegressor(
        splitter="random", max_depth=int(g["max_depth"]),
        min_samples_leaf=int(g["min_leaf"]), max_features=0.25, random_state=env["seed"],
    )
    tree.fit(fq_s, (env["y_s"].astype(np.float32) - env["p_s"]).astype(np.float32))
    deltas = _newton_deltas_fast(tree.apply(fq_s), env["y_s"], env["p_s"], tree.tree_.node_count)
    p_va = _sigmoid(env["logit_va"] + float(g["eta"]) * deltas[tree.apply(fq_va)])
    res = _score_val_only(g, env["p_va"], p_va, env["va_m"], env["tau"], env["y_va"], env["rot_m"], len(keys))
    res["_tree"], res["_deltas"], res["_keys"] = tree, deltas, keys
    res["_feature_ids"] = feats
    return res


def _eval_pop(pop: Sequence[Mapping[str, Any]], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    evs = sorted(pool.map(lambda g: _eval_one_genome(g, env), pop), key=lambda r: -r["fitness"])
    return evs, round((time.perf_counter() - t0) * 1000.0, 2)


def _reduce_winner(winner: Mapping[str, Any], env: Mapping[str, Any], pool: ThreadPoolExecutor) -> tuple[dict[str, Any], list[str]]:
    cur, pruned = dict(winner), []
    while len(cur["genome"]["edits"]) > 1:
        eds = list(cur["genome"]["edits"])
        sub_g = [{**cur["genome"], "edits": tuple(e for e in eds if e != rm)} for rm in eds]
        sub_evs, _ = _eval_pop(sub_g, env, pool)
        elig = [e for e in sub_evs if e["val_ll"] <= cur["val_ll"] + 1.5e-5 and e["val_auc"] >= cur["val_auc"] - 5e-5]
        if not elig:
            break
        pruned.append((set(eds) - set(elig[0]["genome"]["edits"])).pop())
        cur = dict(elig[0])
    return cur, pruned


def _column_overrides(policy: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]], feature_ids: Sequence[str], keys: Sequence[str]) -> dict[str, Any]:
    overrides = {}
    for feature_id, key in zip(feature_ids, keys):
        if feature_id == key:
            continue
        edits = [edit for edit in cat.values() if edit.get("col_key") == key]
        if len(edits) != 1:
            raise ValueError(f"Cannot identify the fitted column definition for {key}")
        edit = edits[0]
        node = copy.deepcopy(policy["judgments"][feature_id])
        field = "temperature" if edit["kind"] == "tune_temp" else "child_agg"
        node[field] = copy.deepcopy(edit["value"])
        overrides[key] = node
    return overrides


def _accepted_step_record(previous: Mapping[str, Any], nxt: Mapping[str, Any], rev: Mapping[str, Any], cat: Mapping[str, Mapping[str, Any]], store: Mapping[str, Mapping[str, Any]], ctx: Mapping[str, Any], it: int) -> dict[str, Any]:
    feature_ids, keys = list(rev["_feature_ids"]), list(rev["_keys"])
    edges = [np.asarray(store["edges"][key], dtype=np.float32).tolist() for key in keys]
    references = [float(store["references"][key]) for key in keys]
    return {
        "iteration": int(it), "eta": float(rev["genome"]["eta"]), "tau": float(rev["tau"]),
        "edits": list(rev["genome"]["edits"]), "feature_ids": feature_ids, "store_keys": keys,
        "bin_edges": edges, "reference_values": references,
        "column_overrides": _column_overrides(nxt, cat, feature_ids, keys),
        "tree": serialize_tree(rev["_tree"], rev["_deltas"]),
        "policy_diff": diff_policies(previous, nxt),
    }


def _apply_accepted(st: dict[str, Any], rev: Mapping[str, Any], cat: dict[str, dict[str, Any]], store: dict[str, dict[str, Any]], ctx: Mapping[str, Any], it: int) -> tuple[int, float]:
    previous = st["pol"]
    nxt = apply_genome_to_policy(previous, rev["genome"], cat)
    nxt["parent_version"], nxt["version"] = int(previous["version"]), it
    nxt["decisions"]["modes"]["balanced"]["threshold"] = float(rev["tau"])
    fq_all = np.column_stack([store["qall"][k] for k in rev["_keys"]])
    p_new = _sigmoid(_logit(st["p"]) + float(rev["genome"]["eta"]) * rev["_deltas"][rev["_tree"].apply(fq_all)])
    te = ctx["sp"] == 2
    pr0, pr1 = (st["p"][te] >= st["tau"]).astype(np.int64), (p_new[te] >= rev["tau"]).astype(np.int64)
    fl = compute_flips(ctx["y"][te], pr0, pr1)
    pres = float(compute_stability_metrics(ctx["y"][te], pr0, pr1, st["p"][te], p_new[te])["correct_preserved_rate"])
    nfl = int(fl["fp_to_tn"] + fl["fn_to_tp"] + fl["tp_to_fn"] + fl["tn_to_fp"])
    step_record = _accepted_step_record(previous, nxt, rev, cat, store, ctx, it)
    for eid in rev["genome"]["edits"]:
        ed = cat.get(eid)
        if ed and ed["kind"] in ("tune_temp", "tune_agg") and ed["col_key"] in store["col"]:
            for bkt in ("col", "qtr", "qva", "qall", "edges", "references"):
                store[bkt][ed["target"]] = store[bkt][ed["col_key"]]
        if len(cat) > 14:
            cat.pop(eid, None)
    st.update(make_run_state(
        nxt, p_new, float(rev["tau"]), _split_metrics_all(p_new, float(rev["tau"]), ctx), [],
        st["steps"] + [step_record], st["flips"] + nfl, st["soa_hits"], st["soa_misses"],
        st["pruned_total"], decision_stack=st.get("decision_stack"),
    ))
    return nfl, pres


def _make_iter_env(it: int, run: dict[str, Any], seed: int) -> dict[str, Any]:
    st, ctx, tr, va = run["state"], run["ctx"], run["ctx"]["sp"] == 0, run["ctx"]["sp"] == 1
    n_tr = int(np.sum(tr))
    sub = np.random.default_rng(seed + it).choice(n_tr, MAX_TREE_ROWS, False) if n_tr > MAX_TREE_ROWS else None
    y_tr, p_tr = ctx["y"][tr], st["p"][tr]
    return {
        "feats": st["pol"]["decisions"]["features"], "cmap": st["col_map"], "uch": st["used_ch"],
        "cat": run["cat"], "store": run["store"], "sub": sub,
        "y_s": y_tr[sub] if sub is not None else y_tr, "p_s": p_tr[sub] if sub is not None else p_tr,
        "p_va": st["p"][va], "logit_va": _logit(st["p"][va]), "y_va": ctx["y"][va],
        "va_m": st["m"]["val"], "tau": st["tau"],
        "rot_m": run["rot_masks"][it % len(run["rot_masks"])], "seed": seed + it,
    }


def _run_one_iter(it: int, target_iters: int, pop_size: int, seed: int, run: dict[str, Any], rng: np.random.Generator, pool: ThreadPoolExecutor) -> dict[str, Any]:
    st, cat = run["state"], run["cat"]
    eta_b = eta_for_iteration(it, 1, target_iters, ETA_START, ETA_END)
    min_cap = max(5, int(np.sum(run["ctx"]["sp"] == 0)) // 40)
    pop = _propose_pop(st["elites"], sorted(cat.keys()), eta_b, pop_size, min_cap, rng)
    env = _make_iter_env(it, run, seed)
    evs, par_ms = _eval_pop(pop, env, pool)
    st["soa_hits"] += sum(e["soa_hits"] for e in evs)
    acc = _is_accepted_3k(evs[0], st["m"]["val"])
    st["elites"] = [e["genome"] for e in evs[:2]]
    rev, pruned, nfl, pres = None, [], 0, 1.0
    if acc:
        rev, pruned = _reduce_winner(evs[0], env, pool)
        nfl, pres = _apply_accepted(st, rev, cat, run["store"], run["ctx"], it)
        st["pruned_total"] += len(pruned)
    else:
        st["pol"] = {**copy.deepcopy(st["pol"]), "parent_version": int(st["pol"]["version"]), "version": it}
    return pack_iter_record(it, eta_b, acc, par_ms, evs[0], rev, pruned, nfl, pres, st)


def _eval_milestone(it: int, run: dict[str, Any]) -> dict[str, Any]:
    st, ctx = run["state"], run["ctx"]
    cols, _, _ = _eval_policy_columns(st["pol"], ctx)
    F = np.column_stack([cols[f] for f in st["pol"]["decisions"]["features"]]).astype(np.float32)
    p_xgb = fit_xgb_exact_probs(F, ctx["y"], ctx["sp"] == 0)
    xgb_m = _split_metrics_all(p_xgb, tune_smooth_f1_wide(ctx["y"][ctx["sp"] == 1], p_xgb[ctx["sp"] == 1]), ctx)
    el = round(run["elapsed_base"] + (time.perf_counter() - run["t0"]), 2)
    entry = {"iteration": it, "n_judgments": len(st["pol"]["judgments"]), "cum_flips": st["flips"],
             "elapsed_s": el, "residual_val": st["m"]["val"], "residual_test": st["m"]["test"],
             "xgb_exact_val": xgb_m["val"], "xgb_exact_test": xgb_m["test"]}
    run["milestones"][f"v{it}"] = entry
    return entry


def _init_fresh_run(ctx: dict[str, Any], ckpt_dir: Path, seed: int, pop_size: int) -> tuple[dict[str, Any], np.random.Generator, int]:
    pol0, baselines = _build_v0_and_baselines(ctx)
    cols0, _, _ = _eval_policy_columns(pol0, ctx)
    F0 = np.column_stack([cols0[f] for f in pol0["decisions"]["features"]])
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    base_classifier = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(F0[tr], ctx["y"][tr])
    p0 = base_classifier.predict_proba(F0)[:, 1].astype(np.float32)
    references = np.median(F0[tr], axis=0)
    decision_stack = make_initial_stack(pol0, base_classifier, pol0["decisions"]["features"], references)
    tau0, used_pairs = tune_smooth_f1_wide(ctx["y"][va], p0[va]), set()
    cat = _build_initial_catalog(pol0, p0, ctx, used_pairs)
    store, hits, misses = _prewarm_store(pol0, cat, ctx)
    st = make_run_state(pol0, p0, tau0, _split_metrics_all(p0, tau0, ctx), [], [], 0, hits, misses, 0, decision_stack=decision_stack)
    rot_m = make_rotating_val_masks(int(np.sum(va)), 4, seed)
    run = make_run_envelope(time.perf_counter(), 0.0, ctx, cat, store, st, rot_m, used_pairs, {}, baselines)
    rng = np.random.default_rng(seed)
    rewrite_jsonl_atomic(ckpt_dir / ITER_JSONL_NAME, [])
    _eval_milestone(0, run)
    save_run_ckpt(ckpt_dir, 0, "running", run, rng, seed, pop_size, 0.0)
    return run, rng, 0


def _run_iter_loop(start_it: int, target_iters: int, ckpt_every: int, pop_size: int, seed: int, ckpt_dir: Path, run: dict[str, Any], rng: np.random.Generator) -> tuple[str, int]:
    ms_set = frozenset({0, target_iters} | {m for m in (250, 500, 750) if m < target_iters})
    with graceful_shutdown_guard() as guard, ThreadPoolExecutor(min(pop_size, os.cpu_count() or 4)) as pool:
        for it in range(start_it + 1, target_iters + 1):
            rec = _run_one_iter(it, target_iters, pop_size, seed, run, rng, pool)
            is_ckpt = (it % ckpt_every == 0) or (it in ms_set) or guard["stop"]
            append_jsonl_record(ckpt_dir / ITER_JSONL_NAME, rec, fsync=is_ckpt)
            if it in ms_set:
                _eval_milestone(it, run)
            if it < target_iters and (it % 250 == 0 or it % 125 == 0):
                _refresh_candidates(it, run, add_clusters=(it % 250 == 0))
            if guard["stop"] and it < target_iters:
                el = run["elapsed_base"] + (time.perf_counter() - run["t0"])
                save_run_ckpt(ckpt_dir, it, "interrupted", run, rng, seed, pop_size, el)
                return "interrupted", it
            if is_ckpt and it < target_iters:
                el = run["elapsed_base"] + (time.perf_counter() - run["t0"])
                save_run_ckpt(ckpt_dir, it, "running", run, rng, seed, pop_size, el)
    return "completed", target_iters


def _reviewer_bundle_ready(ckpt_dir: Path) -> bool:
    path = ckpt_dir / "reviewer_bundle.json"
    if not path.exists():
        return False
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")).get("reviewer_ready"))
    except (OSError, ValueError, TypeError):
        return False


def run_dataset_1k(ds: str, out_dir: Path, data_root: Path, target_iters: int = 1000, checkpoint_every: int = 25, resume: bool = True, pop_size: int = 4, seed: int = 2026, require_reviewer_ready: bool = True, reviewer_samples_per_category: int = 1) -> dict[str, Any]:
    """Run or resume crash-resilient 1k-iter APO for one canonical dataset."""
    ckpt_dir = dataset_ckpt_dir(out_dir, ds)
    loaded = load_checkpoint(ckpt_dir) if resume else None
    completed = loaded is not None and should_skip_completed(loaded[0], target_iters)
    if completed and (not require_reviewer_ready or _reviewer_bundle_ready(ckpt_dir)):
        update_summary_atomic(out_dir)
        return {"dataset": ds, "status": "completed", "skipped": True}
    ctx = load_canonical_dataset(ds, data_root, load_texts=require_reviewer_ready)
    rot_m = make_rotating_val_masks(int(np.sum(ctx["sp"] == 1)), 4, seed)
    run, rng, start_it = (
        restore_run_from_ckpt(loaded[0], loaded[1], loaded[2], ctx, ckpt_dir, seed, _prewarm_store, _split_metrics_all, rot_m, time.perf_counter())
        if loaded is not None else _init_fresh_run(ctx, ckpt_dir, seed, pop_size)
    )
    status, done_it = _run_iter_loop(start_it, target_iters, checkpoint_every, pop_size, seed, ckpt_dir, run, rng)
    if status == "interrupted":
        return {"dataset": ds, "status": "interrupted", "iteration": done_it}
    el = run["elapsed_base"] + (time.perf_counter() - run["t0"])
    save_run_ckpt(ckpt_dir, target_iters, "completed", run, rng, seed, pop_size, el)
    assert validate_policy(run["state"]["pol"])["ok"]
    if run["state"].get("decision_stack") and not ctx.get("allow_legacy_reviewer"):
        review = validate_reviewer_policy(run["state"]["pol"])
        assert review["ok"], f"Final policy is not reviewer-ready: {review['errors']}"
    return finalize_dataset_report(
        ckpt_dir, out_dir, run, target_iters, pop_size, el,
        require_reviewer_ready=require_reviewer_ready,
        reviewer_samples_per_category=reviewer_samples_per_category,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for multi-dataset resilient APO."""
    p = argparse.ArgumentParser(description="Crash-resilient Multi-Dataset APO")
    p.add_argument("--datasets", default="all", help="Comma list or 'all'")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-dir", default="results/multidataset_1k")
    p.add_argument("--data-root", default=str(_ROOT / "data/full_256d_int8"))
    p.add_argument("--pop-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--require-reviewer-ready", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reviewer-samples-per-category", type=int, default=1)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit code 0 on completion or clean interrupt."""
    args = parse_args(argv)
    ds_list = list(ALL_DATASETS) if args.datasets.strip().lower() == "all" else [s.strip() for s in args.datasets.split(",") if s.strip()]
    for ds in ds_list:
        res = run_dataset_1k(
            ds, Path(args.out_dir), Path(args.data_root), args.iters,
            args.checkpoint_every, args.resume, args.pop_size, args.seed,
            require_reviewer_ready=args.require_reviewer_ready,
            reviewer_samples_per_category=args.reviewer_samples_per_category,
        )
        if res.get("status") == "interrupted":
            print(f"[{ds}] Interrupted cleanly at iter {res['iteration']}", flush=True)
            return 0
        print(f"[{ds}] Done (skipped={res.get('skipped', False)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
