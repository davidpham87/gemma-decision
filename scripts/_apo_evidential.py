"""Pure helpers for Evidential (p_j, r_j, u_j) APO evaluation & benchmarking.

Supports both cached cross-domain `irrel` anchors and Colab-embedded in-domain
`irrel` anchors (google/embeddinggemma-2 256d int8, zero synthetic vectors),
plus fine-grained per-iteration speed benchmarking summaries.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from gemma_decision.evidential import (
    evidential_to_simplex,
    score_evidential_pos_desc_2d,
)
from gemma_decision.policy import aggregate_evidential
from scripts._apo_3ds_audit import serialize_tree_dict
from scripts._apo_3ds_common import (
    DATA_DIR,
    _topo_order,
    compute_metrics,
    compute_stability,
    fit_newton_residual_step,
    load_prompt_lookup,
    score_head,
    tune_f1_threshold,
)
from scripts._apo_3ds_prompts import get_prompt_bank
from scripts._apo_evidential_prompts import get_in_domain_irrel

EVIDENTIAL_AGG_OPS = (
    "rel_mean", "rel_noisy_or", "mean", "max", "logsumexp", "top_k_mean",
    "noisy_or",
)
_ALL_DS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
IRREL_NPZ_PATH = DATA_DIR / "apo_3ds_irrel_prompts_256d_int8.npz"


def _in_domain_centroid_key(ds_id: str) -> str:
    return f"In-domain neutral anchor (balanced centroid): {get_in_domain_irrel(ds_id)[0]}"


def irrel_anchors_for_dataset(ds_id: str, mode: str = "in_domain") -> list[str]:
    """Return `irrel` prompt strings for `mode` ('in_domain' or 'cross_domain')."""
    if mode == "in_domain":
        return [_in_domain_centroid_key(ds_id)]
    return [
        str(get_prompt_bank(other)[0]["pos"][0])
        for other in _ALL_DS
        if other != ds_id
    ]


def irrel_provenance_tag(mode: str) -> str:
    """Return canonical provenance label for the active `irrel` prompt mode."""
    return "in_domain_eg2_colab_cpu_balanced_centroid" if mode == "in_domain" else "cross_domain_cached_eg2"


def load_evidential_prompt_lookup(mode: str = "in_domain") -> dict[str, np.ndarray]:
    """Load base prompt embeddings merged with balanced in-domain `irrel` centroids."""
    lookup = load_prompt_lookup()
    if mode == "in_domain" and Path(IRREL_NPZ_PATH).exists():
        raw_ir = load_prompt_lookup(IRREL_NPZ_PATH)
        lookup.update(raw_ir)
        for ds_id in _ALL_DS:
            vecs = [raw_ir[p] for p in get_in_domain_irrel(ds_id) if p in raw_ir]
            if vecs:
                c = np.mean(np.stack(vecs, axis=0), axis=0)
                lookup[_in_domain_centroid_key(ds_id)] = (c / max(float(np.linalg.norm(c)), 1e-8)).astype(np.float32)
    return lookup


def evidential_node_formula(mod: str, temp: float) -> str:
    """Format human-readable 3-way Subjective Logic formula string."""
    return (
        f"b/(b+d) where [b,d,u]=softmax([x_{mod}·pos, "
        f"x_{mod}·neg, x_{mod}·irrel]/{temp})"
    )


def _upgrade_node_evid(
    nd: dict[str, Any], anchors: list[str], prov: str, r_idx: int,
) -> int:
    if nd.get("kind") == "positive_description":
        nd["irrel"] = list(anchors)
        nd["irrel_provenance"] = prov
        temp = float(nd.get("temperature", 0.05))
        nd["formula"] = evidential_node_formula(str(nd.get("modality", "mm")), temp)
        return r_idx
    if nd.get("kind") == "rubric":
        op = "rel_mean" if r_idx % 2 == 0 else "rel_noisy_or"
        nd["child_agg"] = {"op": op, "params": {}}
        nd["formula"] = f"{op}(children, rels)"
        return r_idx + 1
    return r_idx


def attach_evidential_to_policy(
    pol: Mapping[str, Any], ds_id: str, mode: str = "in_domain",
) -> dict[str, Any]:
    """Upgrade v0 policy nodes with 3-way `irrel` anchors & `rel_*` rubrics."""
    nxt = copy.deepcopy(dict(pol))
    anchors, prov, r_idx = irrel_anchors_for_dataset(ds_id, mode), irrel_provenance_tag(mode), 0
    for nd in nxt["judgments"].values():
        r_idx = _upgrade_node_evid(nd, anchors, prov, r_idx)
    return nxt


def evidential_cache_key(
    nid: str, node: Mapping[str, Any], ds_id: str, child_keys: Sequence[str],
) -> str:
    """Content-addressed SHA-256 key covering `irrel` and `child_agg`."""
    payload = {
        "ds": ds_id, "kind": node.get("kind"), "mod": node.get("modality"),
        "id": nid if node.get("kind") != "positive_description" else None,
        "pos": list(node.get("pos", ())), "neg": list(node.get("neg", ())),
        "irrel": list(node.get("irrel", ())), "agg": node.get("child_agg"),
        "temp": float(node.get("temperature", 0.05)), "children": list(child_keys),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _score_evidential_leaf(
    nid: str, node: Mapping[str, Any], ds: Mapping[str, Any],
    heads: Mapping[str, Mapping[str, Any]], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    mod = str(node.get("modality", "mm"))
    if node["kind"] == "positive_description":
        return score_evidential_pos_desc_2d(ds["modalities"][mod], node, prompt_embs)
    if node.get("source") == "cross_modal_cos":
        p = np.clip((ds["cos_it"] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        return p, np.ones_like(p)
    if mod == "img_minus_txt":
        vec = ds["modalities"]["img"] - ds["modalities"]["txt"]
        nrm = np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
        p = score_head((vec / nrm).astype(np.float32), heads[nid])
        return p, np.ones_like(p)
    p = score_head(ds["modalities"][mod], heads[nid])
    return p, np.ones_like(p)


def _compute_evidential_node(
    nid: str, node: Mapping[str, Any], ds: Mapping[str, Any],
    heads: Mapping[str, Mapping[str, Any]], cols: Mapping[str, np.ndarray],
    rels: Mapping[str, np.ndarray], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if node["kind"] == "rubric":
        kids = node["children"]
        p_mat = np.column_stack([cols[c] for c in kids]).astype(np.float32)
        r_mat = np.column_stack([rels[c] for c in kids]).astype(np.float32)
        return aggregate_evidential(p_mat, r_mat, node.get("child_agg"))
    return _score_evidential_leaf(nid, node, ds, heads, prompt_embs)


def eval_evidential_columns(
    policy: Mapping[str, Any], ds: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]],
    memo: dict[str, tuple[np.ndarray, np.ndarray]], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Evaluate policy DAG returning (p_cols, r_cols, u_cols, cache_stats)."""
    judgments = policy["judgments"]
    keys, cols, rels, stats = {}, {}, {}, {"hits": 0, "misses": 0}
    for nid in _topo_order(judgments):
        nd = judgments[nid]
        k = evidential_cache_key(nid, nd, ds["dataset_id"], [keys[c] for c in nd.get("children", ())])
        keys[nid] = k
        if k in memo:
            p, r = memo[k]
            stats["hits"] += 1
        else:
            p, r = _compute_evidential_node(nid, nd, ds, heads, cols, rels, prompt_embs)
            memo[k], stats["misses"] = (p, r), stats["misses"] + 1
        cols[nid], rels[nid] = p, r
    return cols, rels, {n: (1.0 - r).astype(np.float32) for n, r in rels.items()}, stats


def eval_evidential_newton_step(
    pol: Mapping[str, Any], ev_cur: Mapping[str, Any], ds: Mapping[str, Any], cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one incremental Newton residual tree while preserving rels."""
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([ev_cur["cols"][f] for f in feats]).astype(np.float32)
    res = fit_newton_residual_step(
        F, ds["y"][ds["tr"]], ev_cur["p"], ds["tr"],
        cfg["max_depth"], cfg["min_leaf"], cfg["eta"], cfg["reg_lambda"],
    )
    va, te, p_new = ds["va"], ds["te"], res["p_new"]
    tau = tune_f1_threshold(ds["y"][va], p_new[va])
    stab = compute_stability(ds["y"][te], ev_cur["p"][te] >= ev_cur["tau"], p_new[te] >= tau, ev_cur["p"][te], p_new[te])
    return {
        **ev_cur, "trees": [*ev_cur["trees"], serialize_tree_dict(res, feats)], "p": p_new,
        "tau": tau, "stab": stab, "m_va": compute_metrics(ds["y"][va], p_new[va], tau),
        "m_te": compute_metrics(ds["y"][te], p_new[te], tau),
    }


def _node_evid_fields(p_val: float, r_val: float) -> dict[str, float]:
    simp = evidential_to_simplex(
        np.array([p_val], np.float32), np.array([r_val], np.float32),
    )
    return {
        "relevance": round(float(r_val), 4), "uncertainty": round(float(simp["u"][0]), 4),
        "belief": round(float(simp["b"][0]), 4), "disbelief": round(float(simp["d"][0]), 4),
    }


def _mean_evid_for_row(
    feats: Sequence[str], g_idx: int,
    cols: Mapping[str, np.ndarray], rels: Mapping[str, np.ndarray],
) -> dict[str, float]:
    p_m = float(np.mean([float(cols[f][g_idx]) for f in feats]))
    r_m = float(np.mean([float(rels[f][g_idx]) for f in feats]))
    return _node_evid_fields(p_m, r_m)


def enrich_explanations_evidential(
    explanations: list[dict[str, Any]], pol: Mapping[str, Any],
    cols: Mapping[str, np.ndarray], rels: Mapping[str, np.ndarray],
    ds: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Attach (relevance, uncertainty, belief, disbelief) to explanations."""
    feats, te = list(pol["decisions"]["features"]), ds["te"]
    for ex in explanations:
        g_idx = int(te[int(ex["test_pos"])])
        ex.update(_mean_evid_for_row(feats, g_idx, cols, rels))
        for c in ex.get("contributions", ()):
            nid = c["node_id"]
            if nid in cols and nid in rels:
                c.update(_node_evid_fields(float(cols[nid][g_idx]), float(rels[nid][g_idx])))
    return explanations


def summarize_evidential_stats(
    pol: Mapping[str, Any], rels: Mapping[str, np.ndarray], te_idx: np.ndarray,
) -> dict[str, Any]:
    """Summarize locked-test relevance and uncertainty across prompt/rubric nodes."""
    per_node: dict[str, dict[str, float]] = {}
    for nid, nd in pol["judgments"].items():
        if nd.get("kind") in ("positive_description", "rubric") and nid in rels:
            r = rels[nid][te_idx]
            u = 1.0 - r
            per_node[nid] = {
                "mean_r": round(float(np.mean(r)), 4),
                "mean_u": round(float(np.mean(u)), 4),
                "frac_low_rel": round(float(np.mean(u >= 0.5)), 4),
            }
    return per_node


def _phase_stats(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2), "p50_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2), "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2), "total_s": round(float(np.sum(arr) / 1000.0), 2),
    }


def summarize_speed_benchmark(iters: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-iteration speed breakdowns across all APO iterations > 0."""
    timed = [r["iter_timing_ms"] for r in iters[1:] if r.get("iter_timing_ms")]
    if not timed:
        return {}
    phases = ("packet_ms", "vibe_ms", "screen_ms", "eval_ms", "tree_ms", "total_ms")
    by_phase = {k: _phase_stats([t.get(k, 0.0) for t in timed]) for k in phases}
    tot_s = max(by_phase["total_ms"]["total_s"], 1e-6)
    vibe_s = by_phase["vibe_ms"]["total_s"]
    return {
        "n_timed_iters": len(timed), "phases": by_phase,
        "iters_per_min": round(float(len(timed) * 60.0 / tot_s), 2),
        "vibe_share_pct": round(float(100.0 * vibe_s / tot_s), 2),
        "compute_share_pct": round(float(100.0 * max(tot_s - vibe_s, 0.0) / tot_s), 2),
    }
