"""Pure helpers for Evidential (p_j, r_j, u_j) APO evaluation & enrichment.

Uses cached out-of-domain google/embeddinggemma-2 prompt vectors as `irrel`
anchors (zero synthetic embeddings) so every `positive_description` node emits
Subjective Logic triples (b, d, u) <-> (p, r, u) and rubric nodes aggregate via
`rel_mean` / `rel_noisy_or`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from gemma_decision.evidential import (
    evidential_to_simplex,
    score_evidential_pos_desc_2d,
)
from gemma_decision.policy import aggregate_evidential
from scripts._apo_3ds_audit import serialize_tree_dict
from scripts._apo_3ds_common import (
    _topo_order,
    compute_metrics,
    compute_stability,
    fit_newton_residual_step,
    score_head,
    tune_f1_threshold,
)
from scripts._apo_3ds_prompts import get_prompt_bank

EVIDENTIAL_AGG_OPS = (
    "rel_mean", "rel_noisy_or", "mean", "max", "logsumexp", "top_k_mean",
    "noisy_or",
)
_ALL_DS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")


def irrel_anchors_for_dataset(ds_id: str) -> list[str]:
    """Return 2 cached out-of-domain google/embeddinggemma-2 `irrel` anchors."""
    return [
        str(get_prompt_bank(other)[0]["pos"][0])
        for other in _ALL_DS
        if other != ds_id
    ]


def evidential_node_formula(mod: str, temp: float) -> str:
    """Format human-readable 3-way Subjective Logic formula string."""
    return (
        f"b/(b+d) where [b,d,u]=softmax([x_{mod}·pos, "
        f"x_{mod}·neg, x_{mod}·irrel]/{temp})"
    )


def _upgrade_node_evid(nd: dict[str, Any], anchors: list[str], r_idx: int) -> int:
    if nd.get("kind") == "positive_description":
        nd["irrel"] = list(anchors)
        nd["irrel_provenance"] = "cross_domain_cached_eg2"
        temp = float(nd.get("temperature", 0.05))
        nd["formula"] = evidential_node_formula(str(nd.get("modality", "mm")), temp)
        return r_idx
    if nd.get("kind") == "rubric":
        op = "rel_mean" if r_idx % 2 == 0 else "rel_noisy_or"
        nd["child_agg"] = {"op": op, "params": {}}
        nd["formula"] = f"{op}(children, rels)"
        return r_idx + 1
    return r_idx


def attach_evidential_to_policy(pol: Mapping[str, Any], ds_id: str) -> dict[str, Any]:
    """Upgrade v0 policy nodes with 3-way `irrel` anchors & `rel_*` rubrics."""
    nxt = copy.deepcopy(dict(pol))
    anchors, r_idx = irrel_anchors_for_dataset(ds_id), 0
    for nd in nxt["judgments"].values():
        r_idx = _upgrade_node_evid(nd, anchors, r_idx)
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
        "relevance": round(float(r_val), 4),
        "uncertainty": round(float(simp["u"][0]), 4),
        "belief": round(float(simp["b"][0]), 4),
        "disbelief": round(float(simp["d"][0]), 4),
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
