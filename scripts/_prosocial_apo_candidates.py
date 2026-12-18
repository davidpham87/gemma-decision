"""Pure candidate generation, cluster-guided heads, and semantic audit slices
for Topic + Societal Intent + Swear-Intensifier + Prosocial/Antisocial APO.

All functions are pure (zero disk/network I/O) and <= 20 lines.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from gemma_decision import normalize_l2
from scripts._orth_residual_apo import (
    gram_schmidt_residualize,
    mine_orthogonal_prompt_pairs,
)
from scripts._prosocial_topic_prompts import (
    build_new_strategy_judgments,
    build_new_strategy_rubrics,
)

SWEAR_REGEX = re.compile(
    r"\b(fuck\w*|fck\w*|shit\w*|damn\w*|dammit|bloody|hell|asshole\w*|bitch\w*|bastard\w*)\b",
    re.IGNORECASE,
)


def prepare_v0_from_latest(base_policy: Mapping[str, Any]) -> dict[str, Any]:
    """Reset the latest v50 policy schema to v0 for the new 50-iter run."""
    pol = copy.deepcopy(dict(base_policy))
    pol["policy_id"] = "goemotions_anger_prosocial_v1"
    pol["version"] = 0
    pol["parent_version"] = None
    pol["description"] = (
        "Evolved from goemotions_anger_v50: topic, societal intent, "
        "swear-intensifier polarity, prosocial/antisocial rubrics, and 10-iter FN/FP clusters."
    )
    pol["decisions"]["tree"]["nodes"] = []
    return pol


def _fit_cluster_contrast_vec(
    X_tr: np.ndarray, pos_mask: np.ndarray, neg_mask: np.ndarray, emb_basis: np.ndarray,
) -> tuple[dict[str, Any], float]:
    mask = pos_mask | neg_mask
    y_bin = pos_mask[mask].astype(np.int64)
    if len(np.unique(y_bin)) < 2 or int(np.sum(mask)) < 12:
        w_raw = np.mean(X_tr[pos_mask], axis=0) - np.mean(X_tr[neg_mask], axis=0)
    else:
        clf = LogisticRegression(alpha=1.0, max_iter=250, random_state=42)
        clf.fit(X_tr[mask], y_bin)
        w_raw = np.asarray(clf.coef_[0], dtype=np.float32)
    w_perp, orth = gram_schmidt_residualize(w_raw, emb_basis)
    b = float(-np.median(X_tr @ w_perp))
    return {"w": w_perp, "b": b}, orth


def fit_cluster_guided_heads(
    iteration: int, snap_tr: Mapping[str, Any], X_tr: np.ndarray,
    y_tr: np.ndarray, emb_basis: np.ndarray,
) -> list[dict[str, Any]]:
    """Derive train-only orthogonal contrastive heads from top FP & FN clusters."""
    out: list[dict[str, Any]] = []
    for err_kind, c_key in (("fp", "fp_clusters"), ("fn", "fn_clusters")):
        for rank, cl in enumerate(snap_tr.get(c_key, [])[:2]):
            if cl["size"] < 15 or "_centroid" not in cl:
                continue
            sims = X_tr @ cl["_centroid"]
            near = sims >= float(np.percentile(sims, 92))
            pos_m = (y_tr == 1) if err_kind == "fp" else ((y_tr == 1) & near)
            neg_m = ((y_tr == 0) & near) if err_kind == "fp" else (y_tr == 0)
            if int(np.sum(pos_m)) < 5 or int(np.sum(neg_m)) < 5:
                continue
            head, orth = _fit_cluster_contrast_vec(X_tr, pos_m, neg_m, emb_basis)
            out.append(_cluster_head_spec(iteration, err_kind, rank, cl, head, orth))
    return out


def _cluster_head_spec(
    it: int, err_kind: str, rank: int, cl: Mapping[str, Any],
    head: dict[str, Any], orth: float,
) -> dict[str, Any]:
    topic = cl["topic"].replace("topic_", "")
    hid = f"ch_cl_i{it}_{err_kind}{rank}_{topic[:10]}"
    kw = ", ".join(cl.get("keywords", [])[:3]) or topic
    q = (f"Separate anger from {err_kind.upper()} cluster '{topic}' ({kw}) "
         f"discovered at iter {it}?")
    return {
        "id": hid, "head": head, "orth": orth, "topic": cl["topic"],
        "node": {
            "kind": "contrastive_head", "dimension": f"cluster_{err_kind}_{topic}",
            "question": q, "pos_label": "anger",
            "neg_label": f"{err_kind}_cluster_{topic}",
            "chunk_agg": {"op": "max", "params": {}},
        },
    }


def _cand_add_judgment(
    pol: Mapping[str, Any], jid: str, node: Mapping[str, Any], op: str,
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    nxt["judgments"][jid] = copy.deepcopy(dict(node))
    if jid not in nxt["decisions"]["features"]:
        nxt["decisions"]["features"].append(jid)
    return {"op": op, "target": jid, "sig": f"{op}:{jid}", "policy": nxt}


def _cand_add_rubric_with_children(
    pol: Mapping[str, Any], rid: str, rnode: Mapping[str, Any],
    child_lookup: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    nxt = copy.deepcopy(dict(pol))
    for cid in rnode["children"]:
        if cid not in nxt["judgments"] and cid in child_lookup:
            nxt["judgments"][cid] = copy.deepcopy(child_lookup[cid])
            if cid not in nxt["decisions"]["features"]:
                nxt["decisions"]["features"].append(cid)
    nxt["judgments"][rid] = copy.deepcopy(dict(rnode))
    if rid not in nxt["decisions"]["features"]:
        nxt["decisions"]["features"].append(rid)
    return {"op": "add_strategy_rubric", "target": rid, "sig": f"add_rub:{rid}", "policy": nxt}


def _strategy_candidates(pol: Mapping[str, Any], tried: set[str]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    judgs = build_new_strategy_judgments()
    jmap = dict(judgs)
    for jid, node in judgs:
        sig = f"add_strategy_judgment:{jid}"
        if jid not in pol["judgments"] and sig not in tried:
            cands.append(_cand_add_judgment(pol, jid, node, "add_strategy_judgment"))
    for rid, rnode in build_new_strategy_rubrics():
        if rid not in pol["judgments"] and f"add_rub:{rid}" not in tried:
            cands.append(_cand_add_rubric_with_children(pol, rid, rnode, jmap))
    return cands


def _temp_refinement_for(
    pol: Mapping[str, Any], nid: str, node: Mapping[str, Any], tried: set[str],
) -> dict[str, Any] | None:
    cur_t = float(node.get("temperature", 0.05))
    for nt in (0.03, 0.04, 0.06, 0.08):
        sig = f"tune_temp:{nid}:{nt}"
        if abs(nt - cur_t) > 1e-4 and sig not in tried:
            nxt = copy.deepcopy(dict(pol))
            nxt["judgments"][nid]["temperature"] = nt
            return {"op": "tune_temperature", "target": nid, "sig": sig, "policy": nxt}
    return None


def _agg_refinement_for(
    pol: Mapping[str, Any], nid: str, node: Mapping[str, Any], tried: set[str],
) -> dict[str, Any] | None:
    cur_op = node["child_agg"]["op"]
    for op_name, params in (("logsumexp", {"tau": 0.2}), ("mean", {}), ("max", {})):
        sig = f"tune_agg:{nid}:{op_name}"
        if op_name != cur_op and sig not in tried:
            nxt = copy.deepcopy(dict(pol))
            nxt["judgments"][nid]["child_agg"] = {"op": op_name, "params": params}
            return {"op": "tune_rubric_agg", "target": nid, "sig": sig, "policy": nxt}
    return None


def _rubric_and_temp_refinements(pol: Mapping[str, Any], tried: set[str]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    for nid, node in pol["judgments"].items():
        cand = (
            _temp_refinement_for(pol, nid, node, tried)
            if node["kind"] == "positive_description"
            else _agg_refinement_for(pol, nid, node, tried)
            if node["kind"] == "rubric" else None
        )
        if cand is not None:
            cands.append(cand)
    return cands


def _build_orth_prompt_cand(
    pol: Mapping[str, Any], it: int, k: int, pr: Mapping[str, Any], sig: str,
) -> dict[str, Any]:
    node = {
        "kind": "positive_description", "dimension": f"orth_domain_r{it}",
        "question": f"Domain-orthogonal contrast (cos={pr['cos_d_perp']}): {pr['pos'][:64]}?",
        "pos": [pr["pos"]], "neg": [pr["neg"]],
        "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
    }
    c = _cand_add_judgment(pol, f"q_orth_dom_r{it}_{k}", node, "add_orth_domain_prompt")
    c["sig"], c["pair"] = sig, (pr["pos"], pr["neg"])
    return c


def _domain_orth_prompt_candidates(
    pol: Mapping[str, Any], it: int, d_perp: np.ndarray, dom_keys: Sequence[str],
    dom_mat: np.ndarray, used_pairs: set[tuple[str, str]], tried: set[str],
) -> list[dict[str, Any]]:
    pairs = mine_orthogonal_prompt_pairs(d_perp, dom_keys, dom_mat, used_pairs, top_k=2)
    out: list[dict[str, Any]] = []
    for k, pr in enumerate(pairs):
        sig = f"orth_dom:{pr['pos'][:28]}|{pr['neg'][:28]}"
        if sig not in tried:
            out.append(_build_orth_prompt_cand(pol, it, k, pr, sig))
    return out


def propose_prosocial_candidates(
    pol: Mapping[str, Any], it: int, tried: set[str],
    cluster_specs: Sequence[dict[str, Any]], d_perp: np.ndarray,
    dom_keys: Sequence[str], dom_mat: np.ndarray,
    used_pairs: set[tuple[str, str]], max_cands: int = 5,
) -> list[dict[str, Any]]:
    """Combine strategy dimensions, 10-iter cluster heads, domain orth prompts, and refinements."""
    strat = _strategy_candidates(pol, tried)
    cl_cands = [
        {**_cand_add_judgment(pol, s["id"], s["node"], "add_cluster_head"),
         "cluster_head": (s["id"], s["head"])}
        for s in cluster_specs
        if s["id"] not in pol["judgments"] and f"add_cluster_head:{s['id']}" not in tried
    ]
    orth = _domain_orth_prompt_candidates(pol, it, d_perp, dom_keys, dom_mat, used_pairs, tried)
    refs = _rubric_and_temp_refinements(pol, tried)
    pool = strat[:2] + cl_cands[:2] + orth[:2] + refs[:2] + strat[2:] + refs[2:]
    return pool[:max_cands]


def _format_audit_row(
    idx: int, texts_te: Sequence[str], y_te: np.ndarray, p_te: np.ndarray,
    l28_te: np.ndarray, label_names: Sequence[str], scores: Mapping[str, float],
) -> dict[str, Any]:
    emos = [label_names[c] for c in np.flatnonzero(l28_te[idx] > 0)]
    return {
        "test_idx": int(idx), "y_true": int(y_te[idx]),
        "p_anger": round(float(p_te[idx]), 4), "emotions": emos,
        "text": str(texts_te[idx])[:220],
        "scores": {k: round(float(v), 4) for k, v in scores.items()},
    }


def _rank_slice(
    idxs: np.ndarray, key_arr: np.ndarray, top_k: int, ctx: Mapping[str, Any],
    score_cols: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    if len(idxs) == 0:
        return []
    order = idxs[np.argsort(-key_arr[idxs])[:top_k]]
    return [
        _format_audit_row(
            int(i), ctx["texts"], ctx["y"], ctx["p"], ctx["l28"], ctx["names"],
            {k: float(arr[int(i)]) for k, arr in score_cols.items()},
        )
        for i in order
    ]


_SWEAR_AUDIT_KEYS = (
    "q_swear_adj_positive_polarity", "q_swear_adj_disgust_amplifier",
    "q_swear_adj_hostile_amplifier", "rubric_swear_polarity",
)
_PROSOCIAL_AUDIT_KEYS = (
    "q_intent_societally_favored", "q_stance_prosocial_care",
    "q_stance_antisocial_harm", "rubric_prosocial_vs_antisocial",
    "q_topic_politics_injustice",
)


def build_semantic_audit_slices(
    soa_te: Mapping[str, np.ndarray], y_te: np.ndarray, p_te: np.ndarray,
    texts_te: Sequence[str], l28_te: np.ndarray, label_names: Sequence[str],
) -> dict[str, Any]:
    """Audit swear-intensifier polarity & societally favored vs antisocial intent on test."""
    sw_idxs = np.flatnonzero([bool(SWEAR_REGEX.search(t)) for t in texts_te])
    ctx = {"texts": texts_te, "y": y_te, "p": p_te, "l28": l28_te, "names": label_names}
    sw_cols = {k: soa_te[k] for k in _SWEAR_AUDIT_KEYS if k in soa_te}
    ps_cols = {k: soa_te[k] for k in _PROSOCIAL_AUDIT_KEYS if k in soa_te}
    return {
        "swear_intensifier_audit": _swear_audit_section(sw_idxs, y_te, ctx, sw_cols),
        "prosocial_vs_antisocial_audit": _prosocial_audit_section(y_te, p_te, ctx, ps_cols),
    }


def _swear_audit_section(
    sw_idxs: np.ndarray, y_te: np.ndarray, ctx: Mapping[str, Any],
    sw_cols: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    z = np.zeros(len(y_te))
    sw_pos = sw_cols.get("q_swear_adj_positive_polarity", z)
    sw_dis = sw_cols.get("q_swear_adj_disgust_amplifier", z)
    sw_hos = sw_cols.get("q_swear_adj_hostile_amplifier", z)
    return {
        "n_swear_test_docs": int(len(sw_idxs)),
        "swear_anger_rate": round(float(np.mean(y_te[sw_idxs])) if len(sw_idxs) else 0.0, 4),
        "positive_swear_examples": _rank_slice(sw_idxs, sw_pos - sw_hos, 8, ctx, sw_cols),
        "disgust_swear_examples": _rank_slice(sw_idxs, sw_dis - sw_hos, 8, ctx, sw_cols),
        "hostile_swear_examples": _rank_slice(sw_idxs, sw_hos - sw_pos, 8, ctx, sw_cols),
    }


def _prosocial_audit_section(
    y_te: np.ndarray, p_te: np.ndarray, ctx: Mapping[str, Any],
    ps_cols: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    z = np.zeros(len(y_te))
    all_idx = np.arange(len(y_te))
    high_p = np.flatnonzero((p_te >= 0.25) | (y_te == 1))
    fav = ps_cols.get("q_intent_societally_favored", z)
    anti = ps_cols.get("q_stance_antisocial_harm", z)
    return {
        "n_high_anger_candidates": int(len(high_p)),
        "societally_favored_outrage": _rank_slice(high_p, fav - anti, 8, ctx, ps_cols),
        "antisocial_hostility": _rank_slice(high_p, anti - fav, 8, ctx, ps_cols),
        "top_prosocial_overall": _rank_slice(all_idx, fav, 6, ctx, ps_cols),
    }
