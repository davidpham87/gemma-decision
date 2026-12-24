"""Reviewer-ready v0 policies, nested rubrics, and APO specs for 3 datasets.

Every node includes explicit human-readable question text ending in `?`,
strictly affirmative labels/descriptions (zero negation tokens), input
modality channel, exact computation formula, and aggregation operator
(`chunk_agg` / `child_agg`). All fitted heads train strictly on `sp == 0`.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._apo_3ds_common import fit_modality_head
from scripts._apo_3ds_prompts import get_v0_prompt_nodes
from scripts._apo_3ds_sidecar import build_sidecar_sublabel_nodes

DATASET_META: dict[str, dict[str, Any]] = {
    "thruvislies_covid19": {
        "title": "ThruVisLies-COVID19", "target_name": "is_misleading",
        "pos_name": "Misleading Chart", "neg_name": "Trustworthy Chart",
        "license": "CC-BY-NC-4.0", "redacted": False,
        "source": "XAIber-lab/thruvislies-covid19",
        "domain": "Visual Chart Misinformation Policy",
        "split_note": "Stratified 80/10/10 (source single split)",
    },
    "crisismmd": {
        "title": "QCRI/CrisisMMD", "target_name": "informative",
        "pos_name": "Informative Crisis Post",
        "neg_name": "Off-Topic or Promotional Post",
        "license": "CC-BY-NC-SA-4.0", "redacted": False,
        "source": "QCRI/CrisisMMD",
        "domain": "Humanitarian Crisis Triage Policy",
        "split_note": "Official train / dev / test splits",
    },
    "shopify_product_catalogue": {
        "title": "Shopify/product-catalogue",
        "target_name": "ground_truth_is_secondhand",
        "pos_name": "Secondhand Listing",
        "neg_name": "Brand-New Retail Listing",
        "license": "Apache-2.0", "redacted": False,
        "source": "Shopify/product-catalogue",
        "domain": "Marketplace Condition Policy (0.75% rare)",
        "split_note": "Official test + stratified train/val (87.5/12.5 of train)",
    },
}

_DELTA_FORMULA = "sigmoid(scale * (w · norm(x_img - x_txt) + b))"

_TVL_HEAD_ROWS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    ("h_img_primary", "visual_chart_distortion", "img",
     "Does the chart image exhibit visual distortion cues associated with misleading COVID-19 plots?",
     "Image-only misleading chart evidence",
     "Distorted or misleading chart visual cues",
     "Proportional trustworthy chart visual layout"),
    ("h_txt_primary", "caption_claim_risk", "txt",
     "Does the post text framing suggest an exaggerated or misleading claim about the chart?",
     "Text-only misleading claim framing",
     "Exaggerated or misleading chart caption claim",
     "Measured factual statistical caption summary"),
    ("h_mm_primary", "joint_chart_misleading", "mm",
     "Does the combined chart image and caption jointly signal a misleading visualization?",
     "Joint multimodal misleading chart score",
     "Jointly misleading chart image and caption",
     "Jointly transparent chart image and factual caption"),
)

_CMD_HEAD_ROWS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    ("h_img_primary", "visual_crisis_evidence", "img",
     "Does the photo depict observable disaster damage, affected people, or emergency response?",
     "Image-only humanitarian crisis evidence",
     "Observable disaster damage or rescue scene photo",
     "Promotional graphic or everyday lifestyle photo"),
    ("h_txt_primary", "tweet_report_signal", "txt",
     "Does the tweet report concrete crisis conditions, locations, or humanitarian needs?",
     "Text-only crisis informativeness score",
     "Concrete eyewitness crisis report or relief need",
     "General sympathy message or routine commentary"),
    ("h_mm_primary", "joint_crisis_informative", "mm",
     "Does the combined tweet text and photo provide actionable humanitarian crisis information?",
     "Joint multimodal crisis informativeness",
     "Actionable multimodal crisis field report",
     "Off-topic promotional or general reaction post"),
)

_SHP_HEAD_ROWS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    ("h_img_primary", "visual_condition_cue", "img",
     "Does the product photo display visual cues typical of secondhand or pre-owned items?",
     "Image-only secondhand condition signal",
     "Pre-owned item patina, wear, or home-taken photo",
     "Pristine factory-fresh item on crisp studio backdrop"),
    ("h_txt_primary", "listing_text_condition", "txt",
     "Does the product title and description describe used, vintage, refurbished, or pre-owned status?",
     "Text-only secondhand listing cue",
     "Pre-owned, vintage, or refurbished listing copy",
     "Brand-new factory-sealed retail listing copy"),
    ("h_mm_primary", "joint_secondhand_signal", "mm",
     "Does the combined product photo and description indicate a secondhand item?",
     "Joint multimodal secondhand score",
     "Jointly secondhand, vintage, or pre-owned listing",
     "Jointly brand-new retail catalog listing"),
)

# Rubric row schema: (nid, dim, question, sem, children_or_tag, op, params)
_TVL_RUBRIC_ROWS: tuple[tuple[str, str, str, str, Any, str, dict[str, Any]], ...] = (
    ("rubric_prompt_signals", "prompt_distortion_signals",
     "Do the explicit visual and caption distortion prompts flag misleading chart cues?",
     "Aggregated positive-description chart distortion cues",
     "__PROMPTS__", "logsumexp", {"tau": 0.25}),
    ("rubric_visual_evidence", "visual_evidence",
     "Is there strong visual or joint evidence of a misleading chart design?",
     "Aggregated visual and multimodal distortion risk",
     ["h_img_primary", "h_mm_primary", "pd_tvl_truncated_axis", "pd_tvl_area_3d"],
     "logsumexp", {"tau": 0.25}),
    ("rubric_caption_and_gap", "caption_and_gap",
     "Do the caption framing and image-caption divergence indicate misleading presentation?",
     "Aggregated text framing and cross-modal gap",
     ["h_txt_primary", "h_img_txt_delta", "q_cross_modal_cos", "pd_tvl_alarmist_caption"],
     "mean", {}),
    ("rubric_misleading_policy", "misleading_policy",
     "Overall, does the post meet the misleading-visualization policy threshold?",
     "Top-level misleading chart policy rubric",
     ["rubric_visual_evidence", "rubric_caption_and_gap", "rubric_prompt_signals"],
     "mean", {}),
)

_CMD_RUBRIC_ROWS: tuple[tuple[str, str, str, str, Any, str, dict[str, Any]], ...] = (
    ("rubric_prompt_signals", "prompt_crisis_signals",
     "Do the explicit disaster-impact prompts flag observable crisis damage or urgent needs?",
     "Aggregated positive-description crisis impact cues",
     "__PROMPTS__", "logsumexp", {"tau": 0.25}),
    ("rubric_visual_crisis", "visual_crisis",
     "Does visual inspection confirm crisis relevance from the photo or joint context?",
     "Aggregated visual and multimodal crisis signal",
     ["h_img_primary", "h_mm_primary", "pd_cmd_collapsed_bldg", "pd_cmd_flooded_roads"],
     "logsumexp", {"tau": 0.25}),
    ("rubric_text_corroboration", "text_corroboration",
     "Do the tweet content and image-text relationship corroborate an informative report?",
     "Aggregated text and alignment corroboration",
     ["h_txt_primary", "h_img_txt_delta", "q_cross_modal_cos", "pd_cmd_urgent_relief"],
     "mean", {}),
    ("rubric_informative_policy", "informative_policy",
     "Overall, should this crisis post be routed as informative for humanitarian triage?",
     "Top-level crisis informativeness rubric",
     ["rubric_visual_crisis", "rubric_text_corroboration", "rubric_prompt_signals"],
     "mean", {}),
)

_SHP_RUBRIC_ROWS: tuple[tuple[str, str, str, str, Any, str, dict[str, Any]], ...] = (
    ("rubric_prompt_signals", "prompt_condition_signals",
     "Do the explicit wear, staging, and listing-copy prompts indicate pre-owned merchandise?",
     "Aggregated positive-description secondhand cues",
     "__PROMPTS__", "logsumexp", {"tau": 0.25}),
    ("rubric_condition_evidence", "condition_evidence",
     "Is there combined visual, textual, or joint evidence that the item is secondhand?",
     "Aggregated listing condition risk",
     ["h_img_primary", "h_txt_primary", "h_mm_primary", "pd_shp_surface_wear", "pd_shp_preowned_copy"],
     "logsumexp", {"tau": 0.25}),
    ("rubric_category_context", "category_context",
     "Which major product taxonomy branches match this listing to contextualize secondhand priors?",
     "Nested product category sibling context rubric",
     "__CATS__", "max", {}),
    ("rubric_secondhand_policy", "secondhand_policy",
     "Overall, should this marketplace listing be flagged under the secondhand-item policy?",
     "Top-level secondhand classification rubric",
     ["rubric_condition_evidence", "rubric_prompt_signals", "h_img_txt_delta", "q_cross_modal_cos"],
     "mean", {}),
)

_AGG_OPS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("mean", {}), ("max", {}), ("logsumexp", {"tau": 0.25}),
    ("noisy_or", {"alpha": 0.85}), ("top_k_mean", {"k": 2}),
)


def _leaf_node(
    dim: str, mod: str, question: str, sem: str, pos_lbl: str, neg_lbl: str,
    formula: str = "sigmoid(scale * (w · x + b))", source: str = "linear_head",
) -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "modality": mod, "source": source,
        "dimension": dim, "question": question, "semantic_label": sem,
        "pos_label": pos_lbl, "neg_label": neg_lbl, "formula": formula,
        "chunk_agg": {"op": "mean", "params": {}},
    }


def _nodes_from_rows(
    rows: Sequence[tuple[str, str, str, str, str, str, str]],
) -> dict[str, dict[str, Any]]:
    return {
        nid: _leaf_node(dim, mod, q, sem, pos_l, neg_l)
        for nid, dim, mod, q, sem, pos_l, neg_l in rows
    }


def _rubric_formula(op: str, params: Mapping[str, Any]) -> str:
    if op == "logsumexp":
        return f"tau * log(mean(exp(child / tau))), tau={params.get('tau', 0.25)}"
    if op == "noisy_or":
        return f"1 - prod(1 - alpha * child), alpha={params.get('alpha', 1.0)}"
    if op == "top_k_mean":
        return f"mean(top_{params.get('k', 2)}(children))"
    if op == "linear":
        return "clip(sum(w_j * child_j) + b, 0, 1)"
    return f"{op}(children)"


def _rubric_node(
    dim: str, question: str, sem: str, children: list[str],
    op: str = "mean", params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = params or {}
    return {
        "kind": "rubric", "dimension": dim, "question": question,
        "semantic_label": sem, "children": list(children),
        "child_agg": {"op": op, "params": dict(p)},
        "formula": _rubric_formula(op, p),
    }


def _rubrics_from_rows(
    rows: Sequence[tuple[str, str, str, str, Any, str, dict[str, Any]]],
    prompt_ids: list[str],
    cat_ids: list[str] = (),
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for nid, dim, q, sem, ch, op, params in rows:
        kids = prompt_ids if ch == "__PROMPTS__" else (list(cat_ids) if ch == "__CATS__" else list(ch))
        out[nid] = _rubric_node(dim, q, sem, kids, op=op, params=params)
    return out


def _cos_node(domain_q: str) -> dict[str, Any]:
    return _leaf_node(
        dim="cross_modal_alignment", mod="img+txt", question=domain_q,
        sem="Normalized cosine agreement between image and text embeddings",
        pos_lbl="Semantically aligned image and text",
        neg_lbl="Semantically divergent image and text",
        formula="(cos(x_img, x_txt) + 1) / 2", source="cross_modal_cos",
    )


def _fit_delta_head(ds: Mapping[str, Any], reg_c: float = 1.0) -> dict[str, Any]:
    tr = ds["tr"]
    diff = ds["modalities"]["img"] - ds["modalities"]["txt"]
    nrm = np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)
    Xd = (diff / nrm).astype(np.float32)
    return fit_modality_head(
        Xd[tr], ds["y"][tr], "img_minus_txt",
        reg_c=reg_c, fit_scope="train_img_minus_txt",
    )


def _build_base_heads(ds: Mapping[str, Any], reg_c: float = 1.0) -> dict[str, dict[str, Any]]:
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    return {
        "h_img_primary": fit_modality_head(ds["modalities"]["img"][tr], y_tr, "img", reg_c=reg_c),
        "h_txt_primary": fit_modality_head(ds["modalities"]["txt"][tr], y_tr, "txt", reg_c=reg_c),
        "h_mm_primary": fit_modality_head(ds["modalities"]["mm"][tr], y_tr, "mm", reg_c=reg_c),
        "h_img_txt_delta": _fit_delta_head(ds, reg_c=reg_c),
    }


def _attach_sublabel_rubric(
    judgments: dict[str, Any], sub_nodes: dict[str, Any], top_rubric_id: str,
    question: str, sem: str,
) -> None:
    if not sub_nodes:
        return
    top = judgments.pop(top_rubric_id)
    judgments.update(sub_nodes)
    judgments["rubric_atomic_sublabels"] = _rubric_node(
        "atomic_sublabel_evidence", question, sem,
        list(sub_nodes.keys()), op="logsumexp", params={"tau": 0.25},
    )
    top["children"].append("rubric_atomic_sublabels")
    judgments[top_rubric_id] = top


def _build_standard_v0(
    ds: Mapping[str, Any], ds_id: str, reg_c: float, head_rows: tuple[Any, ...],
    delta_node: dict[str, Any], cos_q: str, rubric_rows: tuple[Any, ...],
    top_rubric_id: str, sub_q: str, sub_sem: str, target_dim: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    heads = _build_base_heads(ds, reg_c=reg_c)
    sub_nodes, sub_heads = build_sidecar_sublabel_nodes(ds)
    heads.update(sub_heads)
    pnodes = get_v0_prompt_nodes(ds_id)
    judgments: dict[str, Any] = {
        **_nodes_from_rows(head_rows), "h_img_txt_delta": delta_node,
        "q_cross_modal_cos": _cos_node(cos_q), **pnodes,
        **_rubrics_from_rows(rubric_rows, list(pnodes.keys())),
    }
    _attach_sublabel_rubric(judgments, sub_nodes, top_rubric_id, sub_q, sub_sem)
    return _pack_policy(ds_id, judgments, target_dim), heads


def _build_thruvislies_v0(ds: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    delta = _leaf_node(
        "modality_gap_signal", "img_minus_txt",
        "Does the directional gap between chart image and caption point toward a misleading plot?",
        "Image-minus-text discrepancy head", "Divergent chart visual versus caption claim",
        "Consistent chart visual and factual caption", formula=_DELTA_FORMULA)
    return _build_standard_v0(
        ds, "thruvislies_covid19", 1.5, _TVL_HEAD_ROWS, delta,
        "How strongly do the chart image embedding and its caption text embedding align semantically?",
        _TVL_RUBRIC_ROWS, "rubric_misleading_policy",
        "Do any of the atomic chart-distortion or reasoning-error sub-labels trigger on this post?",
        "Aggregated train-only atomic chart-error sub-label heads", "misleading_chart",
    )


def _build_crisismmd_v0(ds: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    delta = _leaf_node(
        "modality_gap_crisis", "img_minus_txt",
        "Does the contrast between photo and tweet indicate genuine field reporting versus commentary?",
        "Image-minus-text crisis discrepancy head", "Field disaster photo stronger than caption",
        "General commentary stronger than attached photo", formula=_DELTA_FORMULA)
    return _build_standard_v0(
        ds, "crisismmd", 1.0, _CMD_HEAD_ROWS, delta,
        "How closely does the attached disaster photo match the meaning of the tweet text?",
        _CMD_RUBRIC_ROWS, "rubric_informative_policy",
        "Do any atomic humanitarian-category or physical-damage sub-labels trigger on this crisis post?",
        "Aggregated train-only humanitarian and damage sub-label heads", "informative_crisis_post",
    )


def _build_shopify_category_heads(
    ds: Mapping[str, Any], top_k: int = 5,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    tr = ds["tr"]
    cats_tr = [ds["top_cats"][i] for i in tr]
    chosen = [c for c, _ in Counter(cats_tr).most_common(top_k)]
    heads, nodes, X_mm = {}, {}, ds["modalities"]["mm"][tr]
    for idx, cat in enumerate(chosen):
        yc = np.array([1 if c == cat else 0 for c in cats_tr], dtype=np.int64)
        slug = cat.lower().replace(" & ", "_").replace(", ", "_").replace(" ", "_")
        hid = f"h_cat_{idx}_{slug[:12]}"
        heads[hid] = fit_modality_head(X_mm, yc, "mm", reg_c=1.0, fit_scope=f"train_cat_{cat}")
        nodes[hid] = _leaf_node(
            f"category_{slug[:16]}", "mm",
            f"Does this listing belong to the {cat} product taxonomy branch?",
            f"Top-level category sibling head: {cat}",
            f"Product belonging to {cat} catalog branch",
            "Product belonging to peer catalog branches",
        )
    return nodes, heads


def _build_shopify_v0(ds: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    heads = _build_base_heads(ds, reg_c=2.0)
    cat_nodes, cat_heads = _build_shopify_category_heads(ds, top_k=5)
    heads.update(cat_heads)
    pnodes = get_v0_prompt_nodes("shopify_product_catalogue")
    delta_node = _leaf_node(
        "modality_gap_condition", "img_minus_txt",
        "Does the contrast between listing photo and copy signal an implicit or visible pre-owned item?",
        "Image-minus-text condition discrepancy head",
        "Photo showing visible wear beyond listing copy",
        "Consistent brand-new studio photo and retail copy",
        formula=_DELTA_FORMULA,
    )
    cos_q = "How strongly does the product image align with the listing title and description text?"
    judgments: dict[str, Any] = {
        **_nodes_from_rows(_SHP_HEAD_ROWS), "h_img_txt_delta": delta_node,
        "q_cross_modal_cos": _cos_node(cos_q), **cat_nodes, **pnodes,
        **_rubrics_from_rows(_SHP_RUBRIC_ROWS, list(pnodes.keys()), list(cat_nodes.keys())),
    }
    return _pack_policy("shopify_product_catalogue", judgments, "secondhand_listing"), heads


def _pack_policy(ds_id: str, judgments: dict[str, Any], target_dim: str) -> dict[str, Any]:
    feats = list(judgments.keys())
    return {
        "policy_id": f"{ds_id}_apo_policy", "version": 0, "parent_version": None,
        "description": f"Decomplected multimodal policy DAG for {DATASET_META[ds_id]['title']} ({target_dim}).",
        "judgments": judgments,
        "decisions": {
            "features": feats,
            "aggregate_rubrics": [k for k, v in judgments.items() if v["kind"] == "rubric"],
            "tree": {"max_depth": 3, "min_samples_leaf": 30, "nodes": []},
            "modes": {
                "balanced": {"threshold": 0.5, "confidence_threshold": 0.15, "on_low_confidence": "abstain"},
                "high_precision": {"threshold": 0.75, "confidence_threshold": 0.25, "on_low_confidence": "escalate"},
                "high_recall": {"threshold": 0.25, "confidence_threshold": 0.10, "on_low_confidence": "escalate"},
            },
        },
    }


def build_v0_bundle(ds: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Dispatch initial v0 reviewer-ready policy and base heads by dataset id."""
    builders = {
        "thruvislies_covid19": _build_thruvislies_v0,
        "crisismmd": _build_crisismmd_v0,
        "shopify_product_catalogue": _build_shopify_v0,
    }
    return builders[ds["dataset_id"]](ds)


def _orth_head_candidate(
    ds: Mapping[str, Any], sw: np.ndarray, mod: str, reg_c: float,
    emb_basis_by_mod: Mapping[str, np.ndarray], step_idx: int,
) -> dict[str, Any]:
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    hd = fit_modality_head(
        ds["modalities"][mod][tr], y_tr, mod, reg_c=reg_c, sample_weight=sw,
        emb_basis=emb_basis_by_mod.get(mod), fit_scope=f"train_res_weighted_s{step_idx}",
    )
    node = _leaf_node(
        f"orth_res_{mod}_s{step_idx}", mod,
        f"Does the {mod} orthogonal residual direction #{step_idx} distinguish remaining errors?",
        f"Residual-weighted Gram-Schmidt orthogonal {mod} head (step {step_idx})",
        f"Target-class residual {mod} pattern", f"Baseline-class residual {mod} pattern",
        formula=f"sigmoid(w_orth_{mod} · x_{mod} + b)", source="orth_residual_head",
    )
    return {"id": f"ch_orth_{mod}_s{step_idx}", "head": hd, "node": node}


def propose_orth_head_candidates(
    ds: Mapping[str, Any], p_tr: np.ndarray,
    emb_basis_by_mod: Mapping[str, np.ndarray], step_idx: int,
) -> list[dict[str, Any]]:
    """Propose orthogonal residual-weighted heads across img/txt/mm on train."""
    y_tr = ds["y"][ds["tr"]].astype(np.float64)
    sw = (1.0 + 4.0 * np.abs(y_tr - p_tr.astype(np.float64))).astype(np.float32)
    reg_c = 1.0 if step_idx % 2 == 0 else 2.5
    return [
        _orth_head_candidate(ds, sw, mod, reg_c, emb_basis_by_mod, step_idx)
        for mod in ("mm", "img", "txt")
    ]


def _sibling_head_candidate(
    ds: Mapping[str, Any], mask: np.ndarray, cat: str, n_pos: int,
    idx: int, emb_basis_by_mod: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    hd = fit_modality_head(
        ds["modalities"]["mm"][tr[mask]], y_tr[mask], "mm", reg_c=1.0,
        emb_basis=emb_basis_by_mod.get("mm"),
        fit_scope=f"train_within_{cat}_n{int(mask.sum())}",
    )
    slug = cat.lower().replace(" & ", "_").replace(" ", "_")[:12]
    node = _leaf_node(
        f"sibling_used_{slug}", "mm",
        f"Within {cat} listings, does this item resemble secondhand rather than brand-new items?",
        f"Within-category sibling contrast: {cat} pre-owned vs brand-new (pos={n_pos})",
        f"Pre-owned or vintage {cat} listing", f"Brand-new retail {cat} listing",
        formula="sigmoid(w_orth_sib · x_mm + b)", source="sibling_contrast_head",
    )
    return {"id": f"ch_sib_{idx}_{slug}", "head": hd, "node": node}


def propose_shopify_sibling_candidates(
    ds: Mapping[str, Any], emb_basis_by_mod: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Propose train-only within-category secondhand-vs-new sibling contrast heads."""
    if ds["dataset_id"] != "shopify_product_catalogue":
        return []
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    pos_cats = Counter(ds["top_cats"][i] for i in tr if ds["y"][i] == 1)
    cands = []
    for idx, (cat, n_pos) in enumerate(pos_cats.most_common(4)):
        mask = np.array([ds["top_cats"][i] == cat for i in tr], dtype=bool)
        if n_pos >= 12 and np.sum(y_tr[mask] == 0) >= 12:
            cands.append(_sibling_head_candidate(ds, mask, cat, n_pos, idx, emb_basis_by_mod))
    return cands


def propose_agg_mutations(policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Generate child_agg mutations for existing composite rubric nodes."""
    muts = []
    for nid, node in policy["judgments"].items():
        if node["kind"] != "rubric" or len(node.get("children", ())) < 2:
            continue
        cur_op = node.get("child_agg", {}).get("op", "mean")
        for op, params in _AGG_OPS:
            if op != cur_op:
                muts.append({"kind": "change_agg", "target": nid, "op": op, "params": params})
    return muts
