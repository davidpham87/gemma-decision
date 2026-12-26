"""Unified 10-dataset metadata, affirmative prompt banks, irrel anchors, & v0 DAGs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._all_datasets_policy import DATASET_POLICIES
from scripts._apo_3ds_common import fit_modality_head, load_prompt_lookup
from scripts._apo_3ds_prompts import get_prompt_bank
from scripts._apo_3ds_specs import DATASET_META, build_v0_bundle
from scripts._apo_all10_data import FULL_256_DIR, SIX_DS, THREE_DS, dataset_dir_for
from scripts._apo_evidential import (
    attach_evidential_to_policy,
    evidential_node_formula,
    irrel_anchors_for_dataset,
    irrel_provenance_tag,
    load_evidential_prompt_lookup,
)
from scripts._apo_v2_all5_specs import R0_TRACK_A as ALL5_R0
from scripts._apo_v2_engine import _NEG_WORD_RE, _NON_PFX_RE, check_positive_choice_lint
from scripts._mmsd2_policy import APO_CANDIDATE_POOL, BASE_SUBQUESTIONS

_EXTRA_META: dict[str, dict[str, Any]] = {
    "ag_news": {
        "title": "AG News (Sci/Tech Topic Routing)", "target_name": "sci_tech",
        "pos_name": "Sci/Tech News", "neg_name": "World/Sports/Business News",
        "license": "Academic", "redacted": False, "source": "fancyzhx/ag_news",
        "domain": "news_topic_routing", "split_note": "Official train/test with 10% stratified val.",
    },
    "banking77": {
        "title": "Banking77 (Top-10 Intent Routing)", "target_name": "top10_intents",
        "pos_name": "Top-10 High-Volume Intent", "neg_name": "Long-Tail Banking Intent",
        "license": "CC-BY-4.0", "redacted": False, "source": "mteb/banking77",
        "domain": "banking_intent_routing", "split_note": "Official train/test with 15% stratified val.",
    },
    "goemotions": {
        "title": "GoEmotions (Anger Detection)", "target_name": "anger",
        "pos_name": "Angry Comment", "neg_name": "Calm or Other Emotion",
        "license": "Apache-2.0", "redacted": False, "source": "google-research-datasets/go_emotions",
        "domain": "emotion_classification", "split_note": "Official train/val/test splits.",
    },
    "jigsaw": {
        "title": "Jigsaw Toxic Comments", "target_name": "toxic",
        "pos_name": "Toxic Comment", "neg_name": "Civil Comment",
        "license": "CC0-1.0", "redacted": False,
        "source": "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        "domain": "toxicity_moderation", "split_note": "Stratified 80/10/10 train/val/test split.",
    },
    "scienceqa_mm": {
        "title": "ScienceQA Multimodal (Natural Science)", "target_name": "natural_science",
        "pos_name": "Natural Science", "neg_name": "Social or Language Science",
        "license": "CC-BY-NC-SA-4.0", "redacted": False, "source": "derek-thomas/ScienceQA",
        "domain": "multimodal_science_routing", "split_note": "Official multimodal train/val/test splits.",
    },
    "sst2": {
        "title": "SST-2 Movie Sentiment", "target_name": "positive",
        "pos_name": "Positive Review", "neg_name": "Critical Review",
        "license": "Academic", "redacted": False, "source": "stanfordnlp/sst2",
        "domain": "sentiment_analysis", "split_note": "Train carved 90/10 train/val; official val as test.",
    },
    "mmsd2": {
        "title": "MMSD2.0 Multimodal Sarcasm", "target_name": "sarcastic",
        "pos_name": "Sarcastic Post", "neg_name": "Literal Sincere Post",
        "license": "Academic", "redacted": False, "source": "coderchen01/MMSD2.0",
        "domain": "multimodal_sarcasm", "split_note": "Official train/val/test splits.",
    },
}

ALL10_META: dict[str, dict[str, Any]] = {**DATASET_META, **_EXTRA_META}
_DOMAIN_CODES = {
    "ag_news": "agn", "banking77": "bk7", "goemotions": "goe",
    "jigsaw": "jig", "scienceqa_mm": "sqa", "sst2": "sst", "mmsd2": "mms",
}
_ALL5_KEY = {
    "ag_news": "ag_news_4way", "banking77": "banking77_binary",
    "goemotions": "goemotions_neg7", "scienceqa_mm": "scienceqa_mm_3way",
    "sst2": "sst2", "mmsd2": "mmsd2",
}
_SHARED_NPZ = (
    FULL_256_DIR / "apo_v2_all_prompts_256d_int8.npz",
    FULL_256_DIR / "apo_v2_prompts_256d_int8.npz",
    FULL_256_DIR / "align_prompts_256d_int8.npz",
)


def _clean_aff_label(raw: str, fallback: str) -> str:
    txt = re.sub(r"[_/]+", " ", str(raw or "")).strip()
    txt = re.sub(r"\s+", " ", _NEG_WORD_RE.sub(" ", _NON_PFX_RE.sub("contrasting", txt))).strip(" .,:;-")
    return txt if (len(txt) >= 4 and check_positive_choice_lint(txt)["ok"]) else fallback


def _raw_prompt_lookup(ds_id: str) -> dict[str, np.ndarray]:
    ddir = dataset_dir_for(ds_id)
    lookup: dict[str, np.ndarray] = {}
    for p in (*_SHARED_NPZ, ddir / "loss_apo_prompts_256d_int8.npz", ddir / "prompt_embs_256d_int8.npz"):
        if p.exists():
            lookup.update(load_prompt_lookup(p))
    return lookup


def _irrel_centroid_key(ds_id: str) -> str:
    return f"Cross-domain neutral anchor (balanced centroid): {ds_id}"


def _cross_domain_irrel_vecs(ds_id: str, lookup: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    vecs: list[np.ndarray] = []
    for other in (*SIX_DS, "mmsd2"):
        if other == ds_id:
            continue
        p = dataset_dir_for(other) / "prompt_embs_256d_int8.npz"
        if not p.exists():
            continue
        sub = load_prompt_lookup(p)
        k = next(iter(sorted(sub)), None)
        if k is not None:
            vecs.append(sub[k])
    return vecs or [next(iter(lookup.values()))]


def load_any_prompt_lookup(ds_id: str, irrel_mode: str = "in_domain") -> dict[str, np.ndarray]:
    """Load cached EmbeddingGemma 2 prompt vectors + balanced `irrel` centroid."""
    if ds_id in THREE_DS:
        return load_evidential_prompt_lookup(irrel_mode)
    lookup = _raw_prompt_lookup(ds_id)
    vecs = _cross_domain_irrel_vecs(ds_id, lookup)
    c = np.mean(np.stack(vecs, axis=0), axis=0)
    lookup[_irrel_centroid_key(ds_id)] = (c / max(float(np.linalg.norm(c)), 1e-8)).astype(np.float32)
    return lookup


def any_irrel_anchors(ds_id: str, irrel_mode: str = "in_domain") -> list[str]:
    """Return evidential `irrel` anchor keys for any of the 10 datasets."""
    if ds_id in THREE_DS:
        return irrel_anchors_for_dataset(ds_id, irrel_mode)
    return [_irrel_centroid_key(ds_id)]


def any_irrel_provenance(ds_id: str, irrel_mode: str = "in_domain") -> str:
    """Return provenance tag for the dataset's `irrel` anchor."""
    if ds_id in THREE_DS:
        return irrel_provenance_tag(irrel_mode)
    return "cross_domain_cached_eg2_balanced_centroid"


def _make_pair_spec(
    ds_id: str, slug: str, pos: str, neg: str, mod: str, temp: float = 0.05,
) -> dict[str, Any] | None:
    if not (check_positive_choice_lint(pos)["ok"] and check_positive_choice_lint(neg)["ok"]):
        return None
    code = _DOMAIN_CODES[ds_id]
    clean_slug = re.sub(r"[^a-z0-9_]+", "_", slug.lower()).strip("_")[:28]
    dim = _clean_aff_label(clean_slug, "domain criterion")
    return {
        "id": f"pd_{code}_{clean_slug}", "dimension": clean_slug, "modality": mod,
        "question": f"Does this item exhibit clear {dim} evidence?",
        "semantic_label": f"Affirmative criterion: {dim}",
        "pos": [pos], "neg": [neg], "temperature": float(temp),
    }


def _collect_policy_pairs(ds_id: str, lookup: Mapping[str, np.ndarray], mod: str) -> list[dict[str, Any]]:
    raw_items: list[tuple[str, Mapping[str, Any]]] = (
        list(BASE_SUBQUESTIONS.items()) + list(APO_CANDIDATE_POOL.items())
        if ds_id == "mmsd2"
        else list(DATASET_POLICIES[ds_id]["base_subquestions"].items()) + list(DATASET_POLICIES[ds_id]["apo_candidates"].items())
    )
    out: list[dict[str, Any]] = []
    for k, v in raw_items:
        pos = v["positive"] if v["kind"] == "contrast" else v["rubric"][-1]
        neg = v["negative"] if v["kind"] == "contrast" else v["rubric"][0]
        if pos in lookup and neg in lookup:
            sp = _make_pair_spec(ds_id, k, pos, neg, mod, float(v.get("temperature", 0.05)))
            if sp is not None:
                out.append(sp)
    return out


def _collect_all5_pairs(ds_id: str, lookup: Mapping[str, np.ndarray], mod: str) -> list[dict[str, Any]]:
    if ds_id not in _ALL5_KEY:
        return []
    out: list[dict[str, Any]] = []
    for it in ALL5_R0[_ALL5_KEY[ds_id]]:
        pos, neg = it["pos_choices"][0], it["neg_choices"][0]
        if pos in lookup and neg in lookup:
            sp = _make_pair_spec(ds_id, it["name"], pos, neg, mod, 0.05)
            if sp is not None:
                out.append(sp)
    return out


def get_any_prompt_bank(ds_id: str) -> list[dict[str, Any]]:
    """Return strictly affirmative pre-embedded prompt bank for any dataset."""
    if ds_id in THREE_DS:
        return list(get_prompt_bank(ds_id))
    mod = "mm" if ds_id in ("scienceqa_mm", "mmsd2") else "txt"
    lookup = _raw_prompt_lookup(ds_id)
    seen: set[str] = set()
    bank: list[dict[str, Any]] = []
    for sp in (*_collect_policy_pairs(ds_id, lookup, mod), *_collect_all5_pairs(ds_id, lookup, mod)):
        if sp["id"] not in seen:
            seen.add(sp["id"])
            bank.append(sp)
    return bank


def _head_node(mod: str, meta: Mapping[str, Any], src: str = "linear_head") -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "modality": mod, "source": src,
        "dimension": f"{mod}_primary_signal",
        "question": f"Does the {mod} representation indicate {meta['pos_name']}?",
        "semantic_label": f"Primary {mod} head for {meta['pos_name']}",
        "pos_label": f"Clear {meta['pos_name']} evidence",
        "neg_label": f"Clear {meta['neg_name']} baseline",
        "formula": f"sigmoid(scale * (w · x_{mod} + b))",
        "chunk_agg": {"op": "mean", "params": {}},
    }


def _cross_modal_cos_node() -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "modality": "mm", "source": "cross_modal_cos",
        "dimension": "cross_modal_alignment",
        "question": "Do the image and text embeddings strongly align semantically?",
        "semantic_label": "Normalized image-text cosine agreement",
        "pos_label": "Tightly aligned image and text semantics",
        "neg_label": "Divergent image and text semantics",
        "formula": "(cos(x_img, x_txt) + 1) / 2", "chunk_agg": {"op": "mean", "params": {}},
    }


def _fit_primary_heads(ds: Mapping[str, Any], meta: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tr, y_tr, mods = ds["tr"], ds["y"][ds["tr"]], ds["modalities"]
    judgs, heads = {}, {}
    for mod in ("txt", "img", "mm"):
        if mod in mods:
            heads[f"h_{mod}_primary"] = fit_modality_head(mods[mod][tr], y_tr, mod, reg_c=1.0, fit_scope=f"train_{mod}")
            judgs[f"h_{mod}_primary"] = _head_node(mod, meta)
    if "img" in mods and "txt" in mods:
        diff = mods["img"][tr] - mods["txt"][tr]
        nrm = np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)
        heads["h_img_txt_delta"] = fit_modality_head((diff / nrm).astype(np.float32), y_tr, "img_minus_txt", reg_c=1.0)
        judgs["h_img_txt_delta"] = _head_node("img_minus_txt", meta, src="delta_head")
        judgs["q_cross_modal_cos"] = _cross_modal_cos_node()
    return judgs, heads


def _pd_node_evid(spec: Mapping[str, Any], anchors: list[str], prov: str) -> dict[str, Any]:
    temp = float(spec.get("temperature", 0.05))
    return {
        "kind": "positive_description", "modality": spec["modality"],
        "dimension": spec["dimension"], "question": spec["question"],
        "semantic_label": spec["semantic_label"],
        "pos": list(spec["pos"]), "neg": list(spec["neg"]),
        "irrel": list(anchors), "irrel_provenance": prov,
        "temperature": temp, "source": "v0_evidential_prompt",
        "formula": evidential_node_formula(spec["modality"], temp),
        "chunk_agg": {"op": "mean", "params": {}},
    }


def _rubric_node(dim: str, q: str, sem: str, kids: list[str], op: str) -> dict[str, Any]:
    return {
        "kind": "rubric", "dimension": dim, "question": q, "semantic_label": sem,
        "children": kids, "child_agg": {"op": op, "params": {}},
        "formula": f"{op}(children, rels)",
    }


def _attach_v0_rubrics(
    judgs: dict[str, Any], meta: Mapping[str, Any], head_ids: list[str], pd_ids: list[str],
) -> None:
    judgs["rubric_prompt_signals"] = _rubric_node(
        "prompt_signals", f"Do explicit domain prompt criteria flag {meta['pos_name']}?",
        "Aggregated zero-shot affirmative prompt signals", pd_ids, "rel_mean",
    )
    judgs["rubric_modality_evidence"] = _rubric_node(
        "modality_evidence", f"Do modality representations indicate {meta['pos_name']}?",
        "Aggregated primary modality evidence", head_ids + pd_ids[:2], "rel_noisy_or",
    )
    top_id = f"rubric_{meta['target_name']}_policy"
    judgs[top_id] = _rubric_node(
        f"{meta['target_name']}_policy", f"Overall, does this item meet the {meta['pos_name']} policy?",
        f"Top-level {meta['pos_name']} decision rubric",
        ["rubric_prompt_signals", "rubric_modality_evidence"], "rel_mean",
    )


_V0_MODES = {
    "balanced": {"threshold": 0.5, "confidence_threshold": 0.15, "on_low_confidence": "abstain"},
    "high_precision": {"threshold": 0.75, "confidence_threshold": 0.25, "on_low_confidence": "escalate"},
    "high_recall": {"threshold": 0.25, "confidence_threshold": 0.10, "on_low_confidence": "escalate"},
}


def build_any_v0_bundle(ds: Mapping[str, Any], irrel_mode: str = "in_domain") -> tuple[dict[str, Any], dict[str, Any]]:
    """Build evidential v0 policy DAG and train-only heads for any of the 10 datasets."""
    ds_id = str(ds["dataset_id"])
    if ds_id in THREE_DS:
        v0, heads = build_v0_bundle(ds)
        return attach_evidential_to_policy(v0, ds_id, irrel_mode), heads
    meta, bank = ALL10_META[ds_id], get_any_prompt_bank(ds_id)
    anchors, prov = any_irrel_anchors(ds_id, irrel_mode), any_irrel_provenance(ds_id, irrel_mode)
    judgs, heads = _fit_primary_heads(ds, meta)
    head_ids, pd_ids = list(judgs.keys()), [sp["id"] for sp in bank[:4]]
    for sp in bank[:4]:
        judgs[sp["id"]] = _pd_node_evid(sp, anchors, prov)
    _attach_v0_rubrics(judgs, meta, head_ids, pd_ids)
    return {
        "policy_id": f"{ds_id}_evidential_v0", "version": 0, "parent_version": None,
        "description": f"Evidential affirmative policy for {meta['title']}.",
        "judgments": judgs, "decisions": {"features": list(judgs.keys()), "mode": "stacked_evidential", "modes": _V0_MODES},
    }, heads
