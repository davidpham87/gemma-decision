"""Sidecar loader and train-only atomic sub-label heads for 3 unredacted datasets.

Loads aligned `data/embed_vt140/<ds_id>/texts_and_sublabels.jsonl.gz` exported
from the original datasets, extracts safe text evidence for web auditing, and
fits strictly train-only (`sp == 0`) atomic sub-label linear heads with
strictly affirmative contrary-term criteria (zero negation tokens).
"""

from __future__ import annotations

from collections import Counter
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._apo_3ds_common import DATA_DIR, fit_modality_head

_HEAD_FORMULA = "sigmoid(scale * (w · x_{mod} + b))"

# (col_name, node_id, dim, mod, question, sem, pos_label, neg_label)
_TVL_SUBLABEL_SPECS: tuple[tuple[str, ...], ...] = (
    ("error_causal_inference", "h_sub_causal_inference", "causal_inference_error", "mm",
     "Does the chart post assert a causal link from purely observational data?",
     "Atomic sub-label head: causal inference error",
     "Causal claim stretched beyond observational chart data",
     "Observational correlation framed within descriptive limits"),
    ("error_cherry_picking", "h_sub_cherry_picking", "cherry_picking_error", "mm",
     "Does the chart post select a narrow time slice or subset to skew the trend?",
     "Atomic sub-label head: cherry-picking error",
     "Selectively trimmed time window or cohort skewing trend",
     "Representative full time span and complete cohort coverage"),
    ("error_value_as_area_volume", "h_sub_area_volume", "area_volume_distortion", "img",
     "Does the chart map linear numbers onto inflated circle area or 3D volume?",
     "Atomic sub-label head: value as area or volume",
     "Linear metric encoded via exaggerated area or 3D volume",
     "Linear metric encoded via proportional bar length or height"),
    ("error_setting_an_arbitrary_threshold", "h_sub_arbitrary_thresh", "arbitrary_threshold_error", "mm",
     "Does the chart post impose an arbitrary cutoff threshold to exaggerate groups?",
     "Atomic sub-label head: arbitrary threshold error",
     "Arbitrary cutoff threshold distorting risk categories",
     "Established clinical threshold matching epidemiological norms"),
    ("error_dual_axis", "h_sub_dual_axis", "dual_axis_distortion", "img",
     "Does the chart overlay dual y-axes with mismatched scales to fabricate alignment?",
     "Atomic sub-label head: dual-axis scale mismatch",
     "Dual vertical axes with mismatched scales fabricating trends",
     "Single consistent vertical scale shared across series"),
    ("error_failure_to_account_for_statistical_nuance", "h_sub_stat_nuance", "statistical_nuance_omission", "mm",
     "Does the chart post present raw counts while omitting rate, lag, or population context?",
     "Atomic sub-label head: omitted statistical nuance",
     "Raw totals presented while omitting per-capita or lag context",
     "Normalized rates with clear denominator and lag context"),
    ("error_issues_with_data_validity", "h_sub_data_validity", "data_validity_issue", "mm",
     "Does the chart post rely on dubious, mismatched, or questionable source figures?",
     "Atomic sub-label head: data validity concern",
     "Questionable or mismatched source figures in chart",
     "Verified official epidemiological figures with clear provenance"),
    ("error_truncated_axis", "h_sub_truncated_axis", "truncated_axis_distortion", "img",
     "Does the chart truncate its vertical baseline to exaggerate modest visual slopes?",
     "Atomic sub-label head: truncated y-axis",
     "Truncated baseline amplifying small numeric shifts",
     "Full baseline axis preserving true visual proportions"),
    ("error_inverted_axis", "h_sub_inverted_axis", "inverted_axis_distortion", "img",
     "Does the chart flip its axis orientation so rising figures appear to decline?",
     "Atomic sub-label head: inverted axis",
     "Inverted axis orientation reversing intuitive trend direction",
     "Standard ascending axis orientation matching visual intuition"),
    ("error_unclear_encoding", "h_sub_unclear_encoding", "ambiguous_visual_encoding", "img",
     "Does the chart use ambiguous legends, colors, or labels that obscure meaning?",
     "Atomic sub-label head: ambiguous chart encoding",
     "Ambiguous visual legend or color mapping obscuring data",
     "Explicit legible legend and direct visual encoding"),
)

# (field, value, node_id, dim, mod, question, sem, pos_label, neg_label)
_CMD_SUBLABEL_SPECS: tuple[tuple[str, ...], ...] = (
    ("humanitarian_label", "infrastructure_and_utility_damage", "h_sub_infra_damage",
     "infrastructure_damage_report", "mm",
     "Does the crisis post report damaged buildings, roads, bridges, or power lines?",
     "Atomic sub-label head: infrastructure and utility damage",
     "Report of damaged buildings, bridges, roads, or power grids",
     "General commentary or intact everyday scenery"),
    ("humanitarian_label", "rescue_volunteering_or_donation_effort", "h_sub_rescue_relief",
     "rescue_and_relief_effort", "mm",
     "Does the crisis post coordinate rescue crews, volunteering, or relief donations?",
     "Atomic sub-label head: rescue, volunteering, or donation effort",
     "Active rescue deployment, volunteering, or relief supply drive",
     "Routine personal chatter or promotional marketing post"),
    ("humanitarian_label", "affected_individuals", "h_sub_affected_people",
     "affected_civilians_report", "mm",
     "Does the crisis post report displaced, stranded, or directly affected civilians?",
     "Atomic sub-label head: affected individuals",
     "Eyewitness report of displaced, stranded, or sheltered civilians",
     "General commentary unrelated to affected civilians"),
    ("humanitarian_label", "injured_or_dead_people", "h_sub_casualties",
     "casualties_and_injuries", "mm",
     "Does the crisis post document physical injuries or fatalities from the disaster?",
     "Atomic sub-label head: injured or deceased individuals",
     "Verified report of disaster injuries, casualties, or fatalities",
     "Routine post covering everyday topics or promotions"),
    ("humanitarian_label", "vehicle_damage", "h_sub_vehicle_damage",
     "vehicle_damage_report", "mm",
     "Does the crisis post show submerged, crushed, or stranded vehicles in the disaster?",
     "Atomic sub-label head: vehicle damage",
     "Disaster scene depicting flooded, crushed, or overturned vehicles",
     "Everyday street scene or promotional product graphic"),
    ("humanitarian_label", "other_relevant_information", "h_sub_relevant_alert",
     "actionable_crisis_update", "mm",
     "Does the crisis post share official alerts, weather advisories, or situation updates?",
     "Atomic sub-label head: actionable crisis alert or update",
     "Official hazard advisory, evacuation alert, or situation update",
     "Personal opinion, meme, or promotional social post"),
    ("damage_label", "severe_damage", "h_sub_severe_damage",
     "severe_visual_damage", "img",
     "Does the attached photo depict severe structural collapse or major flood destruction?",
     "Atomic sub-label head: severe visual damage",
     "Severe building collapse, submerged streets, or heavy wreckage",
     "Intact environment, clean graphic, or routine portrait"),
    ("damage_label", "mild_damage", "h_sub_mild_damage",
     "moderate_visual_damage", "img",
     "Does the attached photo depict localized debris, fallen limbs, or moderate damage?",
     "Atomic sub-label head: mild visual damage",
     "Localized storm debris, downed branches, or moderate wear",
     "Intact environment, studio graphic, or routine portrait"),
)


def load_sidecar_rows(ds_id: str, expected_n: int) -> list[dict[str, Any]]:
    """Load aligned non-image sidecar JSONL.GZ if present and length-matched."""
    path = DATA_DIR / ds_id / "texts_and_sublabels.jsonl.gz"
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows if len(rows) == expected_n else []


def _sublabel_node(
    dim: str, mod: str, question: str, sem: str, pos_l: str, neg_l: str,
) -> dict[str, Any]:
    return {
        "kind": "contrastive_head", "dimension": dim, "modality": mod,
        "question": question, "semantic_label": sem,
        "pos_label": pos_l, "neg_label": neg_l,
        "formula": _HEAD_FORMULA.format(mod=mod),
        "chunk_agg": {"op": "mean", "params": {}}, "source": "sidecar_sublabel_head",
    }


def _fit_binary_sublabel_heads(
    ds: Mapping[str, Any], specs: tuple[tuple[str, ...], ...],
    min_train_pos: int = 15, reg_c: float = 1.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    rows, tr = ds.get("sidecar") or [], ds["tr"]
    if not rows:
        return {}, {}
    nodes, heads = {}, {}
    for col, nid, dim, mod, q, sem, pos_l, neg_l in specs:
        y_sub = np.array([1 if bool(rows[i].get(col)) else 0 for i in tr], dtype=np.int64)
        if int(y_sub.sum()) < min_train_pos or int(y_sub.sum()) >= len(tr) - 5:
            continue
        heads[nid] = fit_modality_head(
            ds["modalities"][mod][tr], y_sub, mod, reg_c=reg_c, fit_scope=f"train_sub_{col}",
        )
        nodes[nid] = _sublabel_node(dim, mod, q, sem, pos_l, neg_l)
    return nodes, heads


def _fit_value_sublabel_heads(
    ds: Mapping[str, Any], specs: tuple[tuple[str, ...], ...],
    min_train_pos: int = 20, reg_c: float = 1.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    rows, tr = ds.get("sidecar") or [], ds["tr"]
    if not rows:
        return {}, {}
    nodes, heads = {}, {}
    for field, target_val, nid, dim, mod, q, sem, pos_l, neg_l in specs:
        y_sub = np.array([1 if rows[i].get(field) == target_val else 0 for i in tr], dtype=np.int64)
        if int(y_sub.sum()) < min_train_pos or int(y_sub.sum()) >= len(tr) - 5:
            continue
        heads[nid] = fit_modality_head(
            ds["modalities"][mod][tr], y_sub, mod, reg_c=reg_c, fit_scope=f"train_sub_{target_val}",
        )
        nodes[nid] = _sublabel_node(dim, mod, q, sem, pos_l, neg_l)
    return nodes, heads


def build_sidecar_sublabel_nodes(
    ds: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Fit train-only atomic sub-label heads from aligned sidecar metadata."""
    ds_id = ds["dataset_id"]
    if ds_id == "thruvislies_covid19":
        return _fit_binary_sublabel_heads(ds, _TVL_SUBLABEL_SPECS, min_train_pos=15, reg_c=1.0)
    if ds_id == "crisismmd":
        return _fit_value_sublabel_heads(ds, _CMD_SUBLABEL_SPECS, min_train_pos=20, reg_c=1.0)
    return {}, {}


def _pick_first_text(row: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    parts = [str(row[k]).strip() for k in keys if row.get(k) and str(row[k]).strip()]
    return " — ".join(parts)[:360]


def extract_sample_evidence(ds_id: str, row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract safe original text & ground-truth sub-labels for unredacted datasets."""
    if not row:
        return {"sample_text": "", "sublabels": []}
    if ds_id == "thruvislies_covid19":
        tags = list(row.get("design_violations") or []) + list(row.get("reasoning_errors") or [])
        return {"sample_text": _pick_first_text(row, ("text",)), "sublabels": [str(t) for t in tags]}
    if ds_id == "crisismmd":
        tags = [str(row[k]) for k in ("event_name", "humanitarian_label", "damage_label") if row.get(k)]
        return {"sample_text": _pick_first_text(row, ("tweet_text", "text")), "sublabels": tags}
    text = _pick_first_text(row, ("product_title", "title", "product_description", "description"))
    cat = str(row.get("ground_truth_category") or "")
    return {"sample_text": text, "sublabels": [cat] if cat else []}


_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
    "were", "been", "being", "will", "would", "could", "should", "into", "about",
    "your", "their", "they", "them", "then", "than", "when", "what", "which",
    "where", "while", "after", "before", "over", "under", "more", "most", "some",
    "such", "very", "just", "also", "only", "here", "there", "http", "https",
    "amp", "com", "www", "org", "via", "new", "one", "two", "all", "our", "out",
    "you", "his", "her", "its", "can", "may", "but", "how", "who", "why", "has",
})
_WORD_RE = re.compile(r"[a-z]{4,18}")


def _clean_positive_phrase(raw: str) -> str:
    from scripts._apo_v2_engine import check_positive_choice_lint
    cleaned = re.sub(r"[_/]+", " ", str(raw)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) < 3:
        return ""
    return cleaned if check_positive_choice_lint(cleaned)["ok"] else ""


def _tokenize_positive(text: str) -> set[str]:
    from scripts._apo_v2_engine import check_positive_choice_lint
    stripped = re.sub(r"https?://\S+|@\w+|#\w+", " ", text.lower())
    toks = {w for w in _WORD_RE.findall(stripped) if w not in _STOPWORDS}
    return {w for w in toks if check_positive_choice_lint(w)["ok"]}


def _count_slice_tokens(
    ds_id: str, side: Sequence[Mapping[str, Any]], gidxs: Sequence[int],
) -> tuple[Counter[str], Counter[str]]:
    toks, subs = Counter(), Counter()
    for g in gidxs:
        ev = extract_sample_evidence(ds_id, side[int(g)])
        toks.update(_tokenize_positive(ev["sample_text"]))
        for tag in ev["sublabels"]:
            ok = _clean_positive_phrase(tag.split(" > ")[0])
            if ok:
                subs[ok] += 1
    return toks, subs


def _distinctive_cues(
    ds_id: str, side: Sequence[Mapping[str, Any]],
    mem_g: Sequence[int], opp_g: Sequence[int], top_k: int = 4,
) -> tuple[list[str], list[str]]:
    c_mem, sub_mem = _count_slice_tokens(ds_id, side, mem_g)
    c_opp, _ = _count_slice_tokens(ds_id, side, opp_g)
    n_m, n_o = max(len(mem_g), 1), max(len(opp_g), 1)
    scored = sorted(
        ((math.log((cnt + 1.0) / (n_m + 2.0)) - math.log((c_opp[w] + 1.0) / (n_o + 2.0)), w)
         for w, cnt in c_mem.items() if cnt >= 2),
        reverse=True,
    )
    return [s for s, _ in sub_mem.most_common(2)], [w for sc, w in scored[:top_k] if sc > 0.25]


def _build_grounded_copy(
    kind: str, cid: int, n_mem: int, subs: list[str], cues: list[str],
) -> tuple[str, str, str, str]:
    role = "target-class residual slice" if kind == "fn" else "contrast-class residual slice"
    parts = ([f"themes ({', '.join(subs)})"] if subs else []) + ([f"cues ({', '.join(cues)})"] if cues else [])
    detail = " and ".join(parts) if parts else f"multimodal cluster {cid}"
    sem = f"Train-grounded {role} {cid} ({n_mem} examples): {detail}"
    q = f"Does this item exhibit {role} evidence aligned with {detail}?"
    return q, sem, f"Item matching train-grounded {detail}", "Item matching contrasting baseline examples"


def _pack_training_evidence(
    ds: Mapping[str, Any], kind: str, cid: int, mem_gidxs: np.ndarray,
    subs: list[str], cues: list[str],
) -> dict[str, Any]:
    side, rk, top_g = ds.get("sidecar") or [], ds.get("row_keys"), [int(g) for g in mem_gidxs[:8]]
    nids = [str(rk.native_ids[g]) for g in top_g] if rk is not None else [str(int(ds["row_indices"][g])) for g in top_g]
    hashes = [str(rk.content_hashes[g]) for g in top_g] if rk is not None else []
    ex = [extract_sample_evidence(ds["dataset_id"], side[g])["sample_text"][:140] for g in top_g[:3]] if side else []
    return {
        "error_kind": kind, "cluster_id": int(cid), "n_cluster": int(len(mem_gidxs)),
        "row_indices": [int(ds["row_indices"][g]) for g in top_g], "native_ids": nids,
        "content_hashes": hashes, "grounded_sublabels": subs, "grounded_cues": cues, "train_exemplars": ex,
    }


def ground_error_cluster_node(
    ds: Mapping[str, Any], kind: str, cid: int,
    mem_gidxs: np.ndarray, opp_gidxs: np.ndarray,
) -> dict[str, Any]:
    """Build a train-only RowKeyMap-grounded sub-question node from error examples."""
    assert all(int(ds["sp"][int(g)]) == 0 for g in mem_gidxs), "Leakage guard: train split only"
    side = ds.get("sidecar") or []
    subs, cues = _distinctive_cues(ds["dataset_id"], side, mem_gidxs, opp_gidxs) if side else ([], [])
    q, sem, pos_l, neg_l = _build_grounded_copy(kind, cid, len(mem_gidxs), subs, cues)
    return {
        "kind": "contrastive_head", "modality": "mm", "dimension": f"{kind}_cluster_{cid}",
        "semantic_label": sem, "question": q, "pos_label": pos_l, "neg_label": neg_l,
        "formula": "sigmoid(scale * (w_orth · x_mm + b))",
        "chunk_agg": {"op": "mean", "params": {}}, "source": "row_indexed_error_cluster",
        "training_evidence": _pack_training_evidence(ds, kind, cid, mem_gidxs, subs, cues),
    }


def _canonical_row_text(ds_id: str, row: Mapping[str, Any]) -> str:
    """Reconstruct canonical text string hashed into row_keys.npz."""
    if ds_id == "thruvislies_covid19":
        return str(row.get("text") or "")
    if ds_id == "crisismmd":
        return str(row.get("tweet_text") or row.get("text") or "")
    title = str(row.get("product_title") or row.get("title") or "").strip()
    desc = str(row.get("product_description") or row.get("description") or "").strip()
    return f"{title} {desc}".strip()


def _resolve_one_record(
    ds_id: str, rk: Any, side: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any], verify_hash: bool,
) -> dict[str, Any]:
    idx = int(meta["row_idx"])
    row = side[idx] if 0 <= idx < len(side) else None
    ev = extract_sample_evidence(ds_id, row)
    hash_ok = bool(
        verify_hash and row is not None
        and rk.verify_content_hash(idx, text=_canonical_row_text(ds_id, row))
    )
    return {
        "row_idx": idx, "native_id": meta["native_id"],
        "source_key": meta["source_key"], "content_hash": meta["content_hash"],
        "split": meta["split"], "sample_text": ev["sample_text"],
        "sublabels": ev["sublabels"], "hash_verified": hash_ok,
    }


def _resolve_via_fetcher(
    rk: Any, resolver: Any, sp: np.ndarray,
    row_indices: Sequence[int] | np.ndarray, train_only: bool,
) -> list[dict[str, Any]]:
    metas = [rk.record_meta(int(raw_idx)) for raw_idx in row_indices]
    for m in metas:
        if train_only and int(sp[m["row_idx"]]) != 0:
            raise AssertionError(f"Leakage guard: row {m['row_idx']} has sp={int(sp[m['row_idx']])}")
    fetched = resolver.fetch_many([m["row_idx"] for m in metas])
    return [
        {
            "row_idx": m["row_idx"], "native_id": m["native_id"],
            "source_key": m["source_key"], "content_hash": m["content_hash"],
            "split": m["split"], "sample_text": fetched[m["row_idx"]]["sample_text"],
            "sublabels": fetched[m["row_idx"]]["sublabels"],
            "hash_verified": bool(fetched[m["row_idx"]]["hash_verified"]),
        }
        for m in metas
    ]


def retrieve_original_records(
    ds: Mapping[str, Any], row_indices: Sequence[int] | np.ndarray, *,
    train_only: bool = True, verify_hash: bool = True,
) -> list[dict[str, Any]]:
    """Resolve embedding row_idx -> RowKeyMap -> verified original observations."""
    rk = ds.get("row_keys")
    if rk is None:
        raise ValueError("Dataset dict missing required 'row_keys' RowKeyMap.")
    resolver = ds.get("obs_resolver")
    if resolver is not None and not ds.get("sidecar"):
        return _resolve_via_fetcher(rk, resolver, ds["sp"], row_indices, train_only)
    ds_id, side, sp = str(ds["dataset_id"]), ds.get("sidecar") or [], ds["sp"]
    out: list[dict[str, Any]] = []
    for raw_idx in row_indices:
        meta = rk.record_meta(int(raw_idx))
        if train_only and int(sp[meta["row_idx"]]) != 0:
            raise AssertionError(f"Leakage guard: row {meta['row_idx']} has sp={int(sp[meta['row_idx']])}")
        out.append(_resolve_one_record(ds_id, rk, side, meta, verify_hash))
    return out


