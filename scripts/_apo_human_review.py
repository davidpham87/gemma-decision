"""Human-understandable False-Prediction Policy/Question/Criteria Reviewer via Vibe.

Retrieves train-only (`sp == 0`, hash-verified via RowKeyMap) False Positives and
False Negatives together with the exact human-readable questions, +/- criteria,
and active tree paths that fired on them, then asks Mistral Vibe to review and
propose ONLY human-understandable edits (zero opaque black-box linear heads).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._apo_3ds_sidecar import retrieve_original_records
from scripts._apo_3ds_specs import DATASET_META
from scripts._apo_v2_engine import _NEG_WORD_RE, _NON_PFX_RE, check_positive_choice_lint
from scripts._apo_vibe_judge import assert_train_only, parse_vibe_json

HUMAN_ACTIONS = (
    "add_prompt_question", "tune_question_temperature",
    "rewire_rubric_children", "refine_rubric_agg", "prune_misfiring_node",
)
VALID_AGG_OPS = ("mean", "max", "logsumexp", "top_k_mean", "noisy_or")
VALID_TEMPS = (0.02, 0.03, 0.05, 0.08, 0.12, 0.20)
_ABSTR_RE = re.compile(r"(https?://\S+|#\w+|@\w+|\b(?:19|20)\d{2}\b)")

_REVIEW_SCHEMA_PROMPT = (
    "Return ONLY one valid JSON object (no markdown fences) with keys:\n"
    '{"fp_root_causes": [str], "fn_root_causes": [str], '
    '"policy_review_notes": str, "refinement_rationale": str, '
    '"cited_native_ids": [str], "proposed_refinement": {'
    '"action": "add_prompt_question"|"tune_question_temperature"|"rewire_rubric_children"|'
    '"refine_rubric_agg"|"prune_misfiring_node", '
    '"target_node": str, "target_rubric": str, "prompt_pair_id": str, '
    '"child_to_add": str, "child_to_remove": str, "temperature": float, '
    '"agg_op": "mean"|"max"|"logsumexp"|"top_k_mean"|"noisy_or", '
    '"refined_question": str, "semantic_label": str}}\n'
    "RULES: Only human-understandable policy/question/criteria edits (NO opaque heads). "
    "Use strictly affirmative wording (NEVER use no, not, never, without, non-, none, "
    "lack, absent, avoid, cannot) and end refined_question with '?'."
)


def _node_criteria_brief(nid: str, nd: Mapping[str, Any]) -> str:
    kind, mod, q = nd.get("kind", "leaf"), nd.get("modality", "dag"), str(nd.get("question") or nid)[:110]
    if kind == "rubric":
        return f"- {nid} [rubric/{nd.get('child_agg', {}).get('op', 'mean')}] kids={nd.get('children', [])}: {q}"
    if kind == "positive_description":
        pos, neg = str((nd.get("pos") or [""])[0])[:65], str((nd.get("neg") or [""])[0])[:65]
        return f"- {nid} [prompt/{mod}/T={nd.get('temperature', 0.05)}] Q={q} | +'{pos}' vs -'{neg}'"
    return f"- {nid} [{kind}/{mod}] Q={q} | +'{nd.get('pos_label', '')[:45]}' vs -'{nd.get('neg_label', '')[:45]}'"


def _top_misfired_drivers(
    g_idx: int, feats: Sequence[str], cols: Mapping[str, np.ndarray],
    meds: Mapping[str, float], pol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    scored = sorted(((abs(float(cols[f][g_idx]) - meds[f]), f, float(cols[f][g_idx])) for f in feats), reverse=True)[:4]
    out = []
    for _, f, sc in scored:
        nd = pol["judgments"].get(f, {})
        side = "+" if sc >= meds[f] else "-"
        crit = (nd.get("pos") or [nd.get("pos_label", "")])[0] if side == "+" else (nd.get("neg") or [nd.get("neg_label", "")])[0]
        out.append({"node_id": f, "score": round(sc, 4), "median": round(meds[f], 4), "side": side,
                    "question": str(nd.get("question") or f)[:100], "matched_criterion": str(crit)[:90]})
    return out


def _format_fp_fn_record(
    rec: Mapping[str, Any], g_idx: int, prob: float, tau: float,
    feats: Sequence[str], cols: Mapping[str, np.ndarray],
    meds: Mapping[str, float], pol: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "row_idx": int(rec["row_idx"]), "native_id": rec["native_id"],
        "content_hash": rec["content_hash"], "hash_verified": bool(rec["hash_verified"]),
        "sample_text": rec["sample_text"][:220], "sublabels": list(rec["sublabels"][:4]),
        "prob": round(float(prob), 4), "tau": round(float(tau), 4),
        "top_drivers": _top_misfired_drivers(g_idx, feats, cols, meds, pol), "active_tree_path": [],
    }


def _select_error_gidxs(ds: Mapping[str, Any], p_all: np.ndarray, tau: float, k_each: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    tr, y_tr, p_tr = ds["tr"], ds["y"][ds["tr"]], p_all[ds["tr"]]
    pred_tr = (p_tr >= tau).astype(np.int64)
    fp_loc, fn_loc = np.flatnonzero((y_tr == 0) & (pred_tr == 1)), np.flatnonzero((y_tr == 1) & (pred_tr == 0))
    fp_g = tr[fp_loc[np.argsort(-p_tr[fp_loc])[:k_each]]] if len(fp_loc) else np.array([], np.int64)
    fn_g = tr[fn_loc[np.argsort(p_tr[fn_loc])[:k_each]]] if len(fn_loc) else np.array([], np.int64)
    assert_train_only(ds, np.concatenate([fp_g, fn_g]))
    return fp_g, fn_g, int(len(fp_loc)), int(len(fn_loc))


def collect_human_fp_fn_packet(
    ds: Mapping[str, Any], pol: Mapping[str, Any], cols: Mapping[str, np.ndarray],
    p_all: np.ndarray, tau: float, k_each: int = 20,
) -> dict[str, Any]:
    """Collect hash-verified train-only FP & FN records (default 20 each) with misfiring criteria."""
    fp_g, fn_g, n_fp, n_fn = _select_error_gidxs(ds, p_all, tau, k_each)
    feats = list(pol["decisions"]["features"])
    meds = {f: float(np.median(cols[f][ds["tr"]])) for f in feats}
    fp_recs = retrieve_original_records(ds, fp_g.tolist(), train_only=True, verify_hash=True) if len(fp_g) else []
    fn_recs = retrieve_original_records(ds, fn_g.tolist(), train_only=True, verify_hash=True) if len(fn_g) else []
    return {
        "n_fp_train": n_fp, "n_fn_train": n_fn,
        "fp_samples": [_format_fp_fn_record(r, int(g), float(p_all[int(g)]), tau, feats, cols, meds, pol) for r, g in zip(fp_recs, fp_g)],
        "fn_samples": [_format_fp_fn_record(r, int(g), float(p_all[int(g)]), tau, feats, cols, meds, pol) for r, g in zip(fn_recs, fn_g)],
    }


def _sample_lines(samples: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for s in samples:
        drv = "; ".join(f"{d['node_id']}({d['side']}{d['score']:.2f}: {d['matched_criterion'][:38]})" for d in s["top_drivers"][:2])
        lines.append(f"- id={s['native_id']} p={s['prob']} tags={s['sublabels'][:2]} text=\"{s['sample_text'][:105]}\" | misfired=[{drv}]")
    return "\n".join(lines) or "- (none)"


def _bank_lines(unused_prompts: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"- {p['id']} ({p.get('modality', 'mm')}): {p.get('question', p['id'])} | +'{(p.get('pos') or [''])[0][:55]}' vs -'{(p.get('neg') or [''])[0][:55]}'"
        for p in unused_prompts[:8]
    ) or "- (none remaining)"


def build_human_review_prompt(
    ds_id: str, it: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused_prompts: Sequence[Mapping[str, Any]],
) -> str:
    """Build a human-understandable policy/question/criteria review prompt for Vibe."""
    meta = DATASET_META.get(ds_id, {})
    pol_lines = "\n".join(_node_criteria_brief(k, v) for k, v in list(pol["judgments"].items())[:28])
    return (
        f"Review HUMAN-UNDERSTANDABLE policy for {meta.get('title', ds_id)} ({meta.get('pos_name', 'Pos')} vs {meta.get('neg_name', 'Neg')}), iter {it}.\n"
        f"Train errors: FP={packet['n_fp_train']}, FN={packet['n_fn_train']}.\n"
        f"CURRENT POLICY (Rubrics, Questions & +/- Criteria):\n{pol_lines}\n"
        f"AVAILABLE AFFIRMATIVE PROMPT QUESTIONS TO ADD:\n{_bank_lines(unused_prompts)}\n"
        f"TOP TRAIN FALSE POSITIVES (gold=0, pred=1):\n{_sample_lines(packet['fp_samples'])}\n"
        f"TOP TRAIN FALSE NEGATIVES (gold=1, pred=0):\n{_sample_lines(packet['fn_samples'])}\n" + _REVIEW_SCHEMA_PROMPT
    )


def _clean_affirmative(val: Any, fallback: str, qmark: bool = False) -> str:
    raw = _ABSTR_RE.sub(" ", str(val or "").strip())
    raw = re.sub(r"\s+", " ", _NEG_WORD_RE.sub(" ", _NON_PFX_RE.sub("contrasting", raw))).strip(" .,:;-")
    if qmark and raw and not raw.endswith("?"):
        raw = f"{raw}?"
    if len(raw) >= 8 and check_positive_choice_lint(raw)["ok"]:
        return raw
    return fallback if (not qmark or fallback.endswith("?")) else f"{fallback}?"


def _fallback_ref(pol: Mapping[str, Any], unused_ids: Sequence[str], it: int) -> dict[str, Any]:
    rubrics = [k for k, v in pol["judgments"].items() if v.get("kind") == "rubric"]
    pds = [k for k, v in pol["judgments"].items() if v.get("kind") == "positive_description"]
    base = {"target_rubric": rubrics[-1] if rubrics else "", "child_to_add": "", "child_to_remove": "",
            "temperature": VALID_TEMPS[it % len(VALID_TEMPS)], "agg_op": VALID_AGG_OPS[it % len(VALID_AGG_OPS)]}
    if unused_ids:
        return {**base, "action": "add_prompt_question", "prompt_pair_id": str(unused_ids[0]), "target_node": str(unused_ids[0]),
                "refined_question": "Does this item match the newly added affirmative domain criterion?",
                "semantic_label": f"Affirmative prompt criterion {unused_ids[0]}"}
    tgt = pds[it % len(pds)] if pds else base["target_rubric"]
    return {**base, "action": "tune_question_temperature" if pds else "refine_rubric_agg", "prompt_pair_id": "",
            "target_node": tgt, "refined_question": "Does calibrated scoring improve precision and recall balance?",
            "semantic_label": f"Calibrated rubric refinement step {it}"}


def _fallback_human_review(pol: Mapping[str, Any], unused_ids: Sequence[str], it: int, reason: str) -> dict[str, Any]:
    return {
        "fp_root_causes": [f"Fallback review ({reason}): over-broad criteria triggering on baseline examples"],
        "fn_root_causes": [f"Fallback review ({reason}): subtle positive criteria diluted across rubric children"],
        "policy_review_notes": f"Deterministic human-interpretable fallback ({reason}).",
        "refinement_rationale": "Apply strictly human-readable prompt/rubric refinement.",
        "cited_native_ids": [], "proposed_refinement": _fallback_ref(pol, unused_ids, it),
    }


def _sanitize_human_ref(prop: Mapping[str, Any], pol: Mapping[str, Any], unused_ids: Sequence[str], it: int) -> dict[str, Any]:
    rubrics = [k for k, v in pol["judgments"].items() if v.get("kind") == "rubric"]
    pds = [k for k, v in pol["judgments"].items() if v.get("kind") == "positive_description"]
    act = str(prop.get("action") or "")
    act = act if act in HUMAN_ACTIONS else ("add_prompt_question" if unused_ids else "refine_rubric_agg")
    pid = str(prop.get("prompt_pair_id") or "")
    if act == "add_prompt_question" and pid not in unused_ids:
        pid, act = (str(unused_ids[0]), "add_prompt_question") if unused_ids else ("", "tune_question_temperature" if pds else "refine_rubric_agg")
    tr = str(prop.get("target_rubric") or "")
    tr = tr if tr in rubrics else (rubrics[-1] if rubrics else "")
    tn = str(prop.get("target_node") or "")
    tn = tn if tn in pol["judgments"] else (pds[it % len(pds)] if pds else tr)
    temp = min(VALID_TEMPS, key=lambda x: abs(x - float(prop.get("temperature") or 0.05)))
    agg = str(prop.get("agg_op") or "logsumexp")
    return {
        "action": act, "target_node": tn, "target_rubric": tr, "prompt_pair_id": pid,
        "child_to_add": str(prop.get("child_to_add") or ""), "child_to_remove": str(prop.get("child_to_remove") or ""),
        "temperature": temp, "agg_op": agg if agg in VALID_AGG_OPS else "logsumexp",
        "refined_question": _clean_affirmative(prop.get("refined_question"), "Does this item match the refined policy criterion?", qmark=True),
        "semantic_label": _clean_affirmative(prop.get("semantic_label"), f"Human-reviewed criterion step {it}")}


def _run_vibe_review_cmd(prompt: str, thinking: str, time_limit: int) -> tuple[dict[str, Any] | None, str]:
    cmd = ["vibe", "-p", prompt, "--thinking", thinking, "--enabled-tools", "read_file",
           "--max-turns", "4", "--time-limit", str(time_limit), "--output", "text", "--trust"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=time_limit + 15, check=False)
        return (parse_vibe_json(proc.stdout), "malformed_json") if proc.returncode == 0 else (None, f"vibe_exit_{proc.returncode}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)[:60]


def _pack_vibe_diag(raw: Mapping[str, Any], pol: Mapping[str, Any], unused_ids: Sequence[str], it: int) -> dict[str, Any]:
    return {
        "fp_root_causes": [str(x) for x in (raw.get("fp_root_causes") or ["Over-broad positive criteria"])[:3]],
        "fn_root_causes": [str(x) for x in (raw.get("fn_root_causes") or ["Diluted positive signal"])[:3]],
        "policy_review_notes": str(raw.get("policy_review_notes") or "").strip(),
        "refinement_rationale": str(raw.get("refinement_rationale") or "").strip(),
        "cited_native_ids": [str(x) for x in (raw.get("cited_native_ids") or [])[:6]],
        "proposed_refinement": _sanitize_human_ref(raw["proposed_refinement"], pol, unused_ids, it),
    }


def invoke_human_policy_reviewer(
    ds_id: str, it: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused_prompts: Sequence[Mapping[str, Any]], use_vibe: bool = True, time_limit: int = 90,
) -> dict[str, Any]:
    """Invoke Mistral Vibe to review false predictions and refine human-readable criteria."""
    t0, unused_ids, thinking = time.perf_counter(), [str(p["id"]) for p in unused_prompts], os.environ.get("VIBE_THINKING", "low")
    can_vibe = use_vibe and not os.environ.get("VIBE_SESSION") and bool(shutil.which("vibe"))
    raw, reason = _run_vibe_review_cmd(build_human_review_prompt(ds_id, it, pol, packet, unused_prompts), thinking, time_limit) if can_vibe else (None, "vibe_disabled")
    fb_used = not (isinstance(raw, Mapping) and isinstance(raw.get("proposed_refinement"), Mapping))
    diag = _fallback_human_review(pol, unused_ids, it, reason) if fb_used else _pack_vibe_diag(raw, pol, unused_ids, it)
    return {
        "judge_model": f"mistral-5-flash (vibe --thinking {thinking})" + (" [fallback]" if fb_used else ""),
        "fallback_used": fb_used, "vibe_elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_fp_train": packet["n_fp_train"], "n_fn_train": packet["n_fn_train"],
        "fp_samples": packet["fp_samples"], "fn_samples": packet["fn_samples"], "vibe_diagnosis": diag,
    }
