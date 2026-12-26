"""Human-understandable False-Prediction Policy/Question/Criteria Reviewer via Vibe.

Retrieves train-only (`sp == 0`, hash-verified via RowKeyMap) False Positives and
False Negatives together with the exact human-readable questions, +/- criteria,
and active tree paths that fired on them, then asks Mistral Vibe to review and
propose ONLY human-understandable edits (zero opaque black-box linear heads).

Prompt caching layout:
- Layer 1 (provider KV prefix cache): invariant dataset metadata, full sorted
  prompt bank, JSON schema, and zero-negation rules live in
  `--system-prompt-file`; canonically sorted policy nodes sit at the top of
  `--prompt-file`; volatile FP/FN samples sit at the bottom (no `iter` number).
- Layer 2 (local exact cache): content-addressed SHA-256 disk cache in
  `scripts/_apo_vibe_cache.py`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._apo_3ds_sidecar import retrieve_original_records
from scripts._apo_3ds_specs import DATASET_META
from scripts._apo_v2_engine import _NEG_WORD_RE, _NON_PFX_RE, check_positive_choice_lint
from scripts._apo_vibe_cache import (
    DEFAULT_CACHE_DIR, build_cache_key, compute_prefix_hash,
    empty_usage_telemetry, read_local_cache, write_local_cache,
)
from scripts._apo_vibe_judge import assert_train_only
from scripts._reviewer_backend import (
    default_reviewer_spec, reviewer_available, reviewer_cache_namespace,
    reviewer_label, run_reviewer_cmd,
)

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
    "lack, absent, avoid, cannot) and end refined_question with '?'. "
    "CONCISE: <=2 short bullets (<=15 words each) for fp/fn_root_causes, <=25 words for "
    "policy_review_notes and refinement_rationale, <=5 cited_native_ids."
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
    ordered = sorted(samples, key=lambda s: str(s.get("native_id") or s.get("row_idx")))
    lines = []
    for s in ordered:
        drv = "; ".join(f"{d['node_id']}({d['side']}{d['score']:.2f}: {d['matched_criterion'][:38]})" for d in s["top_drivers"][:2])
        lines.append(f"- id={s['native_id']} p={s['prob']} tags={s['sublabels'][:2]} text=\"{s['sample_text'][:105]}\" | misfired=[{drv}]")
    return "\n".join(lines) or "- (none)"


def _bank_lines(prompts: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(prompts, key=lambda p: str(p["id"]))
    return "\n".join(
        f"- {p['id']} ({p.get('modality', 'mm')}): {p.get('question', p['id'])} | +'{(p.get('pos') or [''])[0][:55]}' vs -'{(p.get('neg') or [''])[0][:55]}'"
        for p in ordered
    ) or "- (none)"


def build_static_review_system_prompt(
    ds_id: str, prompt_bank: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Build invariant per-dataset system prompt for Layer 1 KV prefix caching."""
    from scripts._apo_all10_specs import ALL10_META
    meta = ALL10_META.get(ds_id) or DATASET_META.get(ds_id, {})
    bank_txt = _bank_lines(prompt_bank) if prompt_bank else "- (provided in user turn)"
    return (
        f"You review HUMAN-UNDERSTANDABLE decision policies for {meta.get('title', ds_id)} "
        f"({meta.get('pos_name', 'Pos')} vs {meta.get('neg_name', 'Neg')}).\n"
        f"{_REVIEW_SCHEMA_PROMPT}\n"
        f"DOMAIN AFFIRMATIVE PROMPT BANK (canonical sorted):\n{bank_txt}\n"
    )


def build_canonical_policy_block(pol: Mapping[str, Any]) -> str:
    """Render canonically sorted policy nodes for stable prefix caching."""
    items = sorted(pol["judgments"].items(), key=lambda kv: str(kv[0]))[:28]
    return "\n".join(_node_criteria_brief(k, v) for k, v in items)


def _volatile_tail(rejected_notes: Sequence[str], slot_note: str) -> str:
    tail = ""
    if rejected_notes:
        items = "\n".join(f"- {note}" for note in rejected_notes[-16:])
        tail += f"RECENT REJECTED REFINEMENTS (propose a distinct alternative):\n{items}\n"
    return f"{tail}REVIEW FOCUS: {slot_note}\n" if slot_note else tail


def build_cacheable_user_prompt(
    pol: Mapping[str, Any], packet: Mapping[str, Any], unused_ids: Sequence[str],
    rejected_notes: Sequence[str] = (), slot_note: str = "",
) -> str:
    """Build iteration-independent user prompt: stable policy first, volatile tail last."""
    pol_block = build_canonical_policy_block(pol)
    rem_ids = ", ".join(sorted(str(x) for x in unused_ids)[:12]) or "(none remaining)"
    tail = _volatile_tail(rejected_notes, slot_note)
    return (
        f"CURRENT POLICY (canonically sorted):\n{pol_block}\n"
        f"UNUSED PROMPT IDS: {rem_ids}\n"
        f"TRAIN ERRORS: FP={packet['n_fp_train']}, FN={packet['n_fn_train']}\n"
        f"TOP TRAIN FALSE POSITIVES (gold=0, pred=1):\n{_sample_lines(packet['fp_samples'])}\n"
        f"TOP TRAIN FALSE NEGATIVES (gold=1, pred=0):\n{_sample_lines(packet['fn_samples'])}\n"
        f"{tail}"
    )


def build_human_review_prompt(
    ds_id: str, it: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused_prompts: Sequence[Mapping[str, Any]],
) -> str:
    """Build combined single-string prompt (legacy helper preserved verbatim)."""
    sys_txt = build_static_review_system_prompt(ds_id, unused_prompts)
    usr_txt = build_cacheable_user_prompt(pol, packet, [str(p["id"]) for p in unused_prompts])
    return f"{sys_txt}\n[meta iter={it}]\n{usr_txt}"


def prepare_human_review_job(
    ds_id: str, it: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused_prompts: Sequence[Mapping[str, Any]], prompt_bank: Sequence[Mapping[str, Any]] | None = None,
    thinking: str | None = None, model: str = "mistral-5-flash",
    reviewer_spec: Mapping[str, Any] | None = None, rejected_notes: Sequence[str] = (), slot_note: str = "",
) -> dict[str, Any]:
    """Purely assemble cacheable prompts, SHA-256 key, prefix hash, and `ReviewerSpec`."""
    eff_think = thinking or os.environ.get("VIBE_THINKING", "low")
    spec = dict(reviewer_spec) if reviewer_spec is not None else default_reviewer_spec("vibe", {"model": model, "thinking": eff_think})
    eff_model, eff_think = str(spec.get("model") or model), str(spec.get("thinking") if reviewer_spec is not None else eff_think)
    unused_ids = sorted(str(p["id"]) for p in unused_prompts)
    sys_prompt = build_static_review_system_prompt(ds_id, prompt_bank if prompt_bank is not None else unused_prompts)
    user_prompt = build_cacheable_user_prompt(pol, packet, unused_ids, rejected_notes=rejected_notes, slot_note=slot_note)
    return {
        "ds_id": ds_id, "it": int(it), "model": eff_model, "thinking": eff_think, "unused_ids": unused_ids,
        "sys_prompt": sys_prompt, "user_prompt": user_prompt,
        "cache_key": build_cache_key(reviewer_cache_namespace(spec), eff_think, sys_prompt, user_prompt),
        "prefix_hash": compute_prefix_hash(sys_prompt, build_canonical_policy_block(pol)),
        "packet": packet, "pol_snapshot": pol, "reviewer_spec": spec,
    }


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


def run_vibe_cached_cmd(
    sys_prompt: str, user_prompt: str, thinking: str, time_limit: int,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Backward-compatible Vibe wrapper delegating to `run_reviewer_cmd`."""
    spec = default_reviewer_spec("vibe", {"thinking": thinking})
    return run_reviewer_cmd(spec, sys_prompt, user_prompt, time_limit, cache_dir)


def _pack_vibe_diag(raw: Mapping[str, Any], pol: Mapping[str, Any], unused_ids: Sequence[str], it: int) -> dict[str, Any]:
    return {
        "fp_root_causes": [str(x) for x in (raw.get("fp_root_causes") or ["Over-broad positive criteria"])[:3]],
        "fn_root_causes": [str(x) for x in (raw.get("fn_root_causes") or ["Diluted positive signal"])[:3]],
        "policy_review_notes": str(raw.get("policy_review_notes") or "").strip(),
        "refinement_rationale": str(raw.get("refinement_rationale") or "").strip(),
        "cited_native_ids": [str(x) for x in (raw.get("cited_native_ids") or [])[:6]],
        "proposed_refinement": _sanitize_human_ref(raw["proposed_refinement"], pol, unused_ids, it),
    }


def finalize_human_review_result(
    job: Mapping[str, Any], raw: dict[str, Any] | None, reason: str,
    usage: Mapping[str, Any], cache_source: str, local_hit: bool, dedup_hit: bool, elapsed_sec: float,
) -> dict[str, Any]:
    """Purely assemble diagnosis + cache/KV telemetry payload from a completed job."""
    pol, unused_ids, it, pkt = job["pol_snapshot"], job["unused_ids"], job["it"], job["packet"]
    spec = job.get("reviewer_spec") or default_reviewer_spec("vibe", {"thinking": job["thinking"]})
    fb_used = not (isinstance(raw, Mapping) and isinstance(raw.get("proposed_refinement"), Mapping))
    diag = _fallback_human_review(pol, unused_ids, it, reason) if fb_used else _pack_vibe_diag(raw, pol, unused_ids, it)
    tel = {**dict(usage), "cache_key": job["cache_key"], "prefix_hash": job["prefix_hash"],
           "cache_source": cache_source, "local_cache_hit": local_hit, "dedup_hit": dedup_hit,
           "reviewer_name": str(spec.get("name") or "custom")}
    tag = " [cache]" if local_hit else (" [fallback]" if fb_used else "")
    return {
        "judge_model": f"{reviewer_label(spec)}{tag}", "fallback_used": fb_used,
        "vibe_elapsed_sec": round(elapsed_sec, 2), "n_fp_train": pkt["n_fp_train"],
        "n_fn_train": pkt["n_fn_train"], "fp_samples": pkt["fp_samples"],
        "fn_samples": pkt["fn_samples"], "vibe_diagnosis": diag, "vibe_telemetry": tel,
    }


def invoke_human_policy_reviewer(
    ds_id: str, it: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused_prompts: Sequence[Mapping[str, Any]], use_vibe: bool = True, time_limit: int = 90,
    prompt_bank: Sequence[Mapping[str, Any]] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR, reviewer_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke any headless `ReviewerSpec` backend with Layer 1 + Layer 2 caching."""
    t0 = time.perf_counter()
    job = prepare_human_review_job(ds_id, it, pol, packet, unused_prompts, prompt_bank=prompt_bank, reviewer_spec=reviewer_spec)
    ok, avail_reason = reviewer_available(job["reviewer_spec"]) if use_vibe else (False, "reviewer_disabled")
    if not ok:
        return finalize_human_review_result(job, None, avail_reason, empty_usage_telemetry(), "disabled", False, False, time.perf_counter() - t0)
    cached = read_local_cache(cache_dir, job["cache_key"])
    if cached is not None:
        return finalize_human_review_result(job, cached.get("raw"), "local_cache_hit", empty_usage_telemetry(), "local_exact", True, False, time.perf_counter() - t0)
    raw, reason, usage = run_reviewer_cmd(job["reviewer_spec"], job["sys_prompt"], job["user_prompt"], time_limit, cache_dir)
    valid = isinstance(raw, Mapping) and isinstance(raw.get("proposed_refinement"), Mapping)
    if valid:
        write_local_cache(cache_dir, job["cache_key"], {"raw": dict(raw), "usage": usage, "prefix_hash": job["prefix_hash"]})
    return finalize_human_review_result(job, raw, reason, usage, "live_vibe" if valid else "fallback", False, False, time.perf_counter() - t0)
