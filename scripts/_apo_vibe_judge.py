"""Train-only FP/FN extractor and Mistral Vibe judge for 10-iteration APO.

Collects strictly train-split (`sp == 0`) false-positive and false-negative
examples grounded via `RowKeyMap` + sidecar text/sublabels, invokes `vibe -p`
(`mistral-5-flash`, `--thinking high`, read-only tools) to diagnose root causes
and propose strictly-affirmative refinements, enforces zero-negation lint via
`check_positive_choice_lint`, and provides deterministic fallbacks.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from scripts._apo_3ds_audit import _trace_trees
from scripts._apo_3ds_sidecar import extract_sample_evidence
from scripts._apo_3ds_specs import DATASET_META
from scripts._apo_v2_engine import _NEG_WORD_RE, _NON_PFX_RE, check_positive_choice_lint

JUDGE_MODEL_LABEL = "mistral-5-flash (vibe --thinking high)"
VALID_ACTIONS = ("add_error_slice_head", "select_prompt_pair", "refine_rubric_agg")
VALID_MODALITIES = ("mm", "img", "txt")
VALID_AGG_OPS = ("mean", "max", "logsumexp", "top_k_mean")
_ABSTR_CLEAN_RE = re.compile(r"(https?://\S+|#\w+|@\w+|\b(?:19|20)\d{2}\b)")

_PROMPT_SCHEMA_SUFFIX = (
    "Output ONLY one valid JSON object (no markdown, no extra prose) with keys:\n"
    '{"fp_root_causes": [str, ...], "fn_root_causes": [str, ...], '
    '"refinement_rationale": str, "proposed_refinement": {'
    '"action": "add_error_slice_head"|"select_prompt_pair"|"refine_rubric_agg", '
    '"target_rubric": str, "modality": "mm"|"img"|"txt", '
    '"error_focus": "fp"|"fn"|"both", "prompt_pair_id": str, '
    '"agg_op": "mean"|"max"|"logsumexp"|"top_k_mean", '
    '"semantic_label": str, "question": str, "pos_label": str, "neg_label": str}}\n'
    "STRICT RULES: Use ONLY strictly affirmative wording in semantic_label, "
    "question, pos_label, neg_label. NEVER use negation words (no, not, never, "
    "without, non-, none, lack, absent, avoid, cannot) and NEVER include "
    "hashtags, @mentions, URLs, or 4-digit years. End question with '?'."
)


def assert_train_only(ds: Mapping[str, Any], gidxs: Sequence[int]) -> None:
    """Enforce zero split leakage: every global index must belong to `sp == 0`."""
    bad = [int(g) for g in gidxs if int(ds["sp"][int(g)]) != 0]
    assert not bad, f"Leakage guard violated: non-train global indices {bad[:5]}"


def _top_drivers_for_row(
    g: int, feats: Sequence[str], cols: Mapping[str, np.ndarray],
    base: Mapping[str, Any], pol: Mapping[str, Any], k: int = 4,
) -> list[dict[str, Any]]:
    coefs, meds = base["coefficients"], base["train_medians"]
    rows = []
    for j, fn in enumerate(feats):
        sc = float(cols[fn][g])
        contrib = float(coefs[j]) * (sc - float(meds[j]))
        nd = pol["judgments"].get(fn, {})
        rows.append({
            "node_id": fn, "semantic_label": str(nd.get("semantic_label", fn)),
            "question": str(nd.get("question", fn)),
            "score": round(sc, 4), "contrib": round(contrib, 4),
        })
    rows.sort(key=lambda r: -abs(r["contrib"]))
    return rows[:k]


def _extract_row_evidence(ds: Mapping[str, Any], g: int) -> dict[str, Any]:
    side = ds.get("sidecar") or []
    redacted = DATASET_META.get(ds["dataset_id"], {}).get("redacted", True)
    row = side[g] if (side and not redacted) else None
    return extract_sample_evidence(ds["dataset_id"], row)


def _build_error_sample(
    g: int, ds: Mapping[str, Any], feats: Sequence[str],
    cols: Mapping[str, np.ndarray], base: Mapping[str, Any],
    trees: Sequence[Mapping[str, Any]], pol: Mapping[str, Any],
    p_all: np.ndarray, tau: float,
) -> dict[str, Any]:
    rk, ev = ds.get("row_keys"), _extract_row_evidence(ds, g)
    row_vec = np.array([float(cols[f][g]) for f in feats], dtype=np.float32)
    nid = str(rk.native_ids[g]) if rk is not None else str(int(ds["row_indices"][g]))
    chash = str(rk.content_hashes[g]) if rk is not None else ""
    return {
        "row_idx": int(ds["row_indices"][g]), "native_id": nid, "content_hash": chash,
        "sample_text": ev["sample_text"], "sublabels": ev["sublabels"],
        "prob": round(float(p_all[g]), 5), "tau": round(float(tau), 4),
        "top_drivers": _top_drivers_for_row(g, feats, cols, base, pol, k=4),
        "active_tree_path": _trace_trees(trees, row_vec),
    }


def _select_error_globals(
    ds: Mapping[str, Any], p_all: np.ndarray, tau: float, top_k: int,
) -> tuple[int, int, list[int], list[int]]:
    tr = ds["tr"]
    y_tr, p_tr = ds["y"][tr], p_all[tr]
    pred_tr = (p_tr >= tau).astype(np.int64)
    fp_locs = np.flatnonzero((y_tr == 0) & (pred_tr == 1))
    fn_locs = np.flatnonzero((y_tr == 1) & (pred_tr == 0))
    fp_top = fp_locs[np.argsort(-p_tr[fp_locs])[:top_k]] if len(fp_locs) else fp_locs
    fn_top = fn_locs[np.argsort(p_tr[fn_locs])[:top_k]] if len(fn_locs) else fn_locs
    fp_g, fn_g = [int(tr[i]) for i in fp_top], [int(tr[i]) for i in fn_top]
    assert_train_only(ds, fp_g + fn_g)
    return int(len(fp_locs)), int(len(fn_locs)), fp_g, fn_g


def collect_train_fp_fn_samples(
    ds: Mapping[str, Any], pol: Mapping[str, Any],
    cols: Mapping[str, np.ndarray], base: Mapping[str, Any],
    trees: Sequence[Mapping[str, Any]], p_all: np.ndarray,
    tau: float, top_k: int = 20,
) -> dict[str, Any]:
    """Extract top-K train-only (`sp == 0`) FP and FN examples with full context."""
    n_fp, n_fn, fp_g, fn_g = _select_error_globals(ds, p_all, tau, top_k)
    feats = list(pol["decisions"]["features"])
    mk = lambda g: _build_error_sample(g, ds, feats, cols, base, trees, pol, p_all, tau)
    return {
        "n_fp_train": n_fp, "n_fn_train": n_fn,
        "fp_gidxs": fp_g, "fn_gidxs": fn_g,
        "fp_samples": [mk(g) for g in fp_g], "fn_samples": [mk(g) for g in fn_g],
    }


def _format_sample_brief(s: Mapping[str, Any]) -> str:
    txt = str(s.get("sample_text") or "")[:180].replace("\n", " ")
    subs = ", ".join(str(x) for x in (s.get("sublabels") or [])[:4]) or "none"
    drvs = ", ".join(
        f"{d['node_id']}={d['score']}({d['contrib']:+.2f})"
        for d in s.get("top_drivers", [])[:3]
    )
    return f"- id={s['native_id']} p={s['prob']} (tau={s['tau']}) sub=[{subs}] drivers=[{drvs}] text=\"{txt}\""


def _rubric_summary_lines(pol: Mapping[str, Any]) -> list[str]:
    out = []
    for nid, nd in pol["judgments"].items():
        if nd.get("kind") == "rubric":
            agg = nd.get("child_agg", {}).get("op", "mean")
            n_ch = len(nd.get("children", []))
            out.append(f"- {nid} (agg={agg}, children={n_ch}): {nd.get('semantic_label', nid)}")
    return out


def _format_bank_lines(unused_prompts: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"- {p['id']} ({p.get('modality', 'mm')}): {p.get('semantic_label', p['id'])}"
        for p in unused_prompts[:6]
    ) or "- (none remaining)"


def build_vibe_judge_prompt(
    ds_id: str, ds_meta: Mapping[str, Any], it: int, pol: Mapping[str, Any],
    fp_fn: Mapping[str, Any], unused_prompts: Sequence[Mapping[str, Any]],
) -> str:
    """Construct concise train-only FP/FN diagnostic prompt for Mistral Vibe."""
    rubrics = "\n".join(_rubric_summary_lines(pol))
    fps = "\n".join(_format_sample_brief(s) for s in fp_fn["fp_samples"]) or "- (no FPs)"
    fns = "\n".join(_format_sample_brief(s) for s in fp_fn["fn_samples"]) or "- (no FNs)"
    return (
        f"You are an APO policy judge for {ds_meta.get('title', ds_id)} ({ds_meta.get('domain', ds_id)}).\n"
        f"Target: {ds_meta.get('pos_name', 'Positive')} vs {ds_meta.get('neg_name', 'Contrasting')}.\n"
        f"Iteration {it}: train FPs={fp_fn['n_fp_train']}, train FNs={fp_fn['n_fn_train']}.\n"
        f"Active rubrics:\n{rubrics}\nUnused prompt bank:\n{_format_bank_lines(unused_prompts)}\n"
        f"Top Train False Positives (predicted pos, gold neg):\n{fps}\n"
        f"Top Train False Negatives (predicted neg, gold pos):\n{fns}\n"
        + _PROMPT_SCHEMA_SUFFIX
    )


def parse_vibe_json(raw_text: str) -> dict[str, Any] | None:
    """Resiliently extract and parse the outermost JSON object from Vibe stdout."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    cleaned = re.sub(r"```(?:json)?\s*", "", raw_text).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _sanitize_affirmative(text: Any, fallback: str, require_qmark: bool = False) -> str:
    raw = _ABSTR_CLEAN_RE.sub(" ", str(text or "").strip())
    raw = _NEG_WORD_RE.sub(" ", _NON_PFX_RE.sub("contrasting", raw))
    raw = re.sub(r"\s+", " ", raw).strip(" .,:;-")
    if require_qmark and raw and not raw.endswith("?"):
        raw = f"{raw}?"
    if len(raw) >= 6 and check_positive_choice_lint(raw)["ok"]:
        return raw
    fb = fallback.strip()
    return f"{fb}?" if (require_qmark and not fb.endswith("?")) else fb


def _default_refinement_copy(ds_id: str, it: int) -> dict[str, str]:
    meta = DATASET_META.get(ds_id, {})
    pos_n = meta.get("pos_name", "Target Case")
    neg_n = meta.get("neg_name", "Contrasting Baseline")
    return {
        "semantic_label": f"Error-slice contrastive signal step {it} for {pos_n}",
        "question": f"Does this item exhibit residual {pos_n.lower()} cues separating it from {neg_n.lower()}?",
        "pos_label": f"Distinctive {pos_n.lower()} evidence from error slice",
        "neg_label": f"Clear {neg_n.lower()} baseline evidence",
    }


def fallback_diagnosis(
    ds_id: str, pol: Mapping[str, Any], unused_prompt_ids: Sequence[str],
    it: int, reason: str,
) -> dict[str, Any]:
    """Deterministic, lint-clean fallback diagnosis when Vibe output is unavailable."""
    rubrics = [k for k, v in pol["judgments"].items() if v.get("kind") == "rubric"]
    target_r = rubrics[-1] if rubrics else "rubric_decision"
    use_prompt = bool(unused_prompt_ids) and (it % 3 == 1)
    ref = {
        "action": "select_prompt_pair" if use_prompt else "add_error_slice_head",
        "target_rubric": target_r, "modality": VALID_MODALITIES[it % 3],
        "error_focus": "both", "prompt_pair_id": str(unused_prompt_ids[0]) if use_prompt else "",
        "agg_op": "logsumexp", **_default_refinement_copy(ds_id, it),
    }
    return {
        "fp_root_causes": ["Overlapping surface cues between contrasting baseline items and target class"],
        "fn_root_causes": ["Subtle multimodal target cues underweighted by existing linear features"],
        "refinement_rationale": f"Deterministic fallback ({reason}): target train error slice on {target_r}.",
        "proposed_refinement": ref,
    }


def _normalize_causes(val: Any, default: str) -> list[str]:
    if isinstance(val, list):
        items = [str(x).strip() for x in val if str(x).strip()]
        if items:
            return items[:4]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return [default]


def _resolve_refinement_routing(
    prop: Mapping[str, Any], pol: Mapping[str, Any],
    unused_prompt_ids: Sequence[str], it: int,
) -> dict[str, str]:
    rubrics = [k for k, v in pol["judgments"].items() if v.get("kind") == "rubric"]
    tr_raw, act_raw = str(prop.get("target_rubric") or ""), str(prop.get("action") or "")
    action = act_raw if act_raw in VALID_ACTIONS else "add_error_slice_head"
    pid = str(prop.get("prompt_pair_id") or "")
    if action == "select_prompt_pair" and pid not in unused_prompt_ids:
        pid = str(unused_prompt_ids[0]) if unused_prompt_ids else ""
        action = action if pid else "add_error_slice_head"
    mod = str(prop.get("modality") or VALID_MODALITIES[it % 3])
    focus = str(prop.get("error_focus") or "both")
    agg = str(prop.get("agg_op") or "logsumexp")
    return {
        "action": action, "target_rubric": tr_raw if tr_raw in rubrics else (rubrics[-1] if rubrics else "rubric_decision"),
        "modality": mod if mod in VALID_MODALITIES else VALID_MODALITIES[it % 3],
        "error_focus": focus if focus in ("fp", "fn", "both") else "both",
        "prompt_pair_id": pid, "agg_op": agg if agg in VALID_AGG_OPS else "logsumexp",
    }


def _sanitize_refinement_fields(
    prop: Mapping[str, Any], ds_id: str, pol: Mapping[str, Any],
    unused_prompt_ids: Sequence[str], it: int,
) -> dict[str, Any]:
    routing = _resolve_refinement_routing(prop, pol, unused_prompt_ids, it)
    fb = _default_refinement_copy(ds_id, it)
    return {
        **routing,
        "semantic_label": _sanitize_affirmative(prop.get("semantic_label"), fb["semantic_label"]),
        "question": _sanitize_affirmative(prop.get("question"), fb["question"], require_qmark=True),
        "pos_label": _sanitize_affirmative(prop.get("pos_label"), fb["pos_label"]),
        "neg_label": _sanitize_affirmative(prop.get("neg_label"), fb["neg_label"]),
    }


def validate_and_sanitize_diagnosis(
    raw_diag: Mapping[str, Any] | None, ds_id: str, pol: Mapping[str, Any],
    unused_prompt_ids: Sequence[str], it: int, fallback_reason: str = "malformed_json",
) -> tuple[dict[str, Any], bool]:
    """Validate Vibe JSON and enforce zero-negation lint across all text fields."""
    if not isinstance(raw_diag, Mapping) or not isinstance(raw_diag.get("proposed_refinement"), Mapping):
        return fallback_diagnosis(ds_id, pol, unused_prompt_ids, it, fallback_reason), True
    ref = _sanitize_refinement_fields(raw_diag["proposed_refinement"], ds_id, pol, unused_prompt_ids, it)
    for k in ("semantic_label", "question", "pos_label", "neg_label"):
        assert check_positive_choice_lint(ref[k])["ok"], f"Lint failure on {k}: {ref[k]}"
    diag = {
        "fp_root_causes": _normalize_causes(raw_diag.get("fp_root_causes"), "Confusable baseline pattern"),
        "fn_root_causes": _normalize_causes(raw_diag.get("fn_root_causes"), "Missed target signal"),
        "refinement_rationale": str(raw_diag.get("refinement_rationale") or "Refine decision boundary on train errors.").strip(),
        "proposed_refinement": ref,
    }
    return diag, False


def audit_policy_lint(pol: Mapping[str, Any]) -> dict[str, Any]:
    """Verify zero negation or abstraction violations across all policy nodes."""
    viols: list[dict[str, Any]] = []
    for nid, nd in pol.get("judgments", {}).items():
        fields = [nd.get(k, "") for k in ("question", "semantic_label", "pos_label", "neg_label")]
        fields.extend(nd.get("pos") or ())
        fields.extend(nd.get("neg") or ())
        for txt in fields:
            if txt and isinstance(txt, str):
                res = check_positive_choice_lint(txt)
                if not res["ok"]:
                    viols.append({"node_id": nid, "text": txt, **res})
    return {"ok": len(viols) == 0, "n_violations": len(viols), "violations": viols}


def _run_vibe_cli(prompt: str, time_limit: int = 120, cwd: str | None = None) -> tuple[int, str, str]:
    thinking = os.environ.get("VIBE_THINKING", "high")
    cmd = [
        "vibe", "-p", prompt, "--thinking", thinking,
        "--enabled-tools", "read_file", "--max-turns", "4",
        "--time-limit", str(time_limit), "--output", "text", "--trust",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=time_limit + 15, cwd=cwd, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 3, "", str(exc)


def _query_vibe_raw(
    prompt: str, use_vibe: bool, time_limit: int, cwd: str | None,
) -> tuple[dict[str, Any] | None, str]:
    if not use_vibe:
        return None, "vibe_disabled"
    if os.environ.get("VIBE_SESSION"):
        return None, "vibe_session_guard"
    if not shutil.which("vibe"):
        return None, "vibe_not_installed"
    rc, out, err = _run_vibe_cli(prompt, time_limit=time_limit, cwd=cwd)
    if rc != 0:
        return None, f"vibe_exit_{rc}:{err[:60]}"
    return parse_vibe_json(out), "malformed_json"


def invoke_vibe_judge(
    ds_id: str, ds_meta: Mapping[str, Any], it: int, pol: Mapping[str, Any],
    fp_fn: Mapping[str, Any], unused_prompts: Sequence[Mapping[str, Any]],
    use_vibe: bool = True, time_limit: int = 120, cwd: str | None = None,
) -> dict[str, Any]:
    """Invoke Vibe judge on train-only FP/FN bundle and return structured analysis."""
    t0 = time.perf_counter()
    prompt = build_vibe_judge_prompt(ds_id, ds_meta, it, pol, fp_fn, unused_prompts)
    raw_diag, reason = _query_vibe_raw(prompt, use_vibe, time_limit, cwd)
    unused_ids = [str(p["id"]) for p in unused_prompts]
    diag, fb_used = validate_and_sanitize_diagnosis(raw_diag, ds_id, pol, unused_ids, it, reason)
    return {
        "judge_model": f"{JUDGE_MODEL_LABEL} [fallback]" if fb_used else JUDGE_MODEL_LABEL,
        "fallback_used": fb_used, "vibe_elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_fp_train": fp_fn["n_fp_train"], "n_fn_train": fp_fn["n_fn_train"],
        "fp_samples": fp_fn["fp_samples"], "fn_samples": fp_fn["fn_samples"],
        "vibe_diagnosis": diag,
    }
