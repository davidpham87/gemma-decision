"""Hypothesis PBT and unit tests for the Vibe-judged FP/FN APO pipeline.

Verifies:
1. Zero-leakage assertion (`sp == 0` train-only guard on FP/FN extraction).
2. JSON parsing resilience on arbitrary text, fenced JSON, and malformed inputs.
3. Zero-negation lint enforcement (`check_positive_choice_lint`) on Vibe outputs.
4. Deterministic fallback when Vibe is disabled or returns malformed JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._apo_vibe_judge import (
    assert_train_only,
    audit_policy_lint,
    collect_train_fp_fn_samples,
    fallback_diagnosis,
    invoke_vibe_judge,
    parse_vibe_json,
    validate_and_sanitize_diagnosis,
)

_NEG_TOKENS = ("not", "no", "never", "without", "non-misleading", "cannot", "lack", "none", "absent")
_ABSTR_TOKENS = ("#covid", "@user", "https://example.com", "2020", "2024")


def _dummy_policy() -> dict[str, Any]:
    return {
        "policy_id": "test_pol", "version": 1,
        "judgments": {
            "f1": {"kind": "contrastive_head", "modality": "mm",
                   "semantic_label": "Primary visual signal",
                   "question": "Does the item display visual distortion?",
                   "pos_label": "Distorted chart", "neg_label": "Proportional chart"},
            "rubric_decision": {"kind": "rubric", "children": ["f1"],
                                "child_agg": {"op": "mean", "params": {}},
                                "semantic_label": "Top decision rubric",
                                "question": "Does the item match the target class?"},
        },
        "decisions": {"features": ["f1", "rubric_decision"]},
    }


def _dummy_dataset(sp: list[int], y: list[int]) -> dict[str, Any]:
    sp_arr = np.array(sp, dtype=np.int8)
    y_arr = np.array(y, dtype=np.int64)
    n = len(sp)
    return {
        "dataset_id": "thruvislies_covid19", "sp": sp_arr, "y": y_arr,
        "tr": np.flatnonzero(sp_arr == 0), "va": np.flatnonzero(sp_arr == 1),
        "te": np.flatnonzero(sp_arr == 2), "row_indices": np.arange(n, dtype=np.int64),
        "row_keys": None, "sidecar": [],
    }


@settings(max_examples=60)
@given(
    sp=st.lists(st.sampled_from([0, 1, 2]), min_size=5, max_size=40),
    idxs=st.lists(st.integers(min_value=0, max_value=39), min_size=1, max_size=10),
)
def test_pbt_zero_leakage_assertion(sp: list[int], idxs: list[int]) -> None:
    """`assert_train_only` passes iff every index has `sp == 0`."""
    valid_idxs = [i % len(sp) for i in idxs]
    ds = {"sp": np.array(sp, dtype=np.int8)}
    has_non_train = any(sp[i] != 0 for i in valid_idxs)
    if has_non_train:
        try:
            assert_train_only(ds, valid_idxs)
            raise AssertionError("Expected AssertionError on non-train indices")
        except AssertionError as exc:
            assert "Leakage guard violated" in str(exc)
    else:
        assert_train_only(ds, valid_idxs)


@settings(max_examples=40)
@given(
    n=st.integers(min_value=12, max_value=50),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_pbt_collect_train_fp_fn_never_leaks(n: int, seed: int) -> None:
    """`collect_train_fp_fn_samples` strictly returns only `sp == 0` rows."""
    rng = np.random.default_rng(seed)
    sp = rng.choice([0, 1, 2], size=n, p=[0.6, 0.2, 0.2]).tolist()
    y = rng.integers(0, 2, size=n).tolist()
    ds = _dummy_dataset(sp, y)
    pol = _dummy_policy()
    p_all = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
    cols = {"f1": p_all, "rubric_decision": p_all}
    base = {"coefficients": [1.0, 0.5], "train_medians": [0.5, 0.5]}
    out = collect_train_fp_fn_samples(ds, pol, cols, base, [], p_all, tau=0.5, top_k=5)
    for g in out["fp_gidxs"] + out["fn_gidxs"]:
        assert int(ds["sp"][g]) == 0


@settings(max_examples=60)
@given(raw=st.text(min_size=0, max_size=200))
def test_pbt_parse_vibe_json_never_crashes(raw: str) -> None:
    """`parse_vibe_json` safely returns dict or None on arbitrary strings."""
    res = parse_vibe_json(raw)
    assert res is None or isinstance(res, dict)


@settings(max_examples=50)
@given(
    prefix=st.text(alphabet="abc \n\t:", max_size=30),
    suffix=st.text(alphabet="xyz \n\t!", max_size=30),
    key=st.text(alphabet="abcdef_", min_size=1, max_size=12),
    val=st.text(alphabet="abcdef 01234", min_size=1, max_size=20),
    fenced=st.booleans(),
)
def test_pbt_parse_vibe_json_recovers_wrapped(
    prefix: str, suffix: str, key: str, val: str, fenced: bool,
) -> None:
    """`parse_vibe_json` extracts valid JSON dicts even with prose/code fences."""
    blob = json.dumps({key: val})
    wrapped = f"{prefix}\n```json\n{blob}\n```\n{suffix}" if fenced else f"{prefix} {blob} {suffix}"
    parsed = parse_vibe_json(wrapped)
    assert parsed == {key: val}


def _dirty_raw_diag(dirty: str, action: str) -> dict[str, Any]:
    return {
        "fp_root_causes": ["Overlapping cues"], "fn_root_causes": ["Missed cue"],
        "refinement_rationale": "Fix error slice",
        "proposed_refinement": {
            "action": action, "target_rubric": "unknown_rubric", "modality": "bad",
            "error_focus": "both", "prompt_pair_id": "missing_id", "agg_op": "bad",
            "semantic_label": dirty, "question": dirty, "pos_label": dirty, "neg_label": dirty,
        },
    }


@settings(max_examples=60)
@given(
    neg_w=st.sampled_from(_NEG_TOKENS),
    abstr_w=st.sampled_from(_ABSTR_TOKENS),
    base_txt=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=40),
    action=st.sampled_from(["add_error_slice_head", "select_prompt_pair", "refine_rubric_agg", "bogus"]),
    it=st.integers(min_value=1, max_value=10),
)
def test_pbt_zero_negation_lint_enforced(
    neg_w: str, abstr_w: str, base_txt: str, action: str, it: int,
) -> None:
    """Every sanitized Vibe refinement field passes `check_positive_choice_lint`."""
    raw = _dirty_raw_diag(f"{base_txt} {neg_w} {abstr_w} chart signal", action)
    diag, fb_used = validate_and_sanitize_diagnosis(raw, "thruvislies_covid19", _dummy_policy(), ["pd_1"], it)
    assert fb_used is False
    ref = diag["proposed_refinement"]
    assert ref["question"].endswith("?")
    for k in ("semantic_label", "question", "pos_label", "neg_label"):
        assert check_positive_choice_lint(ref[k])["ok"], f"Failed lint on {k}: {ref[k]}"


def test_deterministic_fallback_and_policy_lint() -> None:
    """Fallback diagnosis is deterministic, schema-complete, and passes lint."""
    pol = _dummy_policy()
    fp_fn = {"n_fp_train": 3, "n_fn_train": 4, "fp_samples": [], "fn_samples": []}
    a1 = invoke_vibe_judge("crisismmd", {"title": "CrisisMMD"}, 2, pol, fp_fn, [], use_vibe=False)
    a2 = invoke_vibe_judge("crisismmd", {"title": "CrisisMMD"}, 2, pol, fp_fn, [], use_vibe=False)
    assert a1["fallback_used"] is True and a2["fallback_used"] is True
    assert a1["vibe_diagnosis"] == a2["vibe_diagnosis"]
    fb_mal, flag = validate_and_sanitize_diagnosis(None, "crisismmd", pol, [], 3, "malformed_json")
    assert flag is True and fb_mal == fallback_diagnosis("crisismmd", pol, [], 3, "malformed_json")
    assert audit_policy_lint(pol)["ok"] is True
    pol["judgments"]["f1"]["neg_label"] = "Not a chart without labels"
    assert audit_policy_lint(pol)["n_violations"] == 1


def main() -> None:
    test_pbt_zero_leakage_assertion()
    test_pbt_collect_train_fp_fn_never_leaks()
    test_pbt_parse_vibe_json_never_crashes()
    test_pbt_parse_vibe_json_recovers_wrapped()
    test_pbt_zero_negation_lint_enforced()
    test_deterministic_fallback_and_policy_lint()
    print("[PASS] All 6 Hypothesis PBT + unit tests in test_apo_vibe_pbt.py passed!")


if __name__ == "__main__":
    main()
