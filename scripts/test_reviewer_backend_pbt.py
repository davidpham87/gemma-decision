"""Hypothesis PBT and mock-binary tests for pluggable `ReviewerSpec` backends.

Verifies:
1. `validate_reviewer_spec` rejects unknown placeholders, empty argv, and bad parsers.
2. `render_reviewer_argv` cleanly substitutes all allowed placeholders (`shell=False`).
3. `reviewer_spec_from_cmd` auto-detects `file` vs `stdin` mode safely.
4. Real subprocess execution with custom mock binaries in BOTH `file` and `stdin`
   modes (plus custom stdout `usage` telemetry parsing and Layer 2 cache hit).
5. `env_guard` blocks recursive invocation cleanly.
6. Default `vibe` preset preserves exact legacy cache keys and label format.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any

from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_human_review import invoke_human_policy_reviewer, prepare_human_review_job
from scripts._reviewer_backend import (
    VALID_PLACEHOLDERS, default_reviewer_spec, load_reviewer_spec,
    render_reviewer_argv, reviewer_available, reviewer_cache_namespace,
    reviewer_label, reviewer_spec_from_cmd, run_reviewer_cmd,
    validate_reviewer_spec,
)

_SAFE_ARG = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-./", min_size=1, max_size=24)


def _dummy_pol() -> dict[str, Any]:
    return {
        "policy_id": "p_test", "version": 1,
        "judgments": {
            "q1": {"kind": "positive_description", "modality": "txt", "question": "Is claim strong?",
                   "pos": ["Strong claim"], "neg": ["Calm summary"], "temperature": 0.05},
            "r_top": {"kind": "rubric", "children": ["q1"], "child_agg": {"op": "rel_mean", "params": {}},
                      "question": "Is post misleading?"},
        },
        "decisions": {"features": ["q1", "r_top"]},
    }


def _dummy_pkt() -> dict[str, Any]:
    return {"n_fp_train": 1, "n_fn_train": 0, "fn_samples": [],
            "fp_samples": [{"row_idx": 0, "native_id": "n1", "prob": 0.8, "sublabels": [], "sample_text": "hi", "top_drivers": []}]}


def _write_mock_bin(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@settings(max_examples=40)
@given(prefix=st.lists(_SAFE_ARG, min_size=1, max_size=4), ph=st.sampled_from(sorted(VALID_PLACEHOLDERS)), val=_SAFE_ARG)
def test_pbt_render_reviewer_argv_substitutes_placeholders(prefix: list[str], ph: str, val: str) -> None:
    spec = {**default_reviewer_spec("stdin-json"), "argv_template": [*prefix, ph]}
    assert validate_reviewer_spec(spec)["ok"] is True
    rendered = render_reviewer_argv(spec, {ph.strip("{}"): val})
    assert rendered == [*prefix, val]


def test_validate_rejects_bad_specs() -> None:
    assert not validate_reviewer_spec({"argv_template": []})["ok"]
    assert not validate_reviewer_spec({"argv_template": ["bin", "{evil}"]})["ok"]
    assert not validate_reviewer_spec({"argv_template": ["bin"], "input_mode": "pipe"})["ok"]
    assert not validate_reviewer_spec({"argv_template": ["bin"], "usage_parser": "nope"})["ok"]
    assert not validate_reviewer_spec({"argv_template": ["bin"], "stdout_parser": "nope"})["ok"]


def test_spec_from_cmd_autodetects_mode() -> None:
    s_file = reviewer_spec_from_cmd("mybin --sys {sys_file} --in {prompt_file}")
    s_stdin = reviewer_spec_from_cmd("mybin --json")
    assert s_file["input_mode"] == "file" and s_file["argv_template"][0] == "mybin"
    assert s_stdin["input_mode"] == "stdin" and s_stdin["argv_template"] == ["mybin", "--json"]


def test_mock_binary_stdin_and_cache_hit() -> None:
    script = (
        "#!/usr/bin/env python3\nimport json, sys\n_ = sys.stdin.read()\n"
        "print(json.dumps({'fp_root_causes': ['mock fp'], 'fn_root_causes': ['mock fn'], "
        "'usage': {'input_tokens': 200, 'cached_input_tokens': 150, 'output_tokens': 20}, "
        "'cost_usd': 0.0005, 'steps': 1, 'proposed_refinement': "
        "{'action': 'refine_rubric_agg', 'target_rubric': 'r_top', 'agg_op': 'mean'}}))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        bin_p = _write_mock_bin(Path(td) / "mock_stdin.py", script)
        spec = reviewer_spec_from_cmd(str(bin_p), name="mock-stdin", model="tiny-1", usage_parser="stdout_usage")
        r1 = invoke_human_policy_reviewer("crisismmd", 1, _dummy_pol(), _dummy_pkt(), [], True, 15, [], Path(td) / "c", spec)
        assert not r1["fallback_used"] and r1["vibe_telemetry"]["cached_input_tokens"] == 150
        assert r1["vibe_telemetry"]["provider_cache_hit_pct"] == 75.0 and "mock-stdin" in r1["judge_model"]
        r2 = invoke_human_policy_reviewer("crisismmd", 2, _dummy_pol(), _dummy_pkt(), [], True, 15, [], Path(td) / "c", spec)
        assert r2["vibe_telemetry"]["local_cache_hit"] is True and r2["vibe_telemetry"]["cache_source"] == "local_exact"


def test_mock_binary_file_mode_and_json_spec_loader() -> None:
    script = (
        "#!/usr/bin/env python3\nimport json, pathlib, sys\n"
        "sys_t = pathlib.Path(sys.argv[1]).read_text()\n"
        "usr_t = pathlib.Path(sys.argv[2]).read_text()\n"
        "assert 'DOMAIN' in sys_t and 'CURRENT POLICY' in usr_t\n"
        "print(json.dumps({'proposed_refinement': {'action': 'refine_rubric_agg', 'target_rubric': 'r_top', 'agg_op': 'rel_noisy_or'}}))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        bin_p = _write_mock_bin(Path(td) / "mock_file.py", script)
        spec_p = Path(td) / "reviewer.json"
        spec_p.write_text(json.dumps({"name": "mock-file", "model": "m-file", "input_mode": "file", "usage_parser": "none", "argv_template": [str(bin_p), "{sys_file}", "{prompt_file}"]}))
        spec = load_reviewer_spec(spec_path=spec_p)
        raw, _reason, usage = run_reviewer_cmd(spec, "DOMAIN SYS", "CURRENT POLICY USER", 15, Path(td) / "c")
        assert isinstance(raw, dict) and raw["proposed_refinement"]["agg_op"] == "rel_noisy_or"
        assert usage["input_tokens"] == 0


def test_env_guard_and_legacy_vibe_parity() -> None:
    spec = default_reviewer_spec("vibe")
    assert reviewer_cache_namespace(spec) == "mistral-5-flash"
    assert reviewer_label(spec) == "mistral-5-flash (vibe --thinking low)"
    j_legacy = prepare_human_review_job("crisismmd", 1, _dummy_pol(), _dummy_pkt(), [], [], "low")
    j_spec = prepare_human_review_job("crisismmd", 1, _dummy_pol(), _dummy_pkt(), [], [], reviewer_spec=spec)
    assert j_legacy["cache_key"] == j_spec["cache_key"]
    prev = os.environ.get("APO_TEST_GUARD")
    os.environ["APO_TEST_GUARD"] = "1"
    try:
        guarded = {**default_reviewer_spec("stdin-json"), "argv_template": ["python3"], "env_guard": "APO_TEST_GUARD"}
        ok, reason = reviewer_available(guarded)
        assert not ok and reason == "recursion_guard_APO_TEST_GUARD"
    finally:
        if prev is None:
            os.environ.pop("APO_TEST_GUARD", None)
        else:
            os.environ["APO_TEST_GUARD"] = prev
