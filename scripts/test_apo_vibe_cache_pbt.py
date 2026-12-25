"""Hypothesis PBT, concurrency, and contract tests for async Vibe & prompt cache.

Verifies:
1. `build_cache_key` determinism, sensitivity, and SHA-256 format.
2. Static system prompt byte-identity across iterations & policies (Layer 1 KV).
3. `build_cacheable_user_prompt` invariance to iteration & insertion order,
   plus identical stable policy prefix when only error samples change.
4. `extract_usage_telemetry` robustness and [0, 100] cache hit bounds.
5. `AsyncVibeReviewer`: Layer 2 local exact cache hit (0 runner calls),
   single-flight deduplication (1 concurrent call), non-blocking overlap,
   and no cache poisoning on transient fallback failures.
6. Backward-compatible `invoke_human_policy_reviewer` contract.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_human_review import (
    build_cacheable_user_prompt,
    build_static_review_system_prompt,
    invoke_human_policy_reviewer,
    prepare_human_review_job,
)
from scripts._apo_vibe_cache import (
    AsyncVibeReviewer,
    build_cache_key,
    extract_usage_telemetry,
    read_local_cache,
    summarize_vibe_telemetry,
    write_local_cache,
)

_SAFE_TXT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-.:", min_size=1, max_size=40)


def _sample_policy(order: list[str] | None = None) -> dict[str, Any]:
    nodes = {
        "q_a": {"kind": "positive_description", "modality": "img", "question": "Is axis truncated?",
                "pos": ["Truncated axis"], "neg": ["Full baseline"], "temperature": 0.05},
        "q_b": {"kind": "positive_description", "modality": "txt", "question": "Is caption alarmist?",
                "pos": ["Alarmist claim"], "neg": ["Measured update"], "temperature": 0.05},
        "r_top": {"kind": "rubric", "children": ["q_a", "q_b"],
                  "child_agg": {"op": "rel_mean", "params": {}}, "question": "Is post misleading?"},
    }
    keys = order or list(nodes.keys())
    return {"policy_id": "test_p", "version": 1, "judgments": {k: nodes[k] for k in keys},
            "decisions": {"features": ["q_a", "q_b", "r_top"]}}


def _sample_packet(ids: list[str]) -> dict[str, Any]:
    rows = [{"row_idx": i, "native_id": nid, "prob": 0.7, "sublabels": ["s1"],
             "sample_text": f"text {nid}", "top_drivers": []} for i, nid in enumerate(ids)]
    return {"n_fp_train": len(rows), "n_fn_train": 0, "fp_samples": rows, "fn_samples": []}


def _sample_bank() -> list[dict[str, Any]]:
    return [{"id": "pd_1", "modality": "img", "question": "Q1?", "pos": ["P1"], "neg": ["N1"]},
            {"id": "pd_2", "modality": "txt", "question": "Q2?", "pos": ["P2"], "neg": ["N2"]}]


@settings(max_examples=50)
@given(model=_SAFE_TXT, thinking=_SAFE_TXT, sys_p=_SAFE_TXT, usr_p=_SAFE_TXT)
def test_pbt_cache_key_determinism_and_format(
    model: str, thinking: str, sys_p: str, usr_p: str,
) -> None:
    k1 = build_cache_key(model, thinking, sys_p, usr_p)
    k2 = build_cache_key(model, thinking, sys_p, usr_p)
    assert k1 == k2 and len(k1) == 32
    assert all(ch in "0123456789abcdef" for ch in k1)
    assert k1 != build_cache_key(model, thinking, sys_p, usr_p + "!")


@settings(max_examples=40)
@given(
    it1=st.integers(min_value=1, max_value=500),
    it2=st.integers(min_value=1, max_value=500),
    perm=st.permutations(["q_a", "q_b", "r_top"]),
)
def test_pbt_prefix_and_prompt_invariance(it1: int, it2: int, perm: list[str]) -> None:
    bank = _sample_bank()
    p1, p2 = _sample_policy(["q_a", "q_b", "r_top"]), _sample_policy(perm)
    pkt1, pkt2 = _sample_packet(["id_2", "id_1"]), _sample_packet(["id_1", "id_2"])
    j1 = prepare_human_review_job("crisismmd", it1, p1, pkt1, bank, bank, "low")
    j2 = prepare_human_review_job("crisismmd", it2, p2, pkt2, list(reversed(bank)), list(reversed(bank)), "low")
    assert j1["sys_prompt"] == j2["sys_prompt"]
    assert j1["user_prompt"] == j2["user_prompt"]
    assert j1["prefix_hash"] == j2["prefix_hash"]
    assert j1["cache_key"] == j2["cache_key"]


def test_prefix_stays_identical_when_errors_change() -> None:
    bank, pol = _sample_bank(), _sample_policy()
    j1 = prepare_human_review_job("crisismmd", 1, pol, _sample_packet(["a"]), bank, bank, "low")
    j2 = prepare_human_review_job("crisismmd", 2, pol, _sample_packet(["b"]), bank, bank, "low")
    assert j1["sys_prompt"] == j2["sys_prompt"]
    assert j1["prefix_hash"] == j2["prefix_hash"]
    assert j1["cache_key"] != j2["cache_key"]
    assert j1["user_prompt"].split("TRAIN ERRORS:")[0] == j2["user_prompt"].split("TRAIN ERRORS:")[0]


@settings(max_examples=60)
@given(inp=st.integers(min_value=0, max_value=500000), cached=st.integers(min_value=0, max_value=500000), out=st.integers(min_value=0, max_value=50000))
def test_pbt_extract_usage_telemetry_bounds(inp: int, cached: int, out: int) -> None:
    tel = extract_usage_telemetry({"usage": {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out}, "cost_usd": 0.01, "steps": 1})
    assert 0 <= tel["cached_input_tokens"] <= tel["input_tokens"]
    assert 0.0 <= tel["provider_cache_hit_pct"] <= 100.0
    assert tel["total_tokens"] >= tel["input_tokens"] + tel["output_tokens"]


def _good_raw() -> dict[str, Any]:
    return {"fp_root_causes": ["broad"], "fn_root_causes": ["diluted"],
            "proposed_refinement": {"action": "refine_rubric_agg", "target_rubric": "r_top", "agg_op": "mean"}}


def _make_gated_runner() -> tuple[Any, threading.Event, threading.Event, list[int]]:
    calls, started, release = [0], threading.Event(), threading.Event()
    def _run() -> tuple[dict[str, Any], str, dict[str, Any]]:
        calls[0] += 1
        started.set()
        release.wait(timeout=2.0)
        tel = extract_usage_telemetry({"usage": {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 50}, "cost_usd": 0.001, "steps": 1})
        return _good_raw(), "ok", tel
    return _run, started, release, calls


def test_async_reviewer_cache_hit_and_overlap() -> None:
    runner, started, release, calls = _make_gated_runner()
    with tempfile.TemporaryDirectory() as td, AsyncVibeReviewer(cache_dir=Path(td), max_workers=1) as rev:
        s1, r1 = rev.submit("k1", {"tag": 1}, runner)
        assert s1 == "pending" and r1 is None and started.wait(timeout=1.0)
        assert rev.submit("k1", {"tag": 1}, runner)[0] == "dedup"
        release.set()
        done = rev.wait_one(timeout=2.0)
        assert done is not None and done["cache_source"] == "live_vibe" and calls[0] == 1
        s2, r2 = rev.submit("k1", {"tag": 2}, runner)
        assert s2 == "hit" and r2 is not None and r2["local_cache_hit"] is True
        assert r2["saved_provider_tokens"] == 1000 and calls[0] == 1


def test_async_reviewer_does_not_cache_failures() -> None:
    def fail_runner() -> tuple[None, str, dict[str, Any]]:
        return None, "vibe_exit_1", extract_usage_telemetry(None)

    with tempfile.TemporaryDirectory() as td:
        with AsyncVibeReviewer(cache_dir=Path(td), max_workers=1) as rev:
            rev.submit("k_fail", {}, fail_runner)
            res = rev.wait_one(timeout=2.0)
            assert res is not None and res["cache_source"] == "fallback"
            assert read_local_cache(Path(td), "k_fail") is None


def test_summarize_telemetry_and_legacy_contract() -> None:
    pol, pkt, bank = _sample_policy(), _sample_packet(["x1"]), _sample_bank()
    with tempfile.TemporaryDirectory() as td:
        res = invoke_human_policy_reviewer("crisismmd", 1, pol, pkt, bank, use_vibe=False, cache_dir=Path(td))
        assert res["fallback_used"] is True and "vibe_telemetry" in res
        summary = summarize_vibe_telemetry([{}, {"fp_fn_analysis": {"vibe_telemetry": {"cache_source": "live_vibe", "input_tokens": 1000, "cached_input_tokens": 800, "cost_usd": 0.002, "prefix_hash": "abc"}}}, {"fp_fn_analysis": {"vibe_telemetry": {"cache_source": "local_exact", "local_cache_hit": True, "input_tokens": 0, "cached_input_tokens": 0, "cost_usd": 0.0, "prefix_hash": "abc"}}}])
        assert summary["local_cache_hits"] == 1 and summary["provider_cache_hit_pct"] == 80.0
        assert summary["unique_prefixes"] == 1 and summary["total_cost_usd"] == 0.002


def main() -> None:
    test_pbt_cache_key_determinism_and_format()
    test_pbt_prefix_and_prompt_invariance()
    test_prefix_stays_identical_when_errors_change()
    test_pbt_extract_usage_telemetry_bounds()
    test_async_reviewer_cache_hit_and_overlap()
    test_async_reviewer_does_not_cache_failures()
    test_summarize_telemetry_and_legacy_contract()
    print("[PASS] All 7 async Vibe cache PBT + contract tests passed!")


if __name__ == "__main__":
    main()
