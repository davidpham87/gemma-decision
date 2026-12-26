"""Hypothesis PBT for min-20 Vibe review stopping gate & KV-safe rejected tail."""

from __future__ import annotations

from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_human_review import prepare_human_review_job
from scripts.run_apo_evidential import count_vibe_reviews, should_continue_evid


def _sample_pol() -> dict:
    return {
        "policy_id": "p0", "version": 1,
        "judgments": {
            "pd_a": {"kind": "positive_description", "modality": "txt", "question": "Q?", "pos": ["yes"], "neg": ["no"], "temperature": 0.05},
        },
        "decisions": {"features": ["pd_a"]},
    }


def _sample_packet() -> dict:
    return {"n_fp_train": 1, "n_fn_train": 1, "fp_samples": [], "fn_samples": []}


@settings(max_examples=40, deadline=None)
@given(
    it=st.integers(min_value=1, max_value=200),
    n_iters=st.integers(min_value=1, max_value=80),
    vibe_done=st.integers(min_value=0, max_value=40),
    min_rev=st.integers(min_value=0, max_value=30),
    use_vibe=st.booleans(),
)
def test_should_continue_evid_invariants(
    it: int, n_iters: int, vibe_done: int, min_rev: int, use_vibe: bool,
) -> None:
    max_iters = n_iters + max(min_rev * 3, 20)
    res = should_continue_evid(it, n_iters, use_vibe, vibe_done, min_rev, max_iters)
    if it <= n_iters:
        assert res is True
    elif not use_vibe or vibe_done >= min_rev or it > max_iters:
        assert res is False
    else:
        assert res is True


def test_count_vibe_reviews_dedups_and_filters() -> None:
    iters = [
        {"iteration": 0},
        {"iteration": 1, "fp_fn_analysis": {"vibe_telemetry": {"cache_source": "live_vibe", "cache_key": "k1"}}},
        {"iteration": 2, "fp_fn_analysis": {"vibe_telemetry": {"cache_source": "local_exact", "cache_key": "k1"}}},
        {"iteration": 3, "fp_fn_analysis": {"vibe_telemetry": {"cache_source": "fallback", "cache_key": "k2"}}},
        {"iteration": 4, "fp_fn_analysis": {"vibe_telemetry": {"cache_source": "disabled", "cache_key": "k3"}}},
        {"iteration": 5, "fp_fn_analysis": {"vibe_telemetry": {"cache_source": "local_exact", "cache_key": "k4"}}},
    ]
    assert count_vibe_reviews(iters) == 2


def test_rejected_notes_preserves_prefix_hash_and_rotates_cache_key() -> None:
    pol, pkt = _sample_pol(), _sample_packet()
    j1 = prepare_human_review_job("thruvislies_covid19", 1, pol, pkt, [], prompt_bank=[])
    j2 = prepare_human_review_job(
        "thruvislies_covid19", 2, pol, pkt, [], prompt_bank=[],
        rejected_notes=["#1 evid_add_prompt:pd_tvl_x"],
    )
    assert j1["prefix_hash"] == j2["prefix_hash"]
    assert j1["cache_key"] != j2["cache_key"]
