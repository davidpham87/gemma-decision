"""Hypothesis PBT for 20x20 parallel Vibe review rounds, KV invariance & telemetry."""

from __future__ import annotations

from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_vibe_cache import summarize_vibe_telemetry
from scripts._apo_vibe_rounds import (
    SLOT_LENSES, build_round_jobs, collect_round_proposals, pack_round_analysis,
)
from scripts._reviewer_backend import default_reviewer_spec
from scripts.run_apo_evidential import count_vibe_reviews


def _pol() -> dict:
    return {
        "policy_id": "p0", "version": 1,
        "judgments": {
            "pd_a": {"kind": "positive_description", "modality": "txt", "question": "Is X?", "pos": ["yes"], "neg": ["no"], "temperature": 0.05},
            "rub_0": {"kind": "rubric", "modality": "dag", "question": "Rub?", "children": ["pd_a"], "child_agg": {"op": "rel_mean"}},
        },
        "decisions": {"features": ["pd_a", "rub_0"]},
    }


@settings(max_examples=20, deadline=None)
@given(
    round_idx=st.integers(min_value=1, max_value=30),
    n_slots=st.integers(min_value=2, max_value=20),
)
def test_round_jobs_share_prefix_hash_with_distinct_cache_keys(round_idx: int, n_slots: int) -> None:
    pkt = {"n_fp_train": 2, "n_fn_train": 2, "fp_samples": [], "fn_samples": []}
    jobs = build_round_jobs("sst2", round_idx, _pol(), pkt, [], [], default_reviewer_spec("vibe"), [], n_slots)
    assert len(jobs) == n_slots
    assert len({j["prefix_hash"] for j in jobs}) == 1
    assert len({j["cache_key"] for j in jobs}) == n_slots
    assert len(SLOT_LENSES) == 20


@settings(max_examples=20, deadline=None)
@given(n_rounds=st.integers(min_value=1, max_value=20), per_round=st.integers(min_value=1, max_value=20))
def test_round_review_counting_and_telemetry_aggregation(n_rounds: int, per_round: int) -> None:
    iters: list[dict] = [{"iteration": 0}]
    for r in range(1, n_rounds + 1):
        analyses = [
            {
                "slot_idx": s, "vibe_elapsed_sec": 1.0, "vibe_diagnosis": {"proposed_refinement": {"action": "refine_rubric_agg"}},
                "vibe_telemetry": {"cache_key": f"r{r}_s{s}", "prefix_hash": "pfx1", "cache_source": "live_vibe", "local_cache_hit": False, "dedup_hit": False, "input_tokens": 1000, "cached_input_tokens": 900, "cost_usd": 0.002},
            }
            for s in range(per_round)
        ]
        iters.append({"iteration": r, "fp_fn_analysis": pack_round_analysis(analyses, 0, r, per_round)})
    assert count_vibe_reviews(iters) == n_rounds * per_round
    tel = summarize_vibe_telemetry(iters)
    assert tel["n_reviews"] == n_rounds * per_round
    assert tel["live_vibe_calls"] == n_rounds * per_round
    assert tel["provider_cache_hit_pct"] == 90.0


def test_collect_round_proposals_dedups_and_tracks_slot() -> None:
    pol = _pol()
    analyses = [
        {"vibe_diagnosis": {"proposed_refinement": {"action": "a", "target_rubric": "rub_0"}}},
        {"vibe_diagnosis": {"proposed_refinement": {"action": "a", "target_rubric": "rub_0"}}},
        {"vibe_diagnosis": {"proposed_refinement": {"action": "b", "target_rubric": "rub_0"}}},
    ]
    def _fake_builder(_it, ref, _pol, _u, _ds, _im):
        return [(ref["action"], "rub_0", dict(_pol))] if ref else []
    cands = collect_round_proposals(1, analyses, pol, [], "sst2", "in_domain", _fake_builder)
    assert [(o, t, s) for o, t, _, s in cands] == [("a", "rub_0", 0), ("b", "rub_0", 2)]
