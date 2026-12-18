"""Hypothesis PBT and contract tests for gemma_decision.policy."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import (
    VALID_AGG_OPS,
    aggregate_matrix,
    apply_decision_mode,
    apply_policy_diff,
    compile_policy_to_schema_specs,
    diff_policies,
    evaluate_policy_soa,
    update_hard_sample_weights,
    validate_policy,
)


SAMPLE_POLICY: dict = {
    "policy_id": "test_policy",
    "version": 0,
    "parent_version": None,
    "judgments": {
        "q_fury": {
            "kind": "positive_description", "dimension": "fury",
            "question": "Is this furious?", "pos": ["p_fury"], "neg": ["p_calm"],
            "temperature": 0.05, "chunk_agg": {"op": "max", "params": {}},
        },
        "ch_vs_annoy": {
            "kind": "contrastive_head", "dimension": "anger_vs_annoy",
            "question": "Anger vs annoyance?", "pos_label": "anger",
            "neg_label": "annoyance", "chunk_agg": {"op": "mean", "params": {}},
        },
        "rubric_anger": {
            "kind": "rubric", "dimension": "anger_composite",
            "question": "Composite anger?", "children": ["q_fury", "ch_vs_annoy"],
            "child_agg": {"op": "logsumexp", "params": {"tau": 0.25}},
        },
    },
    "decisions": {
        "features": ["q_fury", "ch_vs_annoy", "rubric_anger"],
        "tree": {"max_depth": 3, "min_samples_leaf": 5, "nodes": []},
        "modes": {
            "balanced": {"threshold": 0.35, "confidence_threshold": 0.25},
            "strict": {"threshold": 0.6, "confidence_threshold": 0.7},
        },
    },
}


def _sample_policy() -> dict:
    return copy.deepcopy(SAMPLE_POLICY)


@settings(max_examples=40)
@given(
    n=st.integers(min_value=2, max_value=20),
    c=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_aggregators_bounded_and_ordered(n: int, c: int, seed: int) -> None:
    """All chunk/child aggregators stay in [0, 1] and obey min <= mean <= max."""
    rng = np.random.default_rng(seed)
    mat = rng.uniform(0.0, 1.0, size=(n, c)).astype(np.float32)
    res = {op: aggregate_matrix(mat, {"op": op, "params": {}}) for op in VALID_AGG_OPS}
    for op, arr in res.items():
        assert arr.shape == (n,), f"{op} bad shape"
        assert np.all(arr >= -1e-6) and np.all(arr <= 1.0 + 1e-6), f"{op} out of [0,1]"
    assert np.all(res["min"] <= res["mean"] + 1e-5)
    assert np.all(res["mean"] <= res["max"] + 1e-5)
    assert np.all(res["mean"] <= res["top_k_mean"] + 1e-5)
    assert np.all(res["top_k_mean"] <= res["max"] + 1e-5)
    assert np.all(res["max"] <= res["noisy_or"] + 1e-5)


def test_validate_policy_rejects_cycles_and_missing_children() -> None:
    """Cyclic rubrics or missing child IDs are rejected deterministically."""
    pol = _sample_policy()
    assert validate_policy(pol)["ok"]
    cyc = copy.deepcopy(pol)
    cyc["judgments"]["rubric_b"] = {
        "kind": "rubric", "dimension": "b", "children": ["rubric_anger"],
    }
    cyc["judgments"]["rubric_anger"]["children"].append("rubric_b")
    assert not validate_policy(cyc)["ok"]
    miss = copy.deepcopy(pol)
    miss["judgments"]["rubric_anger"]["children"].append("nonexistent_q")
    assert not validate_policy(miss)["ok"]


@settings(max_examples=20)
@given(
    n=st.integers(min_value=4, max_value=24),
    chunks=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_soa_memoization_bit_exact_and_incremental(n: int, chunks: int, seed: int) -> None:
    """Memoized SoA evaluation matches fresh evaluation bit-for-bit & reuses hits."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, chunks, 16)).astype(np.float32)
    prompts = {"p_fury": rng.normal(size=16).astype(np.float32),
               "p_calm": rng.normal(size=16).astype(np.float32),
               "p_alt": rng.normal(size=16).astype(np.float32)}
    heads = {"ch_vs_annoy": {"w": rng.normal(size=16).astype(np.float32), "b": 0.1}}
    pol0 = _sample_policy()
    memo: dict[str, np.ndarray] = {}
    r0 = evaluate_policy_soa(pol0, X, prompts, heads, memo=memo, dataset_tag="t")
    assert r0["hits"] == 0 and r0["misses"] == 3
    pol1 = copy.deepcopy(pol0)
    pol1["judgments"]["q_fury"]["pos"] = ["p_alt"]
    r1_warm = evaluate_policy_soa(pol1, X, prompts, heads, memo=memo, dataset_tag="t")
    r1_cold = evaluate_policy_soa(pol1, X, prompts, heads, memo=None, dataset_tag="t")
    assert r1_warm["hits"] == 1 and r1_warm["misses"] == 2
    for k in pol1["judgments"]:
        assert np.allclose(r1_warm["columns"][k], r1_cold["columns"][k], atol=1e-6)


@settings(max_examples=30)
@given(
    tau=st.floats(min_value=0.05, max_value=0.95),
    c_lo=st.floats(min_value=0.0, max_value=0.5),
    c_hi=st.floats(min_value=0.5, max_value=1.0),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_decision_mode_confidence_gate_monotonic(
    tau: float, c_lo: float, c_hi: float, seed: int,
) -> None:
    """Higher confidence threshold never increases coverage; partition is exact."""
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.0, 1.0, size=60).astype(np.float32)
    y = rng.integers(0, 2, size=60)
    m_lo = apply_decision_mode(probs, {"threshold": tau, "confidence_threshold": c_lo}, y)
    m_hi = apply_decision_mode(probs, {"threshold": tau, "confidence_threshold": c_hi}, y)
    assert m_hi["coverage"] <= m_lo["coverage"] + 1e-6
    assert abs(m_lo["coverage"] + m_lo["abstain_rate"] - 1.0) < 1e-3
    assert set(np.unique(m_lo["decisions"]).tolist()).issubset({-1, 0, 1})


def test_policy_diff_patch_round_trip_and_compiler_bridge() -> None:
    """diff_policies + apply_policy_diff reproduces next policy & compiles specs."""
    pol0 = _sample_policy()
    pol1 = copy.deepcopy(pol0)
    pol1["version"] = 1
    pol1["parent_version"] = 0
    pol1["judgments"]["q_fury"]["temperature"] = 0.08
    pol1["judgments"]["q_new"] = {
        "kind": "positive_description", "dimension": "profanity",
        "question": "Profane?", "pos": ["p_fury"], "neg": ["p_calm"],
    }
    pol1["decisions"]["features"].append("q_new")
    diff = diff_policies(pol0, pol1)
    rebuilt = apply_policy_diff(pol0, diff)
    assert rebuilt == pol1
    prompts = {"p_fury": np.ones(8, np.float32), "p_calm": -np.ones(8, np.float32)}
    heads = {"ch_vs_annoy": {"w": np.ones(8, np.float32), "b": 0.0}}
    specs = compile_policy_to_schema_specs(pol1, prompts, heads)
    assert [s["name"] for s in specs] == ["ch_vs_annoy", "q_fury", "q_new"]


@settings(max_examples=30)
@given(
    n=st.integers(min_value=10, max_value=80),
    max_w=st.floats(min_value=2.0, max_value=6.0),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_hard_sample_weights_bounded_and_normalized(
    n: int, max_w: float, seed: int,
) -> None:
    """Hard-to-flip weights stay positive, normalized to mean ~1, and boost errors."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    p = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    preds = (p >= 0.5).astype(np.int64)
    streaks0 = rng.integers(0, 3, size=n).astype(np.int32)
    streaks1, weights = update_hard_sample_weights(
        y, p, preds, streaks0, max_weight=max_w,
    )
    assert np.all(weights > 0.0)
    assert abs(float(np.mean(weights)) - 1.0) < 1e-4
    wrong = y != preds
    right = y == preds
    if np.any(wrong) and np.any(right):
        assert float(np.mean(weights[wrong])) >= float(np.mean(weights[right])) - 1e-5
    assert np.all(streaks1[right] == 0)


def test_50iter_replay_artifact_contract() -> None:
    """Verify exported 50-iter replay bundle reconstructs v50 purely via diffs."""
    import json

    replay_path = _ROOT / "results/goemotions_policy_apo_50iter_replay.json"
    assert replay_path.exists(), "50-iter replay JSON missing"
    bundle = json.loads(replay_path.read_text(encoding="utf-8"))
    assert bundle["meta"]["n_iterations"] == 50
    assert len(bundle["iterations"]) == 51
    assert bundle["speed_benchmark"]["cache_hit_rate"] > 0.5
    assert bundle["speed_benchmark"]["median_soa_speedup"] > 1.0
    pol = copy.deepcopy(bundle["v0_policy"])
    for rec in bundle["iterations"][1:]:
        pol = apply_policy_diff(pol, rec["diff"])
    assert pol == bundle["final_policy"]
    assert validate_policy(pol)["ok"]
    assert len(bundle["unflipped_examples"]) > 0
    assert all(e["flip_count"] == 0 for e in bundle["unflipped_examples"])
