"""Hypothesis PBT and legacy consumer contract tests for evidential logic."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.evidential import (
    agg_rel_mean,
    agg_rel_noisy_or,
    evidential_to_simplex,
    from_mediapipe_choice,
    score_evidential_pos_desc_2d,
    simplex_to_evidential,
)
from gemma_decision.policy import (
    aggregate_evidential,
    aggregate_matrix,
    canonical_judgment_key,
    compile_policy_to_schema_specs,
    evaluate_policy_soa,
    validate_policy,
)

_UNIT_F = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
_POS_R = st.floats(min_value=1e-3, max_value=1.0, allow_nan=False)


@settings(max_examples=80)
@given(p=_UNIT_F, r=_POS_R)
def test_simplex_evidential_round_trip_bijection(p: float, r: float) -> None:
    """evidential_to_simplex <-> simplex_to_evidential is bijective for r > eps."""
    s = evidential_to_simplex(np.array([p], np.float32), np.array([r], np.float32))
    b, d, u = float(s["b"][0]), float(s["d"][0]), float(s["u"][0])
    assert 0.0 <= b <= 1.0 and 0.0 <= d <= 1.0 and 0.0 <= u <= 1.0
    assert abs((b + d + u) - 1.0) < 1e-5
    ev = simplex_to_evidential(s["b"], s["d"], s["u"])
    assert abs(float(ev["p"][0]) - p) < 1e-4
    assert abs(float(ev["r"][0]) - r) < 1e-5
    assert abs(float(ev["u"][0]) - (1.0 - r)) < 1e-5
    assert abs(float(ev["p_hat"][0]) - (b + 0.5 * u)) < 1e-5


def test_simplex_zero_relevance_defaults_to_prior() -> None:
    """When r <= eps (b=d=0, u=1), p falls back cleanly to 0.5 without NaN."""
    ev = simplex_to_evidential(
        np.array([0.0], np.float32),
        np.array([0.0], np.float32),
        np.array([1.0], np.float32),
    )
    assert float(ev["p"][0]) == 0.5
    assert float(ev["r"][0]) == 0.0
    assert float(ev["u"][0]) == 1.0
    assert float(ev["p_hat"][0]) == 0.5


@settings(max_examples=50)
@given(
    n=st.integers(min_value=1, max_value=16),
    c=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_rel_aggregators_reduce_to_legacy_when_r_is_one(
    n: int, c: int, seed: int,
) -> None:
    """When R=1, rel_mean == mean and rel_noisy_or == noisy_or."""
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0.0, 1.0, size=(n, c)).astype(np.float32)
    ones = np.ones_like(vals, dtype=np.float32)
    p_m, r_m = agg_rel_mean(vals, ones, {})
    p_or, r_or = agg_rel_noisy_or(vals, ones, {"alpha": 0.85})
    assert np.allclose(p_m, aggregate_matrix(vals, {"op": "mean"}), atol=1e-5)
    assert np.allclose(r_m, 1.0, atol=1e-6)
    legacy_or = aggregate_matrix(vals, {"op": "noisy_or", "params": {"alpha": 0.85}})
    assert np.allclose(p_or, legacy_or, atol=1e-5)
    assert np.allclose(r_or, 1.0, atol=1e-6)


@settings(max_examples=50)
@given(
    n=st.integers(min_value=2, max_value=12),
    c=st.integers(min_value=2, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_zero_relevance_column_has_zero_influence(
    n: int, c: int, seed: int,
) -> None:
    """When r_j == 0, mutating p_j has zero effect on p_agg or r_agg."""
    rng = np.random.default_rng(seed)
    vals_a = rng.uniform(0.0, 1.0, size=(n, c)).astype(np.float32)
    vals_b = vals_a.copy()
    vals_b[:, 0] = 1.0 - vals_a[:, 0]
    rels = rng.uniform(0.0, 1.0, size=(n, c)).astype(np.float32)
    rels[:, 0] = 0.0
    for fn in (agg_rel_mean, agg_rel_noisy_or):
        pa, ra = fn(vals_a, rels, {})
        pb, rb = fn(vals_b, rels, {})
        assert np.allclose(pa, pb, atol=1e-6)
        assert np.allclose(ra, rb, atol=1e-6)


@settings(max_examples=50)
@given(
    n=st.integers(min_value=2, max_value=12),
    c=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_rel_aggregators_monotonic_in_p_and_r(
    n: int, c: int, seed: int,
) -> None:
    """Both aggregators are monotonic in p_j; noisy_or & r_agg monotonic in r_j."""
    rng = np.random.default_rng(seed)
    p_lo = rng.uniform(0.0, 0.7, size=(n, c)).astype(np.float32)
    p_hi = np.clip(p_lo + 0.25, 0.0, 1.0).astype(np.float32)
    r_lo = rng.uniform(0.0, 0.7, size=(n, c)).astype(np.float32)
    r_hi = np.clip(r_lo + 0.25, 0.0, 1.0).astype(np.float32)
    for fn in (agg_rel_mean, agg_rel_noisy_or):
        p0, r0 = fn(p_lo, r_lo, {})
        p1, _ = fn(p_hi, r_lo, {})
        _, r1 = fn(p_lo, r_hi, {})
        assert np.all(p1 >= p0 - 1e-6)
        assert np.all(r1 >= r0 - 1e-6)
    p_or0, _ = agg_rel_noisy_or(p_lo, r_lo, {})
    p_or1, _ = agg_rel_noisy_or(p_lo, r_hi, {})
    assert np.all(p_or1 >= p_or0 - 1e-6)


@settings(max_examples=60)
@given(
    w_pos=st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
    w_neg=st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
    w_irr=st.floats(min_value=0.0, max_value=10.0, allow_nan=False),
)
def test_from_mediapipe_choice_3way_and_2way_parity(
    w_pos: float, w_neg: float, w_irr: float,
) -> None:
    """3-way ChoiceResult matches 2-way + confidence with identical u=1-r."""
    tot3 = w_pos + w_neg + w_irr
    probs3 = {"supported": w_pos, "contradicted": w_neg, "insufficient": w_irr}
    res3 = from_mediapipe_choice(probs3)
    assert abs((res3["b"] + res3["d"] + res3["u"]) - 1.0) < 1e-5
    assert abs((res3["r"] + res3["u"]) - 1.0) < 1e-5
    if tot3 > 1e-4 and (w_pos + w_neg) > 1e-4:
        conf = (w_pos + w_neg) / tot3
        res2 = from_mediapipe_choice(
            {"supported": w_pos, "contradicted": w_neg}, confidence=conf,
        )
        for k in ("p", "r", "u", "b", "d", "p_hat"):
            assert abs(res3[k] - res2[k]) < 1e-4


def test_from_mediapipe_choice_2way_default_vs_full_confidence() -> None:
    """2-way ChoiceResult with confidence=None matches confidence=1.0."""
    res_def = from_mediapipe_choice({"supported": 0.7, "contradicted": 0.3})
    res_c1 = from_mediapipe_choice(
        {"supported": 0.7, "contradicted": 0.3}, confidence=1.0,
    )
    assert all(abs(res_def[k] - res_c1[k]) < 1e-6 for k in res_def)
    assert abs(res_def["r"] - 1.0) < 1e-6 and abs(res_def["u"]) < 1e-6


_EVIDENTIAL_POLICY: dict = {
    "policy_id": "ev_test", "version": 0, "parent_version": None,
    "judgments": {
        "q_gate": {
            "kind": "positive_description", "dimension": "scope",
            "pos": ["p_in"], "neg": ["p_out"], "temperature": 0.1,
        },
        "q_ev": {
            "kind": "positive_description", "dimension": "claim",
            "pos": ["p_yes"], "neg": ["p_no"], "irrel": ["p_irr"],
            "relevance_node": "q_gate", "temperature": 0.1,
        },
        "rubric_ev": {
            "kind": "rubric", "dimension": "final",
            "children": ["q_gate", "q_ev"],
            "child_agg": {"op": "rel_mean", "params": {"prior": 0.5}},
        },
    },
    "decisions": {"features": ["rubric_ev"], "modes": {}},
}


def test_soa_evidential_relevance_memo_and_compiler() -> None:
    """evaluate_policy_soa tracks relevance/uncertainty & compiles irrel_k."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(8, 12)).astype(np.float32)
    prompts = {k: rng.normal(size=12).astype(np.float32)
               for k in ("p_in", "p_out", "p_yes", "p_no", "p_irr")}
    pol = copy.deepcopy(_EVIDENTIAL_POLICY)
    assert validate_policy(pol)["ok"]
    memo: dict[str, np.ndarray] = {}
    cold = evaluate_policy_soa(pol, X, prompts, {}, memo=memo, dataset_tag="ev")
    warm = evaluate_policy_soa(pol, X, prompts, {}, memo=memo, dataset_tag="ev")
    assert warm["hits"] == 3 and warm["misses"] == 0
    for nid in pol["judgments"]:
        assert np.allclose(cold["columns"][nid], warm["columns"][nid], atol=1e-6)
        assert np.allclose(cold["relevance"][nid], warm["relevance"][nid], atol=1e-6)
        assert np.allclose(cold["relevance"][nid] + cold["uncertainty"][nid], 1.0, atol=1e-5)
    specs = {s["name"]: s for s in compile_policy_to_schema_specs(pol, prompts, {})}
    assert specs["q_ev"]["class_names"] == ("pos_0", "neg_0", "irrel_0")
    assert specs["q_ev"]["W"].shape == (3, 12)


def _legacy_canonical_key(node_id: str, node: dict, child_keys: list, tag: str) -> str:
    payload = {
        "dataset": tag, "kind": node.get("kind"),
        "id": node_id if node.get("kind") == "contrastive_head" else None,
        "pos": list(node.get("pos", ())), "neg": list(node.get("neg", ())),
        "temperature": float(node.get("temperature", 0.05)),
        "pos_label": node.get("pos_label"), "neg_label": node.get("neg_label"),
        "chunk_agg": node.get("chunk_agg"), "child_agg": node.get("child_agg"),
        "child_keys": list(child_keys),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def test_legacy_consumer_contract_bit_exact() -> None:
    """Legacy policies produce bit-for-bit identical keys, scores, and r=1."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 10)).astype(np.float32)
    prompts = {"p_a": rng.normal(size=10).astype(np.float32),
               "p_b": rng.normal(size=10).astype(np.float32)}
    node = {"kind": "positive_description", "dimension": "d",
            "pos": ["p_a"], "neg": ["p_b"], "temperature": 0.05}
    pol = {"policy_id": "leg", "judgments": {"q": node}, "decisions": {"modes": {}}}
    assert canonical_judgment_key("q", node, [], "d") == _legacy_canonical_key("q", node, [], "d")
    res = evaluate_policy_soa(pol, X, prompts, {}, dataset_tag="d")
    assert {"columns", "keys", "hits", "misses", "eval_ms"}.issubset(res.keys())
    p_ev, r_ev = score_evidential_pos_desc_2d(X, node, prompts)
    assert np.array_equal(res["columns"]["q"], p_ev)
    assert np.all(res["relevance"]["q"] == 1.0)
    assert np.all(res["uncertainty"]["q"] == 0.0)
    p_ag, r_ag = aggregate_evidential(
        np.column_stack([p_ev, p_ev]), np.ones((6, 2), np.float32), {"op": "max"},
    )
    assert np.allclose(p_ag, p_ev, atol=1e-6) and np.all(r_ag == 1.0)
