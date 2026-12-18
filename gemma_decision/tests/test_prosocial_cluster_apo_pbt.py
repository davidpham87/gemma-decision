"""Property-based & contract tests for Prosocial/Topic/Swear APO & 10-Iter FN/FP Clusters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from gemma_decision.policy import apply_policy_diff, validate_policy
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._error_cluster_snapshots import snapshot_fn_fp_clusters
from scripts._prosocial_topic_prompts import (
    TOPIC_PROTOTYPES,
    all_custom_prompt_texts,
    build_new_strategy_judgments,
    build_new_strategy_rubrics,
)


def test_all_25_custom_prompts_pass_zero_negation_lint() -> None:
    prompts = all_custom_prompt_texts()
    assert len(prompts) == 25
    for txt in prompts:
        res = check_positive_choice_lint(txt)
        assert res["ok"], f"Lint failure: {txt} -> {res}"


def test_strategy_judgments_and_rubrics_form_valid_dag() -> None:
    judgs = dict(build_new_strategy_judgments())
    rubs = dict(build_new_strategy_rubrics())
    for rid, rnode in rubs.items():
        for cid in rnode["children"]:
            assert cid in judgs, f"Rubric {rid} missing child {cid}"
    pol = {
        "policy_id": "test_dag", "version": 0, "parent_version": None,
        "judgments": {**judgs, **rubs},
        "decisions": {
            "features": list(judgs.keys()) + list(rubs.keys()),
            "tree": {"max_depth": 3, "min_samples_leaf": 10, "nodes": []},
            "modes": {"balanced": {"threshold": 0.3, "confidence_threshold": 0.2, "on_low_confidence": "abstain"}},
        },
    }
    assert validate_policy(pol)["ok"]


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=12, max_value=60),
    seed=st.integers(min_value=0, max_value=10_000),
    max_k=st.integers(min_value=1, max_value=4),
)
def test_pbt_snapshot_fn_fp_clusters_invariants(n: int, seed: int, max_k: int) -> None:
    rng = np.random.default_rng(seed)
    X = normalize_l2(rng.standard_normal((n, 16)).astype(np.float32))
    y = rng.integers(0, 2, size=n)
    probs = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    preds = (probs >= 0.5).astype(np.int64)
    l28 = np.zeros((n, 3), dtype=np.int8)
    l28[:, 0] = y
    texts = [f"sample discussion text number {i} topic word" for i in range(n)]
    topic_vecs = {f"t{k}": normalize_l2(rng.standard_normal((1, 16)).astype(np.float32))[0] for k in range(3)}
    snap = snapshot_fn_fp_clusters(10, "test", X, y, probs, preds, texts, l28, ["anger", "joy", "neutral"], topic_vecs, max_k=max_k)
    _assert_cluster_partition_invariants(snap, y, preds, set(topic_vecs.keys()))


def _assert_cluster_partition_invariants(
    snap: dict, y: np.ndarray, preds: np.ndarray, valid_topics: set[str],
) -> None:
    assert snap["n_fp"] == int(np.sum((y == 0) & (preds == 1)))
    assert snap["n_fn"] == int(np.sum((y == 1) & (preds == 0)))
    for key, expected_n in (("fp_clusters", snap["n_fp"]), ("fn_clusters", snap["n_fn"])):
        cs = snap[key]
        assert sum(c["size"] for c in cs) == expected_n
        if expected_n > 0:
            assert 99.0 <= sum(c["share_pct"] for c in cs) <= 101.0
        for c in cs:
            assert c["topic"] in valid_topics
            assert 0.0 <= c["mean_prob"] <= 1.0
            assert c["mean_log_loss"] >= 0.0
            assert "_centroid" not in c


def test_exported_prosocial_bundle_contract_and_diff_replay() -> None:
    path = _ROOT / "results/goemotions_prosocial_topic_50iter.json"
    if not path.exists():
        return
    bundle = json.loads(path.read_text(encoding="utf-8"))
    assert bundle["meta"]["n_iterations"] == 50
    assert bundle["meta"]["snapshot_iterations"] == [0, 10, 20, 30, 40, 50]
    assert len(bundle["error_cluster_snapshots"]) == 6
    assert validate_policy(bundle["final_policy"])["ok"]
    cur = bundle["v0_policy"]
    for rec in bundle["iterations"][1:]:
        cur = apply_policy_diff(cur, rec["diff"])
    assert cur == bundle["final_policy"]
    slices = bundle["semantic_audit_slices"]
    assert slices["swear_intensifier_audit"]["n_swear_test_docs"] > 0
    assert len(slices["prosocial_vs_antisocial_audit"]["societally_favored_outrage"]) > 0
