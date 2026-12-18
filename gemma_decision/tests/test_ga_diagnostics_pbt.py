"""Hypothesis PBT & contract tests for GA Continuation, LOO Counterfactuals, and 2x2 Node Diagnostics."""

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

from gemma_decision.policy import validate_policy
from scripts._ga_policy_engine import (
    TREE_DEPTHS,
    TREE_ETAS,
    TREE_MIN_LEAVES,
    crossover_genomes,
    mutate_genome,
    propose_generation_population,
    random_genome,
)
from scripts._node_diagnostics_and_loo import diagnose_one_node


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000), pop_size=st.integers(min_value=4, max_value=16))
def test_pbt_ga_genome_operators_and_deduplication(seed: int, pop_size: int) -> None:
    rng = np.random.default_rng(seed)
    cids = [f"edit_{i}" for i in range(12)]
    g1, g2 = random_genome(cids, rng), random_genome(cids, rng)
    child = mutate_genome(crossover_genomes(g1, g2, rng), cids, rng)
    assert len(child["edits"]) == len(set(child["edits"]))
    assert set(child["edits"]).issubset(set(cids))
    assert child["max_depth"] in TREE_DEPTHS
    assert child["min_leaf"] in TREE_MIN_LEAVES
    assert child["eta"] in TREE_ETAS
    pop = propose_generation_population([g1, g2], cids, pop_size, rng)
    assert 1 <= len(pop) <= pop_size
    assert all(len(g["edits"]) >= 1 for g in pop)


@settings(max_examples=30, deadline=None)
@given(n_te=st.integers(min_value=16, max_value=80), seed=st.integers(min_value=0, max_value=10_000))
def test_pbt_node_2x2_choice_confidence_partition(n_te: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_tr = 40
    sp = np.array([0] * n_tr + [2] * n_te, dtype=np.int64)
    col = rng.uniform(0.05, 0.95, size=n_tr + n_te).astype(np.float32)
    y = rng.integers(0, 2, size=n_tr + n_te)
    p_te = rng.uniform(0.01, 0.99, size=n_te).astype(np.float32)
    pred_te = (p_te >= 0.5).astype(np.int64)
    l28 = np.zeros((n_tr + n_te, 2), dtype=np.int8)
    l28[:, 0] = y
    ctx = {"sp": sp, "y": y, "l28": l28, "texts_test": [f"msg {i}" for i in range(n_te)], "label_names": ["anger", "joy"]}
    node = {"kind": "positive_description", "dimension": "d", "question": "q?", "pos": ["yes"], "neg": ["no"]}
    diag = diagnose_one_node("q_test", node, col, p_te, pred_te, ctx)
    _assert_2x2_invariants(diag, n_te)


def _assert_2x2_invariants(diag: dict, n_te: int) -> None:
    qs = diag["quadrants"]
    keys = ("pos_high_conf", "pos_low_conf", "neg_high_conf", "neg_low_conf")
    assert set(qs.keys()) == set(keys)
    assert sum(qs[k]["count"] for k in keys) == n_te
    assert 99.0 <= sum(qs[k]["share_pct"] for k in keys) <= 101.0
    if qs["pos_high_conf"]["count"] > 0 and qs["pos_low_conf"]["count"] > 0:
        assert qs["pos_high_conf"]["mean_conf"] >= qs["pos_low_conf"]["mean_conf"] - 1e-4
        assert qs["pos_high_conf"]["mean_score"] >= diag["midpoint"] - 1e-4
    if qs["neg_high_conf"]["count"] > 0 and qs["neg_low_conf"]["count"] > 0:
        assert qs["neg_high_conf"]["mean_conf"] >= qs["neg_low_conf"]["mean_conf"] - 1e-4
        assert qs["neg_high_conf"]["mean_score"] <= diag["midpoint"] + 1e-4


def test_exported_ga_continuation_bundle_contract() -> None:
    path = _ROOT / "results/goemotions_ga_continuation.json"
    if not path.exists():
        return
    b = json.loads(path.read_text(encoding="utf-8"))
    assert b["meta"]["start_version"] == 50
    assert b["meta"]["total_genomes_evaluated"] >= 100
    assert validate_policy(b["final_policy"])["ok"]
    assert len(b["loo_audit_at_25_flips"]["nodes"]) >= 10
    assert len(b["node_diagnostics"]) == len(b["final_policy"]["decisions"]["features"])
    for nd in b["node_diagnostics"]:
        assert set(nd["quadrants"].keys()) == {"pos_high_conf", "pos_low_conf", "neg_high_conf", "neg_low_conf"}
        assert sum(q["count"] for q in nd["quadrants"].values()) == 5427
