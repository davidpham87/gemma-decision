"""Hypothesis PBT & contract tests for 1,000-iteration GA + Orthogonal evolution."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import validate_policy
from scripts.apo_ga_1000iter import tune_smooth_f1_fast
from scripts.apo_ga_200iter import tune_smooth_f1_threshold


@settings(max_examples=30, deadline=None)
@given(n=st.integers(min_value=20, max_value=200), seed=st.integers(min_value=0, max_value=10_000))
def test_pbt_vectorized_threshold_matches_reference(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    p = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    tau_ref = tune_smooth_f1_threshold(y, p)
    tau_fast = tune_smooth_f1_fast(y, p)
    assert abs(tau_ref - tau_fast) < 1e-6


def test_exported_1000iter_contract() -> None:
    path = _ROOT / "results/goemotions_1000iter_evolution.json"
    if not path.exists():
        return
    b = json.loads(path.read_text(encoding="utf-8"))
    assert b["meta"]["start_version"] == 50
    assert b["meta"]["final_version"] == 1000
    assert b["meta"]["n_generations"] == 950
    assert b["meta"]["total_genomes_evaluated"] >= 5000
    assert b["meta"]["snapshot_versions"] == [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    assert validate_policy(b["final_policy"])["ok"]
    assert len(b["generations"]) == 950
    assert b["final_v1000_residual_metrics"]["test"]["roc_auc"] > 0.90
    assert b["final_v1000_xgb_exact_metrics"]["test"]["roc_auc"] > 0.90
