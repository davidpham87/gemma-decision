"""Hypothesis PBT & contract tests for v1000->v3000 evolution with rotating validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import validate_policy
from scripts.apo_ga_3000iter import make_rotating_val_masks


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=20, max_value=300), k=st.integers(min_value=2, max_value=6), seed=st.integers(min_value=0, max_value=10_000))
def test_pbt_rotating_val_masks_cover_every_element_equally(n: int, k: int, seed: int) -> None:
    masks = make_rotating_val_masks(n, n_folds=k, seed=seed)
    assert len(masks) == k
    counts = sum(m.astype(int) for m in masks)
    assert all(int(c) == k - 1 for c in counts)


def test_exported_3000iter_contract() -> None:
    path = _ROOT / "results/goemotions_3000iter_evolution.json"
    if not path.exists():
        return
    b = json.loads(path.read_text(encoding="utf-8"))
    assert b["meta"]["start_version"] == 1000
    assert b["meta"]["final_version"] == 3000
    assert b["meta"]["n_generations"] == 2000
    assert b["meta"]["total_genomes_evaluated"] == 8000
    assert b["meta"]["checkpoint_versions"] == [1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000]
    assert validate_policy(b["final_policy"])["ok"]
    assert b["final_v3000_xgb_exact_metrics"]["roc_auc"] > 0.90
