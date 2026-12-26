"""Hypothesis PBT for unified 10-dataset specs, verified obs, and dual XGBoost."""

from __future__ import annotations

from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_all10_data import ALL10_DATASETS
from scripts._apo_all10_specs import (
    ALL10_META,
    any_irrel_anchors,
    get_any_prompt_bank,
    load_any_prompt_lookup,
)
from scripts._apo_v2_engine import check_positive_choice_lint
from scripts._apo_xgb_bench import run_dual_xgb_benchmarks


def test_all10_prompt_banks_lint_clean_and_embedded() -> None:
    for ds_id in ALL10_DATASETS:
        assert ds_id in ALL10_META
        bank = get_any_prompt_bank(ds_id)
        lookup = load_any_prompt_lookup(ds_id, "in_domain")
        anchors = any_irrel_anchors(ds_id, "in_domain")
        assert len(bank) >= 8, f"{ds_id} prompt bank too small: {len(bank)}"
        assert all(a in lookup for a in anchors), f"{ds_id} missing irrel anchor"
        for sp in bank:
            assert sp["pos"][0] in lookup and sp["neg"][0] in lookup
            assert check_positive_choice_lint(sp["pos"][0])["ok"]
            assert check_positive_choice_lint(sp["neg"][0])["ok"]


@settings(max_examples=8, deadline=None)
@given(seed=st.integers(min_value=1, max_value=500))
def test_dual_xgb_benchmark_bounds_and_shapes(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, d = 120, 16
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int64)
    ds = {"modalities": {"txt": X}, "y": y, "tr": np.arange(0, 70), "va": np.arange(70, 95), "te": np.arange(95, 120)}
    pol = {
        "judgments": {"h_txt": {"kind": "contrastive_head", "modality": "txt"}, "pd_1": {"kind": "positive_description", "modality": "txt"}},
        "decisions": {"features": ["h_txt", "pd_1"]},
    }
    cols = {"h_txt": 1.0 / (1.0 + np.exp(-X[:, 0])), "pd_1": 1.0 / (1.0 + np.exp(-X[:, 1]))}
    res = run_dual_xgb_benchmarks(pol, cols, {"pd_1": np.full(n, 0.8, dtype=np.float32)}, ds)
    for key, exp_f in (("xgb_embeddings", d), ("xgb_questions", 2), ("xgb_prompt_only", 2)):
        blk = res[key]
        assert blk["n_features"] == exp_f
        assert 0.0 <= blk["test"]["roc_auc"] <= 1.0 and 0.0 <= blk["test"]["f1"] <= 1.0
