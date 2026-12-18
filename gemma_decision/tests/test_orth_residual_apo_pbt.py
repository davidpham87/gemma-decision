"""Hypothesis PBT tests for orthogonal residualization and stability APO."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._orth_residual_apo import (
    compute_stability_metrics,
    fit_stability_residual_step,
    gram_schmidt_residualize,
    orthonormal_basis,
    sample_orthogonality_and_res_corr,
)


@settings(max_examples=40)
@given(
    d=st.integers(min_value=6, max_value=24),
    k=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_gram_schmidt_exact_orthogonality(d: int, k: int, seed: int) -> None:
    """Projected vector v_perp is orthogonal to every basis row and unit-norm."""
    rng = np.random.default_rng(seed)
    vecs = [rng.normal(size=d).astype(np.float32) for _ in range(k)]
    basis = orthonormal_basis(vecs)
    v = rng.normal(size=d).astype(np.float32)
    v_perp, ratio = gram_schmidt_residualize(v, basis)
    assert 0.0 <= ratio <= 1.0 + 1e-5
    if ratio > 1e-4:
        assert abs(float(np.linalg.norm(v_perp)) - 1.0) < 1e-4
        dots = basis @ v_perp
        assert float(np.max(np.abs(dots))) < 1e-4


@settings(max_examples=30)
@given(
    n=st.integers(min_value=20, max_value=80),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sample_orthogonality_zero_for_collinear_feature(n: int, seed: int) -> None:
    """A collinear linear combination of active columns yields ~0 orthogonality."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n).astype(np.float32)
    b = rng.normal(size=n).astype(np.float32)
    res = rng.normal(size=n).astype(np.float32)
    collinear = (0.7 * a - 0.3 * b + 1.5).astype(np.float32)
    orth_col, _ = sample_orthogonality_and_res_corr(collinear, [a, b], res)
    assert orth_col < 1e-3
    orth_ind, corr_ind = sample_orthogonality_and_res_corr(res, [a, b], res)
    assert 0.0 <= orth_ind <= 1.0 + 1e-5
    assert 0.0 <= corr_ind <= 1.0 + 1e-5


@settings(max_examples=25)
@given(
    n=st.integers(min_value=60, max_value=160),
    eta=st.floats(min_value=0.05, max_value=0.35),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_stability_residual_step_bounds_and_descent(n: int, eta: float, seed: int) -> None:
    """Newton-damped residual tree keeps probs in (0, 1) and reduces train log-loss."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, 3)).astype(np.float32)
    y = (F[:, 0] + 0.5 * F[:, 1] > 0.0).astype(np.int64)
    p_prev = np.full(n, 0.5, dtype=np.float32)
    tr = np.ones(n, dtype=bool)
    step = fit_stability_residual_step(F, y, p_prev, F, tr, max_depth=2, min_leaf=10, eta=eta)
    p_new = step["p_new"]
    assert np.all(p_new > 0.0) and np.all(p_new < 1.0)
    ll_prev = float(-np.mean(y * np.log(p_prev) + (1 - y) * np.log(1 - p_prev)))
    ll_new = float(-np.mean(y * np.log(p_new) + (1 - y) * np.log(1 - p_new)))
    assert ll_new <= ll_prev + 1e-5


@settings(max_examples=40)
@given(
    n=st.integers(min_value=10, max_value=100),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_stability_metrics_conservation_law(n: int, seed: int) -> None:
    """preserved + regressions == prev_correct and preservation rate in [0, 1]."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    p0 = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    p1 = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    st_m = compute_stability_metrics(y, (p0 >= 0.5).astype(int), (p1 >= 0.5).astype(int), p0, p1)
    assert st_m["preserved"] + st_m["regressions"] == st_m["prev_correct"]
    assert 0.0 <= st_m["correct_preserved_rate"] <= 1.0
    assert st_m["correct_prob_drift"] >= 0.0


def test_orth_overfit_50iter_artifact_contract() -> None:
    """Verify 3-regime orthogonal overfit comparison JSON & stability dominance."""
    import json

    p = _ROOT / "results/goemotions_orth_overfit_50iter.json"
    assert p.exists(), "goemotions_orth_overfit_50iter.json missing"
    d = json.loads(p.read_text(encoding="utf-8"))
    for k in ("train_overfit_orth_stable", "val_gated_orth_stable", "train_overfit_unconstrained"):
        assert k in d and len(d[k]["iterations"]) == 51
        assert d[k]["soa_cache_hit_rate"] > 0.5
    orth_tr = d["train_overfit_orth_stable"]
    uncon = d["train_overfit_unconstrained"]
    assert orth_tr["min_test_preserved_rate"] > uncon["min_test_preserved_rate"]
    assert orth_tr["final_test"]["log_loss"] < uncon["final_test"]["log_loss"]
