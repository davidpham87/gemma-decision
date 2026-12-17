"""Hypothesis PBT for Track B prompt-to-head alignment & zero-leakage."""

from __future__ import annotations

from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import normalize_l2
from scripts._head_align_helpers import (
    build_contrast_ex_head,
    check_abstract_and_5gram,
    eval_direction_scores,
    fit_eval_aligned_tree_cel,
    fit_unit_head,
    prompt_direction,
    residual_decomposition,
)


@given(
    dim=st.integers(min_value=8, max_value=64),
    seed=st.integers(min_value=0, max_value=1000),
)
@settings(max_examples=25, deadline=None)
def test_residual_orthogonalization_and_cosine_bounds_pbt(
    dim: int, seed: int,
) -> None:
    """Verify cos in [-1, 1], dot(w_prompt, r) == 0, and unit norms."""
    rng = np.random.default_rng(seed)
    vp = normalize_l2(rng.normal(size=(1, dim)).astype(np.float32))[0]
    vn = normalize_l2(rng.normal(size=(1, dim)).astype(np.float32))[0]
    wf = normalize_l2(rng.normal(size=(1, dim)).astype(np.float32))[0]
    wp = prompt_direction(vp, vn)
    assert abs(float(np.linalg.norm(wp)) - 1.0) < 1e-5
    cos_v, r = residual_decomposition(wp, wf)
    assert -1.0 <= cos_v <= 1.0
    assert abs(float(np.dot(wp, r))) < 1e-5
    rn = float(np.linalg.norm(r))
    assert rn < 1e-6 or abs(rn - 1.0) < 1e-5


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=12, deadline=None)
def test_contrast_ex_norm_and_zero_test_leakage_pbt(seed: int) -> None:
    """Corrupting test split leaves w_fit, w_contrast_ex, val identical."""
    rng = np.random.default_rng(seed)
    splits = np.array([0] * 48 + [1] * 24 + [2] * 24, dtype=np.int64)
    X = normalize_l2(rng.normal(size=(96, 12)).astype(np.float32))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int64)
    y[0], y[1], y[48], y[49] = 0, 1, 0, 1
    tr = splits == 0
    wf = fit_unit_head(X[tr], y[tr])
    wc = build_contrast_ex_head(X[tr], y[tr], wf, top_k=8)
    assert abs(float(np.linalg.norm(wf)) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(wc)) - 1.0) < 1e-5
    X_bad, y_bad = X.copy(), y.copy()
    X_bad[splits == 2] = -X_bad[splits == 2]
    y_bad[splits == 2] = 1 - y_bad[splits == 2]
    e1 = eval_direction_scores(X, y, splits, wc, eval_test=False)
    e2 = eval_direction_scores(X_bad, y_bad, splits, wc, eval_test=False)
    assert e1["thresholds"] == e2["thresholds"]
    assert e1["metrics"]["val"] == e2["metrics"]["val"]


@given(seed=st.integers(min_value=0, max_value=100))
@settings(max_examples=10, deadline=None)
def test_aligned_tree_cel_zero_leakage_pbt(seed: int) -> None:
    """Aligned Tree-CEL is invariant to test split & sets hp_f1=None."""
    rng = np.random.default_rng(seed)
    splits = np.array([0] * 50 + [1] * 25 + [2] * 25, dtype=np.int64)
    X = rng.uniform(0.0, 1.0, size=(100, 3)).astype(np.float32)
    y = (X[:, 0] + 0.3 * X[:, 1] > 0.65).astype(np.int64)
    y[0], y[1], y[50], y[51] = 0, 1, 0, 1
    X_bad, y_bad = X.copy(), y.copy()
    X_bad[splits == 2] = 9.0
    y_bad[splits == 2] = 1 - y_bad[splits == 2]
    names = ["p0", "p1", "p2"]
    t1 = fit_eval_aligned_tree_cel(X, names, y, splits, depths=(2, 3))
    t2 = fit_eval_aligned_tree_cel(X_bad, names, y_bad, splits, depths=(2, 3))
    assert t1["best_depth"] == t2["best_depth"]
    assert t1["cel_expr"] == t2["cel_expr"]
    assert t1["metrics"]["val"]["hp_f1"] is None


def test_abstract_and_5gram_guardrail() -> None:
    """5-gram overlap and lint violations are caught cleanly."""
    vals = ["This is a completely harmless everyday remark about weather."]
    ok = check_abstract_and_5gram(
        ["Direct personal insult or profanity."], vals,
    )
    assert ok["ok"]
    bad = check_abstract_and_5gram(
        ["completely harmless everyday remark about"], vals,
    )
    assert not bad["ok"] and len(bad["five_gram_overlaps"]) == 1
