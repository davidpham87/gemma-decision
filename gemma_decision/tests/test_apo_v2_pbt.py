"""Hypothesis PBT for Positive-Choice-Only APO v2 engine."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from pathlib import Path
import sys
import tempfile

from hypothesis import given, settings, strategies as st
import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision import normalize_l2
from scripts._all6_apo_helpers import verify_binary_tree_cel_parity
from scripts._apo_v2_engine import (
    check_positive_choice_lint,
    compute_flip_matrix,
    compute_neg_recall,
    fit_eval_linear_apo_tnr,
    fit_eval_tree_cel_tnr,
    fit_unit_head,
    margin_direction,
    residual_decomposition,
    score_multichoice,
    track_b_step_eval,
)

NEG_WORDS = (
    "no", "not", "never", "without", "non", "none", "neither", "nor",
    "lack", "lacking", "lacks", "absent", "absence", "devoid", "avoid",
    "avoiding", "cannot", "can't", "isn't", "aren't", "doesn't", "don't",
    "didn't", "won't", "wouldn't", "shouldn't", "couldn't", "free of",
    "non-toxic", "non-angry",
)


def _make_splits(
    n: int, seed: int, d: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = ((X[:, 0] + 0.4 * X[:, 1]) > 0.2).astype(np.int64)
    sp = np.array(
        [0] * (n // 2) + [1] * (n // 4) + [2] * (n - n // 2 - n // 4),
        dtype=np.int64,
    )
    for sid in (0, 1, 2):
        idx = np.flatnonzero(sp == sid)
        y[idx[0]], y[idx[1]] = 0, 1
    return X, y, sp


@given(neg=st.sampled_from(NEG_WORDS), upper=st.booleans())
@settings(max_examples=40, deadline=None)
def test_positive_choice_lint_rejects_negations_pbt(
    neg: str, upper: bool,
) -> None:
    """Reject every negation word and non- prefix regardless of case."""
    w = neg.upper() if upper else neg
    res = check_positive_choice_lint(f"Calm discussion with {w} hostility.")
    assert not res["ok"]
    assert len(res["neg_violations"]) >= 1


@given(
    adj=st.sampled_from(["calm", "polite", "friendly", "neutral", "factual"]),
    noun=st.sampled_from(["discussion", "citation", "banter", "reply"]),
)
@settings(max_examples=20, deadline=None)
def test_positive_choice_lint_accepts_clean_pbt(adj: str, noun: str) -> None:
    """Accept clean affirmative descriptions without negation or URLs."""
    res = check_positive_choice_lint(f"A {adj} {noun} about a technical topic.")
    assert res["ok"]


@given(
    n=st.integers(min_value=24, max_value=140),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=25, deadline=None)
def test_neg_recall_and_flip_conservation_pbt(n: int, seed: int) -> None:
    """Verify TNR in [0,1] and fp_flips + fn_flips - reg == delta_correct."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    pb = rng.integers(0, 2, size=n, dtype=np.int64)
    pa = rng.integers(0, 2, size=n, dtype=np.int64)
    tnr = compute_neg_recall(yt, pb)
    assert 0.0 <= tnr <= 1.0
    fm = compute_flip_matrix(yt, pb, pa)
    lhs = fm["fp_flips"] + fm["fn_flips"] - fm["regressions"]
    assert lhs == fm["delta_correct"] == fm["net_flips"]


@given(
    n=st.integers(min_value=20, max_value=60),
    k_pos=st.integers(min_value=1, max_value=3),
    k_neg=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=300),
)
@settings(max_examples=20, deadline=None)
def test_multichoice_softmax_and_orthogonal_residual_pbt(
    n: int, k_pos: int, k_neg: int, seed: int,
) -> None:
    """Verify softmax bounds, permutation invariance, & r _|_ w_margin."""
    rng = np.random.default_rng(seed)
    X = normalize_l2(rng.normal(size=(n, 16)).astype(np.float32))
    wp = normalize_l2(rng.normal(size=(k_pos, 16)).astype(np.float32))
    wn = normalize_l2(rng.normal(size=(k_neg, 16)).astype(np.float32))
    p1 = score_multichoice(X, wp, wn, temp=0.05)
    p2 = score_multichoice(X, wp[::-1], wn[::-1], temp=0.05)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    assert np.allclose(p1, p2, atol=1e-5)
    wm = margin_direction(wp, wn)
    wf = normalize_l2(rng.normal(size=(1, 16)).astype(np.float32))[0]
    _, r = residual_decomposition(wm, wf)
    assert abs(float(np.dot(wm, r))) < 1e-5


@given(
    n=st.integers(min_value=40, max_value=100),
    d=st.integers(min_value=3, max_value=5),
    cw=st.sampled_from([None, "balanced"]),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=12, deadline=None)
def test_5backend_tree_cel_parity_pbt(
    n: int, d: int, cw: str | None, seed: int,
) -> None:
    """Verify 5-backend 0-diff parity for single-tree C99 CEL."""
    X, y, _ = _make_splits(n, seed, d=4)
    clf = DecisionTreeClassifier(
        max_depth=d, min_samples_leaf=5, class_weight=cw, random_state=seed,
    ).fit(X, y)
    with tempfile.TemporaryDirectory() as td:
        cel, op_p, y_c = verify_binary_tree_cel_parity(
            clf, X, ["f0", "f1", "f2", "f3"], cache_dir=td,
        )
    assert np.array_equal(clf.predict(X).astype(np.int64), y_c)
    assert len(cel.cel_expr) > 0 and isinstance(op_p, dict)


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_zero_test_leakage_track_a_pbt(seed: int) -> None:
    """Corrupting test split leaves Linear & Tree val selections intact."""
    X, y, sp = _make_splits(80, seed, d=4)
    Xb, yb = X.copy(), y.copy()
    Xb[sp == 2], yb[sp == 2] = -99.0, 1 - yb[sp == 2]
    names = ["f0", "f1", "f2", "f3"]
    t1 = fit_eval_tree_cel_tnr(X, names, y, sp, depths=(3, 4))
    t2 = fit_eval_tree_cel_tnr(Xb, names, yb, sp, depths=(3, 4))
    assert t1["cel"].cel_expr == t2["cel"].cel_expr
    assert t1["metrics"]["val"]["hp_f1"] is None
    l1 = fit_eval_linear_apo_tnr(X, y, sp, reg_cs=(0.5, 1.0))
    l2 = fit_eval_linear_apo_tnr(Xb, yb, sp, reg_cs=(0.5, 1.0))
    assert l1["thresholds"]["max_f1"] == l2["thresholds"]["max_f1"]


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_zero_test_leakage_track_b_pbt(seed: int) -> None:
    """Corrupting test split leaves Track B head & cos(w, w_fit) intact."""
    X, y, sp = _make_splits(80, seed, d=4)
    Xb, yb = X.copy(), y.copy()
    Xb[sp == 2], yb[sp == 2] = -99.0, 1 - yb[sp == 2]
    wf1 = fit_unit_head(X[sp == 0], y[sp == 0])
    wf2 = fit_unit_head(Xb[sp == 0], yb[sp == 0])
    assert np.allclose(wf1, wf2)
    b1 = track_b_step_eval(X, y, sp, wf1, X[:2], X[2:4])
    b2 = track_b_step_eval(Xb, yb, sp, wf2, X[:2], X[2:4])
    assert b1["cos_fit"] == b2["cos_fit"]
