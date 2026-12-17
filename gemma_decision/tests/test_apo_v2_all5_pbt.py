"""Hypothesis PBT for 5-dataset (6-task) Positive-Choice-Only APO v2."""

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

from scripts._all6_apo_helpers import (
    compile_ovr_trees_cel,
    predict_ovr_trees_cel,
    verify_binary_tree_cel_parity,
)
from scripts._apo_v2_all5_specs import R0_TRACK_A, R0_TRACK_B
from scripts._apo_v2_engine import (
    check_choice_spec_lint,
    compute_flip_matrix,
    fit_eval_tree_cel_tnr,
    word_5grams,
)


def _make_mc_data(
    n: int, n_cls: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (np.arange(n) % n_cls).astype(np.int64)
    X += y[:, None] * 0.6
    sp = np.array(
        [0] * (n // 2) + [1] * (n // 4) + [2] * (n - n // 2 - n // 4),
        dtype=np.int64,
    )
    return X, y, sp


def test_all5_r0_specs_zero_negation_lint() -> None:
    """Verify every R0 and frozen R10 choice passes zero-negation lint."""
    import json

    for ds, specs in R0_TRACK_A.items():
        for sp in specs:
            assert check_choice_spec_lint(sp)["ok"], f"{ds}/{sp['name']}"
    for tid, sp in R0_TRACK_B.items():
        assert check_choice_spec_lint(sp)["ok"], tid
    res_p = ROOT / "results" / "benchmark_apo_v2_all5_10rounds.json"
    if res_p.exists():
        fr = json.loads(res_p.read_text("utf-8")).get("frozen_r10_specs", {})
        for ds, specs in fr.get("track_a", {}).items():
            for sp in specs:
                assert check_choice_spec_lint(sp)["ok"], f"R10 {ds}/{sp['name']}"
        for tid, sp in fr.get("track_b", {}).items():
            assert check_choice_spec_lint(sp)["ok"], f"R10 {tid}"


@given(
    n=st.integers(min_value=60, max_value=120),
    n_cls=st.sampled_from([3, 4]),
    d=st.integers(min_value=3, max_value=4),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=10, deadline=None)
def test_5backend_ovr_and_binary_cel_parity_pbt(
    n: int, n_cls: int, d: int, seed: int,
) -> None:
    """Verify 5-backend 0-diff C99 CEL parity for OvR & binary trees."""
    X, y, sp = _make_mc_data(n, n_cls, seed)
    names = ["f0", "f1", "f2", "f3"]
    with tempfile.TemporaryDirectory() as td:
        ovr = compile_ovr_trees_cel(
            X[sp == 0], y[sp == 0], names, n_cls, d, 3, cache_dir=td,
        )
        yp = predict_ovr_trees_cel(ovr, X, names, celpy_limit=30)
        assert yp.shape == (n,) and np.all((yp >= 0) & (yp < n_cls))
        yb = (y == 0).astype(np.int64)
        clf = DecisionTreeClassifier(
            max_depth=d, min_samples_leaf=3, random_state=seed,
        ).fit(X[sp == 0], yb[sp == 0])
        _, _, yc = verify_binary_tree_cel_parity(clf, X, names, td, 30)
        assert np.array_equal(clf.predict(X).astype(np.int64), yc)


@given(seed=st.integers(min_value=0, max_value=150))
@settings(max_examples=10, deadline=None)
def test_zero_test_leakage_all5_pbt(seed: int) -> None:
    """Corrupting test split leaves val tree & hp_f1=None invariant."""
    X, y, sp = _make_mc_data(90, 2, seed)
    Xb, yb = X.copy(), y.copy()
    Xb[sp == 2], yb[sp == 2] = -88.0, 1 - yb[sp == 2]
    names = ["f0", "f1", "f2", "f3"]
    t1 = fit_eval_tree_cel_tnr(X, names, y, sp, depths=(3, 4))
    t2 = fit_eval_tree_cel_tnr(Xb, names, yb, sp, depths=(3, 4))
    assert t1["cel"].cel_expr == t2["cel"].cel_expr
    assert t1["metrics"]["val"]["hp_f1"] is None


@given(
    n=st.integers(min_value=24, max_value=100),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=20, deadline=None)
def test_flip_conservation_and_5gram_guard_pbt(n: int, seed: int) -> None:
    """Verify flip conservation & 5-gram overlap rejection."""
    rng = np.random.default_rng(seed)
    yt = np.ones(n, dtype=np.int64)
    pb = rng.integers(0, 2, size=n, dtype=np.int64)
    pa = rng.integers(0, 2, size=n, dtype=np.int64)
    fm = compute_flip_matrix(yt, pb, pa)
    assert fm["fn_flips"] - fm["regressions"] == fm["net_flips"]
    v5 = word_5grams("Calm technical discussion about reliable citations")
    sp = {
        "pos_choices": ["Calm technical discussion about reliable citations"],
        "neg_choices": ["Angry hostile personal attack"],
    }
    assert not check_choice_spec_lint(sp, v5)["ok"]
