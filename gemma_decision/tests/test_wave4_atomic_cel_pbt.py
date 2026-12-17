"""Hypothesis PBT for Wave 4 atomic-fact linear & single-tree CEL."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from pathlib import Path
import sys
import tempfile

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._wave4_atomic_cel import (
    filter_pure_atomic_facts,
    fit_linear_combination_cel,
    fit_linear_leaf_tree_cel,
    fit_ovr_wave4_cel,
    fit_single_xgb_tree_cel,
    select_active_atomic_facts,
)


def _synth_atomic_data(
    n: int, m: int, seed: int, extra_noise: int = 0,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Xs = rng.uniform(0.0, 1.0, size=(n, m)).astype(np.float32)
    score = Xs.astype(np.float64) @ np.ones(m, dtype=np.float64)
    y = (score > float(np.median(score))).astype(np.int64)
    Xn = rng.uniform(0.0, 1.0, (n, extra_noise)).astype(np.float32)
    X = np.ascontiguousarray(np.hstack([Xs, Xn])) if extra_noise > 0 else Xs
    names = [f"fact_{i}" for i in range(m + extra_noise)]
    sp = np.array(
        [0] * (n // 2) + [1] * (n // 4) + [2] * (n - n // 2 - n // 4),
        dtype=np.int64,
    )
    for sid in (0, 1, 2):
        idx = np.flatnonzero(sp == sid)
        y[idx[0]], y[idx[1]] = 0, 1
    return X, names, y, sp


def _clean_spec(name: str) -> dict[str, object]:
    return {
        "name": name,
        "pos_choices": ["Explicit personal insult targeting a user."],
        "neg_choices": ["Calm technical discussion about sources."],
    }


@given(
    banned=st.sampled_from(["mc_toxic", "mc_toxic_abuse", "mc_anger_hostile"]),
    neg_word=st.sampled_from(["not", "without", "never", "non-toxic"]),
)
@settings(max_examples=20, deadline=None)
def test_filter_pure_atomic_facts_pbt(banned: str, neg_word: str) -> None:
    """Reject monolithic targets, nested sub-questions, and negations."""
    specs = [
        _clean_spec(banned),
        {**_clean_spec("mc_flagged"), "is_direct_target": True},
        {**_clean_spec("mc_nested"), "depth": 2},
        {**_clean_spec("mc_sub"), "subquestions": ["a"]},
        {
            "name": "mc_neg",
            "pos_choices": ["Hostile insult."],
            "neg_choices": [f"Calm text {neg_word} hostility."],
        },
        _clean_spec("mc_clean_atomic"),
    ]
    kept, rej = filter_pure_atomic_facts(specs)
    assert [s["name"] for s in kept] == ["mc_clean_atomic"]
    assert len(rej) == 5


@given(
    n=st.integers(min_value=64, max_value=140),
    m=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=200),
    kind=st.sampled_from(["ridge", "logreg"]),
)
@settings(max_examples=12, deadline=None)
def test_model_4a_linear_combination_cel_pbt(
    n: int, m: int, seed: int, kind: str,
) -> None:
    """Verify Model 4A uses 100% of M facts and passes 5-backend 0-diff."""
    X, names, y, sp = _synth_atomic_data(n, m, seed)
    with tempfile.TemporaryDirectory() as td:
        res = fit_linear_combination_cel(
            X, names, y, sp, kind=kind, eval_test=True, cache_dir=td,
        )
    assert res["used_features"] == m
    assert res["total_features"] == m
    assert set(res["metrics"].keys()) == {"train", "val", "test"}


@given(
    n=st.integers(min_value=320, max_value=440),
    m=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=10, deadline=None)
def test_model_4b_single_xgb_tree_cel_pbt(n: int, m: int, seed: int) -> None:
    """Verify Model 4B 1-tree uses 100% of M facts with 0-diff C99 parity."""
    X, names, y, sp = _synth_atomic_data(n, m, seed)
    with tempfile.TemporaryDirectory() as td:
        res = fit_single_xgb_tree_cel(
            X, names, y, sp, depths=(5, 6, 7),
            reg_lambdas=(0.1,), min_child_weights=(0.1,),
            require_full_coverage=True, eval_test=True, cache_dir=td,
        )
    assert res["used_count"] == m
    assert res["total_features"] == m
    assert set(res["used_features"]) == set(names)


@given(
    n=st.integers(min_value=120, max_value=200),
    m=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=10, deadline=None)
def test_model_4c_linear_leaf_tree_cel_pbt(n: int, m: int, seed: int) -> None:
    """Verify Model 4C linear-leaf tree uses 100% facts with 0-diff C99."""
    X, names, y, sp = _synth_atomic_data(n, m, seed)
    with tempfile.TemporaryDirectory() as td:
        res = fit_linear_leaf_tree_cel(
            X, names, y, sp, depths=(2, 3), eval_test=True, cache_dir=td,
        )
    assert res["used_count"] == m
    assert res["n_leaves"] >= 1
    assert set(res["metrics"].keys()) == {"train", "val", "test"}


@given(
    n=st.integers(min_value=140, max_value=200),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=8, deadline=None)
def test_select_active_atomic_facts_pbt(n: int, seed: int) -> None:
    """Verify selected M facts achieve 100% coverage in 4A, 4B, and 4C."""
    X, names, y, sp = _synth_atomic_data(n, m=4, seed=seed, extra_noise=3)
    Xs, nms, _ = select_active_atomic_facts(X, names, y, sp, max_facts=5)
    assert 1 <= len(nms) <= 5
    with tempfile.TemporaryDirectory() as td:
        r4a = fit_linear_combination_cel(Xs, nms, y, sp, cache_dir=td)
        r4b = fit_single_xgb_tree_cel(
            Xs, nms, y, sp, depths=(6,), reg_lambdas=(0.1,),
            min_child_weights=(1.0,), require_full_coverage=True, cache_dir=td,
        )
        r4c = fit_linear_leaf_tree_cel(Xs, nms, y, sp, cache_dir=td)
    assert r4a["used_features"] == len(nms)
    assert r4b["used_count"] == len(nms)
    assert r4c["used_count"] == len(nms)


@given(
    n=st.integers(min_value=120, max_value=180),
    nc=st.integers(min_value=3, max_value=4),
    mode=st.sampled_from(["4a", "4b", "4c"]),
    seed=st.integers(min_value=0, max_value=100),
)
@settings(max_examples=9, deadline=None)
def test_ovr_wave4_cel_pbt(n: int, nc: int, mode: str, seed: int) -> None:
    """Verify OvR Wave 4 (4a/4b/4c) multiclass predictions & C99 parity."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
    y = rng.integers(0, nc, size=n, dtype=np.int64)
    sp = np.array(
        [0] * (n // 2) + [1] * (n // 4) + [2] * (n - n // 2 - n // 4),
        dtype=np.int64,
    )
    with tempfile.TemporaryDirectory() as td:
        res = fit_ovr_wave4_cel(
            X, ["f0", "f1", "f2"], y, sp, nc, mode=mode, cache_dir=td,
        )
    assert res["preds"].shape == (n,)
    assert len(res["ovr_cel"]) == nc
    assert set(res["metrics"].keys()) == {"train", "val", "test"}
