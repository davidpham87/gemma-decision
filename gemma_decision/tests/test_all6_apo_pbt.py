"""Hypothesis PBT for all-6 APO helpers: splits, OvR tree-CEL & metrics."""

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
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts._all6_apo_helpers import (
    GOEMOTIONS_ANGER_IDX,
    GOEMOTIONS_NEG7_INDICES,
    bench_ovr_cel_speed,
    carve_train_val,
    carve_train_val_test,
    clean_binary_metrics,
    compile_ovr_trees_cel,
    goemotions_targets,
    pack_sd,
    predict_ovr_trees_cel,
    tune_val_thresholds_clean,
    verify_binary_tree_cel_parity,
    verify_split_disjointness,
)
from scripts._mmsd2_tree_cel import (
    compile_sklearn_tree_cel,
    scores_matrix_to_dict,
)


@given(
    n=st.integers(min_value=60, max_value=180),
    n_cls=st.integers(min_value=2, max_value=5),
    val_frac=st.sampled_from([0.1, 0.15, 0.2]),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=12, deadline=None)
def test_stratified_carve_disjoint_and_balanced_pbt(
    n: int, n_cls: int, val_frac: float, seed: int,
) -> None:
    """carve_train_val & carve_train_val_test keep balance & 0 overlap."""
    rng = np.random.default_rng(seed)
    labels = np.array([i % n_cls for i in range(n)], dtype=np.int64)
    rng.shuffle(labels)
    sp = carve_train_val_test(
        labels, val_frac=val_frac, test_frac=0.15, seed=seed,
    )
    counts = verify_split_disjointness(sp)
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0
    for c in range(n_cls):
        r_tr = float(np.mean(labels[sp == 0] == c))
        r_te = float(np.mean(labels[sp == 2] == c))
        assert abs(r_tr - r_te) <= 0.15
    raw = np.where(np.arange(n) < int(0.8 * n), 0, 1).astype(np.int8)
    sp2 = carve_train_val(raw, labels, val_frac, seed, remap_test_from=1)
    assert verify_split_disjointness(sp2)["test"] == int(np.sum(raw == 1))


@given(
    n=st.integers(min_value=36, max_value=96),
    n_feats=st.integers(min_value=2, max_value=5),
    max_depth=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=10, deadline=None)
def test_binary_tree_cel_zero_diff_pbt(
    n: int, n_feats: int, max_depth: int, seed: int,
) -> None:
    """Binary single-tree -> CEL 0-diff parity across all 5 backends."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, n_feats)).astype(np.float32)
    y = ((X[:, 0] + X[:, 1]) > 1.0).astype(np.int64)
    y[0], y[-1] = 0, 1
    names = [f"f_{i}" for i in range(n_feats)]
    clf = DecisionTreeClassifier(
        max_depth=max_depth, random_state=seed,
    ).fit(X, y)
    with tempfile.TemporaryDirectory() as td:
        _, _, yc = verify_binary_tree_cel_parity(clf, X, names, cache_dir=td)
    assert np.array_equal(clf.predict(X), yc)


@given(
    n=st.integers(min_value=45, max_value=105),
    n_cls=st.integers(min_value=3, max_value=4),
    max_depth=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=10, deadline=None)
def test_ovr_multiclass_tree_cel_zero_diff_pbt(
    n: int, n_cls: int, max_depth: int, seed: int,
) -> None:
    """Multiclass OvR trees -> CEL 0-diff parity across all 5 backends."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 4)).astype(np.float32)
    y = np.floor(X[:, 0] * n_cls).clip(0, n_cls - 1).astype(np.int64)
    for c in range(n_cls):
        y[c] = c
    names = ["f_0", "f_1", "f_2", "f_3"]
    with tempfile.TemporaryDirectory() as td:
        ovr = compile_ovr_trees_cel(
            X, y, names, n_cls, max_depth=max_depth,
            min_samples_leaf=2, cache_dir=td,
        )
        yp_cel = predict_ovr_trees_cel(ovr, X, names)
    yp_sk = np.argmax(
        np.column_stack([clf.predict(X) for clf, _, _ in ovr]), axis=1,
    )
    assert np.array_equal(yp_sk, yp_cel)


def test_clean_hp_f1_none_and_goemotions_indices() -> None:
    """HP-F1 is None when unmet or hard tree, and GoEmotions indices match."""
    y = np.array([0, 0, 1, 0, 1, 0, 0, 0], dtype=np.int64)
    sc = np.array([0.5, 0.4, 0.45, 0.3, 0.2, 0.1, 0.6, 0.7], dtype=np.float32)
    th = tune_val_thresholds_clean(sc, y, target_p=0.95)
    assert th["val_hit_hp"] is False and th["hp_85"] is None
    m = clean_binary_metrics(y, (sc >= th["max_f1"]).astype(np.int64), sc)
    assert m["hp_f1"] is None
    l28 = np.zeros((3, 28), dtype=np.int8)
    l28[0, GOEMOTIONS_ANGER_IDX] = 1
    l28[1, GOEMOTIONS_NEG7_INDICES[-1]] = 1
    neg7, ang = goemotions_targets(l28)
    assert neg7.tolist() == [1, 1, 0] and ang.tolist() == [1, 0, 0]


def test_bench_ovr_cel_speed_unequal_features() -> None:
    """OvR bench_ovr_cel_speed handles unequal per-tree feature counts."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(80, 4)).astype(np.float32)
    names = ["f_0", "f_1", "f_2", "f_3"]
    y0 = (X[:, 0] > 0.5).astype(np.int64)
    y1 = ((X[:, 1] + X[:, 2] + X[:, 3]) > 1.5).astype(np.int64)
    c0 = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y0)
    c1 = DecisionTreeClassifier(max_depth=3, random_state=1).fit(X, y1)
    with tempfile.TemporaryDirectory() as td:
        cel0, op0 = compile_sklearn_tree_cel(c0, names, td)
        cel1, op1 = compile_sklearn_tree_cel(c1, names, td)
        assert len(cel1.feature_names) > len(cel0.feature_names)
        ovr = [(c0, cel0, op0), (c1, cel1, op1)]
        sd = scores_matrix_to_dict(X, names)
        for _, cel, op in ovr:
            _, mat = pack_sd(cel, X, names)
            assert (cel.eval_c(sd, op) == cel.eval_c_matrix(mat, op)).all()
        sp = bench_ovr_cel_speed(ovr, X, names, np.arange(80) >= 60)
        assert sp["stage2b_c_mat_all"]["m_docs_s"] > 0.0
