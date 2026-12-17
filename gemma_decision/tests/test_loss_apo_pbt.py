"""Hypothesis PBT for loss-guided APO: flips, zero-leakage, 5-backend CEL."""

from __future__ import annotations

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

from scripts._loss_apo_engine import (
    check_abstraction_lint,
    cluster_error_embeddings,
    compute_flip_matrix,
    error_slice_auc,
    extract_error_slices,
    fit_eval_linear_apo,
    fit_eval_tree_cel,
    greedy_select_candidates,
    verify_tree_5backend_parity,
)


@given(
    n=st.integers(min_value=1, max_value=120),
    seed=st.integers(min_value=0, max_value=1000),
)
@settings(max_examples=25, deadline=None)
def test_flip_accounting_conservation_pbt(n: int, seed: int) -> None:
    """Conservation: fp_flips + fn_flips - regressions == delta_correct."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    pb = rng.integers(0, 2, size=n, dtype=np.int64)
    pa = rng.integers(0, 2, size=n, dtype=np.int64)
    fm = compute_flip_matrix(yt, pb, pa)
    lhs = fm["fp_flips"] + fm["fn_flips"] - fm["regressions"]
    assert lhs == fm["delta_correct"]
    assert fm["regressions"] == fm["tp_regressions"] + fm["tn_regressions"]
    assert fm["fp_flips"] >= 0 and fm["fn_flips"] >= 0


def _make_split_dataset(
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    splits = np.array([0] * 40 + [1] * 20 + [2] * 20, dtype=np.int64)
    X = rng.normal(size=(80, 4)).astype(np.float32)
    y = ((X[:, 0] + 0.4 * X[:, 1]) > 0.0).astype(np.int64)
    y[0], y[1], y[40], y[41] = 0, 1, 0, 1
    cands = rng.normal(size=(80, 3)).astype(np.float32)
    return X, cands, y, splits


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_zero_leakage_split_isolation_pbt(seed: int) -> None:
    """Corrupting test split (splits==2) leaves discovery & val identical."""
    X, cands, y, splits = _make_split_dataset(seed)
    te = splits == 2
    X_bad, cands_bad, y_bad = X.copy(), cands.copy(), y.copy()
    X_bad[te] = -99.0
    cands_bad[te] = 99.0
    y_bad[te] = 1 - y_bad[te]
    g1 = greedy_select_candidates(
        X, cands, ["c0", "c1", "c2"], y, splits == 0, splits == 1,
    )
    g2 = greedy_select_candidates(
        X_bad, cands_bad, ["c0", "c1", "c2"], y_bad, splits == 0, splits == 1,
    )
    assert g1["selected_names"] == g2["selected_names"]
    assert np.array_equal(g1["val_preds"], g2["val_preds"])
    assert all(
        s["net_flips"] >= 1 and s["delta_f1"] > 0.0 for s in g1["history"]
    )


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_zero_leakage_linear_and_tree_pbt(seed: int) -> None:
    """Linear APO and Tree-CEL fit/selection are invariant to test split."""
    X, _, y, splits = _make_split_dataset(seed)
    te = splits == 2
    X_bad, y_bad = X.copy(), y.copy()
    X_bad[te] = 42.0
    y_bad[te] = 1 - y_bad[te]
    names = ["f0", "f1", "f2", "f3"]
    l1 = fit_eval_linear_apo(X, y, splits, eval_test=False)
    l2 = fit_eval_linear_apo(X_bad, y_bad, splits, eval_test=False)
    assert l1["best_c"] == l2["best_c"]
    assert l1["thresholds"] == l2["thresholds"]
    t1 = fit_eval_tree_cel(X, names, y, splits, depths=(2, 3), eval_test=False)
    t2 = fit_eval_tree_cel(
        X_bad, names, y_bad, splits, depths=(2, 3), eval_test=False,
    )
    assert t1["best_depth"] == t2["best_depth"]
    assert t1["cel"].cel_expr == t2["cel"].cel_expr
    assert t1["metrics"]["val"]["hp_f1"] is None


@given(
    n=st.integers(min_value=24, max_value=72),
    d=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=300),
)
@settings(max_examples=12, deadline=None)
def test_5backend_tree_cel_parity_pbt(n: int, d: int, seed: int) -> None:
    """0-diff parity across sklearn, celpy, NumPy, C99 eval_c & eval_c_mat."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 4)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0.75).astype(np.int64)
    y[0], y[-1] = 0, 1
    names = ["f0", "f1", "f2", "f3"]
    clf = DecisionTreeClassifier(max_depth=d, random_state=seed).fit(X, y)
    with tempfile.TemporaryDirectory() as td:
        cel, op_p, y_c = verify_tree_5backend_parity(
            clf, X, names, cache_dir=td,
        )
    assert np.array_equal(clf.predict(X).astype(np.int64), y_c)
    assert len(cel.cel_expr) > 0 and isinstance(op_p, dict)


def test_error_clustering_auc_and_abstraction_lint() -> None:
    """Error slice extraction, clustering, AUC, and lint behave cleanly."""
    rng = np.random.default_rng(7)
    yt = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=np.int64)
    yp = np.array([1, 1, 0, 0, 0, 1, 1, 0], dtype=np.int64)
    sc = np.array([0.9, 0.7, 0.2, 0.1, 0.3, 0.8, 0.85, 0.4])
    sl = extract_error_slices(yt, yp, y_score=sc)
    assert list(sl["fp_idx"]) == [0, 6, 1]
    assert list(sl["fn_idx"]) == [3, 4, 7]
    embs = rng.normal(size=(8, 16)).astype(np.float32)
    clusters = cluster_error_embeddings(embs, sl["fp_idx"], n_clusters=2)
    assert sum(c["size"] for c in clusters) == 3
    auc = error_slice_auc(sc, sl["fp_idx"], sl["fn_idx"])
    assert 0.5 <= auc <= 1.0
    assert check_abstraction_lint("Mocking praise over a broken screen")["ok"]
    bad = check_abstraction_lint("Tweet with #sarcasm in 2024 @bob")
    assert not bad["ok"] and len(bad["violations"]) == 3
