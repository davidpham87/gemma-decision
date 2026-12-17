"""Hypothesis PBT for sklearn single tree -> CEL -> C99 parity & 256d int8."""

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

from gemma_decision import compress_mrl, normalize_l2
from scripts._mmsd2_tree_cel import (
    binary_metrics,
    compile_sklearn_tree_cel,
    compile_specs_to_schema,
    contrast_spec,
    dequant_l2_256d,
    eval_schema_scores,
    rubric_spec,
    scores_matrix_to_dict,
    sklearn_tree_to_cel,
    tune_val_thresholds,
)


def _synth_tree_data(
    n_samples: int, n_features: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0.75).astype(np.int64)
    if len(np.unique(y)) < 2:
        y[0] = 0
        y[-1] = 1
    names = [f"f_{i}" for i in range(n_features)]
    return X, y, names


@given(
    n_samples=st.integers(min_value=24, max_value=80),
    n_features=st.integers(min_value=2, max_value=6),
    max_depth=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=12, deadline=None)
def test_sklearn_tree_cel_c99_zero_diff_pbt(
    n_samples: int, n_features: int, max_depth: int, seed: int,
) -> None:
    """0-diff parity: sklearn tree == cel-python == NumPy == C99 eval_c."""
    X, y, names = _synth_tree_data(n_samples, n_features, seed)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    clf.fit(X, y)
    y_sk = clf.predict(X).astype(np.int64)
    with tempfile.TemporaryDirectory() as td:
        cel, op_p = compile_sklearn_tree_cel(clf, names, cache_dir=td)
        sd = scores_matrix_to_dict(X, names)
        y_np = cel.eval_numpy_compiled(sd, op_p)
        y_c = cel.eval_c(sd, op_p)
        mat = cel.pack_score_matrix(sd) if cel.feature_names else X[:, :1]
        y_cm = cel.eval_c_matrix(mat, op_p)
        y_celpy, _ = cel.eval_celpy(sd, op_p)
    assert np.array_equal(y_sk, y_np)
    assert np.array_equal(y_sk, y_c)
    assert np.array_equal(y_sk, y_cm)
    assert np.array_equal(y_sk, y_celpy)


@given(label=st.sampled_from([0, 1]), seed=st.integers(0, 50))
@settings(max_examples=6, deadline=None)
def test_constant_tree_cel_parity_pbt(label: int, seed: int) -> None:
    """Single-class DecisionTreeClassifier compiles and matches C99."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(16, 3)).astype(np.float32)
    y = np.full(16, label, dtype=np.int64)
    names = ["f_0", "f_1", "f_2"]
    clf = DecisionTreeClassifier(max_depth=2, random_state=seed).fit(X, y)
    expr, op_p = sklearn_tree_to_cel(clf, names)
    assert expr in ("true", "false")
    with tempfile.TemporaryDirectory() as td:
        cel, op_p2 = compile_sklearn_tree_cel(clf, names, cache_dir=td)
        sd = scores_matrix_to_dict(X, names)
        assert np.array_equal(clf.predict(X), cel.eval_c(sd, op_p2))
        assert np.array_equal(clf.predict(X), cel.eval_numpy_compiled(sd, op_p))


def _rand_unit(rng: np.random.Generator, dim: int = 256) -> np.ndarray:
    return normalize_l2(rng.normal(size=dim).astype(np.float32))


@given(
    n=st.integers(min_value=8, max_value=32),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=12, deadline=None)
def test_int8_256d_dequant_and_schema_invariants_pbt(n: int, seed: int) -> None:
    """dequant_l2_256d is unit-norm; schema scores lie in [0, 1]."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, 256)).astype(np.float32)
    q_i8, scales = compress_mrl(raw, dim=256, quantize_int8=True)
    assert scales is not None
    rec = dequant_l2_256d(q_i8, scales)
    assert rec.shape == (n, 256) and rec.dtype == np.float32
    assert np.allclose(np.linalg.norm(rec, axis=1), 1.0, atol=1e-5)
    assert np.all(np.sum(normalize_l2(raw) * rec, axis=1) > 0.995)
    specs = [
        contrast_spec("c0", _rand_unit(rng), _rand_unit(rng)),
        rubric_spec("r0", [_rand_unit(rng) for _ in range(5)]),
    ]
    scores = eval_schema_scores(compile_specs_to_schema(specs, dim=256), rec)
    assert set(scores.keys()) == {"c0", "r0"}
    assert np.all((scores["c0"] >= 0.0) & (scores["c0"] <= 1.0))
    assert np.all((scores["r0"] >= 0.0) & (scores["r0"] <= 1.0))


def test_metrics_and_threshold_tuning() -> None:
    """tune_val_thresholds & binary_metrics return valid bounded stats."""
    rng = np.random.default_rng(123)
    y = np.array([0, 1] * 30, dtype=np.int64)
    sc = np.where(
        y == 1, rng.uniform(0.55, 0.95, 60), rng.uniform(0.05, 0.45, 60),
    )
    th = tune_val_thresholds(sc, y, target_p=0.85)
    yp = (sc >= th["max_f1"]).astype(np.int64)
    hp = (sc >= th["hp_85"]).astype(np.int64)
    m = binary_metrics(y, yp, y_score=sc, hp_pred=hp)
    assert m["acc"] >= 0.9 and m["f1"] >= 0.9 and m["roc_auc"] >= 0.95
    assert 0.0 <= m["hp_f1"] <= 1.0
