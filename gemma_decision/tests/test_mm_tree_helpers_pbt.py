"""Hypothesis PBT and unit tests for _mm_schema_defs, _mm_tree_eval, and _mm_image_helps_text."""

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
from scripts._mm_image_helps_text import (
    align_image_to_text,
    compute_modality_gap,
    fit_lupi_student,
    predict_head,
    run_images_help_text_curve,
)
from scripts._mm_schema_defs import build_incongruity_features
from scripts._mm_tree_eval import (
    binary_metrics,
    compute_oof_features,
    mcnemar_exact_p,
    paired_bootstrap_ci,
    run_decision_tree_apo_sweep,
    train_xgb_to_c99_cel,
)


def _synth_norm_vecs(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return normalize_l2(x).astype(np.float32)


@given(
    n=st.integers(min_value=6, max_value=24),
    d=st.integers(min_value=4, max_value=16),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=15, deadline=None)
def test_modality_centering_invariance_pbt(n: int, d: int, seed: int) -> None:
    """align_image_to_text is L2-normalized and invariant to constant shift."""
    rng = np.random.default_rng(seed)
    X_img = rng.normal(loc=2.0, size=(n, d)).astype(np.float32)
    mu_i = np.mean(X_img, axis=0)
    mu_t = rng.normal(size=(d,)).astype(np.float32)
    shift = rng.normal(size=(d,)).astype(np.float32)
    al1 = align_image_to_text(X_img, mu_i, mu_t)
    al2 = align_image_to_text(X_img + shift, mu_i + shift, mu_t)
    assert np.allclose(np.linalg.norm(al1, axis=1), 1.0, atol=1e-5)
    assert np.allclose(al1, al2, atol=1e-5)


@given(
    n=st.integers(min_value=10, max_value=40),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=15, deadline=None)
def test_mcnemar_and_bootstrap_invariants_pbt(n: int, seed: int) -> None:
    """McNemar p in [0,1] symmetric; bootstrap CI ordered and 0 on identical preds."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n)
    pa = rng.integers(0, 2, size=n)
    pb = rng.integers(0, 2, size=n)
    p_ab = mcnemar_exact_p(yt, pa, pb)
    p_ba = mcnemar_exact_p(yt, pb, pa)
    assert 0.0 <= p_ab <= 1.0
    assert abs(p_ab - p_ba) < 1e-12
    assert mcnemar_exact_p(yt, pa, pa) == 1.0
    ci = paired_bootstrap_ci(yt, pa, pb, n_boot=200, seed=seed)
    assert ci["ci95_f1"][0] <= ci["ci95_f1"][1]
    assert ci["ci95_acc"][0] <= ci["ci95_acc"][1]
    ci_same = paired_bootstrap_ci(yt, pa, pa, n_boot=100, seed=seed)
    assert ci_same["delta_f1"] == 0.0 and ci_same["delta_acc"] == 0.0


def test_incongruity_features_exact() -> None:
    """build_incongruity_features computes exact cosine gap and interactions."""
    Xt = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    Xi = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    st_d = {"txt_praise": np.array([0.8, 0.2], dtype=np.float32),
            "txt_exaggeration": np.array([0.5, 0.9], dtype=np.float32)}
    si_d = {"img_fail_broken": np.array([0.1, 0.7], dtype=np.float32)}
    out = build_incongruity_features(Xt, Xi, st_d, si_d)
    assert np.allclose(out["cos_txt_img"], [1.0, 0.0], atol=1e-6)
    assert np.allclose(out["incongruity_gap"], [0.0, 1.0], atol=1e-6)
    assert np.allclose(out["praise_x_img_fail"], [0.08, 0.14], atol=1e-6)
    assert np.allclose(out["exag_x_incongruity"], [0.0, 0.9], atol=1e-6)


def test_oof_zero_leakage() -> None:
    """Changing val/test inputs must not alter train OOF predictions or best_reg."""
    X_tr = _synth_norm_vecs(24, 16, 1)
    y_tr = np.array([0, 1] * 12, dtype=np.int64)
    X_val1, X_te1 = _synth_norm_vecs(8, 16, 2), _synth_norm_vecs(8, 16, 3)
    X_val2, X_te2 = _synth_norm_vecs(8, 16, 99), _synth_norm_vecs(8, 16, 100)
    o1, _, _, r1 = compute_oof_features(X_tr, y_tr, X_val1, X_te1, n_folds=4)
    o2, _, _, r2 = compute_oof_features(X_tr, y_tr, X_val2, X_te2, n_folds=4)
    assert o1.shape == (24,) and np.all((o1 >= 0.0) & (o1 <= 1.0))
    assert np.array_equal(o1, o2) and r1 == r2


def test_xgb_to_c99_cel_parity_and_sweep() -> None:
    """train_xgb_to_c99_cel achieves 0-diff parity; APO sweep runs >=72 configs."""
    rng = np.random.default_rng(7)
    S_tr = rng.uniform(0, 1, size=(40, 4)).astype(np.float32)
    y_tr = (S_tr[:, 0] + S_tr[:, 1] > 1.0).astype(np.int64)
    S_val = rng.uniform(0, 1, size=(20, 4)).astype(np.float32)
    y_val = (S_val[:, 0] + S_val[:, 1] > 1.0).astype(np.int64)
    S_te = rng.uniform(0, 1, size=(20, 4)).astype(np.float32)
    y_te = (S_te[:, 0] + S_te[:, 1] > 1.0).astype(np.int64)
    fnames = ["f_a", "f_b", "f_c", "f_d"]
    res = train_xgb_to_c99_cel(
        S_tr, y_tr, S_val, y_val, S_te, y_te, fnames,
        {"max_depth": 2, "num_boost_round": 5, "reg_lambda": 5.0},
    )
    assert res["parity_ok"] is True
    assert res["throughput"]["c99_m_docs_s"] > 0.0
    fs = {"mm_tree_hybrid": (S_tr, S_val, S_te, fnames), "text_only": (S_tr, S_val, S_te, fnames)}
    sw = run_decision_tree_apo_sweep(fs, y_tr, y_val)
    assert sw["n_configs"] >= 72


def test_lupi_pure_text_student_contract() -> None:
    """LUPI student requires only X_txt at test time and outputs valid probs."""
    Xt_tr, Xi_tr = _synth_norm_vecs(24, 16, 10), _synth_norm_vecs(24, 16, 11)
    Xt_va, Xi_va = _synth_norm_vecs(12, 16, 12), _synth_norm_vecs(12, 16, 13)
    Xt_te = _synth_norm_vecs(12, 16, 14)
    y_tr = np.array([0, 1, 2] * 8, dtype=np.int64)
    y_va = np.array([0, 1, 2] * 4, dtype=np.int64)
    y_te = np.array([0, 1, 2] * 4, dtype=np.int64)
    classes = ("c0", "c1", "c2")
    st_hd = fit_lupi_student(Xt_tr, Xi_tr, y_tr, Xt_va, Xi_va, y_va, classes)
    assert st_hd.weights.shape == (3, 16)
    preds, probs = predict_head(st_hd, Xt_te)
    assert preds.shape == (12,) and np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)
    gap = compute_modality_gap(Xt_tr, Xi_tr)
    assert gap["centroid_l2_gap"] >= 0.0
    curve = run_images_help_text_curve(
        Xt_tr, Xi_tr, y_tr, Xt_va, Xi_va, y_va, Xt_te, y_te, classes, (0, 2), n_seeds=2,
    )
    assert len(curve["curve"]) == 2
