"""Hypothesis PBT tests for XGB-Questions logit distillation & RuleFit CEL."""

from __future__ import annotations

from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.bench_distill_xgb_questions import (
    eval_rules_matrix, extract_teacher_rules, fit_distilled_student,
    fit_rulefit_cel, fit_xgb_teacher, sigmoid, teacher_margins_and_weights,
)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=50))
def test_distill_and_rulefit_invariants(seed: int) -> None:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(240, 6)).astype(np.float32)
    z_true = 1.8 * (X[:, 0] > 0.2) * (X[:, 1] < 0.4) - 1.2 * (X[:, 2] > 0.6) + 0.5 * X[:, 3]
    y = (rng.uniform(size=240) < sigmoid(z_true)).astype(np.int64)
    if y[:140].sum() < 5 or y[140:190].sum() < 2 or y[190:].sum() < 2:
        return
    tr, va, te = np.arange(0, 140), np.arange(140, 190), np.arange(190, 240)
    teacher = fit_xgb_teacher(X, y, tr, va, max_depth=3, n_estimators=40, seed=seed)
    z_t, w_t = teacher_margins_and_weights(teacher, X)
    assert np.all((w_t >= 0.02 - 1e-6) & (w_t <= 0.25 + 1e-6))
    stud = fit_distilled_student(X, y, tr, va, te, z_t, w_t, n_trees=10, max_depth=3, seed=seed)
    assert 0.0 <= stud["test"]["roc_auc"] <= 1.0 and 0.0 <= stud["test"]["f1"] <= 1.0
    rf = fit_rulefit_cel(X, y, tr, va, te, teacher, [f"q_{i}" for i in range(6)], max_active_rules=10)
    assert rf["n_active_rules"] <= 10
    assert all(" && " in r["cel"] or "<" in r["cel"] or ">=" in r["cel"] for r in rf["selected_rules"])


def test_eval_rules_matrix_exact_boolean_match() -> None:
    X = np.array([[0.8, 0.2], [0.8, 0.9], [0.1, 0.2]], dtype=np.float32)
    rules = [{"conds": ((0, ">=", 0.5), (1, "<", 0.5)), "cel": "q0 >= 0.5000 && q1 < 0.5000"}]
    M = eval_rules_matrix(X, rules)
    assert M.shape == (3, 1) and M[:, 0].tolist() == [1.0, 0.0, 0.0]
