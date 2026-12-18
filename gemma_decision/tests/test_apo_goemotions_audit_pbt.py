"""Hypothesis PBT & consumer contract tests for GoEmotions Anger APO Audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._apo_goemotions_helpers import (
    binary_log_loss,
    calibrated_tree_probs,
    check_positive_choice_lint,
    compute_flips,
    eval_tree_metrics,
    extract_continuous_loss,
    row_log_losses,
    serialize_tree,
    tree_paths_for_rows,
)

AUDIT_JSON = ROOT / "results/apo_goemotions_audit.json"
WEBAPP_JSON = ROOT / "webapp/public/data/goemotions_audit.json"


@given(
    n=st.integers(min_value=10, max_value=120),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None)
def test_flip_matrix_conservation_laws(n: int, seed: int) -> None:
    """Verify flip-matrix conservation & error-bound invariants."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    pb = rng.integers(0, 2, size=n, dtype=np.int64)
    pa = rng.integers(0, 2, size=n, dtype=np.int64)
    fl = compute_flips(yt, pb, pa)
    delta_correct = int(np.sum(yt == pa)) - int(np.sum(yt == pb))
    assert fl["net_gain"] == delta_correct
    assert fl["total_flips"] == fl["fp_to_tn"] + fl["fn_to_tp"] + fl["tp_to_fn"] + fl["tn_to_fp"]
    assert fl["total_flips"] >= abs(fl["net_gain"])
    assert fl["fp_to_tn"] + fl["tn_to_fp"] <= int(np.sum(yt == 0))
    assert fl["fn_to_tp"] + fl["tp_to_fn"] <= int(np.sum(yt == 1))


@given(
    n=st.integers(min_value=8, max_value=100),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None)
def test_log_loss_bounds_and_mean_identity(n: int, seed: int) -> None:
    """Verify binary_log_loss >= 0 and equals mean(row_log_losses)."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    pr = rng.uniform(0.0, 1.0, size=n)
    ll = binary_log_loss(yt, pr)
    rll = row_log_losses(yt, pr)
    assert ll >= 0.0
    assert np.all(rll >= 0.0)
    assert np.isclose(ll, float(np.mean(rll)), atol=1e-7)


@given(neg_tok=st.sampled_from(["no", "not", "never", "without", "non-angry", "don't", "cannot"]))
@settings(max_examples=20, deadline=None)
def test_positive_choice_lint_rejects_negation(neg_tok: str) -> None:
    """Verify lint rejects negation words and non- prefixes."""
    res = check_positive_choice_lint(f"This text has {neg_tok} hostility.")
    assert not res["ok"]
    assert len(res["violations"]) >= 1
    assert check_positive_choice_lint("Furious personal anger and hostile outrage.")["ok"]


@given(
    n=st.integers(min_value=40, max_value=160),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=30, deadline=None)
def test_serialized_tree_and_paths_valid(n: int, seed: int) -> None:
    """Verify serialized tree nodes and root-to-leaf paths are consistent."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.75).astype(np.int64)
    if np.sum(y) == 0 or np.sum(y) == n:
        y[0], y[1] = 0, 1
    active = [{"name": f"f{i}", "dimension": f"d{i}", "kind": "positive_description"} for i in range(3)]
    clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed).fit(X, y)
    nodes = serialize_tree(clf, X, y, active)
    by_id = {nd["id"]: nd for nd in nodes}
    assert by_id[0]["parent_id"] is None
    for nd in nodes:
        assert 0 <= nd["n_pos"] <= nd["n_samples"]
        assert 0.0 <= nd["p_anger"] <= 1.0
    for p in tree_paths_for_rows(clf, X):
        assert p[0] == 0 and by_id[p[-1]]["is_leaf"] and len(p) <= 5
    cal_p = calibrated_tree_probs(clf, X, nodes)
    tm = eval_tree_metrics(clf, X, y, X, y, nodes)
    assert np.isclose(tm["tree_test_log_loss"], binary_log_loss(y, cal_p), atol=1e-5)


@given(
    n=st.integers(min_value=20, max_value=80),
    n_it=st.integers(min_value=3, max_value=7),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=30, deadline=None)
def test_continuous_loss_invariants(n: int, n_it: int, seed: int) -> None:
    """Verify continuous-loss rows have flip_count == 0 and persistent error."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    probs = rng.uniform(0.05, 0.95, size=(n_it, n))
    preds = (probs >= 0.5).astype(np.int64)
    paths = [[[0] for _ in range(n)] for _ in range(n_it)]
    fmat = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
    l28 = np.zeros((n, 28), dtype=np.int64)
    cl = extract_continuous_loss(yt, probs, preds, paths, fmat, ["f0", "f1"], [f"t{i}" for i in range(n)], l28, 10)
    for row in cl:
        assert row["flip_count"] == 0
        assert row["mean_log_loss"] >= row["min_log_loss"] - 1e-6
        assert len(row["prob_trajectory"]) == n_it
        assert np.all(preds[:, row["test_idx"]] != yt[row["test_idx"]])


def test_exported_audit_json_contract() -> None:
    """Verify exported results/apo_goemotions_audit.json & webapp copy parity."""
    assert AUDIT_JSON.exists(), "Run scripts/apo_goemotions_audit.py first"
    assert WEBAPP_JSON.exists(), "Webapp copy missing"
    raw = AUDIT_JSON.read_text("utf-8")
    assert WEBAPP_JSON.read_text("utf-8") == raw
    data = json.loads(raw)
    assert (data["n_train"], data["n_val"], data["n_test"], data["n_test_pos"]) == (43410, 5426, 5427, 198)
    assert len(data["iterations"]) >= 7
    for it in data["iterations"]:
        for sp in ("train", "val", "test"):
            assert {"roc_auc", "pr_auc", "f1", "precision", "recall", "tnr", "log_loss"} <= set(it["metrics"][sp])
        assert {"test", "val"} <= set(it["flips_from_prev"])
        assert len(it["schema"]) >= 2 and len(it["tree"]["nodes"]) >= 1
        assert it["tree"]["tree_test_log_loss"] < 0.25
    assert len(data["audit_points"]) >= 1400
    assert len(data["graph_links"]) == 4 * len(data["audit_points"])
