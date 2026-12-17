"""Hypothesis PBT for Jigsaw & GoEmotions Anger R0..R5 Loss-Guided APO."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile

from hypothesis import given, settings, strategies as st
import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import verify_binary_tree_cel_parity
from scripts._loss_apo_engine import (
    check_abstraction_lint,
    compute_flip_matrix,
    greedy_select_candidates,
)
from scripts._loss_apo_ja_specs import DATASET_ROUNDS_RAW, round_prompt_list
from scripts.benchmark_loss_apo_jigsaw_anger import fit_eval_balanced_tree_cel


def _make_imbalanced_splits(
    n: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 4)).astype(np.float32)
    y = ((X[:, 0] + 0.3 * X[:, 1]) > 1.05).astype(np.int64)
    y[0], y[1] = 0, 1
    sp = np.array(
        [0] * (n // 2) + [1] * (n // 4) + [2] * (n - n // 2 - n // 4),
        dtype=np.int64,
    )
    y[sp == 1] = np.where(np.arange(np.sum(sp == 1)) == 0, 1, y[sp == 1])
    y[sp == 1] = np.where(np.arange(np.sum(sp == 1)) == 1, 0, y[sp == 1])
    return X, y, sp


@given(
    n=st.integers(min_value=40, max_value=120),
    d=st.integers(min_value=3, max_value=6),
    cw=st.sampled_from([None, "balanced"]),
    seed=st.integers(min_value=0, max_value=300),
)
@settings(max_examples=12, deadline=None)
def test_balanced_tree_5backend_parity_pbt(
    n: int, d: int, cw: str | None, seed: int,
) -> None:
    """0-diff parity across 5 backends for None/balanced single-tree CEL."""
    X, y, _ = _make_imbalanced_splits(n, seed)
    names = ["f0", "f1", "f2", "f3"]
    clf = DecisionTreeClassifier(
        max_depth=d, min_samples_leaf=5, class_weight=cw, random_state=seed,
    ).fit(X, y)
    with tempfile.TemporaryDirectory() as td:
        cel, op_p, y_c = verify_binary_tree_cel_parity(
            clf, X, names, cache_dir=td,
        )
    assert np.array_equal(clf.predict(X).astype(np.int64), y_c)
    assert len(cel.cel_expr) > 0 and isinstance(op_p, dict)


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_balanced_tree_zero_test_leakage_pbt(seed: int) -> None:
    """Corrupting test split leaves balanced tree selection & hp_f1 intact."""
    X, y, sp = _make_imbalanced_splits(80, seed)
    te = sp == 2
    X_bad, y_bad = X.copy(), y.copy()
    X_bad[te] = -99.0
    y_bad[te] = 1 - y_bad[te]
    names = ["f0", "f1", "f2", "f3"]
    t1 = fit_eval_balanced_tree_cel(X, names, y, sp, eval_test=False)
    t2 = fit_eval_balanced_tree_cel(X_bad, names, y_bad, sp, eval_test=False)
    assert t1["best_depth"] == t2["best_depth"]
    assert t1["class_weight"] == t2["class_weight"]
    assert t1["cel"].cel_expr == t2["cel"].cel_expr
    assert t1["metrics"]["val"]["hp_f1"] is None


@given(
    n=st.integers(min_value=20, max_value=140),
    seed=st.integers(min_value=0, max_value=500),
)
@settings(max_examples=25, deadline=None)
def test_dual_gate_and_flip_conservation_pbt(n: int, seed: int) -> None:
    """Conservation: fp_flips + fn_flips - regressions == delta_correct."""
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 2, size=n, dtype=np.int64)
    pb = rng.integers(0, 2, size=n, dtype=np.int64)
    pa = rng.integers(0, 2, size=n, dtype=np.int64)
    fm = compute_flip_matrix(yt, pb, pa)
    lhs = fm["fp_flips"] + fm["fn_flips"] - fm["regressions"]
    assert lhs == fm["delta_correct"] == fm["net_flips"]
    assert fm["regressions"] == fm["tp_regressions"] + fm["tn_regressions"]


@given(seed=st.integers(min_value=0, max_value=200))
@settings(max_examples=10, deadline=None)
def test_greedy_dual_gate_invariant_pbt(seed: int) -> None:
    """Every accepted greedy step satisfies net_flips >= 1 & delta_f1 > 0."""
    X, y, sp = _make_imbalanced_splits(80, seed)
    rng = np.random.default_rng(seed + 1)
    cands = rng.normal(size=(80, 3)).astype(np.float32)
    gs = greedy_select_candidates(
        X, cands, ["c0", "c1", "c2"], y, sp == 0, sp == 1, min_net_flips=1,
    )
    assert all(
        h["net_flips"] >= 1 and h["delta_f1"] > 0.0 for h in gs["history"]
    )


def _word_5grams(s: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i : i + 5]) for i in range(max(0, len(w) - 4))}


def test_all_ja_round_prompts_abstract_and_zero_ngram_overlap() -> None:
    """All R1..R5 prompts pass abstraction lint & 0 5-gram val overlap."""
    for ds, rounds in DATASET_ROUNDS_RAW.items():
        vp = ROOT / "data" / "full_256d_int8" / ds / "val_texts.json"
        val_5g: set[tuple[str, ...]] = set()
        if vp.exists():
            for t in json.loads(vp.read_text("utf-8"))["texts"]:
                val_5g.update(_word_5grams(t))
        for r_num in sorted(rounds):
            for p in round_prompt_list(ds, r_num):
                assert check_abstraction_lint(p)["ok"], f"{ds} R{r_num}: {p}"
                if val_5g:
                    assert not (_word_5grams(p) & val_5g), f"{ds} R{r_num}: {p}"
