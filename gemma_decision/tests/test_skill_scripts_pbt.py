"""Hypothesis PBT & unit tests for `skills/train-gemma-decision/scripts/`."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = ROOT / "skills" / "train-gemma-decision" / "scripts"
for p in (str(ROOT / "gemma_decision"), str(SKILL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bundle_and_verify_cel import tune_and_verify_cel_bundle
from lint_positive_prompts import audit_prompt_bank, lint_prompt_text
from oof_stack_heads import build_oof_head_features

NEG_TOKENS = (
    "no", "not", "without", "zero", "never", "non-toxic", "unironic",
    "lack", "absent", "free of", "nothing", "neither", "nor",
    "don't", "isn't", "none", "nobody", "cannot",
)
POS_WORDS = (
    "urgent", "polite", "damage", "praise", "outage", "calm",
    "banter", "report", "routine", "warning", "clean", "clear",
)


@given(
    neg=st.sampled_from(NEG_TOKENS),
    pre=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=10),
    suf=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=10),
)
@settings(max_examples=30, deadline=None)
def test_pbt_linter_rejects_negations(neg: str, pre: str, suf: str) -> None:
    res = lint_prompt_text(f"{pre} {neg} {suf}".strip())
    assert res["ok"] is False and len(res["violations"]) >= 1


@given(words=st.lists(st.sampled_from(POS_WORDS), min_size=1, max_size=6))
@settings(max_examples=30, deadline=None)
def test_pbt_linter_accepts_affirmative_text(words: list[str]) -> None:
    res = lint_prompt_text(" ".join(words))
    assert res["ok"] is True and res["violations"] == []


def test_example_templates_pass_linter() -> None:
    md = (ROOT / "skills" / "train-gemma-decision" / "references" / "example_templates.md").read_text("utf-8")
    blocks = re.findall(r"```json\n(.*?)\n```", md, flags=re.DOTALL)
    assert len(blocks) >= 2
    for blk in blocks:
        rep = audit_prompt_bank(json.loads(blk))
        assert rep["ok"] is True, f"Example template failed lint: {rep}"


def test_oof_stack_heads_zero_test_leakage() -> None:
    rng = np.random.default_rng(7)
    n, d = 150, 16
    splits = np.array([0] * 100 + [1] * 25 + [2] * 25, dtype=np.int64)
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[y == 1, 0] += 2.0
    sib = ((y == 0) & (np.arange(n) % 4 == 0)).astype(np.int64)
    f1, names = build_oof_head_features(X, y, splits, {"sub": y}, {"sib_a": sib}, n_folds=4)
    y_flip = y.copy()
    y_flip[splits == 2] = 1 - y_flip[splits == 2]
    f2, _ = build_oof_head_features(X, y_flip, splits, {"sub": y_flip}, {"sib_a": sib}, n_folds=4)
    assert names == ["fit_direct", "fit_sub", "fit_vs_sib_a"]
    assert np.allclose(f1, f2, atol=1e-6)


def test_bundle_and_verify_cel_exact_parity() -> None:
    rng = np.random.default_rng(11)
    n = 120
    splits = np.array([0] * 60 + [1] * 30 + [2] * 30, dtype=np.int64)
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    f_a = np.clip(0.25 + 0.55 * y + rng.normal(0, 0.1, n), 0.0, 1.0).astype(np.float32)
    veto = np.clip(0.75 - 0.50 * y + rng.normal(0, 0.1, n), 0.0, 1.0).astype(np.float32)
    res = tune_and_verify_cel_bundle(
        "f_a >= op.t_main && veto < op.t_veto",
        {"f_a": f_a, "veto": veto}, y, splits,
    )
    assert res["parity_verified"] is True
    assert set(res["operating_points"]) == {"max_f1", "high_precision", "high_recall"}
    assert res["locked_test_metrics"]["max_f1"]["f1"] >= 0.85
