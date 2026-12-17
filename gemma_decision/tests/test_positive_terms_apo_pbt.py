"""Hypothesis PBT & unit tests for Positive-Terms APO & C99 CEL."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import normalize_l2
from scripts._mmsd2_positive_terms import (
    POSITIVE_TERMS_BANK,
    all_positive_term_entries,
    export_positive_terms_prompts,
    lint_positive_term,
)
from scripts._mmsd2_tree_cel import compile_specs_to_schema, eval_schema_scores
from scripts.benchmark_mmsd2_positive_apo import (
    build_positive_feature_specs,
    fit_and_verify_dt_cel,
    fit_and_verify_xgb_cel,
    fit_train_image_medoids,
    positive_term_spec,
    run_iterative_positive_apo,
    score_positive_features,
)

NEGATION_WORDS = (
    "no", "not", "without", "zero", "never", "non-ironic",
    "unironic", "lack", "absent", "free of", "nothing", "neither", "nor",
    "don't", "isn't", "none", "nobody", "cannot",
)
AFFIRMATIVE_WORDS = (
    "mocking", "praise", "deadpan", "satire", "sunny", "joyful",
    "broken", "burnt", "crowded", "sincere", "portrait", "landscape",
)


@given(
    neg=st.sampled_from(NEGATION_WORDS),
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=12),
    suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=12),
)
@settings(max_examples=40, deadline=None)
def test_pbt_lint_rejects_all_negation_words(
    neg: str, prefix: str, suffix: str,
) -> None:
    text = f"{prefix} {neg} {suffix}".strip()
    res = lint_positive_term(text)
    assert res["ok"] is False
    assert len(res["violations"]) >= 1


@given(words=st.lists(st.sampled_from(AFFIRMATIVE_WORDS), min_size=1, max_size=6))
@settings(max_examples=40, deadline=None)
def test_pbt_lint_accepts_affirmative_phrases(words: list[str]) -> None:
    res = lint_positive_term(" ".join(words))
    assert res["ok"] is True
    assert res["violations"] == []


def test_bank_has_at_least_48_all_positive_terms(tmp_path: Path) -> None:
    assert len(POSITIVE_TERMS_BANK) >= 48
    entries = all_positive_term_entries()
    assert len({e["name"] for e in entries}) == len(entries)
    for e in entries:
        lint = lint_positive_term(e["prompt"])
        assert lint["ok"] is True, f"Negation in {e['name']}: {lint}"
    out = tmp_path / "prompts.json"
    prompts = export_positive_terms_prompts(out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == prompts and len(loaded) == len(entries)


@given(
    seed=st.integers(min_value=1, max_value=1000),
    mu_tr=st.floats(min_value=-0.3, max_value=0.3, allow_nan=False),
)
@settings(max_examples=15, deadline=None)
def test_pbt_positive_term_spec_matches_sigmoid_cosine(
    seed: int, mu_tr: float,
) -> None:
    rng = np.random.default_rng(seed)
    vec = normalize_l2(rng.normal(size=(256,)).astype(np.float32))
    X = normalize_l2(rng.normal(size=(24, 256)).astype(np.float32))
    spec = positive_term_spec("pos_test", vec, mu_tr=mu_tr, temp=0.05)
    schema = compile_specs_to_schema([spec], dim=256)
    got = eval_schema_scores(schema, X)["pos_test"]
    logits = np.clip((X @ vec - mu_tr) / 0.05, -30.0, 30.0)
    expected = 1.0 / (1.0 + np.exp(-logits))
    assert np.all((got >= 0.0) & (got <= 1.0))
    assert np.allclose(got, expected, atol=1e-5)


def _synthetic_embeddings(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = 180, 256
    splits = np.array(([0] * 100) + ([1] * 40) + ([2] * 40), dtype=int)
    y = rng.integers(0, 2, size=n, dtype=np.int64)
    sig = rng.normal(size=(d,)).astype(np.float32)
    sig /= np.linalg.norm(sig)
    delta = ((2 * y - 1)[:, None] * 0.45 * sig[None, :]).astype(np.float32)
    txt = normalize_l2(rng.normal(size=(n, d)).astype(np.float32) + delta)
    img = normalize_l2(rng.normal(size=(n, d)).astype(np.float32) + delta)
    mm = normalize_l2(0.5 * txt + 0.5 * img)
    return {"txt": txt, "img": img, "mm": mm, "y": y, "splits": splits}


def _build_synthetic_features(seed: int = 11) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    d = _synthetic_embeddings(seed)
    rng = np.random.default_rng(seed)
    prompts = {
        e["prompt"]: normalize_l2(rng.normal(size=(256,)).astype(np.float32))
        for e in all_positive_term_entries()
    }
    tr = d["splits"] == 0
    meds = fit_train_image_medoids(d["img"][tr], d["y"][tr], k_per_class=2)
    specs, meta = build_positive_feature_specs(
        prompts, d["img"][tr], d["txt"][tr], d["mm"][tr], meds,
    )
    X, names, _ = score_positive_features(specs, meta, d["txt"], d["img"], d["mm"])
    return X, names, d


def test_apo_loop_has_zero_test_leakage_and_c99_parity() -> None:
    X, names, d = _build_synthetic_features(11)
    traj1, sel1 = run_iterative_positive_apo(X, names, d["y"], d["splits"], batch_size=4)
    y_flip, X_flip = d["y"].copy(), X.copy()
    te = d["splits"] == 2
    y_flip[te], X_flip[te] = 1 - y_flip[te], 1.0 - X_flip[te]
    traj2, sel2 = run_iterative_positive_apo(X_flip, names, y_flip, d["splits"], batch_size=4)
    assert sel1 == sel2
    assert [r["val_f1"] for r in traj1] == [r["val_f1"] for r in traj2]
    assert [r["added_terms"] for r in traj1] == [r["added_terms"] for r in traj2]
    X_sel, sel_names = X[:, sel1], [names[i] for i in sel1]
    xgb_out = fit_and_verify_xgb_cel(X_sel, sel_names, d["y"], d["splits"])
    dt_out = fit_and_verify_dt_cel(X_sel, sel_names, d["y"], d["splits"])
    assert xgb_out["metrics"]["test"]["f1"] >= 0.0
    assert dt_out["metrics"]["test"]["f1"] >= 0.0
