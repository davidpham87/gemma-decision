"""Property-based tests (Hypothesis) for 3-dataset APO invariants."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import given, settings, strategies as st

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import (
    aggregate_matrix,
    apply_policy_diff,
    diff_policies,
    validate_policy,
)
from scripts._apo_3ds_common import (
    dequantize_l2,
    fit_newton_residual_step,
    gram_schmidt_residualize,
    orthonormal_basis,
)
from scripts._apo_3ds_prompts import PROMPT_BANKS, all_unique_prompts
from scripts._apo_3ds_specs import build_v0_bundle
from scripts._apo_reviewer import validate_reviewer_policy
from scripts._apo_v2_engine import check_positive_choice_lint


@given(st.integers(min_value=2, max_value=12), st.integers(min_value=1, max_value=3), st.integers(min_value=0, max_value=999))
@settings(max_examples=40, deadline=None)
def test_gram_schmidt_orthogonality(dim: int, k: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    vecs = [rng.normal(size=dim).astype(np.float32) for _ in range(min(k, dim - 1))]
    basis = orthonormal_basis(vecs)
    cand = rng.normal(size=dim).astype(np.float32)
    perp, ratio = gram_schmidt_residualize(cand, basis)
    assert 0.0 <= ratio <= 1.00001
    if np.linalg.norm(perp) > 0.5:
        dots = basis @ perp
        assert float(np.max(np.abs(dots))) < 1e-4
        assert abs(float(np.linalg.norm(perp)) - 1.0) < 1e-4


@given(st.integers(min_value=2, max_value=20), st.integers(min_value=2, max_value=5), st.integers(min_value=0, max_value=999))
@settings(max_examples=40, deadline=None)
def test_aggregator_bounds_and_order(n: int, c: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mat = rng.uniform(0.0, 1.0, size=(n, c)).astype(np.float32)
    v_min = aggregate_matrix(mat, {"op": "min", "params": {}})
    v_mean = aggregate_matrix(mat, {"op": "mean", "params": {}})
    v_max = aggregate_matrix(mat, {"op": "max", "params": {}})
    assert np.all(v_min <= v_mean + 1e-5)
    assert np.all(v_mean <= v_max + 1e-5)
    for op, params in (("noisy_or", {"alpha": 0.9}), ("top_k_mean", {"k": 2}), ("logsumexp", {"tau": 0.25})):
        out = aggregate_matrix(mat, {"op": op, "params": params})
        assert np.all((out >= -1e-5) & (out <= 1.00001))


@given(st.integers(min_value=30, max_value=80), st.integers(min_value=0, max_value=999))
@settings(max_examples=20, deadline=None)
def test_newton_residual_identity_and_bounds(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    F = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    p = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
    tr = np.arange(n)
    zero_step = fit_newton_residual_step(F, y, p, tr, eta=0.0)
    assert np.allclose(zero_step["p_new"], p, atol=1e-5)
    step = fit_newton_residual_step(F, y, p, tr, eta=0.25)
    assert np.all((step["p_new"] > 0.0) & (step["p_new"] < 1.0))


@given(st.floats(min_value=0.01, max_value=1.0), st.integers(min_value=0, max_value=999))
@settings(max_examples=25, deadline=None)
def test_dequantize_l2_unit_norm(scale: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    i8 = rng.integers(-120, 120, size=(6, 16), dtype=np.int8)
    i8[:, 0] = 5
    out = dequantize_l2(i8, np.full(6, scale, dtype=np.float32))
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_policy_diff_roundtrip() -> None:
    v0 = {
        "policy_id": "p", "version": 0, "parent_version": None,
        "judgments": {"r1": {"kind": "rubric", "children": ["a"], "child_agg": {"op": "mean", "params": {}}},
                      "a": {"kind": "contrastive_head", "modality": "mm"}},
        "decisions": {"features": ["r1", "a"]},
    }
    v1 = {
        "policy_id": "p", "version": 1, "parent_version": 0,
        "judgments": {"r1": {"kind": "rubric", "children": ["a", "b"], "child_agg": {"op": "max", "params": {}}},
                      "a": {"kind": "contrastive_head", "modality": "mm"},
                      "b": {"kind": "contrastive_head", "modality": "img"}},
        "decisions": {"features": ["r1", "a", "b"]},
    }
    assert apply_policy_diff(v0, diff_policies(v0, v1)) == v1


_EXTRA_NEG_RE = re.compile(
    r"\b(?:non_[a-z0-9_]+|unironic|unused|unrelated|unstated|unmarked|"
    r"unopened|uninformative|unverified|unbiased)\b",
    re.IGNORECASE,
)


def _load_skill_linter() -> Any:
    path = _ROOT / "skills" / "train-gemma-decision" / "scripts" / "lint_positive_prompts.py"
    spec = importlib.util.spec_from_file_location("lint_positive_prompts", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_zero_negations(text: str, ctx: str, linter: Any) -> None:
    r1 = linter.lint_prompt_text(text)
    assert r1["ok"], f"{ctx}: skill linter failed {r1['violations']} on {text!r}"
    r2 = check_positive_choice_lint(text)
    assert r2["ok"], f"{ctx}: v2 linter failed {r2} on {text!r}"
    extra = _EXTRA_NEG_RE.findall(text)
    assert not extra, f"{ctx}: extra negation tokens {extra} in {text!r}"


def _node_text_fields(node: dict[str, Any]) -> list[tuple[str, str]]:
    fields: list[tuple[str, str]] = []
    for k in ("question", "semantic_label", "pos_label", "neg_label"):
        if node.get(k):
            fields.append((k, str(node[k])))
    for k in ("pos", "neg"):
        for idx, s in enumerate(node.get(k) or ()):
            fields.append((f"{k}[{idx}]", str(s)))
    return fields


def _synthetic_ds(ds_id: str, n: int = 32, dim: int = 16) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    mods = {m: rng.normal(size=(n, dim)).astype(np.float32) for m in ("img", "txt", "mm")}
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    cats = [f"Cat{i % 6}" for i in range(n)] if ds_id == "shopify_product_catalogue" else []
    return {
        "dataset_id": ds_id, "modalities": mods, "y": y,
        "tr": np.arange(n), "top_cats": cats,
    }


def test_prompt_banks_zero_negation_and_coverage() -> None:
    linter = _load_skill_linter()
    req_groups = ("atomic_facet", "sibling_anchor", "pragmatic_axis")
    for ds_id, entries in PROMPT_BANKS.items():
        assert 12 <= len(entries) <= 18
        flat = [
            {"name": f"{e['id']}_{pole}", "group": e["group"], "prompt": txt}
            for e in entries
            for pole in ("pos", "neg")
            for txt in e[pole]
        ]
        rep = linter.audit_prompt_bank(flat, required_groups=req_groups)
        assert rep["ok"], f"{ds_id} prompt bank audit failed: {rep}"
        for e in entries:
            for field, val in _node_text_fields(e):
                _assert_zero_negations(val, f"{ds_id}.{e['id']}.{field}", linter)
    assert len(all_unique_prompts()) == 2 * sum(len(v) for v in PROMPT_BANKS.values())


def test_v0_policies_positive_descriptions_and_zero_negation() -> None:
    linter = _load_skill_linter()
    for ds_id in ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue"):
        pol, _ = build_v0_bundle(_synthetic_ds(ds_id))
        assert validate_policy(pol)["ok"], f"{ds_id} invalid policy"
        rev = validate_reviewer_policy(pol)
        assert rev["ok"], f"{ds_id} reviewer validation failed: {rev['errors']}"
        pos_nodes = [n for n in pol["judgments"].values() if n["kind"] == "positive_description"]
        assert len(pos_nodes) >= 4
        for nid, node in pol["judgments"].items():
            for field, val in _node_text_fields(node):
                _assert_zero_negations(val, f"{ds_id}.v0.{nid}.{field}", linter)

