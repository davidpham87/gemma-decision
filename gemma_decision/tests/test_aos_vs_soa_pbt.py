"""Property-based tests for AoS (Array of Maps) vs SoA (Map of Arrays)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from gemma_decision.cel import ParameterizedCEL
from gemma_decision.schema import _pack_question_specs

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from aos_soa_helpers import (  # noqa: E402
    _kind_and_names,
    build_schema,
    compile_c_kernels,
    eval_aos_per_obs,
    eval_soa_packed_arrays,
    eval_soa_per_question,
    make_embeddings,
    run_c_kernel,
)


@pytest.fixture(scope="module")
def c_lib() -> ctypes.CDLL:
    """Compile and return the C99 AoS/SoA shared library."""
    return compile_c_kernels()


def _spec_for_kind(
    idx: int, kind: str, k_choice: int, dim: int, rng: np.random.Generator,
) -> dict[str, Any]:
    k = 1 if kind == "binary_sigmoid" else (
        2 if kind == "binary_softmax" else k_choice
    )
    resolved, cnames = _kind_and_names(k, kind)
    w = rng.standard_normal((k, dim), dtype=np.float32)
    w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-8)
    b = rng.normal(0.0, 0.05, size=(k,)).astype(np.float32)
    return {
        "name": f"q_{idx}", "kind": resolved, "prompt_mode": "cls",
        "W": w, "b": b, "class_names": cnames,
        "temperature": 0.08, "threshold": 0.5, "is_zeroshot": False,
    }


def _build_mixed_specs(
    kinds: list[str], dim: int, seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [
        _spec_for_kind(i, kd, 3 + (i % 4), dim, rng)
        for i, kd in enumerate(kinds)
    ]


def _assert_obs_parity(
    aos_a: dict[str, Any], aos_b: dict[str, Any], sp: dict[str, Any],
) -> None:
    d_a, d_b = aos_a[sp["name"]], aos_b[sp["name"]]
    if sp["kind"] in ("binary_sigmoid", "binary_softmax"):
        assert d_a["value"] == d_b["value"]
        assert np.isclose(d_a["probability"], d_b["probability"], atol=1e-4)
    elif sp["kind"] == "score":
        assert np.isclose(
            d_a["expected_score"], d_b["expected_score"], atol=1e-4
        )
        assert np.allclose(
            d_a["probabilities"], d_b["probabilities"], atol=1e-4
        )
    else:
        assert d_a["selected"] == d_b["selected"]
        assert np.allclose(
            d_a["probabilities"], d_b["probabilities"], atol=1e-4
        )


def _assert_arr_parity(
    aos_a: list[dict[str, Any]], arr_lbl: dict[str, np.ndarray],
    arr_prb: dict[str, np.ndarray], sp: dict[str, Any],
) -> None:
    name, kind = sp["name"], sp["kind"]
    if kind in ("binary_sigmoid", "binary_softmax"):
        exp = np.array([int(r[name]["value"]) for r in aos_a], dtype=np.int32)
        assert np.array_equal(arr_lbl[name], exp)
    elif kind == "score":
        exp = np.array(
            [r[name]["expected_score"] for r in aos_a], dtype=np.float32
        )
        assert np.allclose(arr_lbl[name], exp, atol=1e-4)
    else:
        exp = np.array(
            [int(r[name]["selected"][1:]) for r in aos_a], dtype=np.int32
        )
        assert np.array_equal(arr_lbl[name], exp)
        assert arr_prb[name].shape == (len(aos_a), len(sp["class_names"]))


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=32),
    dim=st.sampled_from([16, 64, 128]),
    kinds=st.lists(
        st.sampled_from(
            ["binary_sigmoid", "binary_softmax", "choice", "score"]
        ),
        min_size=1, max_size=8,
    ),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_mixed_schema_aos_vs_soa_parity(
    n: int, dim: int, kinds: list[str], seed: int,
) -> None:
    """AoS per-obs, Batch->AoS, SoA per-Q, SoA packed, and pure-array match."""
    x = make_embeddings(n, dim, seed)
    specs = _build_mixed_specs(kinds, dim, seed + 1)
    schema = build_schema(specs)
    res = schema.evaluate_embeddings(X_cls=x)
    aos_a = eval_aos_per_obs(x, specs)
    aos_b = [res.for_sample(i) for i in range(n)]
    _, soa_p = eval_soa_per_question(x, specs)
    arr_lbl, arr_prb = eval_soa_packed_arrays(schema, x)
    for i in range(n):
        for sp in specs:
            _assert_obs_parity(aos_a[i], aos_b[i], sp)
    for sp in specs:
        assert np.allclose(res.probs[sp["name"]], soa_p[sp["name"]], atol=1e-4)
        assert np.allclose(arr_prb[sp["name"]], soa_p[sp["name"]], atol=1e-4)
        _assert_arr_parity(aos_a, arr_lbl, arr_prb, sp)


def _assert_c_vs_py(
    so: tuple[np.ndarray, np.ndarray], py_l: dict[str, np.ndarray],
    py_p: dict[str, np.ndarray], q: int, k: int,
) -> None:
    for j in range(q):
        nm = f"q_{j}"
        assert np.array_equal(so[0][j], py_l[nm])
        p_exp = py_p[nm] if k <= 2 else np.max(py_p[nm], axis=1)
        assert np.allclose(so[1][j], p_exp, atol=1e-4)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=96),
    q=st.integers(min_value=1, max_value=10),
    k=st.integers(min_value=1, max_value=6),
    dim=st.sampled_from([16, 64, 128]),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_c99_aos_vs_soa_parity(
    c_lib: ctypes.CDLL, n: int, q: int, k: int, dim: int, seed: int,
) -> None:
    """C99 AoS [N, Q] & SoA [Q, N] must match 1T, OMP, and Python."""
    x = make_embeddings(n, dim, seed)
    kd = "binary_sigmoid" if k == 1 else (
        "binary_softmax" if k == 2 else "choice"
    )
    rng = np.random.default_rng(seed + 2)
    specs = [_spec_for_kind(i, kd, k, dim, rng) for i in range(q)]
    _, wc, bc, _, _, _ = _pack_question_specs(specs)
    py_l, py_p = eval_soa_packed_arrays(build_schema(specs), x)
    a1 = run_c_kernel(c_lib.aos_eval_f32_1t, x, wc, bc, q, k, 12.5, False)
    ao = run_c_kernel(c_lib.aos_eval_f32_omp, x, wc, bc, q, k, 12.5, False)
    s1 = run_c_kernel(c_lib.soa_eval_f32_1t, x, wc, bc, q, k, 12.5, True)
    so = run_c_kernel(c_lib.soa_eval_f32_omp, x, wc, bc, q, k, 12.5, True)
    assert np.array_equal(a1[0], ao[0]) and np.array_equal(a1[0], s1[0].T)
    assert np.array_equal(a1[0], so[0].T)
    assert np.allclose(a1[1], so[1].T, atol=1e-4)
    _assert_c_vs_py(so, py_l, py_p, q, k)


@settings(max_examples=20, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=32),
    q=st.integers(min_value=2, max_value=6),
    dim=st.sampled_from([16, 64]),
    thresh=st.floats(min_value=0.1, max_value=0.9),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_e2e_schema_cel_aos_vs_soa_parity(
    n: int, q: int, dim: int, thresh: float, seed: int,
) -> None:
    """Schema + CEL must agree across celpy, C-row, NumPy, C-cols 1T/OMP."""
    x = make_embeddings(n, dim, seed)
    specs = _build_mixed_specs(["binary_softmax"] * q, dim, seed + 5)
    scores = build_schema(specs).evaluate_embeddings(X_cls=x).scores_for_cel
    expr = "(q_0 >= op.t0) && (q_1 >= op.t1 || !(q_0 < 0.2))"
    cel_1t, cel_omp = ParameterizedCEL(expr), ParameterizedCEL(expr)
    cel_1t.compile_c(use_openmp=False)
    cel_omp.compile_c(use_openmp=True)
    params = {"t0": thresh, "t1": thresh * 0.8}
    y_1t = cel_1t.eval_c(scores, params)
    assert np.array_equal(y_1t, cel_omp.eval_c(scores, params))
    assert np.array_equal(y_1t, cel_1t.eval_numpy_compiled(scores, params))
    mat = cel_1t.pack_score_matrix(scores)
    assert np.array_equal(y_1t, cel_1t.eval_c_matrix(mat, params))
    assert np.array_equal(y_1t, cel_1t.eval_celpy(scores, params)[0])


@settings(max_examples=15, deadline=None)
@given(
    n1=st.integers(min_value=1, max_value=16),
    n2=st.integers(min_value=1, max_value=16),
    dim=st.sampled_from([16, 64]),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_soa_batch_split_invariance(
    n1: int, n2: int, dim: int, seed: int,
) -> None:
    """SoA evaluation of [X1, X2] must equal concatenated X1 and X2 evals."""
    x = make_embeddings(n1 + n2, dim, seed)
    specs = _build_mixed_specs(
        ["binary_sigmoid", "choice", "score"], dim, seed + 7
    )
    schema = build_schema(specs)
    full = schema.evaluate_embeddings(X_cls=x)
    p1 = schema.evaluate_embeddings(X_cls=x[:n1])
    p2 = schema.evaluate_embeddings(X_cls=x[n1:])
    for sp in specs:
        k = sp["name"]
        joined = np.concatenate([p1.probs[k], p2.probs[k]], axis=0)
        assert np.allclose(full.probs[k], joined, atol=1e-5)
        assert full.probs[k].flags["C_CONTIGUOUS"]


def _assert_lib_arr_parity(
    res_def: Any, res_arr: Any, specs: list[dict[str, Any]], n: int,
) -> None:
    for k in res_def.scores_for_cel:
        assert np.array_equal(
            res_arr.scores_for_cel[k], res_def.scores_for_cel[k],
        )
    for sp in specs:
        nm = sp["name"]
        assert np.array_equal(res_arr.probs[nm], res_def.probs[nm])
        if sp["kind"] == "choice":
            assert isinstance(res_def.selected[nm], list)
            assert all(isinstance(v, str) for v in res_def.selected[nm])
            assert isinstance(res_arr.selected[nm], np.ndarray)
            assert res_arr.selected[nm].dtype == np.int32
        else:
            assert np.array_equal(res_arr.selected[nm], res_def.selected[nm])
    for i in range(n):
        assert res_arr.for_sample(i) == res_def.for_sample(i)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=32),
    dim=st.sampled_from([16, 64, 128]),
    kinds=st.lists(
        st.sampled_from(
            ["binary_sigmoid", "binary_softmax", "choice", "score"]
        ),
        min_size=1, max_size=8,
    ),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_compiled_schema_return_str_labels_contract(
    n: int, dim: int, kinds: list[str], seed: int,
) -> None:
    """Contract: return_str_labels=False keeps bit-exact parity & for_sample."""
    x = make_embeddings(n, dim, seed)
    specs = _build_mixed_specs(kinds, dim, seed + 3)
    schema = build_schema(specs)
    res_def = schema.evaluate_embeddings(X_cls=x)
    res_arr = schema.evaluate_embeddings(X_cls=x, return_str_labels=False)
    _assert_lib_arr_parity(res_def, res_arr, specs, n)
