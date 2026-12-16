"""Property-based tests for AoS (Array of Maps) vs SoA (Map of Arrays)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from gemma_decision.cel import ParameterizedCEL
from gemma_decision.schema import CompiledSchema, _pack_question_specs

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from aos_soa_helpers import eval_soa_packed_arrays  # noqa: E402

C_SRC = ROOT / "scripts" / "batch_aos_vs_soa.c"
SO_PATH = Path("/tmp/test_batch_aos_vs_soa.so")

_C_ARGTYPES = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
]


def _load_c_lib() -> ctypes.CDLL:
    cmd = [
        "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
        str(C_SRC), "-o", str(SO_PATH), "-lm",
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    for name in (
        "aos_eval_f32_1t", "aos_eval_f32_omp",
        "soa_eval_f32_1t", "soa_eval_f32_omp",
    ):
        fn = getattr(lib, name)
        fn.argtypes = _C_ARGTYPES
        fn.restype = None
    return lib


@pytest.fixture(scope="module")
def c_lib() -> ctypes.CDLL:
    """Compile and return the C99 AoS/SoA shared library."""
    return _load_c_lib()


def _make_embeddings(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim), dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-8))


def _spec_for_kind(
    idx: int, kind: str, k_choice: int, dim: int, rng: np.random.Generator,
) -> dict[str, Any]:
    k = 1 if kind == "binary_sigmoid" else (
        2 if kind == "binary_softmax" else k_choice
    )
    cnames = (
        ("true",) if kind == "binary_sigmoid"
        else (("false", "true") if kind == "binary_softmax"
              else tuple(f"c{j}" for j in range(k)))
    )
    w = rng.standard_normal((k, dim), dtype=np.float32)
    w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-8)
    b = rng.normal(0.0, 0.05, size=(k,)).astype(np.float32)
    return {
        "name": f"q_{idx}", "kind": kind, "prompt_mode": "cls",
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


def _aos_eval_one(xi: np.ndarray, sp: dict[str, Any]) -> dict[str, Any]:
    lg = (xi @ sp["W"].T + sp["b"]) / sp["temperature"]
    if sp["kind"] == "binary_sigmoid":
        p = float(1.0 / (1.0 + np.exp(-np.clip(lg[0], -30.0, 30.0))))
        return {"value": p >= sp["threshold"], "probability": p}
    e = np.exp(lg - np.max(lg))
    pr = (e / np.sum(e)).astype(np.float32)
    if sp["kind"] == "binary_softmax":
        pt = float(pr[1])
        return {"value": pt >= sp["threshold"], "probability": pt}
    if sp["kind"] == "score":
        exp_s = float(pr @ np.linspace(0.0, 1.0, len(pr), dtype=np.float32))
        return {"expected_score": exp_s, "probabilities": pr.tolist()}
    lbl = sp["class_names"][int(np.argmax(pr))]
    return {"selected": lbl, "probabilities": pr.tolist()}


def _eval_aos_per_obs(
    x: np.ndarray, specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {sp["name"]: _aos_eval_one(x[i], sp) for sp in specs}
        for i in range(x.shape[0])
    ]


def _eval_soa_per_q(
    x: np.ndarray, specs: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for sp in specs:
        lg = (x @ sp["W"].T + sp["b"]) / sp["temperature"]
        if sp["kind"] == "binary_sigmoid":
            c = np.clip(lg[:, 0], -30.0, 30.0)
            out[sp["name"]] = (1.0 / (1.0 + np.exp(-c))).astype(np.float32)
        else:
            e = np.exp(lg - np.max(lg, axis=1, keepdims=True))
            pr = (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)
            out[sp["name"]] = pr[:, 1] if sp["kind"] == "binary_softmax" else pr
    return out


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
    x = _make_embeddings(n, dim, seed)
    specs = _build_mixed_specs(kinds, dim, seed + 1)
    slots, wc, bc, wq, bq, fdim = _pack_question_specs(specs)
    schema = CompiledSchema(slots, wc, bc, wq, bq, dim=fdim)
    res = schema.evaluate_embeddings(X_cls=x)
    aos_a = _eval_aos_per_obs(x, specs)
    aos_b = [res.for_sample(i) for i in range(n)]
    soa_q = _eval_soa_per_q(x, specs)
    arr_lbl, arr_prb = eval_soa_packed_arrays(schema, x)
    for i in range(n):
        for sp in specs:
            _assert_obs_parity(aos_a[i], aos_b[i], sp)
    for sp in specs:
        assert np.allclose(res.probs[sp["name"]], soa_q[sp["name"]], atol=1e-4)
        assert np.allclose(arr_prb[sp["name"]], soa_q[sp["name"]], atol=1e-4)
        _assert_arr_parity(aos_a, arr_lbl, arr_prb, sp)


def _call_c(
    fn: Any, x: np.ndarray, w: np.ndarray, b: np.ndarray,
    q: int, k: int, soa: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    shape = (q, n) if soa else (n, q)
    lbl = np.empty(shape, dtype=np.int32)
    prb = np.empty(shape, dtype=np.float32)
    fn(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, d,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q, k, ctypes.c_float(12.5),
        lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        prb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return lbl, prb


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
    x = _make_embeddings(n, dim, seed)
    kd = "binary_sigmoid" if k == 1 else (
        "binary_softmax" if k == 2 else "choice"
    )
    specs = [_spec_for_kind(i, kd, k, dim, np.random.default_rng(seed + 2 + i))
             for i in range(q)]
    slots, wc, bc, wq, bq, fdim = _pack_question_specs(specs)
    py_l, py_p = eval_soa_packed_arrays(CompiledSchema(slots, wc, bc, wq, bq, fdim), x)
    a1 = _call_c(c_lib.aos_eval_f32_1t, x, wc, bc, q, k, False)
    ao = _call_c(c_lib.aos_eval_f32_omp, x, wc, bc, q, k, False)
    s1 = _call_c(c_lib.soa_eval_f32_1t, x, wc, bc, q, k, True)
    so = _call_c(c_lib.soa_eval_f32_omp, x, wc, bc, q, k, True)
    assert np.array_equal(a1[0], ao[0]) and np.array_equal(a1[0], s1[0].T)
    assert np.array_equal(a1[0], so[0].T) and np.allclose(a1[1], so[1].T, atol=1e-4)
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
    x = _make_embeddings(n, dim, seed)
    specs = _build_mixed_specs(["binary_softmax"] * q, dim, seed + 5)
    slots, wc, bc, wq, bq, fdim = _pack_question_specs(specs)
    sc = CompiledSchema(slots, wc, bc, wq, bq, dim=fdim)
    scores = sc.evaluate_embeddings(X_cls=x).scores_for_cel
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
    x = _make_embeddings(n1 + n2, dim, seed)
    specs = _build_mixed_specs(
        ["binary_sigmoid", "choice", "score"], dim, seed + 7
    )
    slots, wc, bc, wq, bq, fdim = _pack_question_specs(specs)
    schema = CompiledSchema(slots, wc, bc, wq, bq, dim=fdim)
    full = schema.evaluate_embeddings(X_cls=x)
    p1 = schema.evaluate_embeddings(X_cls=x[:n1])
    p2 = schema.evaluate_embeddings(X_cls=x[n1:])
    for sp in specs:
        k = sp["name"]
        joined = np.concatenate([p1.probs[k], p2.probs[k]], axis=0)
        assert np.allclose(full.probs[k], joined, atol=1e-5)
        assert full.probs[k].flags["C_CONTIGUOUS"]
