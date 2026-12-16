"""Pure AoS vs SoA evaluators, synthetic data builders, and C99 kernel FFI."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from gemma_decision.schema import CompiledSchema, _pack_question_specs

ROOT = Path(__file__).resolve().parent.parent
C_SRC = ROOT / "scripts" / "batch_aos_vs_soa.c"
_SO_CACHE = Path.home() / ".cache" / "gemma_decision" / "aos_soa_so"

_MIXED_KINDS = ("binary_sigmoid", "binary_softmax", "choice", "score")

_C_ARGTYPES = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
]


def make_embeddings(n: int, dim: int, seed: int = 42) -> np.ndarray:
    """Generate L2-normalized [N, D] float32 embeddings."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim), dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-8))


def _kind_and_names(
    k: int, kind: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    if kind == "binary_sigmoid" or (kind is None and k == 1):
        return "binary_sigmoid", ("true",)
    if kind == "binary_softmax" or (kind is None and k == 2):
        return "binary_softmax", ("false", "true")
    resolved = kind if kind is not None else "choice"
    return resolved, tuple(f"c{j}" for j in range(k))


def _make_one_spec(
    idx: int, k: int, dim: int, rng: np.random.Generator,
    kind: str | None = None,
) -> dict[str, Any]:
    resolved_kind, cnames = _kind_and_names(k, kind)
    w = rng.standard_normal((k, dim), dtype=np.float32)
    w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-8)
    b = rng.normal(0.0, 0.05, size=(k,)).astype(np.float32)
    return {
        "name": f"q_{idx}", "kind": resolved_kind, "prompt_mode": "cls",
        "W": w, "b": b, "class_names": cnames,
        "temperature": 0.08, "threshold": 0.5, "is_zeroshot": False,
    }


def make_specs(
    q_count: int, k: int, dim: int, seed: int = 7,
) -> list[dict[str, Any]]:
    """Build Q homogeneous synthetic question specs for K classes at dim D."""
    rng = np.random.default_rng(seed)
    return [_make_one_spec(q, k, dim, rng) for q in range(q_count)]


def make_mixed_specs(
    q_count: int, dim: int, seed: int = 11,
) -> list[dict[str, Any]]:
    """Build Q mixed-type specs (sigmoid, softmax, choice, score)."""
    rng = np.random.default_rng(seed)
    specs: list[dict[str, Any]] = []
    for q in range(q_count):
        kd = _MIXED_KINDS[q % len(_MIXED_KINDS)]
        k = 1 if kd == "binary_sigmoid" else (
            2 if kd == "binary_softmax" else 3 + (q % 3)
        )
        specs.append(_make_one_spec(q, k, dim, rng, kind=kd))
    return specs


def build_schema(specs: list[dict[str, Any]]) -> CompiledSchema:
    """Compile question specs into a packed CompiledSchema."""
    slots, wc, bc, wq, bq, final_dim = _pack_question_specs(specs)
    return CompiledSchema(slots, wc, bc, wq, bq, dim=final_dim)


def _softmax_1d(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return (e / np.sum(e)).astype(np.float32)


def _softmax_2d(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clamped = np.clip(z, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clamped))).astype(np.float32)


def _eval_one_obs_q(xi: np.ndarray, sp: dict[str, Any]) -> dict[str, Any]:
    lg = (xi @ sp["W"].T + sp["b"]) / sp["temperature"]
    if sp["kind"] == "binary_sigmoid":
        p = float(1.0 / (1.0 + np.exp(-np.clip(lg[0], -30.0, 30.0))))
        return {"value": p >= sp["threshold"], "probability": p}
    pr = _softmax_1d(lg)
    if sp["kind"] == "binary_softmax":
        pt = float(pr[1])
        return {"value": pt >= sp["threshold"], "probability": pt}
    if sp["kind"] == "score":
        vals = np.linspace(0.0, 1.0, len(pr), dtype=np.float32)
        exp_s = float(pr @ vals)
        return {"expected_score": exp_s, "probabilities": pr.tolist()}
    idx = int(np.argmax(pr))
    return {"selected": sp["class_names"][idx], "probabilities": pr.tolist()}


def eval_aos_per_obs(
    x: np.ndarray, specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """(a) Python/NumPy AoS per-observation loop -> list[dict]."""
    out: list[dict[str, Any]] = []
    for i in range(x.shape[0]):
        xi = x[i]
        out.append({sp["name"]: _eval_one_obs_q(xi, sp) for sp in specs})
    return out


def eval_batch_then_aos(
    schema: CompiledSchema, x: np.ndarray,
) -> list[dict[str, Any]]:
    """(b) Batch GEMM followed by AoS materialization via for_sample."""
    res = schema.evaluate_embeddings(X_cls=x)
    return [res.for_sample(i) for i in range(res.num_samples)]


def _dispatch_batch_scores(
    kind: str, z: np.ndarray, threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "binary_sigmoid":
        p = _sigmoid(z[:, 0])
        return (p >= threshold).astype(np.int32), p
    pr = _softmax_2d(z)
    if kind == "binary_softmax":
        pt = pr[:, 1]
        return (pt >= threshold).astype(np.int32), pt
    if kind == "score":
        vals = np.linspace(0.0, 1.0, pr.shape[1], dtype=np.float32)
        return (pr @ vals).astype(np.float32), pr
    return np.argmax(pr, axis=1).astype(np.int32), pr


def eval_soa_per_question(
    x: np.ndarray, specs: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(c) Python/NumPy SoA per-subquestion one-shot -> dict[str, arr]."""
    labels: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}
    for sp in specs:
        z = (x @ sp["W"].T + sp["b"]) / sp["temperature"]
        labels[sp["name"]], probs[sp["name"]] = _dispatch_batch_scores(
            sp["kind"], z, sp["threshold"],
        )
    return labels, probs


def eval_soa_packed(schema: CompiledSchema, x: np.ndarray) -> Any:
    """(d1) CompiledSchema.evaluate_embeddings -> BatchDecisionResult."""
    return schema.evaluate_embeddings(X_cls=x)


def eval_soa_lib_arrays(schema: CompiledSchema, x: np.ndarray) -> Any:
    """(d2) CompiledSchema.evaluate_embeddings(..., return_str_labels=False)."""
    return schema.evaluate_embeddings(X_cls=x, return_str_labels=False)


def eval_soa_packed_arrays(
    schema: CompiledSchema, x: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(d2) Pure-array SoA packed GEMM with int argmax (no list[str] alloc)."""
    logits = x @ schema.W_cls_T + schema.b_cls
    labels: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}
    for s in schema._slots:
        z = logits[:, s.row_start : s.row_end] / s.temperature
        labels[s.name], probs[s.name] = _dispatch_batch_scores(
            s.kind, z, s.threshold,
        )
    return labels, probs


def _build_c_so() -> Path:
    digest = hashlib.sha256(C_SRC.read_bytes()).hexdigest()[:16]
    _SO_CACHE.mkdir(parents=True, exist_ok=True)
    so_path = _SO_CACHE / f"aos_soa_{digest}.so"
    if not so_path.exists():
        tmp = _SO_CACHE / f"aos_soa_{digest}.{os.getpid()}.tmp.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            str(C_SRC), "-o", str(tmp), "-lm",
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp, so_path)
    return so_path


def compile_c_kernels() -> ctypes.CDLL:
    """Compile batch_aos_vs_soa.c atomically into user-private cache."""
    lib = ctypes.CDLL(str(_build_c_so()))
    for fn_name in (
        "aos_eval_f32_1t", "aos_eval_f32_omp",
        "soa_eval_f32_1t", "soa_eval_f32_omp",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = _C_ARGTYPES
        fn.restype = None
    return lib


def _validate_c_inputs(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, q: int, k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    xc = np.ascontiguousarray(x, dtype=np.float32)
    wc = np.ascontiguousarray(w, dtype=np.float32)
    bc = np.ascontiguousarray(b, dtype=np.float32)
    n, d = xc.shape
    if n <= 0 or q <= 0 or d <= 0 or not (1 <= k <= 64):
        raise ValueError(f"Invalid dims n={n}, q={q}, d={d}, k={k}")
    if wc.shape != (q * k, d) or bc.shape != (q * k,):
        raise ValueError(f"Shape mismatch W={wc.shape}, b={bc.shape}")
    return xc, wc, bc, n, d


def run_c_kernel(
    fn: Any, x: np.ndarray, w: np.ndarray, b: np.ndarray,
    q: int, k: int, inv_temp: float, soa_layout: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes/dtypes and invoke a C99 AoS or SoA kernel."""
    xc, wc, bc, n, d = _validate_c_inputs(x, w, b, q, k)
    lbl = np.empty((q, n) if soa_layout else (n, q), dtype=np.int32)
    prb = np.empty((q, n) if soa_layout else (n, q), dtype=np.float32)
    fn(
        xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, d,
        wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q, k, ctypes.c_float(inv_temp),
        lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        prb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return lbl, prb
