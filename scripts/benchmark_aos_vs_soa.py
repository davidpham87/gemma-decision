"""AoS (Array of Maps) vs SoA (Map of Arrays) Batch Schema Benchmark.

Compares observation-major AoS (`list[dict]` / `[N, Q]`) against
question-major SoA (`dict[str, np.ndarray]` / `[Q, N]`) across:
  (a) Python/NumPy AoS per-observation loop -> list[dict]
  (b) Python/NumPy Batch GEMM -> AoS materialization (for_sample)
  (c) Python/NumPy SoA per-subquestion one-shot -> dict[str, ndarray]
  (d) Python/NumPy SoA packed GEMM (CompiledSchema + pure-array int argmax)
  (e) C99/OpenMP AoS vs SoA kernels (1T & OMP, isolated from OpenBLAS)
  (f) Mixed-question-type schema (binary_sigmoid, binary_softmax, choice, score)
  (g) Stage-2 CEL (celpy, C row-major zero-copy & packed, NumPy, C col 1T/OMP)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np  # noqa: E402
from cytoolz import valmap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aos_soa_helpers import (  # noqa: E402
    build_schema,
    compile_c_kernels,
    eval_aos_per_obs,
    eval_batch_then_aos,
    eval_soa_lib_arrays,
    eval_soa_packed,
    eval_soa_packed_arrays,
    eval_soa_per_question,
    make_embeddings,
    make_mixed_specs,
    make_specs,
    run_c_kernel,
)
from gemma_decision.cel import ParameterizedCEL  # noqa: E402
from gemma_decision.schema import CompiledSchema  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "results" / "benchmark_aos_vs_soa.json"


def bench_fn(fn: Callable[[], Any], warmup: int = 2) -> dict[str, float]:
    """Warm up, collect GC, and measure median/p95 latency in ms."""
    gc.collect()
    for _ in range(warmup):
        fn()
    times, t_start = [], time.perf_counter()
    while len(times) < 7 or (time.perf_counter() - t_start) < 0.02:
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
        elapsed = time.perf_counter() - t_start
        if len(times) >= 50 or (len(times) >= 5 and elapsed >= 0.5):
            break
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)), "iters": float(len(times)),
    }


def _add_docs_per_s(stats: dict[str, float], n: int) -> dict[str, float]:
    rate = float(n / (stats["median_ms"] / 1000.0))
    return {**stats, "docs_per_s": rate}


def _extract_aos_lp(
    aos_list: list[dict[str, Any]], q: int, k: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(aos_list)
    lbl = np.empty((n, q), dtype=np.int32)
    prb = np.empty((n, q), dtype=np.float32)
    for i, row in enumerate(aos_list):
        for j in range(q):
            item = row[f"q_{j}"]
            if k <= 2:
                lbl[i, j] = 1 if item["value"] else 0
                prb[i, j] = float(item["probability"])
            else:
                lbl[i, j] = int(item["selected"][1:])
                prb[i, j] = max(item["probabilities"])
    return lbl, prb


def _verify_c_parity(
    x: np.ndarray, schema: CompiledSchema, lib: ctypes.CDLL, q: int, k: int,
    aos_l: np.ndarray, aos_p: np.ndarray,
) -> None:
    c_aos = run_c_kernel(
        lib.aos_eval_f32_omp, x, schema.W_cls, schema.b_cls, q, k, 12.5, False,
    )
    c_soa = run_c_kernel(
        lib.soa_eval_f32_omp, x, schema.W_cls, schema.b_cls, q, k, 12.5, True,
    )
    assert np.array_equal(c_aos[0], c_soa[0].T)
    assert np.allclose(c_aos[1], c_soa[1].T, atol=1e-5)
    assert np.array_equal(c_aos[0], aos_l)
    assert np.allclose(c_aos[1], aos_p, atol=1e-4)


def verify_parity(
    x: np.ndarray, specs: list[dict[str, Any]],
    schema: CompiledSchema, lib: ctypes.CDLL, k: int,
) -> None:
    """Assert 100% label & probability parity across all AoS/SoA variants."""
    q = len(specs)
    aos_a = _extract_aos_lp(eval_aos_per_obs(x, specs), q, k)
    aos_b = _extract_aos_lp(eval_batch_then_aos(schema, x), q, k)
    assert np.array_equal(aos_a[0], aos_b[0])
    assert np.allclose(aos_a[1], aos_b[1], atol=1e-5)
    soa_l, soa_p = eval_soa_per_question(x, specs)
    arr_l, arr_p = eval_soa_packed_arrays(schema, x)
    for j in range(q):
        nm = f"q_{j}"
        assert np.array_equal(aos_a[0][:, j], soa_l[nm])
        assert np.array_equal(aos_a[0][:, j], arr_l[nm])
        assert np.allclose(soa_p[nm], arr_p[nm], atol=1e-5)
        p_cmp = soa_p[nm] if k <= 2 else np.max(soa_p[nm], axis=1)
        assert np.allclose(aos_a[1][:, j], p_cmp, atol=1e-4)
    _verify_c_parity(x, schema, lib, q, k, aos_a[0], aos_a[1])


def _bench_c_variants(
    x: np.ndarray, schema: CompiledSchema, lib: ctypes.CDLL, q: int, k: int,
) -> dict[str, dict[str, float]]:
    specs = (
        ("c_aos_1t", lib.aos_eval_f32_1t, False),
        ("c_aos_omp", lib.aos_eval_f32_omp, False),
        ("c_soa_1t", lib.soa_eval_f32_1t, True),
        ("c_soa_omp", lib.soa_eval_f32_omp, True),
    )
    return {
        name: bench_fn(
            lambda f=fn, s=is_soa: run_c_kernel(
                f, x, schema.W_cls, schema.b_cls, q, k, 12.5, s,
            )
        )
        for name, fn, is_soa in specs
    }


def run_schema_py_point(
    n: int, q: int, k: int, d: int, lib: ctypes.CDLL,
) -> dict[str, Any]:
    """Benchmark Python/NumPy AoS vs SoA variants for one (N, Q, K, D)."""
    x, specs = make_embeddings(n, d), make_specs(q, k, d)
    schema = build_schema(specs)
    if n <= 256:
        verify_parity(x, specs, schema, lib, k)
    res: dict[str, Any] = {}
    if n * q <= 4096:
        res["aos_per_obs"] = bench_fn(lambda: eval_aos_per_obs(x, specs))
    res["batch_to_aos"] = bench_fn(lambda: eval_batch_then_aos(schema, x))
    res["soa_per_q"] = bench_fn(lambda: eval_soa_per_question(x, specs))
    res["soa_packed"] = bench_fn(lambda: eval_soa_packed(schema, x))
    res["soa_lib_arr"] = bench_fn(lambda: eval_soa_lib_arrays(schema, x))
    res["soa_arrays"] = bench_fn(lambda: eval_soa_packed_arrays(schema, x))
    variants = valmap(lambda v: _add_docs_per_s(v, n), res)
    return {"n": n, "q": q, "k": k, "d": d, "variants": variants}


def _verify_mixed_parity(
    x: np.ndarray, specs: list[dict[str, Any]], schema: CompiledSchema,
) -> None:
    aos_a = eval_aos_per_obs(x, specs)
    aos_b = eval_batch_then_aos(schema, x)
    _, soa_p = eval_soa_per_question(x, specs)
    arr_l, arr_p = eval_soa_packed_arrays(schema, x)
    for sp in specs:
        nm, kd = sp["name"], sp["kind"]
        assert np.allclose(soa_p[nm], arr_p[nm], atol=1e-4)
        for i in range(x.shape[0]):
            if kd in ("binary_sigmoid", "binary_softmax"):
                assert aos_a[i][nm]["value"] == aos_b[i][nm]["value"]
                assert int(aos_a[i][nm]["value"]) == int(arr_l[nm][i])
            elif kd == "choice":
                assert aos_a[i][nm]["selected"] == aos_b[i][nm]["selected"]


def run_mixed_schema_point(n: int, q: int, d: int) -> dict[str, Any]:
    """Benchmark mixed-type schema (sigmoid, softmax, choice, score)."""
    x, specs = make_embeddings(n, d), make_mixed_specs(q, d)
    schema = build_schema(specs)
    if n <= 256:
        _verify_mixed_parity(x, specs, schema)
    res: dict[str, Any] = {}
    if n * q <= 4096:
        res["aos_per_obs"] = bench_fn(lambda: eval_aos_per_obs(x, specs))
    res["batch_to_aos"] = bench_fn(lambda: eval_batch_then_aos(schema, x))
    res["soa_per_q"] = bench_fn(lambda: eval_soa_per_question(x, specs))
    res["soa_packed"] = bench_fn(lambda: eval_soa_packed(schema, x))
    res["soa_lib_arr"] = bench_fn(lambda: eval_soa_lib_arrays(schema, x))
    res["soa_arrays"] = bench_fn(lambda: eval_soa_packed_arrays(schema, x))
    variants = valmap(lambda v: _add_docs_per_s(v, n), res)
    return {"n": n, "q": q, "d": d, "variants": variants}


def build_cel_pair(
    q: int,
) -> tuple[ParameterizedCEL, ParameterizedCEL, dict[str, float]]:
    """Create 1T and OpenMP ParameterizedCEL rules over Q binary questions."""
    terms = [f"(q_{i} >= op.t{i})" for i in range(min(q, 8))]
    expr = f"({terms[0]} && {terms[1]})"
    for idx in range(2, len(terms), 2):
        rhs = f"!{terms[idx + 1]}" if idx + 1 < len(terms) else None
        pair = f"({terms[idx]} && {rhs})" if rhs else terms[idx]
        expr = f"({expr} || {pair})"
    cel_1t, cel_omp = ParameterizedCEL(expr), ParameterizedCEL(expr)
    cel_1t.compile_c(use_openmp=False)
    cel_omp.compile_c(use_openmp=True)
    params = {p: 0.45 for p in cel_1t.op_params}
    return cel_1t, cel_omp, params


def _verify_cel_parity(
    scores: dict[str, np.ndarray], mat: np.ndarray,
    cel_1t: ParameterizedCEL, cel_omp: ParameterizedCEL,
    params: dict[str, float],
) -> None:
    y_omp = cel_omp.eval_c(scores, params)
    assert np.array_equal(y_omp, cel_1t.eval_c(scores, params))
    assert np.array_equal(y_omp, cel_omp.eval_numpy_compiled(scores, params))
    assert np.array_equal(y_omp, cel_omp.eval_c_matrix(mat, params))
    if mat.shape[0] <= 256:
        y_cp, _ = cel_omp.eval_celpy(scores, params)
        assert np.array_equal(y_omp, np.asarray(y_cp, dtype=np.int64))


def _cel_mat_pack(
    cel: ParameterizedCEL, scores: dict[str, np.ndarray], p: dict[str, float],
) -> np.ndarray:
    return cel.eval_c_matrix(cel.pack_score_matrix(scores), p)


def _bench_cel_variants(
    n: int, scores: dict[str, np.ndarray], mat: np.ndarray,
    cel_1t: ParameterizedCEL, cel_omp: ParameterizedCEL,
    params: dict[str, float],
) -> dict[str, Any]:
    pairs = [
        ("cel_aos_c_mat_zc", lambda: cel_omp.eval_c_matrix(mat, params)),
        ("cel_aos_c_mat_pack", lambda: _cel_mat_pack(cel_omp, scores, params)),
        ("cel_soa_numpy", lambda: cel_omp.eval_numpy_compiled(scores, params)),
        ("cel_soa_c_1t", lambda: cel_1t.eval_c(scores, params)),
        ("cel_soa_c_omp", lambda: cel_omp.eval_c(scores, params)),
    ]
    if n <= 256:
        fn = lambda: cel_omp.eval_celpy(scores, params)  # noqa: E731
        pairs.insert(0, ("cel_aos_celpy", fn))
    return {key: bench_fn(fn) for key, fn in pairs}


def run_cel_point(n: int, q: int, d: int) -> dict[str, Any]:
    """Benchmark Stage-2 CEL (AoS vs SoA)."""
    x = make_embeddings(n, d)
    schema = build_schema(make_specs(q, 2, d))
    scores = schema.evaluate_embeddings(X_cls=x).scores_for_cel
    cel_1t, cel_omp, params = build_cel_pair(q)
    mat = cel_omp.pack_score_matrix(scores)
    _verify_cel_parity(scores, mat, cel_1t, cel_omp, params)
    res = _bench_cel_variants(n, scores, mat, cel_1t, cel_omp, params)
    variants = valmap(lambda v: _add_docs_per_s(v, n), res)
    return {
        "n": n, "q": q, "active_features": len(cel_1t.feature_names),
        "d": d, "variants": variants,
    }


def _fmt_rate(docs_s: float) -> str:
    if docs_s >= 1e6:
        return f"{docs_s / 1e6:.2f}M/s"
    if docs_s >= 1e3:
        return f"{docs_s / 1e3:.1f}k/s"
    return f"{docs_s:.0f}/s"


def _print_schema_table(rows: list[dict[str, Any]]) -> None:
    hdr = "N     Q  | Batch>AoS SoA-Pack SoA-Arr  C-AoS-OMP C-SoA-OMP | SpdUp"
    print("\n=== AoS vs SoA Schema Scoring (D=768, K=4, docs/sec) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["d"] != 768 or r["k"] != 4 or r["q"] not in (5, 40):
            continue
        v = r["variants"]
        b_aos = v["batch_to_aos"]["docs_per_s"]
        s_arr = v["soa_arrays"]["docs_per_s"]
        print(
            f"{r['n']:<5} {r['q']:<2} | {_fmt_rate(b_aos):<9} "
            f"{_fmt_rate(v['soa_packed']['docs_per_s']):<8} "
            f"{_fmt_rate(s_arr):<8} "
            f"{_fmt_rate(v['c_aos_omp']['docs_per_s']):<9} "
            f"{_fmt_rate(v['c_soa_omp']['docs_per_s']):<9} | "
            f"{s_arr / max(b_aos, 1e-9):>4.1f}x"
        )


def _print_mixed_table(rows: list[dict[str, Any]]) -> None:
    hdr = "N     | AoS-Obs   Batch>AoS SoA-PerQ  SoA-Pack  SoA-Arr   | SpdUp"
    print("\n=== Mixed Schema (sigmoid+softmax+choice+score, D=768, Q=20) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        v = r["variants"]
        ao_v = v.get("aos_per_obs")
        ao = _fmt_rate(ao_v["docs_per_s"]) if ao_v else "skip"
        b_aos = v["batch_to_aos"]["docs_per_s"]
        s_arr = v["soa_arrays"]["docs_per_s"]
        print(
            f"{r['n']:<5} | {ao:<9} {_fmt_rate(b_aos):<9} "
            f"{_fmt_rate(v['soa_per_q']['docs_per_s']):<9} "
            f"{_fmt_rate(v['soa_packed']['docs_per_s']):<9} "
            f"{_fmt_rate(s_arr):<9} | {s_arr / max(b_aos, 1e-9):>4.1f}x"
        )


def _print_cel_table(rows: list[dict[str, Any]]) -> None:
    hdr = "N     | celpy    Mat-ZC    Mat-Pack  SoA-NP   SoA-C-1T  SoA-C-OMP"
    print("\n=== Stage-2 CEL (Q=40 map, 8 active features, docs/sec) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["q"] != 40:
            continue
        v = r["variants"]
        cp_v = v.get("cel_aos_celpy")
        cp = _fmt_rate(cp_v["docs_per_s"]) if cp_v else "skip"
        print(
            f"{r['n']:<5} | {cp:<8} "
            f"{_fmt_rate(v['cel_aos_c_mat_zc']['docs_per_s']):<9} "
            f"{_fmt_rate(v['cel_aos_c_mat_pack']['docs_per_s']):<9} "
            f"{_fmt_rate(v['cel_soa_numpy']['docs_per_s']):<8} "
            f"{_fmt_rate(v['cel_soa_c_1t']['docs_per_s']):<9} "
            f"{_fmt_rate(v['cel_soa_c_omp']['docs_per_s']):<9}"
        )


def _sweep_grid(
    quick: bool,
) -> tuple[tuple[int, ...], list[tuple[int, int, int]]]:
    ns = (1, 64, 1024) if quick else (1, 16, 128, 1024, 10000)
    qs = (5, 40) if quick else (5, 20, 40, 100)
    return ns, [(q, 4, 768) for q in qs] + [(40, 2, 256)]


def _run_c_only(quick: bool) -> list[dict[str, dict[str, float]]]:
    lib = compile_c_kernels()
    ns, cfgs = _sweep_grid(quick)
    out = []
    for q, k, d in cfgs:
        for n in ns:
            x, specs = make_embeddings(n, d), make_specs(q, k, d)
            sc = build_schema(specs)
            res = _bench_c_variants(x, sc, lib, q, k)
            out.append(valmap(lambda v: _add_docs_per_s(v, n), res))
    return out


def _run_isolated_c(quick: bool) -> list[dict[str, dict[str, float]]]:
    env = {
        **os.environ, "OPENBLAS_NUM_THREADS": "1",
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    cmd = [sys.executable, __file__, "--c-only"]
    if quick:
        cmd.append("--quick")
    proc = subprocess.run(
        cmd, env=env, capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def _collect_provenance() -> dict[str, Any]:
    sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    return {
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "openblas_threads_c_subprocess": "1",
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", "unset"),
        "git_sha": sha,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for quick, full, or isolated C-only sweep."""
    p = argparse.ArgumentParser(description="AoS vs SoA batch benchmark")
    p.add_argument("--quick", action="store_true", help="Run reduced sweep")
    p.add_argument("--c-only", action="store_true", help="Run C99 only")
    p.add_argument("--out", type=Path, default=OUT_JSON, help="JSON out path")
    return p.parse_args()


def _run_full_sweep(quick: bool) -> dict[str, Any]:
    c_rows = _run_isolated_c(quick)
    lib = compile_c_kernels()
    ns, cfgs = _sweep_grid(quick)
    s_rows = [
        run_schema_py_point(n, q, k, d, lib) for (q, k, d) in cfgs for n in ns
    ]
    for row, c_res in zip(s_rows, c_rows, strict=True):
        row["variants"].update(c_res)
    m_rows = [run_mixed_schema_point(n, 20, 768) for n in ns]
    cel_qs = (40,) if quick else (5, 40)
    c2_rows = [run_cel_point(n, q, 768) for q in cel_qs for n in ns]
    return {
        "provenance": _collect_provenance(), "schema_sweep": s_rows,
        "mixed_schema_sweep": m_rows, "cel_stage2_sweep": c2_rows,
    }


def main() -> None:
    """Run AoS vs SoA benchmark sweep, print ASCII tables, and save JSON."""
    args = parse_args()
    if args.c_only:
        print(json.dumps(_run_c_only(args.quick)))
        return
    payload = _run_full_sweep(args.quick)
    _print_schema_table(payload["schema_sweep"])
    _print_mixed_table(payload["mixed_schema_sweep"])
    _print_cel_table(payload["cel_stage2_sweep"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
