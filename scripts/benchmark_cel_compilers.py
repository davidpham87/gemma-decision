#!/usr/bin/env python3
"""Benchmark CEL Compilation Tiers inside `gemma_decision`:
  Tier 0: `cel-python` (`celpy`) row-by-row interpreter
  Tier 1: `eval_fast` (compiled AST closure tree -> NumPy)
  Tier 2: `eval_numpy_compiled` (fused Python-bytecode NumPy expression)
  Tier 3a: `eval_c` (native C99 `gcc -O3 -march=native` over `scores_dict` columns)
  Tier 3b: `eval_c_matrix` (native C99 over contiguous `[N, Q]` float32 matrix, 1T & OpenMP)

Also benchmarks:
  - One-time `gcc` compile latency vs. cached `.so` reload latency
  - `optimize_thresholds` & `optimize_thresholds_cv` speedup (NumPy vs. C-compiled confusion kernel)
  - End-to-end cached Stage 2 (`CompiledSchema` NumPy BLAS + Compiled CEL) on 10,000 Jigsaw docs
  - Bit-exact `0`-diff parity verification across all tiers against `cel-python`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from gemma_decision import (
    CompiledSchema,
    ParamBound,
    ParameterizedCEL,
    fit_binary_head,
    optimize_thresholds,
    optimize_thresholds_cv,
)

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
OUT_JSON = BASE_DIR / "results" / "benchmark_cel_compilers.json"

CEL_SIMPLE_5Q = (
    "(s_severe >= op.t_main || s_obscene >= op.t_main || s_threat >= op.t_main || "
    "s_insult >= op.t_main || s_identity >= op.t_main) ? true : "
    "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
)

CEL_COMPLEX_9Q = (
    "(s_severe >= op.t_hi || s_obscene >= op.t_hi || s_threat >= op.t_thr || "
    "s_insult >= op.t_hi || s_identity >= op.t_id) ? true : "
    "((((s_obscene >= op.t_cor ? 1 : 0) + (s_insult >= op.t_cor ? 1 : 0) + "
    "(s_hostile >= op.t_cor ? 1 : 0) + (s_mockery >= op.t_cor ? 1 : 0) + "
    "(s_extremist >= op.t_cor ? 1 : 0)) >= 2) && "
    "s_wiki_veto < op.t_veto && s_civil_veto < op.t_veto)"
)


def bench_fn(fn, iters: int) -> float:
    """Return average elapsed time in microseconds per call."""
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return ((time.perf_counter() - t0) / iters) * 1e6


def main() -> None:
    # Load real cached Jigsaw 2,000 embeddings & train 5 real fitted heads
    npz = np.load(BASE_DIR / "data" / "jigsaw_2000" / "cached_embeddings.npz")
    ds = json.loads((BASE_DIR / "data" / "jigsaw_2000" / "dataset.json").read_text())
    samples = ds["samples"]
    tr_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    ev_idx = [i for i, s in enumerate(samples) if s["split"] == "eval"]

    X_tr = npz["embs_768"][tr_idx]
    X_ev = npz["embs_768"][ev_idx]
    y_ev = np.array([samples[i]["is_toxic"] for i in ev_idx], dtype=np.int64)

    sub_map = {
        "s_severe": "severe_toxic",
        "s_obscene": "obscene",
        "s_threat": "threat",
        "s_insult": "insult",
        "s_identity": "identity_hate",
    }
    heads = {
        fname: fit_binary_head(X_tr, np.array([samples[i]["labels"][lbl] for i in tr_idx], dtype=np.int64), reg=0.001)
        for fname, lbl in sub_map.items()
    }
    schema_5q = CompiledSchema.compile(heads)
    ev_res = schema_5q.evaluate_embeddings(X_cls=X_ev)
    scores_200_5q = ev_res.scores_for_cel

    # Build 9-feature scores for complex CEL (5 fitted + 4 synthetic/derived realistic scores in [0,1])
    rng = np.random.default_rng(42)
    scores_200_9q = {
        **scores_200_5q,
        "s_hostile": rng.uniform(0.05, 0.99, size=200).astype(np.float32),
        "s_mockery": rng.uniform(0.05, 0.99, size=200).astype(np.float32),
        "s_extremist": rng.uniform(0.01, 0.99, size=200).astype(np.float32),
        "s_wiki_veto": rng.uniform(0.01, 0.95, size=200).astype(np.float32),
        "s_civil_veto": rng.uniform(0.01, 0.95, size=200).astype(np.float32),
    }

    op_5q = {"t_main": 0.54, "t_pair": 0.35}
    op_9q = {"t_hi": 0.72, "t_thr": 0.80, "t_id": 0.80, "t_cor": 0.45, "t_veto": 0.65}

    results: dict[str, Any] = {"tiers": {}, "compile_overhead_ms": {}, "optimizer_speedup": {}, "end_to_end_10k": {}}

    for label, expr, base_scores, op in [
        ("Simple_5Q_CEL", CEL_SIMPLE_5Q, scores_200_5q, op_5q),
        ("Complex_9Q_2of5_Veto_CEL", CEL_COMPLEX_9Q, scores_200_9q, op_9q),
    ]:
        cel_1t = ParameterizedCEL(expr)
        t0 = time.perf_counter()
        cel_1t.compile_c(use_openmp=False, force_rebuild=True)
        cold_c_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        cel_1t.compile_c(use_openmp=False, force_rebuild=False)
        warm_c_ms = (time.perf_counter() - t0) * 1000.0

        cel_omp = ParameterizedCEL(expr)
        cel_omp.compile_c(use_openmp=True, force_rebuild=True)

        # Bit-exact parity verification on 200 samples against real cel-python!
        exact_200, _ = cel_1t.verify_exact(base_scores, op)
        mat_200 = cel_1t.pack_score_matrix(base_scores)
        assert np.array_equal(exact_200, cel_1t.eval_c_matrix(mat_200, op))
        assert np.array_equal(exact_200, cel_omp.eval_c_matrix(mat_200, op))

        results["compile_overhead_ms"][label] = {
            "cold_gcc_compile_ms": round(cold_c_ms, 1),
            "cached_so_load_ms": round(warm_c_ms, 3),
        }

        print("\n" + "=" * 116, flush=True)
        print(f"BENCHMARK: {label} (0-diff verified vs cel-python | cold gcc={cold_c_ms:.1f} ms, cached .so={warm_c_ms:.2f} ms)", flush=True)
        print("=" * 116, flush=True)
        print(
            f"{'Batch B':>8} | {'cel-python':>14} | {'NumPy AST':>14} | {'NumPy Bytecode':>14} | "
            f"{'C99 (dict)':>14} | {'C99 (matrix 1T)':>15} | {'C99 (OpenMP)':>14} | {'Speedup vs celpy':>16}",
            flush=True,
        )
        print("-" * 116, flush=True)

        tier_rows = []
        for B in (1, 16, 200, 10_000):
            idx = np.arange(B) % 200
            sc_b = {k: np.ascontiguousarray(v[idx], dtype=np.float32) for k, v in base_scores.items()}
            mat_b = cel_1t.pack_score_matrix(sc_b)
            op_arr = np.asarray([float(op[k]) for k in cel_1t.op_params], dtype=np.float64)
            out_buf = np.empty(B, dtype=np.int64)

            # Verify 0-diff at B=10,000 across all compiled tiers
            if B == 10_000:
                ref_10k = cel_1t.eval_fast(sc_b, op)
                assert np.array_equal(ref_10k, cel_1t.eval_numpy_compiled(sc_b, op))
                assert np.array_equal(ref_10k, cel_1t.eval_c(sc_b, op))
                assert np.array_equal(ref_10k, cel_1t.eval_c_matrix(mat_b, op_arr, out=out_buf))
                assert np.array_equal(ref_10k, cel_omp.eval_c_matrix(mat_b, op_arr, out=out_buf))

            # Time cel-python directly for B <= 200; extrapolate cleanly for B=10,000 (linear O(B))
            if B <= 200:
                _, celpy_ms_per = cel_1t.eval_celpy(sc_b, op)
                celpy_us_per = celpy_ms_per * 1000.0
            else:
                _, celpy_ms_per = cel_1t.eval_celpy(base_scores, op)
                celpy_us_per = celpy_ms_per * 1000.0

            iters = 500 if B <= 200 else 100
            t_ast = bench_fn(lambda: cel_1t.eval_fast(sc_b, op), iters) / B
            t_pyc = bench_fn(lambda: cel_1t.eval_numpy_compiled(sc_b, op), iters) / B
            t_cdict = bench_fn(lambda: cel_1t.eval_c(sc_b, op, out=out_buf), iters) / B
            t_cmat = bench_fn(lambda: cel_1t.eval_c_matrix(mat_b, op_arr, out=out_buf), iters * 5) / B
            t_comp = bench_fn(lambda: cel_omp.eval_c_matrix(mat_b, op_arr, out=out_buf), iters * 5) / B

            best_c = min(t_cmat, t_comp)
            speedup = celpy_us_per / max(best_c, 1e-9)

            row = {
                "batch_size": B,
                "celpy_us_per_sample": round(celpy_us_per, 2),
                "numpy_ast_us_per_sample": round(t_ast, 4),
                "numpy_bytecode_us_per_sample": round(t_pyc, 4),
                "c_dict_us_per_sample": round(t_cdict, 4),
                "c_matrix_1t_us_per_sample": round(t_cmat, 4),
                "c_matrix_omp_us_per_sample": round(t_comp, 4),
                "speedup_c_vs_celpy": round(speedup, 1),
                "speedup_c_vs_numpy_ast": round(t_ast / max(best_c, 1e-9), 1),
            }
            tier_rows.append(row)
            print(
                f"{B:>8} | {celpy_us_per:11.1f} us | {t_ast:11.4f} us | {t_pyc:11.4f} us | "
                f"{t_cdict:11.4f} us | {t_cmat:12.4f} us | {t_comp:11.4f} us | {speedup:14,.0f}x",
                flush=True,
            )
        results["tiers"][label] = tier_rows

    # -------------------------------------------------------------------------
    # Optimizer Speedup: NumPy vs C-Compiled Confusion Kernel on 6-DOF CV Sweep!
    # -------------------------------------------------------------------------
    cel_6dof_expr = (
        "(s_severe >= op.t_sev || s_obscene >= op.t_obs || s_threat >= op.t_thr || "
        "s_insult >= op.t_ins || s_identity >= op.t_id) ? true : "
        "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
    )
    bnds_6 = {k: ParamBound(0.05, 1.001, group="main") for k in ("t_sev", "t_obs", "t_thr", "t_ins", "t_id")}
    bnds_6["t_pair"] = ParamBound(0.05, 1.001, group="pair")

    cel_np = ParameterizedCEL(cel_6dof_expr)
    cel_cc = ParameterizedCEL(cel_6dof_expr)
    cel_cc.compile_c(use_openmp=False)

    t0 = time.perf_counter()
    p_np, _ = optimize_thresholds(cel_np, scores_200_5q, y_ev, bounds=bnds_6, objective="max_f1", n_restarts=10, max_passes=5)
    opt_np_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_cc, _ = optimize_thresholds(cel_cc, scores_200_5q, y_ev, bounds=bnds_6, objective="max_f1", n_restarts=10, max_passes=5)
    opt_cc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_cv_np, sh_np, _ = optimize_thresholds_cv(cel_np, scores_200_5q, y_ev, bounds=bnds_6, objective="max_f1", n_folds=5)
    cv_np_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_cv_cc, sh_cc, _ = optimize_thresholds_cv(cel_cc, scores_200_5q, y_ev, bounds=bnds_6, objective="max_f1", n_folds=5)
    cv_cc_ms = (time.perf_counter() - t0) * 1000.0

    assert p_np == p_cc, f"Optimizer mismatch: {p_np} vs {p_cc}"
    assert p_cv_np == p_cv_cc, f"CV optimizer mismatch: {p_cv_np} vs {p_cv_cc}"

    results["optimizer_speedup"] = {
        "6dof_coord_ascent_numpy_ms": round(opt_np_ms, 1),
        "6dof_coord_ascent_c_ms": round(opt_cc_ms, 1),
        "6dof_speedup": round(opt_np_ms / opt_cc_ms, 1),
        "6dof_5fold_cv_numpy_ms": round(cv_np_ms, 1),
        "6dof_5fold_cv_c_ms": round(cv_cc_ms, 1),
        "6dof_cv_speedup": round(cv_np_ms / cv_cc_ms, 1),
        "exact_params_match": True,
    }
    print("\n" + "=" * 100, flush=True)
    print("OPERATING-POINT OPTIMIZER SPEEDUP (6-DOF Per-Head CEL on 200 Eval Samples — Exact Same Params!)", flush=True)
    print("=" * 100, flush=True)
    print(f"  Single Optimize (10 restarts): NumPy={opt_np_ms:7.1f} ms -> C-compiled={opt_cc_ms:6.1f} ms ({opt_np_ms/opt_cc_ms:5.1f}x faster!)", flush=True)
    print(f"  5-Fold Eval CV (4 shrinkages): NumPy={cv_np_ms:7.1f} ms -> C-compiled={cv_cc_ms:6.1f} ms ({cv_np_ms/cv_cc_ms:5.1f}x faster!)", flush=True)

    # -------------------------------------------------------------------------
    # End-to-End Cached Stage 2 (CompiledSchema NumPy BLAS + Compiled CEL) on 10,000 docs!
    # -------------------------------------------------------------------------
    N = 10_000
    idx_10k = np.arange(N) % len(X_ev)
    X768_10k = np.ascontiguousarray(X_ev[idx_10k], dtype=np.float32)
    X256_i8_ev = npz["embs_256_i8"][ev_idx]
    sc256_ev = npz["scales_256"][ev_idx]
    X256_10k = np.ascontiguousarray((X256_i8_ev[idx_10k].astype(np.float32) * sc256_ev[idx_10k, None]), dtype=np.float32)

    cel_e2e = ParameterizedCEL(CEL_SIMPLE_5Q)
    cel_e2e.compile_c(use_openmp=False)
    op_e2e_arr = np.asarray([op_5q[k] for k in cel_e2e.op_params], dtype=np.float64)
    out_10k = np.empty(N, dtype=np.int64)

    print("\n" + "=" * 100, flush=True)
    print("END-TO-END STAGE 2 + CEL ON 10,000 CACHED JIGSAW DOCS (5 Fitted Sub-Heads + CEL Tree)", flush=True)
    print("=" * 100, flush=True)
    for tag, Xm in [("768d fp32", X768_10k), ("256d int8->f32", X256_10k)]:
        # Stage 2 BLAS matmul only
        blas_us = bench_fn(lambda: schema_5q.evaluate_embeddings(X_cls=Xm), 20)
        # Stage 2 + C-compiled CEL (packing matrix or direct dict cols)
        def e2e_c():
            r = schema_5q.evaluate_embeddings(X_cls=Xm)
            return cel_e2e.eval_c(r.scores_for_cel, op_5q, out=out_10k)
        def e2e_np():
            r = schema_5q.evaluate_embeddings(X_cls=Xm)
            return cel_e2e.eval_numpy_compiled(r.scores_for_cel, op_5q)

        e2e_np_ms = bench_fn(e2e_np, 20) / 1000.0
        e2e_c_ms = bench_fn(e2e_c, 20) / 1000.0
        blas_ms = blas_us / 1000.0
        # Compare against cel-python extrapolated on 10,000 docs (~18,000 ms!)
        _, celpy_ms_per = cel_e2e.eval_celpy(scores_200_5q, op_5q)
        e2e_celpy_ms = blas_ms + celpy_ms_per * N
        results["end_to_end_10k"][tag] = {
            "stage2_blas_ms": round(blas_ms, 2),
            "e2e_celpy_ms": round(e2e_celpy_ms, 1),
            "e2e_numpy_cel_ms": round(e2e_np_ms, 2),
            "e2e_c_cel_ms": round(e2e_c_ms, 2),
            "e2e_c_docs_per_sec": round(N / (e2e_c_ms / 1000.0), 0),
            "e2e_speedup_vs_celpy": round(e2e_celpy_ms / e2e_c_ms, 0),
        }
        print(
            f"  {tag:<15} | BLAS={blas_ms:5.2f} ms | +cel-python={e2e_celpy_ms:8.1f} ms | "
            f"+NumPy CEL={e2e_np_ms:5.2f} ms | +C99 CEL={e2e_c_ms:5.2f} ms "
            f"({N/(e2e_c_ms/1000.0):,.0f} docs/s, {e2e_celpy_ms/e2e_c_ms:,.0f}x faster!)",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved CEL compiler benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
