#!/usr/bin/env python3
"""Compile and benchmark `batch_decision.c`:
  - Per-item Python ctypes -> MediaPipe C API
  - Option 1: C-side loop -> MediaPipe C API (removes Python FFI loop)
  - Option 2: Compiled C fixed-schema batched scorer (fp32 & direct int8, 768d & 256d)
  - NumPy OpenBLAS GEMM batched scorer
Verifies 100% label stability against native MediaPipe `.head`!
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
)
from mediapipe.tasks.python.decision import decision_maker as dm_mod

from benchmark_batch_throughput_stability import parse_linear_head
from benchmark_c_wrapper_mrl import compress_mrl, make_fast_c_evaluator

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
C_SRC = SCRIPTS_DIR / "batch_decision.c"
SO_OUT = SCRIPTS_DIR / "libbatch_decision.so"
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
EMB_CACHE = BASE_DIR / "data" / "ag_news_270m_embs.npz"
FITTED_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
OUT_JSON = BASE_DIR / "results" / "benchmark_c_batch_wrapper.json"


def compile_c_lib() -> ctypes.CDLL:
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(C_SRC), "-o", str(SO_OUT), "-lm"]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_OUT))

    lib.mp_c_loop_eval_batch_choice.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.mp_c_loop_eval_batch_choice.restype = ctypes.c_int

    lib.fixed_schema_eval_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.fixed_schema_eval_f32.restype = None

    lib.fixed_schema_eval_i8.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.fixed_schema_eval_i8.restype = None
    return lib


def main() -> None:
    clib = compile_c_lib()
    cls_vecs = np.ascontiguousarray(np.load(EMB_CACHE)["cls_vecs"], dtype=np.float32)  # [120, 768]
    head_bytes = FITTED_HEAD.read_bytes()
    classes, W, b = parse_linear_head(head_bytes)  # W: [4, 768], b: [4]

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), max_num_tokens=2048)
    )
    fit_schema = {"topic": ChoiceQuestion(fitted_head=head_bytes)}
    dm.prewarm_schema(fit_schema)

    # 1. Per-item Python ctypes -> MediaPipe C API (120 docs x 1Q)
    py_c_eval = make_fast_c_evaluator(dm, fit_schema)
    native_preds = [py_c_eval(cls_vecs[i], None) for i in range(120)]
    t0 = time.perf_counter()
    for _ in range(5):
        native_preds = [py_c_eval(cls_vecs[i], None) for i in range(120)]
    py_c_us = ((time.perf_counter() - t0) / (5 * 120)) * 1e6

    # 2. Option 1: C-side loop -> MediaPipe C API (eliminates Python FFI per item)
    raw_mp = dm._lib._lib
    eval_ptr = ctypes.cast(raw_mp.MpDecisionMakerEvaluateContextSchema, ctypes.c_void_p).value
    close_ptr = ctypes.cast(raw_mp.MpDecisionMakerCloseSchemaResult, ctypes.c_void_p).value
    q_arr, names, keepalive = dm_mod._build_schema_questions_c(fit_schema)
    res_arr = (dm_mod._MpSchemaQuestionResultC * 1)()

    # warm
    st = clib.mp_c_loop_eval_batch_choice(
        eval_ptr, close_ptr, dm._handle, ctypes.byref(q_arr), 1, ctypes.byref(res_arr),
        cls_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 120,
    )
    assert st == 0
    t0 = time.perf_counter()
    for _ in range(5):
        st = clib.mp_c_loop_eval_batch_choice(
            eval_ptr, close_ptr, dm._handle, ctypes.byref(q_arr), 1, ctypes.byref(res_arr),
            cls_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 120,
        )
    c_loop_us = ((time.perf_counter() - t0) / (5 * 120)) * 1e6
    del keepalive
    dm.close()

    # 3. Option 2: Compiled C Fixed-Schema Batched Scorer on 120 docs (1Q) -> verify exact parity
    out_lbl_120 = np.empty((120, 1), dtype=np.int32)
    out_p_120 = np.empty((120, 1), dtype=np.float32)
    W_c = np.ascontiguousarray(W, dtype=np.float32)
    b_c = np.ascontiguousarray(b, dtype=np.float32)

    clib.fixed_schema_eval_f32(
        cls_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 120, 768,
        W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1, 4, 1.0,
        out_lbl_120.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_p_120.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    t0 = time.perf_counter()
    for _ in range(500):
        clib.fixed_schema_eval_f32(
            cls_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 120, 768,
            W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1, 4, 1.0,
            out_lbl_120.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_p_120.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    c_fixed_1q_us = ((time.perf_counter() - t0) / (500 * 120)) * 1e6
    c_fixed_preds = [classes[j] for j in out_lbl_120[:, 0]]
    exact_agree = sum(a == b_ for a, b_ in zip(native_preds, c_fixed_preds))

    print("=" * 78, flush=True)
    print("A. 120 REAL AG NEWS DOCS x 1 FITTED HEAD (768d fp32)", flush=True)
    print(f"   1) Python ctypes -> MediaPipe C API (per-doc): {py_c_us:8.2f} us/doc (1.0x)", flush=True)
    print(f"   2) Option 1: C loop -> MediaPipe C API:        {c_loop_us:8.2f} us/doc ({py_c_us/c_loop_us:5.1f}x)", flush=True)
    print(f"   3) Option 2: C fixed-schema batch (OpenMP):    {c_fixed_1q_us:8.3f} us/doc ({py_c_us/c_fixed_1q_us:5.1f}x) | parity={exact_agree}/120", flush=True)

    # 4. Large-scale 10,000 docs x 40 4-way heads (400,000 Q-evals): C Fixed-Schema vs NumPy BLAS
    N_BIG, Q_NUM, K = 10_000, 40, 4
    idx_tile = np.arange(N_BIG) % 120
    X768 = np.ascontiguousarray(cls_vecs[idx_tile], dtype=np.float32)
    W768 = np.ascontiguousarray(np.tile(W, (Q_NUM, 1)), dtype=np.float32)  # [160, 768]
    b160 = np.ascontiguousarray(np.tile(b, Q_NUM), dtype=np.float32)

    X256_f32, _ = compress_mrl(X768, 256, False)
    X256_f32 = np.ascontiguousarray(X256_f32, dtype=np.float32)
    X256_i8, sc256 = compress_mrl(X768, 256, True)
    X256_i8 = np.ascontiguousarray(X256_i8, dtype=np.int8)
    sc256 = np.ascontiguousarray(sc256, dtype=np.float32)
    W256 = np.ascontiguousarray(W768[:, :256], dtype=np.float32)

    out_lbl = np.empty((N_BIG, Q_NUM), dtype=np.int32)
    out_pr = np.empty((N_BIG, Q_NUM), dtype=np.float32)

    print("\n" + "=" * 78, flush=True)
    print("B. 10,000 DOCS x 40 4-WAY HEADS (400,000 Q-evals): C Fixed-Schema vs NumPy BLAS", flush=True)

    def bench_c_f32(X, Wm, dim):
        clib.fixed_schema_eval_f32(
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N_BIG, dim,
            Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b160.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Q_NUM, K, 1.0,
            out_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        t0 = time.perf_counter()
        for _ in range(3):
            clib.fixed_schema_eval_f32(
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N_BIG, dim,
                Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b160.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Q_NUM, K, 1.0,
                out_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        return ((time.perf_counter() - t0) / 3) * 1000.0, out_lbl.copy()

    def bench_c_i8(Xi8, sc, Wm, dim):
        clib.fixed_schema_eval_i8(
            Xi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            N_BIG, dim,
            Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b160.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Q_NUM, K, 1.0,
            out_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        t0 = time.perf_counter()
        for _ in range(3):
            clib.fixed_schema_eval_i8(
                Xi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N_BIG, dim,
                Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b160.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Q_NUM, K, 1.0,
                out_lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        return ((time.perf_counter() - t0) / 3) * 1000.0, out_lbl.copy()

    def bench_numpy_blas(X, sc, Wm_T, B=1024):
        res = np.empty((N_BIG, Q_NUM), dtype=np.int32)
        t0 = time.perf_counter()
        for _ in range(3):
            for s in range(0, N_BIG, B):
                e = min(s + B, N_BIG)
                xb = X[s:e]
                if sc is not None:
                    xb = xb.astype(np.float32) * sc[s:e, None]
                res[s:e] = np.argmax((xb @ Wm_T + b160).reshape(e - s, Q_NUM, K), axis=2)
        return ((time.perf_counter() - t0) / 3) * 1000.0, res

    c768_ms, c768_lbl = bench_c_f32(X768, W768, 768)
    np768_ms, np768_lbl = bench_numpy_blas(X768, None, np.ascontiguousarray(W768.T))
    c256_f32_ms, c256_f32_lbl = bench_c_f32(X256_f32, W256, 256)
    np256_f32_ms, np256_f32_lbl = bench_numpy_blas(X256_f32, None, np.ascontiguousarray(W256.T))
    c256_i8_ms, c256_i8_lbl = bench_c_i8(X256_i8, sc256, W256, 256)
    np256_i8_ms, np256_i8_lbl = bench_numpy_blas(X256_i8, sc256, np.ascontiguousarray(W256.T))

    rows = [
        ("C fixed-schema (768d fp32)", c768_ms, float(np.mean(c768_lbl == np768_lbl) * 100)),
        ("NumPy BLAS GEMM (768d fp32, B=1024)", np768_ms, 100.0),
        ("C fixed-schema (256d fp32)", c256_f32_ms, float(np.mean(c256_f32_lbl == np256_f32_lbl) * 100)),
        ("NumPy BLAS GEMM (256d fp32, B=1024)", np256_f32_ms, 100.0),
        ("C fixed-schema (256d int8, 0-copy)", c256_i8_ms, float(np.mean(c256_i8_lbl == np256_i8_lbl) * 100)),
        ("NumPy BLAS GEMM (256d int8, B=1024)", np256_i8_ms, 100.0),
    ]
    for name, ms, agree in rows:
        print(f"   {name:38s}: {ms:7.2f} ms | {ms*1000/N_BIG:6.2f} us/doc | {400_000/(ms/1000)/1e6:5.2f} MQ/s | agree={agree:.4f}%", flush=True)

    out = {
        "single_head_120docs_us_per_doc": {
            "python_ctypes_mediapipe_c": round(py_c_us, 2),
            "c_loop_mediapipe_c": round(c_loop_us, 2),
            "c_fixed_schema_batch": round(c_fixed_1q_us, 3),
            "exact_parity_with_native": f"{exact_agree}/120",
        },
        "scale_10k_x_40q_ms": {name: {"total_ms": round(ms, 2), "mq_per_sec": round(400_000 / (ms / 1000) / 1e6, 2), "agree_pct": agree} for name, ms, agree in rows},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
