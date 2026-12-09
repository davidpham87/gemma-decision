#!/usr/bin/env python3
"""Benchmark calling MediaPipe's native C function `MpDecisionMakerEvaluateContextSchema`
via Python ctypes with different cached MRL embedding sizes (768d, 512d, 256d, 128d, 64d,
fp32 and symmetric int8) using zero-padding to satisfy the native 768d ABI check.

Evaluates on 120 real-world AG News articles for BOTH:
  - Native Zero-Shot ChoiceQuestion
  - Native Fitted-Head ChoiceQuestion (agnews_fitted.head)
and measures exact accuracy, F1, storage bytes, and per-call C-wrapper latency."""

from __future__ import annotations

import ctypes
import json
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
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

from split_decision_pipe import _MpDecisionContextC, _bind_eval_context_schema

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
AG_NEWS_JSON = BASE_DIR / "data" / "ag_news_real.json"
FITTED_HEAD = BASE_DIR / "heads" / "agnews_fitted.head"
OUT_JSON = BASE_DIR / "results" / "benchmark_c_wrapper_mrl.json"

LABELS = ["world", "sports", "business", "sci_tech"]
CRITERIA = {
    "world": "International news, politics, diplomacy, conflicts, and global affairs",
    "sports": "Sports competitions, athletes, teams, games, scores, and tournaments",
    "business": "Finance, stock markets, companies, economy, corporate earnings, and trade",
    "sci_tech": "Science, technology, software, hardware, space, internet, and research",
}
EMB_CACHE = BASE_DIR / "data" / "ag_news_270m_embs.npz"


def compress_mrl(vecs: np.ndarray, dim: int, use_int8: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Truncate to `dim` (MRL), L2-normalize sub-vector, and optionally quantize to symmetric int8."""
    sub = vecs[:, :dim].copy()
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    sub /= np.maximum(norms, 1e-12)
    if not use_int8:
        return sub.astype(np.float32), None
    scales = np.max(np.abs(sub), axis=1, keepdims=True) / 127.0
    scales = np.maximum(scales, 1e-12).astype(np.float32)
    q = np.clip(np.round(sub / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(-1)


def make_fast_c_evaluator(dm: DecisionMaker, schema: dict):
    """Pre-build C question structs once so we measure pure unpack + zero-pad + C call latency."""
    fn = _bind_eval_context_schema(dm)
    q_arr, names, keepalive = dm_mod._build_schema_questions_c(schema)
    n = len(names)
    res_arr = (dm_mod._MpSchemaQuestionResultC * n)()
    err_msg = ctypes.c_char_p()
    buf768 = np.zeros(768, dtype=np.float32)

    def eval_one(vec_stored: np.ndarray, scale: float | None) -> str:
        dim = vec_stored.shape[0]
        if scale is not None:
            buf768[:dim] = vec_stored.astype(np.float32) * scale
        else:
            buf768[:dim] = vec_stored
        if dim < 768:
            buf768[dim:] = 0.0

        ctx_c = _MpDecisionContextC(
            text=None,
            image_bytes=None,
            image_bytes_length=0,
            audio_samples=None,
            audio_samples_length=0,
            embedding=buf768.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            embedding_length=768,
        )
        status = fn(dm._handle, ctypes.byref(ctx_c), q_arr, n, res_arr, ctypes.byref(err_msg))
        if status != 0:
            raise RuntimeError(err_msg.value.decode("utf-8") if err_msg.value else f"status={status}")
        sel = res_arr[0].choice_result.selected_key.decode("utf-8")
        dm._lib.MpDecisionMakerCloseSchemaResult(res_arr, n)
        return sel

    eval_one._keepalive = keepalive  # type: ignore[attr-defined]
    return eval_one


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s = []
    for c in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s)


def main() -> None:
    with open(AG_NEWS_JSON, "r", encoding="utf-8") as f:
        ds = json.load(f)
    test_rows = ds["test"]
    y_true = [LABELS[r["label"]] if isinstance(r["label"], int) else r["label"].lower().replace("/", "_") for r in test_rows]

    if EMB_CACHE.exists():
        npz = np.load(EMB_CACHE)
        qa_vecs, cls_vecs = npz["qa_vecs"], npz["cls_vecs"]
        print(f"Loaded cached embeddings from {EMB_CACHE}", flush=True)
    else:
        print(f"Loaded {len(test_rows)} real AG News test articles. Embedding once with 270M...", flush=True)
        ue = UniversalEmbedder.create_from_options(
            UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
        )
        t0 = time.perf_counter()
        qa_vecs = np.stack([
            np.asarray(ue.embed_text(f"task: question answering | query: {r['text']}").embeddings[0].embedding, dtype=np.float32)
            for r in test_rows
        ])
        cls_vecs = np.stack([
            np.asarray(ue.embed_text(f"task: classification | query: {r['text']}").embeddings[0].embedding, dtype=np.float32)
            for r in test_rows
        ])
        ue.close()
        np.savez(EMB_CACHE, qa_vecs=qa_vecs, cls_vecs=cls_vecs)
        print(f"Embedded 120 articles (qa + cls) in {time.perf_counter() - t0:.1f}s\n", flush=True)

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), max_num_tokens=2048)
    )
    zs_schema = {"topic": ChoiceQuestion(instructions="Classify the news article topic.", criteria=CRITERIA)}
    fit_schema = {"topic": ChoiceQuestion(fitted_head=FITTED_HEAD.read_bytes())}
    dm.prewarm_schema(zs_schema)
    dm.prewarm_schema(fit_schema)

    zs_eval = make_fast_c_evaluator(dm, zs_schema)
    fit_eval = make_fast_c_evaluator(dm, fit_schema)

    # First verify direct un-padded 256d fails cleanly in C API
    direct_256_err = None
    try:
        fn = _bind_eval_context_schema(dm)
        q_arr, names, ka = dm_mod._build_schema_questions_c(zs_schema)
        res_arr = (dm_mod._MpSchemaQuestionResultC * 1)()
        err_msg = ctypes.c_char_p()
        v256 = np.ascontiguousarray(qa_vecs[0, :256], dtype=np.float32)
        ctx_c = _MpDecisionContextC(None, None, 0, None, 0, v256.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 256)
        st = fn(dm._handle, ctypes.byref(ctx_c), q_arr, 1, res_arr, ctypes.byref(err_msg))
        if st != 0:
            direct_256_err = err_msg.value.decode("utf-8") if err_msg.value else f"status={st}"
    except Exception as e:
        direct_256_err = str(e)
    print(f"Direct C call with embedding_length=256: {direct_256_err}\n", flush=True)

    rows = []
    print(f"{'Dim':>4} {'Dtype':>5} {'B/vec':>6} | {'ZS Acc':>7} {'ZS F1':>6} {'ZS us/doc':>10} | {'Fit Acc':>7} {'Fit F1':>6} {'Fit us/doc':>10}", flush=True)
    print("-" * 82, flush=True)

    for dim in (768, 512, 256, 128, 64):
        for use_int8 in (False, True):
            dtype = "int8" if use_int8 else "fp32"
            b_per_vec = dim + 4 if use_int8 else dim * 4

            qa_comp, qa_sc = compress_mrl(qa_vecs, dim, use_int8)
            cls_comp, cls_sc = compress_mrl(cls_vecs, dim, use_int8)

            # Warm 1 pass + time 5 full passes over 120 articles for clean microsecond timing
            _ = [zs_eval(qa_comp[i], float(qa_sc[i]) if qa_sc is not None else None) for i in range(len(test_rows))]
            t0 = time.perf_counter()
            zs_preds = []
            for _ in range(5):
                zs_preds = [zs_eval(qa_comp[i], float(qa_sc[i]) if qa_sc is not None else None) for i in range(len(test_rows))]
            zs_us = ((time.perf_counter() - t0) / (5 * len(test_rows))) * 1e6

            _ = [fit_eval(cls_comp[i], float(cls_sc[i]) if cls_sc is not None else None) for i in range(len(test_rows))]
            t0 = time.perf_counter()
            fit_preds = []
            for _ in range(5):
                fit_preds = [fit_eval(cls_comp[i], float(cls_sc[i]) if cls_sc is not None else None) for i in range(len(test_rows))]
            fit_us = ((time.perf_counter() - t0) / (5 * len(test_rows))) * 1e6

            zs_acc = sum(t == p for t, p in zip(y_true, zs_preds)) / len(y_true) * 100.0
            zs_f1 = macro_f1(y_true, zs_preds)
            fit_acc = sum(t == p for t, p in zip(y_true, fit_preds)) / len(y_true) * 100.0
            fit_f1 = macro_f1(y_true, fit_preds)

            row = {
                "dim": dim,
                "dtype": dtype,
                "bytes_per_vec": b_per_vec,
                "compression": round(3072 / b_per_vec, 1),
                "native_zs_acc": round(zs_acc, 2),
                "native_zs_f1": round(zs_f1, 4),
                "native_zs_us_per_doc": round(zs_us, 1),
                "native_fit_acc": round(fit_acc, 2),
                "native_fit_f1": round(fit_f1, 4),
                "native_fit_us_per_doc": round(fit_us, 1),
            }
            rows.append(row)
            print(
                f"{dim:4d} {dtype:>5} {b_per_vec:6d} | {zs_acc:6.2f}% {zs_f1:6.4f} {zs_us:8.1f} us | "
                f"{fit_acc:6.2f}% {fit_f1:6.4f} {fit_us:8.1f} us",
                flush=True,
            )

    dm.close()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"direct_256d_error": direct_256_err, "results": rows}, f, indent=2)
    print(f"\nSaved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
