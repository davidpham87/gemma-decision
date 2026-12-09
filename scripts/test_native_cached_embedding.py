#!/usr/bin/env python3
"""Split embedding generation from DecisionMaker schema evaluation using the native C API
`MpDecisionMakerEvaluateContextSchema` with `MpDecisionContext.embedding`."""

import ctypes
import json
import time
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    BooleanResult,
    ChoiceQuestion,
    ChoiceResult,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
    ScoreResult,
)
from mediapipe.tasks.python.decision import decision_maker as dm_mod
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DATASET_PATH = BASE_DIR / "data" / "benchmark_40q.json"


class _MpDecisionContextC(ctypes.Structure):
    """Matches `struct MpDecisionContext` in mediapipe/tasks/c/decision/decision_maker/decision_maker.h."""

    _fields_ = [
        ("text", ctypes.c_char_p),
        ("image_bytes", ctypes.POINTER(ctypes.c_ubyte)),
        ("image_bytes_length", ctypes.c_int),
        ("audio_samples", ctypes.POINTER(ctypes.c_float)),
        ("audio_samples_length", ctypes.c_int),
        ("embedding", ctypes.POINTER(ctypes.c_float)),
        ("embedding_length", ctypes.c_int),
    ]


def evaluate_schema_with_embedding(dm: DecisionMaker, embedding: np.ndarray, questions: dict):
    """Call native MpDecisionMakerEvaluateContextSchema with a precomputed float32 embedding."""
    emb = np.ascontiguousarray(embedding, dtype=np.float32)
    ctx_c = _MpDecisionContextC(
        text=None,
        image_bytes=None,
        image_bytes_length=0,
        audio_samples=None,
        audio_samples_length=0,
        embedding=emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        embedding_length=emb.size,
    )

    # Bind C function once on the underlying shared library
    lib = dm._lib
    if not hasattr(lib, "_bound_eval_ctx_schema"):
        fn = lib._lib.MpDecisionMakerEvaluateContextSchema
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_MpDecisionContextC),
            ctypes.POINTER(dm_mod._MpSchemaQuestionC),
            ctypes.c_int,
            ctypes.POINTER(dm_mod._MpSchemaQuestionResultC),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        fn.restype = ctypes.c_int
        lib._bound_eval_ctx_schema = fn

    q_arr, names, keepalive = dm_mod._build_schema_questions_c(questions)
    n = len(names)
    res_arr = (dm_mod._MpSchemaQuestionResultC * n)()
    err_msg = ctypes.c_char_p()

    status = lib._bound_eval_ctx_schema(
        dm._handle,
        ctypes.byref(ctx_c),
        q_arr,
        n,
        res_arr,
        ctypes.byref(err_msg),
    )
    del keepalive
    if status != 0:
        msg = err_msg.value.decode("utf-8") if err_msg.value else f"status={status}"
        raise RuntimeError(f"MpDecisionMakerEvaluateContextSchema failed: {msg}")

    try:
        out = {}
        for i, name in enumerate(names):
            q_type = res_arr[i].question_type
            if q_type == dm_mod._MP_QUESTION_TYPE_BOOLEAN:
                b = res_arr[i].boolean_result
                out[name] = BooleanResult(
                    value=b.value,
                    probability_true=b.probability_true,
                    confidence=b.confidence,
                )
            elif q_type == dm_mod._MP_QUESTION_TYPE_CHOICE:
                c = res_arr[i].choice_result
                probs = {c.keys[j].decode("utf-8"): c.probabilities[j] for j in range(c.count)}
                sel = c.selected_key.decode("utf-8") if c.selected_key else ""
                out[name] = ChoiceResult(
                    selected_key=sel,
                    probabilities=probs,
                    confidence=c.confidence,
                    prediction_set=dm_mod._compute_prediction_set(probs),
                )
            elif q_type == dm_mod._MP_QUESTION_TYPE_SCORE:
                s = res_arr[i].score_result
                probs = [s.probabilities[j] for j in range(s.count)]
                sel = s.selected_key.decode("utf-8") if s.selected_key else ""
                out[name] = ScoreResult(
                    expected_score=s.expected_score,
                    probabilities=probs,
                    confidence=s.confidence,
                    selected_key=sel,
                )
        return out
    finally:
        lib.MpDecisionMakerCloseSchemaResult(res_arr, n)


def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        ds = json.load(f)

    sample_qs = [
        ds["questions"][0],
        ds["questions"][1],
        ds["questions"][15],
        ds["questions"][16],
        ds["questions"][30],
        ds["questions"][31],
    ]
    ctx_text = ds["contexts"][0]["text"]

    schema = {}
    for q in sample_qs:
        if q["type"] == "boolean":
            schema[q["id"]] = BooleanQuestion(condition=q["prompt"])
        elif q["type"] == "choice":
            schema[q["id"]] = ChoiceQuestion(
                instructions=q["prompt"],
                criteria={f"opt_{i}": opt for i, opt in enumerate(q["options"])},
            )
        else:
            schema[q["id"]] = ScoreQuestion(
                instructions=q["prompt"],
                rubric=[q["rubric"][str(i)] for i in range(1, 6)],
            )

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), max_num_tokens=2048)
    )
    dm.prewarm_schema(schema)

    # 1. Baseline: native evaluate_schema(text)
    t0 = time.perf_counter()
    dm_ref = dm.evaluate_schema(ctx_text, schema)
    dm_text_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Baseline evaluate_schema(text) [6Q]: {dm_text_ms:.2f} ms", flush=True)

    # 2. Precompute input embeddings with UniversalEmbedder under candidate prompt prefixes
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), l2_normalize=True)
    )
    candidates = {
        "raw": ctx_text,
        "classification": f"task: classification | query: {ctx_text}",
        "question_answering": f"task: question answering | query: {ctx_text}",
        "search_result": f"task: search result | query: {ctx_text}",
        "fact_checking": f"task: fact checking | query: {ctx_text}",
    }
    embeddings = {}
    for label, prompt_str in candidates.items():
        t0 = time.perf_counter()
        vec = np.asarray(ue.embed_text(prompt_str).embeddings[0].embedding, dtype=np.float32)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        embeddings[label] = vec
        print(f"UniversalEmbedder [{label:18s}]: {embed_ms:.2f} ms (dim={vec.size})", flush=True)
    ue.close()

    # 3. Call native MpDecisionMakerEvaluateContextSchema with each precomputed embedding
    for label, vec in embeddings.items():
        t0 = time.perf_counter()
        res = evaluate_schema_with_embedding(dm, vec, schema)
        eval_ms = (time.perf_counter() - t0) * 1000.0

        print("=" * 72, flush=True)
        print(f"MpDecisionMakerEvaluateContextSchema(embedding='{label}'): {eval_ms:.4f} ms", flush=True)
        max_abs_diff = 0.0
        exact_matches = 0
        for q in sample_qs:
            qid = q["id"]
            r_ref = dm_ref[qid]
            r_emb = res[qid]
            if q["type"] == "boolean":
                diff = abs(r_ref.probability_true - r_emb.probability_true)
                ok = r_ref.value == r_emb.value
                print(f"  {qid} (bool):   ref={r_ref.value}({r_ref.probability_true:.6f}) vs emb={r_emb.value}({r_emb.probability_true:.6f}) | diff={diff:.2e}")
            elif q["type"] == "choice":
                diff = max(abs(r_ref.probabilities[k] - r_emb.probabilities[k]) for k in r_ref.probabilities)
                ok = r_ref.selected_key == r_emb.selected_key
                print(f"  {qid} (choice): ref={r_ref.selected_key}({r_ref.probabilities[r_ref.selected_key]:.6f}) vs emb={r_emb.selected_key}({r_emb.probabilities[r_emb.selected_key]:.6f}) | diff={diff:.2e}")
            else:
                diff = abs(r_ref.expected_score - r_emb.expected_score)
                ok = r_ref.selected_key == r_emb.selected_key
                print(f"  {qid} (score):  ref={r_ref.selected_key}({r_ref.expected_score:.6f}) vs emb={r_emb.selected_key}({r_emb.expected_score:.6f}) | diff={diff:.2e}")
            max_abs_diff = max(max_abs_diff, diff)
            exact_matches += int(ok)
        print(f"  --> Exact label matches: {exact_matches}/{len(sample_qs)} | max_abs_diff={max_abs_diff:.2e}", flush=True)

    dm.close()


if __name__ == "__main__":
    main()
