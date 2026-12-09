"""Exact MediaPipe C API 2-stage pipe (`MpDecisionMakerEvaluateContextSchema`).

Use when you need strict 0.00e+00 bit-for-bit parity with native MediaPipe
`DecisionMaker.evaluate_schema` while still feeding cached EmbeddingGemma 2 vectors.
For high-throughput batched inference (>100,000 docs/sec), prefer `CompiledSchema`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Mapping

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


class _MpDecisionContextC(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("image_bytes", ctypes.POINTER(ctypes.c_ubyte)),
        ("image_bytes_length", ctypes.c_int),
        ("audio_samples", ctypes.POINTER(ctypes.c_float)),
        ("audio_samples_length", ctypes.c_int),
        ("embedding", ctypes.POINTER(ctypes.c_float)),
        ("embedding_length", ctypes.c_int),
    ]


class NativeCachedDecisionPipe:
    """Wraps MediaPipe `DecisionMaker` to evaluate prewarmed schemas on cached embeddings."""

    def __init__(self, model_path: str | Path, max_num_tokens: int = 2048) -> None:
        self.model_path = Path(model_path)
        self._dm = DecisionMaker.create_from_options(
            DecisionMakerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                max_num_tokens=max_num_tokens,
            )
        )
        self._fn = self._dm._lib._lib.MpDecisionMakerEvaluateContextSchema
        self._fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_MpDecisionContextC),
            ctypes.POINTER(dm_mod._MpSchemaQuestionC),
            ctypes.c_int,
            ctypes.POINTER(dm_mod._MpSchemaQuestionResultC),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._fn.restype = ctypes.c_int
        self._closed = False

    def __enter__(self) -> "NativeCachedDecisionPipe":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._dm.close()
            self._closed = True

    def prewarm_schema(self, schema: Mapping[str, Any]) -> None:
        self._dm.prewarm_schema(dict(schema))

    def _eval_subset(self, embedding: np.ndarray, questions: Mapping[str, Any]) -> dict[str, Any]:
        if not questions:
            return {}
        emb = np.ascontiguousarray(embedding, dtype=np.float32).reshape(-1)
        if emb.size < 768:
            padded = np.zeros(768, dtype=np.float32)
            padded[: emb.size] = emb
            emb = padded
        ctx_c = _MpDecisionContextC(
            text=None,
            image_bytes=None,
            image_bytes_length=0,
            audio_samples=None,
            audio_samples_length=0,
            embedding=emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            embedding_length=emb.size,
        )
        q_arr, names, keepalive = dm_mod._build_schema_questions_c(questions)
        n = len(names)
        res_arr = (dm_mod._MpSchemaQuestionResultC * n)()
        err_msg = ctypes.c_char_p()

        status = self._fn(self._dm._handle, ctypes.byref(ctx_c), q_arr, n, res_arr, ctypes.byref(err_msg))
        del keepalive
        if status != 0:
            msg = err_msg.value.decode("utf-8") if err_msg.value else f"status={status}"
            raise RuntimeError(f"MpDecisionMakerEvaluateContextSchema failed: {msg}")

        try:
            out: dict[str, Any] = {}
            for i, name in enumerate(names):
                q_type = res_arr[i].question_type
                if q_type == dm_mod._MP_QUESTION_TYPE_BOOLEAN:
                    b = res_arr[i].boolean_result
                    out[name] = BooleanResult(b.value, b.probability_true, b.confidence)
                elif q_type == dm_mod._MP_QUESTION_TYPE_CHOICE:
                    c = res_arr[i].choice_result
                    probs = {c.keys[j].decode("utf-8"): c.probabilities[j] for j in range(c.count)}
                    sel = c.selected_key.decode("utf-8") if c.selected_key else ""
                    out[name] = ChoiceResult(sel, probs, c.confidence, dm_mod._compute_prediction_set(probs))
                elif q_type == dm_mod._MP_QUESTION_TYPE_SCORE:
                    s = res_arr[i].score_result
                    probs = [s.probabilities[j] for j in range(s.count)]
                    sel = s.selected_key.decode("utf-8") if s.selected_key else ""
                    out[name] = ScoreResult(s.expected_score, probs, s.confidence, sel)
            return out
        finally:
            self._dm._lib.MpDecisionMakerCloseSchemaResult(res_arr, n)

    def evaluate_cached(
        self,
        schema: Mapping[str, Any],
        cls_embedding: np.ndarray | None = None,
        qa_embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate a prewarmed MediaPipe schema using precomputed `cls`/`qa` vectors."""
        qa_qs: dict[str, Any] = {}
        cls_qs: dict[str, Any] = {}
        for k, q in schema.items():
            if isinstance(q, ChoiceQuestion):
                (cls_qs if (q.fitted_head is not None or q.examples is not None) else qa_qs)[k] = q
            elif isinstance(q, ScoreQuestion):
                cls_qs[k] = q
            elif isinstance(q, BooleanQuestion):
                (cls_qs if (q.fitted_head is not None or (q.positive_examples and q.negative_examples)) else qa_qs)[k] = q
            else:
                raise TypeError(f"Unsupported MediaPipe question type: {type(q)}")

        res: dict[str, Any] = {}
        if qa_qs:
            if qa_embedding is None:
                raise ValueError("`qa_embedding` required for zero-shot Choice/Boolean questions.")
            res.update(self._eval_subset(qa_embedding, qa_qs))
        if cls_qs:
            if cls_embedding is None:
                raise ValueError("`cls_embedding` required for Score/fitted questions.")
            res.update(self._eval_subset(cls_embedding, cls_qs))
        return {k: res[k] for k in schema}
