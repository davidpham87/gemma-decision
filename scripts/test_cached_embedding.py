#!/usr/bin/env python3
"""Compare DecisionMaker.evaluate_schema against cached-input-embedding scoring
using UniversalEmbedder + numpy (centroid whitening + L2 norm + softmax)."""

import json
import time
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
)
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DATASET_PATH = BASE_DIR / "data" / "benchmark_40q.json"


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def softmax(x: np.ndarray, temp: float = 0.05) -> np.ndarray:
    z = (x - np.max(x)) / temp
    e = np.exp(z)
    return e / np.sum(e)


def embed_vec(ue: UniversalEmbedder, text: str) -> np.ndarray:
    res = ue.embed_text(text)
    return np.asarray(res.embeddings[0].embedding, dtype=np.float32)


def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        ds = json.load(f)

    # Pick 6 representative questions (2 boolean, 2 choice, 2 score) + 1 context
    sample_qs = [ds["questions"][0], ds["questions"][1], ds["questions"][15], ds["questions"][16], ds["questions"][30], ds["questions"][31]]
    ctx_text = ds["contexts"][0]["text"]

    # 1. Ground truth via DecisionMaker.evaluate_schema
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
    t0 = time.perf_counter()
    dm_res = dm.evaluate_schema(ctx_text, schema)
    dm_eval_ms = (time.perf_counter() - t0) * 1000.0
    dm.close()

    # 2. Cached-embedding approach via UniversalEmbedder
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), l2_normalize=True)
    )

    # Pre-embed input context ONCE (this is what gets cached!)
    t0 = time.perf_counter()
    ctx_vec = l2_norm(embed_vec(ue, ctx_text))
    embed_ctx_ms = (time.perf_counter() - t0) * 1000.0

    # Pre-embed question options (prewarm equivalent)
    cached_q_vecs = {}
    for q in sample_qs:
        if q["type"] == "choice":
            vecs = np.stack([embed_vec(ue, f"{q['prompt']}\n{opt}") for opt in q["options"]])
            # Within-question centroid whitening + L2 normalization
            vecs = l2_norm(vecs - vecs.mean(axis=0, keepdims=True))
            cached_q_vecs[q["id"]] = ("choice", [f"opt_{i}" for i in range(len(q["options"]))], vecs)
        elif q["type"] == "score":
            rubric = [q["rubric"][str(i)] for i in range(1, 6)]
            vecs = np.stack([embed_vec(ue, f"{q['prompt']}\n{r}") for r in rubric])
            vecs = l2_norm(vecs - vecs.mean(axis=0, keepdims=True))
            cached_q_vecs[q["id"]] = ("score", [str(i) for i in range(len(rubric))], vecs)
        else:
            pos = embed_vec(ue, f"Yes: {q['prompt']}")
            neg = embed_vec(ue, f"No: {q['prompt']}")
            vecs = np.stack([pos, neg])
            vecs = l2_norm(vecs - vecs.mean(axis=0, keepdims=True))
            cached_q_vecs[q["id"]] = ("boolean", ["True", "False"], vecs)
    ue.close()

    # 3. Score all 6 questions from cached input embedding + benchmark 240Q equivalent
    t0 = time.perf_counter()
    cached_res = {}
    for qid, (qtype, keys, vecs) in cached_q_vecs.items():
        sims = vecs @ ctx_vec
        probs = softmax(sims, temp=0.05)
        cached_res[qid] = (qtype, keys, probs)
    cached_6q_ms = (time.perf_counter() - t0) * 1000.0

    # Simulate 240Q (40x the 6 questions) scoring from cached input embedding
    all_vecs_240 = np.tile(np.vstack([v[2] for v in cached_q_vecs.values()]), (40, 1))  # ~880 option vecs
    t0 = time.perf_counter()
    _ = all_vecs_240 @ ctx_vec
    cached_240q_ms = (time.perf_counter() - t0) * 1000.0

    print("=" * 72)
    print(f"DecisionMaker.evaluate_schema (6Q):      {dm_eval_ms:.2f} ms")
    print(f"UniversalEmbedder.embed_text (1x cache): {embed_ctx_ms:.2f} ms")
    print(f"Cached-embedding scoring (6Q):           {cached_6q_ms:.4f} ms")
    print(f"Cached-embedding scoring (240Q):         {cached_240q_ms:.4f} ms")
    print("-" * 72)

    matches = 0
    for q in sample_qs:
        qid = q["id"]
        qtype, keys, probs = cached_res[qid]
        dm_r = dm_res[qid]
        if qtype == "boolean":
            c_val = bool(probs[0] >= 0.5)
            ok = c_val == dm_r.value
            matches += int(ok)
            print(f"{qid} (boolean): DM={dm_r.value} (p={dm_r.probability_true:.3f}) | Cached={c_val} (p={probs[0]:.3f}) | match={ok}")
        elif qtype == "choice":
            c_key = keys[int(np.argmax(probs))]
            ok = c_key == dm_r.selected_key
            matches += int(ok)
            print(f"{qid} (choice):  DM={dm_r.selected_key} (p={dm_r.probabilities[dm_r.selected_key]:.3f}) | Cached={c_key} (p={np.max(probs):.3f}) | match={ok}")
        else:
            c_key = keys[int(np.argmax(probs))]
            c_exp = float(np.sum(probs * np.arange(len(keys))))
            ok = c_key == dm_r.selected_key
            matches += int(ok)
            print(f"{qid} (score):   DM={dm_r.selected_key} (exp={dm_r.expected_score:.2f}) | Cached={c_key} (exp={c_exp:.2f}) | match={ok}")
    print("-" * 72)
    print(f"Exact label agreement: {matches}/{len(sample_qs)}")


if __name__ == "__main__":
    main()
