#!/usr/bin/env python3
"""Benchmark 240 questions with MediaPipe Decision Maker (EmbeddingGemma 2)
and measure how input context length vs. number of questions impacts latency."""

import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any, Dict

import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
OUT_DATASET = BASE_DIR / "data" / "benchmark_240q.json"
OUT_RESULTS = BASE_DIR / "results" / "benchmark_240q_results.json"


def build_240q_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)

    entries = []
    for article in squad["data"]:
        topic = article["title"].replace("_", " ")
        for para in article["paragraphs"]:
            ctx = para["context"].strip()
            qas = para.get("qas", [])
            if len(ctx) > 300 and qas:
                entries.append((topic, ctx, qas[0]["question"].strip()))

    questions = []
    for i in range(240):
        topic, ctx, q_text = entries[i % len(entries)]
        qid = f"q{i + 1:03d}"
        excerpt = ctx[:220]
        if i < 90:
            prompt = f"Topic: {topic}. Does the passage answer '{q_text}'? Ref: {excerpt}"
            questions.append({"id": qid, "type": "boolean", "topic": topic, "prompt": prompt})
        elif i < 180:
            alt1 = entries[(i + 13) % len(entries)][0]
            alt2 = entries[(i + 29) % len(entries)][0]
            prompt = f"Topic: {topic}. Classify relation to '{q_text}'."
            options = [
                f"A) Directly answers {topic}: {q_text}",
                f"B) Primarily about {alt1}",
                f"C) Primarily about {alt2}",
                f"D) Unrelated to {topic}",
            ]
            questions.append({"id": qid, "type": "choice", "topic": topic, "prompt": prompt, "options": options})
        else:
            prompt = f"Topic: {topic}. Score coverage of '{q_text}' (1-5)."
            rubric = {
                "1": f"Unrelated to {topic}.",
                "2": f"Tangential mention of {topic}.",
                "3": f"Partial coverage of {topic}.",
                "4": f"Strong evidence for {topic}.",
                "5": f"Direct answer for {topic}: {q_text}",
            }
            questions.append({"id": qid, "type": "score", "topic": topic, "prompt": prompt, "rubric": rubric})

    # Build 5 test contexts of increasing length (~150, ~400, ~800, ~1200, ~1800 tokens)
    enc = tiktoken.get_encoding("cl100k_base")
    pool_texts = [e[1] for e in entries[300:340]]
    target_lengths = [150, 400, 800, 1200, 1800]
    contexts = []
    for idx, target in enumerate(target_lengths):
        buf = ""
        j = idx * 4
        while len(enc.encode(buf)) < target and j < len(pool_texts):
            buf = (buf + "\n\n" + pool_texts[j]).strip()
            j += 1
        toks = enc.encode(buf)[:target]
        text = enc.decode(toks)
        contexts.append({"id": f"ctx_{target}tok", "target_tokens": target, "actual_tokens": len(toks), "text": text})

    with open(OUT_DATASET, "w", encoding="utf-8") as f:
        json.dump({"num_questions": len(questions), "questions": questions, "contexts": contexts}, f, indent=2)

    return questions, contexts


def build_schema(questions_data: list[dict[str, Any]]) -> tuple[Dict[str, Any], int]:
    enc = tiktoken.get_encoding("cl100k_base")
    schema: Dict[str, Any] = {}
    total_tokens = 0
    for q in questions_data:
        qid = q["id"]
        if q["type"] == "boolean":
            schema[qid] = BooleanQuestion(condition=q["prompt"])
            total_tokens += len(enc.encode(q["prompt"]))
        elif q["type"] == "choice":
            criteria = {f"opt_{i}": opt for i, opt in enumerate(q["options"])}
            schema[qid] = ChoiceQuestion(instructions=q["prompt"], criteria=criteria)
            total_tokens += len(enc.encode(q["prompt"] + "\n" + "\n".join(q["options"])))
        else:
            rubric = [q["rubric"][str(i)] for i in range(1, 6)]
            schema[qid] = ScoreQuestion(instructions=q["prompt"], rubric=rubric)
            total_tokens += len(enc.encode(q["prompt"] + "\n" + "\n".join(rubric)))
    return schema, total_tokens


def main() -> None:
    questions, contexts = build_240q_dataset()
    schema, total_q_tokens = build_schema(questions)

    print("=" * 74, flush=True)
    print(f"EmbeddingGemma 2 Decision Maker — 240Q & Context-Length Benchmark", flush=True)
    print(f"Questions: {len(schema)} (90 Boolean, 90 Choice, 60 Score) | Total Q tokens: {total_q_tokens:,}", flush=True)
    print("=" * 74, flush=True)

    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        max_num_tokens=2048,
    )
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(options)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Load: {load_ms:.1f} ms | prewarm_schema (240Q, {total_q_tokens:,} tok): {prewarm_ms:.1f} ms", flush=True)

    # Evaluate across increasing input context lengths
    ctx_results = []
    for ctx in contexts:
        t0 = time.perf_counter()
        res = dm.evaluate_schema(ctx["text"], schema)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_res = len(res) if isinstance(res, dict) else 0
        qps = 240.0 / (elapsed_ms / 1000.0)
        ctx_results.append({
            "context_tokens": ctx["actual_tokens"],
            "latency_ms": round(elapsed_ms, 2),
            "ms_per_question": round(elapsed_ms / 240.0, 2),
            "questions_per_sec": round(qps, 2),
            "returned_answers": n_res,
        })
        print(
            f"  Input {ctx['actual_tokens']:4d} tok -> {elapsed_ms:8.2f} ms "
            f"({elapsed_ms / 240.0:5.2f} ms/Q, {qps:5.1f} Q/s, {n_res} answers)",
            flush=True,
        )

    dm.close()
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"Peak RSS: {peak_rss_mb:.1f} MiB", flush=True)

    out = {
        "num_questions": len(schema),
        "total_question_tokens_cl100k": total_q_tokens,
        "max_num_tokens": 2048,
        "load_ms": round(load_ms, 2),
        "prewarm_ms": round(prewarm_ms, 2),
        "peak_rss_mib": round(peak_rss_mb, 2),
        "context_length_scaling": ctx_results,
    }
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_RESULTS, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {OUT_RESULTS}", flush=True)


if __name__ == "__main__":
    main()
