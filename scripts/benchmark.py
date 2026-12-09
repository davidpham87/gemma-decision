#!/usr/bin/env python3
"""Benchmark MediaPipe Decision Maker speed with EmbeddingGemma 2 on 40 questions (>8k tokens)."""

import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path
from typing import Dict, Any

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
DEFAULT_MODEL = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DEFAULT_DATASET = BASE_DIR / "data" / "benchmark_40q.json"
DEFAULT_RESULTS = BASE_DIR / "results" / "benchmark_results.json"


def build_schema_and_count_tokens(questions_data: list[dict[str, Any]]):
    """Build a MediaPipe Decision Maker schema dict and compute exact tiktoken counts."""
    enc = tiktoken.get_encoding("cl100k_base")
    schema: Dict[str, Any] = {}
    per_question_tokens = []
    type_counts = {"boolean": 0, "choice": 0, "score": 0}

    for q in questions_data:
        qid = q["id"]
        qtype = q["type"]
        type_counts[qtype] = type_counts.get(qtype, 0) + 1

        if qtype == "boolean":
            schema[qid] = BooleanQuestion(condition=q["prompt"])
            full_text = q["prompt"]
        elif qtype == "choice":
            criteria = {f"opt_{i}": opt for i, opt in enumerate(q["options"])}
            schema[qid] = ChoiceQuestion(instructions=q["prompt"], criteria=criteria)
            full_text = q["prompt"] + "\n" + "\n".join(q["options"])
        elif qtype == "score":
            rubric = [q["rubric"][str(i)] for i in range(1, 6)]
            schema[qid] = ScoreQuestion(instructions=q["prompt"], rubric=rubric)
            full_text = q["prompt"] + "\n" + "\n".join(rubric)
        else:
            raise ValueError(f"Unsupported question type: {qtype}")

        per_question_tokens.append(len(enc.encode(full_text)))

    return schema, per_question_tokens, type_counts


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_benchmark(
    model_path: Path,
    dataset_path: Path,
    results_path: Path,
    max_num_tokens: int = 2048,
    num_contexts: int | None = None,
    skip_cold: bool = False,
) -> dict[str, Any]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions_data = dataset["questions"]
    contexts = dataset["contexts"][:num_contexts] if num_contexts else dataset["contexts"]
    enc = tiktoken.get_encoding("cl100k_base")

    schema, q_tokens, type_counts = build_schema_and_count_tokens(questions_data)
    total_q_tokens = sum(q_tokens)
    context_tokens = [len(enc.encode(c["text"])) for c in contexts]

    print("=" * 72)
    print("MediaPipe Decision Maker — EmbeddingGemma 2 Speed Benchmark")
    print("=" * 72)
    print(f"Model:            {model_path.name} ({model_path.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"Dataset:          {dataset_path.name} ({len(questions_data)} questions, {len(contexts)} contexts)")
    print(f"Question types:   {type_counts}")
    print(f"40-Q token count: {total_q_tokens:,} tokens (tiktoken cl100k_base; min={min(q_tokens)}, max={max(q_tokens)}, avg={total_q_tokens / len(q_tokens):.1f})")
    print(f"Context tokens:   total={sum(context_tokens):,}, avg={sum(context_tokens) / len(context_tokens):.1f} per context")
    print(f"max_num_tokens:   {max_num_tokens}")
    print("-" * 72)

    assert len(schema) == 40, f"Expected 40 questions, got {len(schema)}"
    assert total_q_tokens > 8000, f"Expected >8000 tokens across 40 questions, got {total_q_tokens}"

    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        max_num_tokens=max_num_tokens,
    )

    # 1. Optional: measure model load + cold evaluate_schema (no prewarm)
    cold_load_ms = None
    cold_eval_ms = None
    if not skip_cold:
        t0 = time.perf_counter()
        dm_cold = DecisionMaker.create_from_options(options)
        cold_load_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _ = dm_cold.evaluate_schema(contexts[0]["text"], schema)
        cold_eval_ms = (time.perf_counter() - t0) * 1000.0
        dm_cold.close()
        print(f"[Cold]  Model load: {cold_load_ms:.1f} ms | First evaluate_schema (40 Qs, no prewarm): {cold_eval_ms:.1f} ms", flush=True)

    # 2. Fresh instance: measure model load + prewarm_schema + warm evaluate_schema across all contexts
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(options)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Warm]  Model load: {load_ms:.1f} ms | prewarm_schema (40 Qs, {total_q_tokens:,} tokens): {prewarm_ms:.1f} ms", flush=True)

    warm_latencies_ms = []
    sample_outputs = {}
    for idx, ctx in enumerate(contexts):
        t0 = time.perf_counter()
        res = dm.evaluate_schema(ctx["text"], schema)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        warm_latencies_ms.append(elapsed_ms)
        if idx == 0:
            res_map = res if isinstance(res, dict) else getattr(res, "results", {})
            for qid in ("q01", "q16", "q31"):
                if qid in res_map:
                    sample_outputs[qid] = str(res_map[qid])
        print(f"  Context {idx + 1:02d}/{len(contexts):02d} ({context_tokens[idx]:3d} tok): {elapsed_ms:7.2f} ms  ({elapsed_ms / 40.0:.2f} ms/question)", flush=True)

    dm.close()

    mean_ms = statistics.mean(warm_latencies_ms)
    median_ms = statistics.median(warm_latencies_ms)
    p95_ms = percentile(warm_latencies_ms, 95)
    min_ms = min(warm_latencies_ms)
    max_ms = max(warm_latencies_ms)
    total_warm_s = sum(warm_latencies_ms) / 1000.0
    q_per_sec = (len(contexts) * 40) / total_warm_s
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    speedup = (cold_eval_ms / mean_ms) if cold_eval_ms is not None else (prewarm_ms / mean_ms)

    print("-" * 72)
    print(f"Warm evaluate_schema (40 Qs / call, {len(contexts)} calls):")
    print(f"  Mean:   {mean_ms:.2f} ms  ({mean_ms / 40.0:.2f} ms/question)")
    print(f"  Median: {median_ms:.2f} ms  ({median_ms / 40.0:.2f} ms/question)")
    print(f"  Min:    {min_ms:.2f} ms | P95: {p95_ms:.2f} ms | Max: {max_ms:.2f} ms")
    print(f"  Throughput: {q_per_sec:.1f} questions/sec | Speedup vs Cold/Prewarm: {speedup:.1f}x")
    print(f"  Peak RSS:   {peak_rss_mb:.1f} MiB")
    print("=" * 72, flush=True)

    results = {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
        "config": {
            "model_path": str(model_path),
            "model_size_bytes": model_path.stat().st_size,
            "dataset_path": str(dataset_path),
            "max_num_tokens": max_num_tokens,
            "num_questions": len(schema),
            "question_types": type_counts,
            "total_question_tokens_cl100k": total_q_tokens,
            "min_question_tokens_cl100k": min(q_tokens),
            "max_question_tokens_cl100k": max(q_tokens),
            "num_contexts": len(contexts),
            "total_context_tokens_cl100k": sum(context_tokens),
        },
        "timings_ms": {
            "cold_load_ms": round(cold_load_ms, 2) if cold_load_ms is not None else None,
            "cold_evaluate_schema_40q_ms": round(cold_eval_ms, 2) if cold_eval_ms is not None else None,
            "warm_load_ms": round(load_ms, 2),
            "prewarm_schema_40q_ms": round(prewarm_ms, 2),
            "warm_evaluate_schema_40q_runs_ms": [round(x, 2) for x in warm_latencies_ms],
            "warm_mean_ms": round(mean_ms, 2),
            "warm_median_ms": round(median_ms, 2),
            "warm_p95_ms": round(p95_ms, 2),
            "warm_min_ms": round(min_ms, 2),
            "warm_max_ms": round(max_ms, 2),
            "warm_ms_per_question": round(mean_ms / 40.0, 3),
        },
        "throughput": {
            "questions_per_sec": round(q_per_sec, 2),
            "prewarm_speedup_vs_cold": round(speedup, 2),
            "peak_rss_mib": round(peak_rss_mb, 2),
        },
        "sample_outputs_context_0": sample_outputs,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved detailed results to {results_path}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--max-num-tokens", type=int, default=2048)
    parser.add_argument("--num-contexts", type=int, default=None)
    parser.add_argument("--skip-cold", action="store_true", help="Skip the separate un-prewarmed cold run")
    args = parser.parse_args()
    run_benchmark(
        model_path=args.model,
        dataset_path=args.dataset,
        results_path=args.output,
        max_num_tokens=args.max_num_tokens,
        num_contexts=args.num_contexts,
        skip_cold=args.skip_cold,
    )


if __name__ == "__main__":
    main()
