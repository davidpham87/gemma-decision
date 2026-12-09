#!/usr/bin/env python3
"""Benchmark 80Q scaling with sequential, asyncio/threaded, and multi-process (multi-core) execution."""

import argparse
import asyncio
import json
import os
import resource
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
DEFAULT_MODEL = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DEFAULT_DATASET = BASE_DIR / "data" / "benchmark_80q.json"
DEFAULT_RESULTS = BASE_DIR / "results" / "benchmark_80q_scaling.json"


def build_schema(questions_data: list[dict[str, Any]]) -> Dict[str, Any]:
    schema: Dict[str, Any] = {}
    for q in questions_data:
        qid = q["id"]
        qtype = q["type"]
        if qtype == "boolean":
            schema[qid] = BooleanQuestion(condition=q["prompt"])
        elif qtype == "choice":
            criteria = {f"opt_{i}": opt for i, opt in enumerate(q["options"])}
            schema[qid] = ChoiceQuestion(instructions=q["prompt"], criteria=criteria)
        elif qtype == "score":
            rubric = [q["rubric"][str(i)] for i in range(1, 6)]
            schema[qid] = ScoreQuestion(instructions=q["prompt"], rubric=rubric)
        else:
            raise ValueError(f"Unsupported question type: {qtype}")
    return schema


def count_tokens(questions_data: list[dict[str, Any]]) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    total = 0
    for q in questions_data:
        if q["type"] == "boolean":
            txt = q["prompt"]
        elif q["type"] == "choice":
            txt = q["prompt"] + "\n" + "\n".join(q["options"])
        else:
            txt = q["prompt"] + "\n" + "\n".join(q["rubric"][str(i)] for i in range(1, 6))
        total += len(enc.encode(txt))
    return total


def _worker_process_run(args: tuple[str, list[dict[str, Any]], list[str], int]) -> dict[str, Any]:
    """Run in a separate process: load model, prewarm 80Q schema, evaluate assigned contexts."""
    model_path, questions_data, context_texts, max_num_tokens = args
    schema = build_schema(questions_data)
    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        max_num_tokens=max_num_tokens,
    )
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(options)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0

    t_eval_start = time.perf_counter()
    latencies = []
    for txt in context_texts:
        t1 = time.perf_counter()
        _ = dm.evaluate_schema(txt, schema)
        latencies.append((time.perf_counter() - t1) * 1000.0)
    eval_wall_ms = (time.perf_counter() - t_eval_start) * 1000.0
    dm.close()

    return {
        "pid": os.getpid(),
        "load_ms": round(load_ms, 2),
        "prewarm_ms": round(prewarm_ms, 2),
        "eval_wall_ms": round(eval_wall_ms, 2),
        "latencies_ms": [round(x, 2) for x in latencies],
        "num_contexts": len(context_texts),
    }


async def run_async_threaded(dm: DecisionMaker, schema: Dict[str, Any], contexts: list[str], workers: int) -> dict[str, Any]:
    """Evaluate contexts concurrently using asyncio + ThreadPoolExecutor on a single DecisionMaker."""
    loop = asyncio.get_running_loop()
    per_call_ms: list[float] = []

    def _eval_one(txt: str) -> float:
        t0 = time.perf_counter()
        _ = dm.evaluate_schema(txt, schema)
        return (time.perf_counter() - t0) * 1000.0

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [loop.run_in_executor(pool, _eval_one, txt) for txt in contexts]
        per_call_ms = await asyncio.gather(*tasks)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    total_q = len(contexts) * len(schema)
    return {
        "workers": workers,
        "wall_ms": round(wall_ms, 2),
        "mean_call_ms": round(statistics.mean(per_call_ms), 2),
        "median_call_ms": round(statistics.median(per_call_ms), 2),
        "questions_per_sec": round(total_q / (wall_ms / 1000.0), 2),
        "per_call_ms": [round(x, 2) for x in per_call_ms],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--max-num-tokens", type=int, default=2048)
    parser.add_argument("--num-contexts", type=int, default=10)
    args = parser.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions_data = dataset["questions"]
    context_texts = [c["text"] for c in dataset["contexts"][: args.num_contexts]]
    num_q = len(questions_data)
    total_tokens = count_tokens(questions_data)
    cpu_count = os.cpu_count() or 1

    print("=" * 74, flush=True)
    print(f"EmbeddingGemma 2 Decision Maker — {num_q}Q Scaling Benchmark (CPU cores={cpu_count})", flush=True)
    print(f"Dataset: {args.dataset.name} | {num_q} questions | {total_tokens:,} tokens (cl100k_base) | {len(context_texts)} contexts", flush=True)
    print("=" * 74, flush=True)

    schema = build_schema(questions_data)
    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model)),
        max_num_tokens=args.max_num_tokens,
    )

    # 1. Load + Prewarm 80Q once
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(options)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[1P] Load: {load_ms:.1f} ms | prewarm_schema ({num_q}Q, {total_tokens:,} tok): {prewarm_ms:.1f} ms", flush=True)

    # 2. Sequential baseline (1 process, 1 thread)
    seq_latencies = []
    t_wall0 = time.perf_counter()
    for txt in context_texts:
        t1 = time.perf_counter()
        _ = dm.evaluate_schema(txt, schema)
        seq_latencies.append((time.perf_counter() - t1) * 1000.0)
    seq_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    seq_qps = (len(context_texts) * num_q) / (seq_wall_ms / 1000.0)
    print(
        f"[Seq 1T]   Wall: {seq_wall_ms:.1f} ms | Mean: {statistics.mean(seq_latencies):.1f} ms/call "
        f"({statistics.mean(seq_latencies) / num_q:.2f} ms/Q) | Throughput: {seq_qps:.1f} Q/s",
        flush=True,
    )

    # 3. Async + ThreadPoolExecutor (2 threads and 4 threads sharing 1 DecisionMaker)
    async_results = {}
    for w in (2, 4):
        res = asyncio.run(run_async_threaded(dm, schema, context_texts, workers=w))
        async_results[f"async_{w}t"] = res
        print(
            f"[Async {w}T] Wall: {res['wall_ms']:.1f} ms | Mean: {res['mean_call_ms']:.1f} ms/call | "
            f"Throughput: {res['questions_per_sec']:.1f} Q/s | Speedup vs Seq: {seq_wall_ms / res['wall_ms']:.2f}x",
            flush=True,
        )

    dm.close()

    # 4. Multi-process (2 processes across 2 CPU cores, each with its own DecisionMaker)
    # Split contexts evenly across 2 processes
    mid = len(context_texts) // 2
    shards = [context_texts[:mid], context_texts[mid:]]
    print(f"[MP 2P]    Spawning 2 processes ({len(shards[0])} + {len(shards[1])} contexts)...", flush=True)
    t_mp_total0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        mp_workers = list(
            pool.map(
                _worker_process_run,
                [(str(args.model), questions_data, shard, args.max_num_tokens) for shard in shards],
            )
        )
    mp_total_wall_ms = (time.perf_counter() - t_mp_total0) * 1000.0
    mp_eval_wall_ms = max(w["eval_wall_ms"] for w in mp_workers)
    mp_qps = (len(context_texts) * num_q) / (mp_eval_wall_ms / 1000.0)
    print(
        f"[MP 2P]    Eval Wall (max worker): {mp_eval_wall_ms:.1f} ms | Total Wall (incl. prewarm): {mp_total_wall_ms:.1f} ms | "
        f"Throughput: {mp_qps:.1f} Q/s | Eval Speedup vs Seq: {seq_wall_ms / mp_eval_wall_ms:.2f}x",
        flush=True,
    )

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "cpu_count": cpu_count,
        "num_questions": num_q,
        "total_question_tokens_cl100k": total_tokens,
        "num_contexts": len(context_texts),
        "single_process": {
            "load_ms": round(load_ms, 2),
            "prewarm_ms": round(prewarm_ms, 2),
            "seq_wall_ms": round(seq_wall_ms, 2),
            "seq_mean_call_ms": round(statistics.mean(seq_latencies), 2),
            "seq_median_call_ms": round(statistics.median(seq_latencies), 2),
            "seq_ms_per_question": round(statistics.mean(seq_latencies) / num_q, 3),
            "seq_questions_per_sec": round(seq_qps, 2),
            "peak_rss_mib": round(peak_rss_mb, 2),
        },
        "async_threaded": async_results,
        "multiprocess_2p": {
            "total_wall_ms_incl_prewarm": round(mp_total_wall_ms, 2),
            "eval_wall_ms_max_worker": round(mp_eval_wall_ms, 2),
            "eval_questions_per_sec": round(mp_qps, 2),
            "eval_speedup_vs_seq": round(seq_wall_ms / mp_eval_wall_ms, 2),
            "workers": mp_workers,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved scaling results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
