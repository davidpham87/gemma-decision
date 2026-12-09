#!/usr/bin/env python3
"""Benchmark latency, memory, and cross-model parity of running the EXACT SAME
DecisionMaker schema across all three EmbeddingGemma 2 variants:
  - 270M (Text-only)
  - 440M (Text + Vision)
  - 740M (Text + Vision + Audio)

Each model is benchmarked in its own isolated subprocess so Peak RSS and load times
are completely clean and uncontended.
"""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
)
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS = {
    "270M_text": BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm",
    "440M_text_vision": BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm",
    "740M_text_vision_audio": BASE_DIR / "models" / "embeddinggemma-2-740m.litertlm",
}
DATASET_40Q = BASE_DIR / "data" / "benchmark_40q.json"
SAMPLE_IMG = BASE_DIR / "data" / "age_images" / "middle_aged_47yo.png"
OUT_JSON = BASE_DIR / "results" / "benchmark_same_schema_models.json"


def build_shared_schema(num_choice: int = 5, num_score: int = 5):
    with open(DATASET_40Q, "r", encoding="utf-8") as f:
        ds = json.load(f)
    schema = {}
    c_cnt, s_cnt = 0, 0
    for q in ds["questions"]:
        if q["type"] == "choice" and c_cnt < num_choice:
            schema[q["id"]] = ChoiceQuestion(
                instructions=q["prompt"],
                criteria={f"opt_{i}": o for i, o in enumerate(q["options"])},
            )
            c_cnt += 1
        elif q["type"] == "score" and s_cnt < num_score:
            schema[q["id"]] = ScoreQuestion(
                instructions=q["prompt"],
                rubric=[q["rubric"][str(i)] for i in range(1, 6)],
            )
            s_cnt += 1
    return schema, ds["contexts"]


def run_single_model(model_key: str) -> dict:
    model_path = MODELS[model_key]
    schema, contexts = build_shared_schema(num_choice=5, num_score=5)
    enc = tiktoken.get_encoding("cl100k_base")

    # Build 3 standardized text lengths: ~50t, ~200t, ~800t
    base_txt = "\n\n".join(c["text"] for c in contexts[:8])
    toks = enc.encode(base_txt)
    texts = {
        "50t": enc.decode(toks[:50]),
        "200t": enc.decode(toks[:200]),
        "800t": enc.decode(toks[:800]),
    }

    # 1. DecisionMaker load + prewarm_schema (10Q: 5 Choice + 5 Score)
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(model_path)), max_num_tokens=2048)
    )
    dm_load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Monolithic evaluate_schema on 50t, 200t, 800t
    eval_text_ms = {}
    ref_probs_200t = {}
    for label, txt in texts.items():
        # warm 1st call on 50t or average 2 runs for 50t/200t
        runs = 2 if label != "800t" else 1
        lats = []
        last_res = None
        for _ in range(runs):
            t0 = time.perf_counter()
            last_res = dm.evaluate_schema(txt, schema)
            lats.append((time.perf_counter() - t0) * 1000.0)
        eval_text_ms[label] = round(sum(lats) / len(lats), 2)
        if label == "200t":
            for qid, r in last_res.items():
                if hasattr(r, "selected_key") and hasattr(r, "expected_score"):
                    ref_probs_200t[qid] = round(r.expected_score, 6)
                elif hasattr(r, "selected_key"):
                    ref_probs_200t[qid] = round(r.probabilities[r.selected_key], 6)

    # 3. UniversalEmbedder load + Stage 1 text embed (200t) + Stage 2 native cached eval
    t0 = time.perf_counter()
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            l2_normalize=True,
            vision_tokens_per_image=70,
        )
    )
    ue_load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    qa_vec = np.asarray(
        ue.embed_text(f"task: question answering | query: {texts['200t']}").embeddings[0].embedding,
        dtype=np.float32,
    )
    ue_text_200t_ms = (time.perf_counter() - t0) * 1000.0

    choice_sub = {k: v for k, v in schema.items() if isinstance(v, ChoiceQuestion)}
    s2_runs = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = _eval_native_with_embedding(dm, qa_vec, choice_sub)
        s2_runs.append((time.perf_counter() - t0) * 1000.0)
    stage2_5choice_ms = round(sum(s2_runs) / len(s2_runs), 4)

    # 4. Vision embed timing if 440M or 740M
    img_cold_ms = None
    img_warm_ms = None
    img_vec_head = None
    if model_key != "270M_text" and SAMPLE_IMG.exists():
        img_bytes = SAMPLE_IMG.read_bytes()
        t0 = time.perf_counter()
        iv1 = np.asarray(
            ue.embed_content([TextPart("task: question answering | query: "), ImagePart(image_bytes=img_bytes)]).embeddings[0].embedding,
            dtype=np.float32,
        )
        img_cold_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        t0 = time.perf_counter()
        _ = ue.embed_content([TextPart("task: question answering | query: "), ImagePart(image_bytes=img_bytes)])
        img_warm_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        img_vec_head = [round(float(x), 6) for x in iv1[:8]]

    ue.close()
    dm.close()
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    return {
        "model_key": model_key,
        "model_size_mib": round(model_path.stat().st_size / (1024 * 1024), 1),
        "dm_load_ms": round(dm_load_ms, 1),
        "prewarm_10q_ms": round(prewarm_ms, 1),
        "eval_schema_text_ms": eval_text_ms,
        "ue_load_ms": round(ue_load_ms, 1),
        "ue_text_200t_ms": round(ue_text_200t_ms, 1),
        "stage2_5choice_ms": stage2_5choice_ms,
        "img_embed_cold_ms": img_cold_ms,
        "img_embed_warm_ms": img_warm_ms,
        "peak_rss_mib": peak_rss_mib,
        "ref_outputs_200t": ref_probs_200t,
        "qa_vec_first8": [round(float(x), 6) for x in qa_vec[:8]],
        "img_vec_first8": img_vec_head,
    }


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        res = run_single_model(sys.argv[2])
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    all_results = {}
    for key in MODELS:
        if not MODELS[key].exists():
            print(f"Skipping missing model: {MODELS[key]}", flush=True)
            continue
        print(f"Running isolated benchmark for {key} ({MODELS[key].stat().st_size / (1024*1024):.1f} MiB)...", flush=True)
        proc = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", key],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("__JSON_RESULT__"):
                res = json.loads(line[len("__JSON_RESULT__"):])
                all_results[key] = res
                print(
                    f"  {key:24s} | size={res['model_size_mib']:5.1f} MiB | RSS={res['peak_rss_mib']:6.1f} MiB | "
                    f"dm_load={res['dm_load_ms']:6.1f} ms | prewarm10Q={res['prewarm_10q_ms']:7.1f} ms | "
                    f"eval(50/200/800t)={res['eval_schema_text_ms']['50t']:.0f}/{res['eval_schema_text_ms']['200t']:.0f}/{res['eval_schema_text_ms']['800t']:.0f} ms | "
                    f"img_warm={res['img_embed_warm_ms']} ms | S2={res['stage2_5choice_ms']:.3f} ms",
                    flush=True,
                )

    # Verify cross-model vector & answer parity
    parity = {}
    if "270M_text" in all_results:
        base_out = all_results["270M_text"]["ref_outputs_200t"]
        base_v = np.array(all_results["270M_text"]["qa_vec_first8"])
        for k, r in all_results.items():
            if k == "270M_text":
                continue
            max_out_diff = max(abs(base_out[q] - r["ref_outputs_200t"][q]) for q in base_out)
            max_vec_diff = float(np.max(np.abs(base_v - np.array(r["qa_vec_first8"]))))
            parity[f"270M_vs_{k}"] = {"max_schema_output_diff": max_out_diff, "max_text_vec_diff": max_vec_diff}
    if "440M_text_vision" in all_results and "740M_text_vision_audio" in all_results:
        v440 = np.array(all_results["440M_text_vision"]["img_vec_first8"])
        v740 = np.array(all_results["740M_text_vision_audio"]["img_vec_first8"])
        parity["440M_vs_740M_img_vec_max_diff"] = float(np.max(np.abs(v440 - v740)))

    print("\nCross-model parity:", json.dumps(parity, indent=2), flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"models": all_results, "cross_model_parity": parity}, f, indent=2)
    print(f"Saved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
