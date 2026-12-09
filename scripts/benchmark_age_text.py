#!/usr/bin/env python3
"""Needle-in-a-Haystack Age Detection Benchmark for MediaPipe Decision Maker
(EmbeddingGemma 2 Text 270M).

Measures how accurately and quickly EmbeddingGemma 2 Text 270M detects a person's
age / life stage when a short patient note ("needle") is buried inside long
unrelated Wikipedia distractor text from SQuAD v2.0 ("haystack").

Evaluates:
1. Context length scaling: clean (~25 tok), 300_tok, 800_tok, 1500_tok (needle in middle)
2. Needle position sensitivity at 800_tok: start vs middle vs end
3. Four DecisionMaker formulations (prewarmed once):
   - score_age_class:  ScoreQuestion (5 ordered age classes, 0..4)
   - score_direct_age: ScoreQuestion (8 numeric age decades 10..80 -> (expected_score+1)*10)
   - choice_age_class: ChoiceQuestion (5 age classes)
   - fitted_age_class: ChoiceQuestion fitted head (5 synthetic examples/class)
4. Chunked mitigation on 1500_tok inputs (~200-token chunks, pick highest-confidence chunk)
"""

from __future__ import annotations

import json
import platform
import re
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
    ScoreQuestion,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
SQUAD_PATH = BASE_DIR / "data" / "squad_dev_v2.0.json"
OUTPUT_PATH = BASE_DIR / "results" / "benchmark_age_text.json"

AGE_CLASSES = ["child", "teen", "young_adult", "middle_aged", "senior"]
CLASS_TO_IDX = {k: i for i, k in enumerate(AGE_CLASSES)}

NEEDLES: list[dict[str, Any]] = [
    {
        "class_idx": 0,
        "class_key": "child",
        "true_age": 8,
        "text": "Patient note: Leo is an 8-year-old child in 3rd grade attending elementary school.",
    },
    {
        "class_idx": 1,
        "class_key": "teen",
        "true_age": 16,
        "text": "Patient note: Maya is a 16-year-old teenager in high school preparing for her driver's permit.",
    },
    {
        "class_idx": 2,
        "class_key": "young_adult",
        "true_age": 26,
        "text": "Patient note: Daniel is a 26-year-old young adult working his first job after college graduation.",
    },
    {
        "class_idx": 3,
        "class_key": "middle_aged",
        "true_age": 47,
        "text": "Patient note: Sarah is a 47-year-old middle-aged professional with twenty years of career experience.",
    },
    {
        "class_idx": 4,
        "class_key": "senior",
        "true_age": 74,
        "text": "Patient note: Arthur is a 74-year-old retired senior citizen living on his pension.",
    },
]

# Non-biographical Wikipedia articles from SQuAD v2.0 dev set
SAFE_SQUAD_TOPICS = {
    "Computational_complexity_theory",
    "Steam_engine",
    "Oxygen",
    "Amazon_rainforest",
    "Ctenophora",
    "Packet_switching",
    "Geology",
    "Prime_number",
    "Rhine",
    "Force",
    "Construction",
    "Intergovernmental_Panel_on_Climate_Change",
}

AGE_LEAK_RE = re.compile(
    r"\b(child|children|teen|teenager|adolescent|adult|adults|senior|elderly|"
    r"retire|retired|retirement|pension|school|college|university|student|students|"
    r"patient|patients|year-old|years old|aged|youth|boy|girl|infant|toddler|"
    r"octogenarian|middle-aged|young)\b",
    re.IGNORECASE,
)

# 5 short synthetic training examples per age class (disjoint names/ages/details from test needles)
FITTED_EXAMPLES: dict[str, list[str]] = {
    "child": [
        "Oliver is a 6-year-old boy starting first grade at his neighborhood primary school.",
        "Clinical summary: Emma, age 9, enjoys soccer practice and fourth-grade science class.",
        "Noah is a 5-year-old kindergartner learning to read picture books at home.",
        "Chloe is an 11-year-old child in fifth grade who plays piano after school.",
        "Liam is a 7-year-old kid who lost two baby teeth this summer.",
    ],
    "teen": [
        "Ethan is a 15-year-old sophomore playing varsity basketball at his high school.",
        "Intake record: Sofia, age 17, is applying to colleges during her senior year of high school.",
        "Lucas is a 14-year-old teenager starting ninth grade and joining the robotics club.",
        "Hannah is a 13-year-old eighth grader preparing for her transition to high school.",
        "Caleb is a 16-year-old adolescent working a part-time summer job while in eleventh grade.",
    ],
    "young_adult": [
        "Rachel is a 24-year-old graduate student studying architecture in her twenties.",
        "Profile: Marcus, age 29, is a young software developer renting his first apartment.",
        "Priya is a 22-year-old recent university graduate starting an entry-level analyst role.",
        "Tyler is a 31-year-old young adult launching a small coffee roastery with friends.",
        "Nadia is a 21-year-old college junior majoring in biology.",
    ],
    "middle_aged": [
        "David is a 45-year-old operations manager raising two teenagers while advancing his career.",
        "Patient record: Laura, age 52, is a middle-aged accountant with 25 years at her firm.",
        "Carlos is a 41-year-old architect who has led commercial building projects for fifteen years.",
        "Michelle is a 56-year-old veteran hospital nurse planning her final decade before retirement.",
        "Kevin is a 49-year-old middle-aged business owner celebrating his twentieth anniversary.",
    ],
    "senior": [
        "Margaret is a 71-year-old retiree who enjoys gardening and visiting her grandchildren.",
        "Chart note: Robert, age 78, is an elderly retired engineer living on Social Security.",
        "Eleanor is a 68-year-old senior citizen who volunteers at the library after retiring.",
        "Walter is an 82-year-old octogenarian residing in a quiet senior community.",
        "Dorothy is a 66-year-old newly retired teacher collecting her state pension.",
    ],
}


def load_clean_distractor_paragraphs(squad_path: Path) -> list[tuple[str, str]]:
    """Load non-biographical Wikipedia paragraphs with zero age-related keyword leakage."""
    with open(squad_path, "r", encoding="utf-8") as f:
        squad = json.load(f)

    paragraphs: list[tuple[str, str]] = []
    for article in squad["data"]:
        title = article["title"]
        if title not in SAFE_SQUAD_TOPICS:
            continue
        for para in article["paragraphs"]:
            ctx = para["context"].strip()
            if len(ctx) < 200:
                continue
            if AGE_LEAK_RE.search(ctx):
                continue
            paragraphs.append((title, ctx))

    if len(paragraphs) < 40:
        raise RuntimeError(f"Too few clean distractor paragraphs found: {len(paragraphs)}")
    return paragraphs


def trim_to_tokens_clean(enc: tiktoken.Encoding, text: str, target_tokens: int) -> str:
    """Truncate text to at most target_tokens, snapping to a clean whitespace boundary."""
    toks = enc.encode(text)
    if len(toks) <= target_tokens:
        return text.strip()
    decoded = enc.decode(toks[:target_tokens])
    # Snap back to last whitespace to avoid partial words
    last_space = decoded.rfind(" ")
    if last_space > len(decoded) // 2:
        decoded = decoded[:last_space]
    return decoded.strip()


def build_haystack_text(
    enc: tiktoken.Encoding,
    paragraphs: list[tuple[str, str]],
    needle_text: str,
    noise_tokens: int,
    position: str,
    start_para_idx: int,
) -> dict[str, Any]:
    """Assemble a haystack document with exact tiktoken measurements."""
    needle_toks = len(enc.encode(needle_text))
    if noise_tokens == 0:
        return {
            "text": needle_text,
            "noise_tokens_cl100k": 0,
            "needle_tokens_cl100k": needle_toks,
            "total_tokens_cl100k": needle_toks,
            "position": "only",
            "topics": [],
        }

    # Gather enough distractor paragraphs
    selected_texts: list[str] = []
    topics: list[str] = []
    buf = ""
    idx = start_para_idx % len(paragraphs)
    while len(enc.encode(buf)) < noise_tokens + 40:
        topic, para = paragraphs[idx]
        selected_texts.append(para)
        if topic not in topics:
            topics.append(topic)
        buf = "\n\n".join(selected_texts)
        idx = (idx + 1) % len(paragraphs)

    noise_text = trim_to_tokens_clean(enc, buf, noise_tokens)
    actual_noise_toks = len(enc.encode(noise_text))

    if position == "start":
        full_text = f"{needle_text}\n\n{noise_text}"
    elif position == "end":
        full_text = f"{noise_text}\n\n{needle_text}"
    elif position == "middle":
        half_toks = actual_noise_toks // 2
        toks = enc.encode(noise_text)
        left_raw = enc.decode(toks[:half_toks])
        # Snap split to a sentence or whitespace boundary near the midpoint
        split_at = max(left_raw.rfind(". "), left_raw.rfind("\n\n"))
        if split_at != -1 and split_at > len(left_raw) * 0.65:
            split_char = split_at + 1
        else:
            sp = left_raw.rfind(" ")
            split_char = sp if sp > len(left_raw) // 2 else len(left_raw)
        prefix = noise_text[:split_char].strip()
        suffix = noise_text[split_char:].strip()
        full_text = f"{prefix}\n\n{needle_text}\n\n{suffix}"
    else:
        raise ValueError(f"Unsupported position: {position}")

    total_toks = len(enc.encode(full_text))
    return {
        "text": full_text,
        "noise_tokens_cl100k": actual_noise_toks,
        "needle_tokens_cl100k": needle_toks,
        "total_tokens_cl100k": total_toks,
        "position": position,
        "topics": topics,
    }


def split_into_chunks(enc: tiktoken.Encoding, text: str, target_chunk_tokens: int = 200) -> list[str]:
    """Split text into ~target_chunk_tokens chunks along paragraph/sentence boundaries
    so short needles remain intact inside a single chunk."""
    # First split into paragraphs, then split overly long paragraphs by sentences
    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(enc.encode(para)) <= target_chunk_tokens:
            units.append(para)
        else:
            sents = re.split(r"(?<=[.!?])\s+", para)
            for s in sents:
                s = s.strip()
                if s:
                    units.append(s)

    chunks: list[str] = []
    cur_units: list[str] = []
    cur_toks = 0
    for u in units:
        u_toks = len(enc.encode(u))
        if cur_units and cur_toks + u_toks > target_chunk_tokens:
            chunks.append("\n\n".join(cur_units))
            cur_units = [u]
            cur_toks = u_toks
        else:
            cur_units.append(u)
            cur_toks += u_toks
    if cur_units:
        chunks.append("\n\n".join(cur_units))
    return chunks


def age_to_class_idx(age: float) -> int:
    if age < 13.0:
        return 0
    if age < 18.0:
        return 1
    if age < 35.0:
        return 2
    if age < 60.0:
        return 3
    return 4


def extract_metrics(res: dict[str, Any], needle: dict[str, Any]) -> dict[str, Any]:
    """Extract structured predictions and errors from a 4-question schema result."""
    true_idx = needle["class_idx"]
    true_key = needle["class_key"]
    true_age = needle["true_age"]

    # 1. score_age_class (expected_score is 0-indexed in [0, 4]; selected_key is 1-indexed '1'..'5')
    r_sc = res["score_age_class"]
    sc_probs = list(r_sc.probabilities)
    sc_argmax_idx = max(range(len(sc_probs)), key=lambda i: sc_probs[i])
    sc_round_idx = max(0, min(len(AGE_CLASSES) - 1, round(r_sc.expected_score)))
    score_age_class = {
        "expected_score": round(float(r_sc.expected_score), 4),
        "selected_key": r_sc.selected_key,
        "pred_class_idx": sc_argmax_idx,
        "pred_class_key": AGE_CLASSES[sc_argmax_idx],
        "correct": sc_argmax_idx == true_idx,
        "rounded_class_idx": sc_round_idx,
        "rounded_correct": sc_round_idx == true_idx,
        "class_abs_error": round(abs(float(r_sc.expected_score) - true_idx), 4),
        "confidence": round(float(r_sc.confidence), 4),
        "probabilities": [round(float(p), 4) for p in sc_probs],
    }

    # 2. score_direct_age (8 levels: 10..80 -> expected_score in [0, 7] -> (expected_score + 1) * 10)
    r_da = res["score_direct_age"]
    da_probs = list(r_da.probabilities)
    pred_age = (float(r_da.expected_score) + 1.0) * 10.0
    da_argmax_age = (max(range(len(da_probs)), key=lambda i: da_probs[i]) + 1) * 10
    score_direct_age = {
        "expected_score": round(float(r_da.expected_score), 4),
        "predicted_age_years": round(pred_age, 2),
        "abs_error_years": round(abs(pred_age - true_age), 2),
        "argmax_age_years": da_argmax_age,
        "mapped_class_idx": age_to_class_idx(pred_age),
        "mapped_class_correct": age_to_class_idx(pred_age) == true_idx,
        "confidence": round(float(r_da.confidence), 4),
        "probabilities": [round(float(p), 4) for p in da_probs],
    }

    # 3. choice_age_class
    r_ch = res["choice_age_class"]
    choice_age_class = {
        "selected_key": r_ch.selected_key,
        "pred_class_idx": CLASS_TO_IDX.get(r_ch.selected_key, -1),
        "correct": r_ch.selected_key == true_key,
        "confidence": round(float(r_ch.confidence), 4),
        "probabilities": {k: round(float(v), 4) for k, v in r_ch.probabilities.items()},
    }

    # 4. fitted_age_class
    r_ft = res["fitted_age_class"]
    fitted_age_class = {
        "selected_key": r_ft.selected_key,
        "pred_class_idx": CLASS_TO_IDX.get(r_ft.selected_key, -1),
        "correct": r_ft.selected_key == true_key,
        "confidence": round(float(r_ft.confidence), 4),
        "probabilities": {k: round(float(v), 4) for k, v in r_ft.probabilities.items()},
    }

    return {
        "score_age_class": score_age_class,
        "score_direct_age": score_direct_age,
        "choice_age_class": choice_age_class,
        "fitted_age_class": fitted_age_class,
    }


def summarize_condition(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate accuracy, MAE, expected scores, and latencies across the 5 age classes."""
    n = len(records)
    latencies = [r["latency_ms"] for r in records]
    toks = [r["total_tokens_cl100k"] for r in records]
    return {
        "n": n,
        "mean_total_tokens_cl100k": round(statistics.mean(toks), 1),
        "mean_latency_ms": round(statistics.mean(latencies), 1),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "score_age_class": {
            "accuracy": round(sum(1 for r in records if r["metrics"]["score_age_class"]["correct"]) / n, 4),
            "rounded_accuracy": round(sum(1 for r in records if r["metrics"]["score_age_class"]["rounded_correct"]) / n, 4),
            "class_mae": round(statistics.mean(r["metrics"]["score_age_class"]["class_abs_error"] for r in records), 4),
            "mean_confidence": round(statistics.mean(r["metrics"]["score_age_class"]["confidence"] for r in records), 4),
            "expected_scores_by_class": {
                r["class_key"]: r["metrics"]["score_age_class"]["expected_score"] for r in records
            },
        },
        "score_direct_age": {
            "mae_years": round(statistics.mean(r["metrics"]["score_direct_age"]["abs_error_years"] for r in records), 2),
            "mapped_class_accuracy": round(
                sum(1 for r in records if r["metrics"]["score_direct_age"]["mapped_class_correct"]) / n, 4
            ),
            "mean_confidence": round(statistics.mean(r["metrics"]["score_direct_age"]["confidence"] for r in records), 4),
            "predicted_ages_by_class": {
                r["class_key"]: r["metrics"]["score_direct_age"]["predicted_age_years"] for r in records
            },
        },
        "choice_age_class": {
            "accuracy": round(sum(1 for r in records if r["metrics"]["choice_age_class"]["correct"]) / n, 4),
            "mean_confidence": round(statistics.mean(r["metrics"]["choice_age_class"]["confidence"] for r in records), 4),
            "predictions_by_class": {
                r["class_key"]: r["metrics"]["choice_age_class"]["selected_key"] for r in records
            },
        },
        "fitted_age_class": {
            "accuracy": round(sum(1 for r in records if r["metrics"]["fitted_age_class"]["correct"]) / n, 4),
            "mean_confidence": round(statistics.mean(r["metrics"]["fitted_age_class"]["confidence"] for r in records), 4),
            "predictions_by_class": {
                r["class_key"]: r["metrics"]["fitted_age_class"]["selected_key"] for r in records
            },
        },
    }


def main() -> None:
    t_start_total = time.perf_counter()
    enc = tiktoken.get_encoding("cl100k_base")
    paragraphs = load_clean_distractor_paragraphs(SQUAD_PATH)
    print(f"Loaded {len(paragraphs)} clean non-age SQuAD paragraphs.", flush=True)

    # 1. Build questions & fit the linear ChoiceQuestion head
    age_rubric = [
        "Child (ages 0-12): a young child in elementary school or early childhood.",
        "Teen (ages 13-17): a teenager or adolescent in middle or high school.",
        "Young Adult (ages 18-34): a young adult in college, recent graduate, or early career.",
        "Middle-Aged (ages 35-59): a middle-aged adult with established career experience.",
        "Senior (ages 60+): an older adult or retired senior citizen.",
    ]
    age_criteria = {key: desc for key, desc in zip(AGE_CLASSES, age_rubric)}

    score_age_class_q = ScoreQuestion(
        instructions="Rate the age group of the person mentioned in the text.",
        rubric=age_rubric,
    )
    score_direct_age_q = ScoreQuestion(
        instructions="Estimate the numeric age in years of the person mentioned in the text.",
        rubric=[f"The person is {age} years old." for age in (10, 20, 30, 40, 50, 60, 70, 80)],
    )
    choice_age_class_q = ChoiceQuestion(
        instructions="Identify the age group of the person mentioned in the text.",
        criteria=age_criteria,
    )
    fitted_train_q = ChoiceQuestion(
        input_prompt=InputPrompt.CLASSIFICATION,
        balance_class_weights=True,
        examples=FITTED_EXAMPLES,
    )

    options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        max_num_tokens=2048,
    )
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(options)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    fitted_heads = dm.export_fitted_heads({"fitted_age_class": fitted_train_q})
    fit_ms = (time.perf_counter() - t0) * 1000.0
    fitted_head_bytes = fitted_heads["fitted_age_class"]

    schema = {
        "score_age_class": score_age_class_q,
        "score_direct_age": score_direct_age_q,
        "choice_age_class": choice_age_class_q,
        "fitted_age_class": ChoiceQuestion(fitted_head=fitted_head_bytes),
    }

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Model loaded in {load_ms:.1f} ms | Fitted head (25 examples, {len(fitted_head_bytes):,} B) "
        f"in {fit_ms:.1f} ms | Prewarmed 4-Q schema in {prewarm_ms:.1f} ms",
        flush=True,
    )

    # 2. Run main context-length sweep (clean, 300_tok, 800_tok, 1500_tok; needle in middle)
    #    plus position sensitivity on 800_tok (start, end; middle reused)
    conditions = [
        ("clean", 0, "only"),
        ("300_tok", 300, "middle"),
        ("800_tok_middle", 800, "middle"),
        ("800_tok_start", 800, "start"),
        ("800_tok_end", 800, "end"),
        ("1500_tok", 1500, "middle"),
    ]

    all_records: dict[str, list[dict[str, Any]]] = {}
    docs_1500: list[dict[str, Any]] = []

    for cond_name, noise_toks, position in conditions:
        print(f"\n--- Condition: {cond_name} (noise={noise_toks} tok, pos={position}) ---", flush=True)
        cond_records: list[dict[str, Any]] = []
        for idx, needle in enumerate(NEEDLES):
            # Deterministic non-overlapping paragraph offsets per class
            doc = build_haystack_text(
                enc=enc,
                paragraphs=paragraphs,
                needle_text=needle["text"],
                noise_tokens=noise_toks,
                position=position,
                start_para_idx=idx * 17,
            )
            t0 = time.perf_counter()
            res = dm.evaluate_schema(doc["text"], schema)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            metrics = extract_metrics(res, needle)

            rec = {
                "condition": cond_name,
                "class_idx": needle["class_idx"],
                "class_key": needle["class_key"],
                "true_age": needle["true_age"],
                "position": doc["position"],
                "noise_tokens_cl100k": doc["noise_tokens_cl100k"],
                "needle_tokens_cl100k": doc["needle_tokens_cl100k"],
                "total_tokens_cl100k": doc["total_tokens_cl100k"],
                "latency_ms": round(elapsed_ms, 2),
                "metrics": metrics,
            }
            cond_records.append(rec)
            if cond_name == "1500_tok":
                docs_1500.append({"needle": needle, "doc": doc, "whole_doc_record": rec})

            sc = metrics["score_age_class"]
            da = metrics["score_direct_age"]
            ch = metrics["choice_age_class"]
            ft = metrics["fitted_age_class"]
            print(
                f"  [{needle['class_key']:11s} age={needle['true_age']:2d}] {doc['total_tokens_cl100k']:4d} tok | "
                f"{elapsed_ms:7.1f} ms | "
                f"sc={sc['expected_score']:.2f}({sc['pred_class_key']:11s},{'OK' if sc['correct'] else 'XX'}) | "
                f"da={da['predicted_age_years']:4.1f}y(err={da['abs_error_years']:4.1f}) | "
                f"ch={ch['selected_key']:11s}({'OK' if ch['correct'] else 'XX'}) | "
                f"ft={ft['selected_key']:11s}({'OK' if ft['correct'] else 'XX'})",
                flush=True,
            )

        all_records[cond_name] = cond_records

    # 3. Chunked mitigation on 1500_tok noisy inputs (~200-token chunks, pick highest-confidence chunk)
    print("\n--- Chunked Mitigation on 1500_tok (~200-token chunks, max-confidence selection) ---", flush=True)
    chunked_records: list[dict[str, Any]] = []
    for item in docs_1500:
        needle = item["needle"]
        doc = item["doc"]
        chunks = split_into_chunks(enc, doc["text"], target_chunk_tokens=200)
        chunk_tok_counts = [len(enc.encode(c)) for c in chunks]
        needle_chunk_idx = next((i for i, c in enumerate(chunks) if needle["text"] in c), -1)

        t0 = time.perf_counter()
        chunk_evals = []
        for c_idx, chunk_text in enumerate(chunks):
            c_res = dm.evaluate_schema(chunk_text, schema)
            c_metrics = extract_metrics(c_res, needle)
            chunk_evals.append({
                "chunk_idx": c_idx,
                "tokens_cl100k": chunk_tok_counts[c_idx],
                "contains_needle": c_idx == needle_chunk_idx,
                "metrics": c_metrics,
            })
        total_chunked_ms = (time.perf_counter() - t0) * 1000.0

        # Pick highest-confidence chunk independently for each formulation
        best_metrics: dict[str, Any] = {}
        best_chunk_info: dict[str, Any] = {}
        for q_name in ("score_age_class", "score_direct_age", "choice_age_class", "fitted_age_class"):
            best = max(chunk_evals, key=lambda ce: ce["metrics"][q_name]["confidence"])
            best_metrics[q_name] = best["metrics"][q_name]
            best_chunk_info[q_name] = {
                "selected_chunk_idx": best["chunk_idx"],
                "hit_needle_chunk": best["contains_needle"],
                "confidence": best["metrics"][q_name]["confidence"],
            }

        crec = {
            "condition": "1500_tok_chunked_200",
            "class_idx": needle["class_idx"],
            "class_key": needle["class_key"],
            "true_age": needle["true_age"],
            "total_tokens_cl100k": doc["total_tokens_cl100k"],
            "num_chunks": len(chunks),
            "chunk_tokens_cl100k": chunk_tok_counts,
            "needle_chunk_idx": needle_chunk_idx,
            "latency_ms": round(total_chunked_ms, 2),
            "metrics": best_metrics,
            "chunk_selection": best_chunk_info,
        }
        chunked_records.append(crec)

        sc = best_metrics["score_age_class"]
        da = best_metrics["score_direct_age"]
        ch = best_metrics["choice_age_class"]
        ft = best_metrics["fitted_age_class"]
        print(
            f"  [{needle['class_key']:11s} age={needle['true_age']:2d}] {len(chunks)} chunks | "
            f"{total_chunked_ms:7.1f} ms | "
            f"sc={sc['expected_score']:.2f}({sc['pred_class_key']:11s},{'OK' if sc['correct'] else 'XX'},hit={best_chunk_info['score_age_class']['hit_needle_chunk']}) | "
            f"da={da['predicted_age_years']:4.1f}y(err={da['abs_error_years']:4.1f}) | "
            f"ch={ch['selected_key']:11s}({'OK' if ch['correct'] else 'XX'},hit={best_chunk_info['choice_age_class']['hit_needle_chunk']}) | "
            f"ft={ft['selected_key']:11s}({'OK' if ft['correct'] else 'XX'},hit={best_chunk_info['fitted_age_class']['hit_needle_chunk']})",
            flush=True,
        )

    dm.close()
    total_runtime_s = time.perf_counter() - t_start_total
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # 4. Build summary tables
    summaries = {name: summarize_condition(recs) for name, recs in all_records.items()}
    chunked_summary = summarize_condition(chunked_records)
    chunked_summary["mean_num_chunks"] = round(statistics.mean(r["num_chunks"] for r in chunked_records), 2)
    chunked_summary["needle_chunk_hit_rate"] = {
        q_name: round(
            sum(1 for r in chunked_records if r["chunk_selection"][q_name]["hit_needle_chunk"]) / len(chunked_records),
            4,
        )
        for q_name in ("score_age_class", "score_direct_age", "choice_age_class", "fitted_age_class")
    }
    summaries["1500_tok_chunked_200"] = chunked_summary

    # Print final summary table
    print("\n" + "=" * 108)
    print("SUMMARY: EmbeddingGemma 2 Text 270M — Needle-in-a-Haystack Age Detection")
    print("=" * 108)
    header = (
        f"{'Condition':22s} | {'Tok':>5s} | {'Lat(ms)':>8s} | "
        f"{'ScoreCls':>8s} | {'DirectMAE':>9s} | {'ChoiceCls':>9s} | {'FittedCls':>9s}"
    )
    print(header)
    print("-" * 108)
    order = [
        "clean",
        "300_tok",
        "800_tok_start",
        "800_tok_middle",
        "800_tok_end",
        "1500_tok",
        "1500_tok_chunked_200",
    ]
    for name in order:
        s = summaries[name]
        print(
            f"{name:22s} | {s['mean_total_tokens_cl100k']:5.0f} | {s['mean_latency_ms']:8.1f} | "
            f"{s['score_age_class']['accuracy']*100:7.1f}% | "
            f"{s['score_direct_age']['mae_years']:7.2f} y | "
            f"{s['choice_age_class']['accuracy']*100:8.1f}% | "
            f"{s['fitted_age_class']['accuracy']*100:8.1f}%"
        )
    print("=" * 108)
    print(f"Total runtime: {total_runtime_s:.1f} s | Peak RSS: {peak_rss_mb:.1f} MiB", flush=True)

    output = {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
        "config": {
            "model_path": str(MODEL_PATH),
            "model_size_bytes": MODEL_PATH.stat().st_size,
            "squad_path": str(SQUAD_PATH),
            "clean_distractor_pool_size": len(paragraphs),
            "max_num_tokens": 2048,
            "chunk_target_tokens_cl100k": 200,
            "fitted_head_bytes": len(fitted_head_bytes),
            "fitted_examples_per_class": 5,
            "needles": NEEDLES,
        },
        "setup_timings_ms": {
            "model_load_ms": round(load_ms, 2),
            "fit_head_ms": round(fit_ms, 2),
            "prewarm_schema_4q_ms": round(prewarm_ms, 2),
            "total_runtime_s": round(total_runtime_s, 2),
            "peak_rss_mib": round(peak_rss_mb, 2),
        },
        "summaries": summaries,
        "records": all_records,
        "chunked_1500_records": chunked_records,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved full JSON results to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
