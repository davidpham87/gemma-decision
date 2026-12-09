#!/usr/bin/env python3
"""Download SQuAD v2.0 and build the 40-question (>8,000 tokens) benchmark dataset.

Creates:
  - /home/antigravity/benchmark_embeddinggemma2/data/squad_dev_v2.0.json
  - /home/antigravity/benchmark_embeddinggemma2/data/benchmark_40q.json

The generated benchmark contains:
  - 40 structured decision questions (15 boolean, 15 choice, 10 rubric score)
    whose combined text exceeds 8,000 tokens (~9,500-11,500 tokens).
  - 15 real Wikipedia context passages from SQuAD v2.0 for evaluation.
  - Exact character, word, regex-token, and subword-estimated token counts.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import re
import urllib.request
from typing import Any

SQUAD_V2_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
BASE_DIR = pathlib.Path("/home/antigravity/benchmark_embeddinggemma2")
DATA_DIR = BASE_DIR / "data"
RAW_DATASET_PATH = DATA_DIR / "squad_dev_v2.0.json"
OUTPUT_BENCHMARK_PATH = DATA_DIR / "benchmark_40q.json"

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_text_stats(text: str) -> dict[str, int]:
    """Return char, word, regex-token, and conservative Gemma/SentencePiece token estimates."""
    chars = len(text)
    words = len(text.split())
    regex_tokens = len(TOKEN_RE.findall(text))
    # SentencePiece/BPE tokenizers typically produce ~1.3 tokens/word or ~chars/4.
    estimated_tokens = max(math.ceil(words * 1.3), math.ceil(chars / 4))
    return {
        "chars": chars,
        "words": words,
        "regex_tokens": regex_tokens,
        "estimated_tokens": estimated_tokens,
    }


def download_squad(url: str, dest: pathlib.Path, force: bool = False) -> pathlib.Path:
    """Download SQuAD v2.0 dev set if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"Using cached dataset at {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"Downloading SQuAD v2.0 dev dataset from {url} ...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "benchmark-embeddinggemma2-dataset-builder/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_bytes = resp.read()
    dest.write_bytes(raw_bytes)
    print(f"Saved {len(raw_bytes):,} bytes to {dest}")
    return dest


def build_boolean_question(
    idx: int,
    article: dict[str, Any],
    paragraph: dict[str, Any],
) -> dict[str, Any]:
    """Build a rich boolean decision question grounded in a SQuAD paragraph."""
    title = article["title"].replace("_", " ")
    context_excerpt = paragraph["context"].strip()
    qas = paragraph.get("qas", [])
    sample_qs = [qa["question"].strip() for qa in qas[:3] if qa.get("question")]
    q_bullets = "\n".join(f"  - {q}" for q in sample_qs) if sample_qs else "  - What is the main subject?"

    prompt = (
        f"Decision Task (Boolean Verification - Topic: {title}):\n"
        f"Evaluate whether the candidate context passage provides sufficient, directly stated "
        f"factual evidence to support or answer the core claims described in the reference "
        f"domain excerpt below without relying on external assumptions.\n\n"
        f"Reference Domain Excerpt ({title}):\n"
        f"{context_excerpt}\n\n"
        f"Key Verification Probes:\n"
        f"{q_bullets}\n\n"
        f"Decision Question: Does the provided input context contain verifiable factual alignment "
        f"with the {title} reference excerpt and allow answering at least one of the verification "
        f"probes above? Answer Yes or No."
    )
    stats = count_text_stats(prompt)
    return {
        "id": f"q{idx:02d}",
        "type": "boolean",
        "topic": title,
        "prompt": prompt,
        "options": ["Yes", "No"],
        "token_stats": stats,
    }


def build_choice_question(
    idx: int,
    article: dict[str, Any],
    paragraph: dict[str, Any],
    distractor_titles: list[str],
) -> dict[str, Any]:
    """Build a 4-option multiple-choice decision question grounded in a SQuAD paragraph."""
    title = article["title"].replace("_", " ")
    context_excerpt = paragraph["context"].strip()
    qas = paragraph.get("qas", [])
    probe_q = qas[0]["question"].strip() if qas else f"What key concept is described for {title}?"

    options = [
        f"A) Directly addresses {title} and supplies concrete evidence relevant to: {probe_q}",
        f"B) Primarily discusses {distractor_titles[0]} rather than {title}",
        f"C) Primarily discusses {distractor_titles[1]} with only tangential overlap",
        f"D) Unrelated to {title}, {distractor_titles[0]}, and {distractor_titles[1]}",
    ]
    options_block = "\n".join(options)

    prompt = (
        f"Decision Task (Multiple-Choice Classification - Topic: {title}):\n"
        f"Classify the relationship between the candidate input passage and the reference "
        f"knowledge snippet below. Select the single best-matching option (A, B, C, or D).\n\n"
        f"Reference Knowledge Snippet ({title}):\n"
        f"{context_excerpt}\n\n"
        f"Target Information Need: {probe_q}\n\n"
        f"Options:\n"
        f"{options_block}\n\n"
        f"Decision Question: Which option best characterizes the candidate input passage?"
    )
    stats = count_text_stats(prompt)
    return {
        "id": f"q{idx:02d}",
        "type": "choice",
        "topic": title,
        "prompt": prompt,
        "options": options,
        "token_stats": stats,
    }


def build_score_question(
    idx: int,
    article: dict[str, Any],
    paragraph: dict[str, Any],
) -> dict[str, Any]:
    """Build a 1-5 rubric score decision question grounded in a SQuAD paragraph."""
    title = article["title"].replace("_", " ")
    context_excerpt = paragraph["context"].strip()
    qas = paragraph.get("qas", [])
    probe_q = qas[0]["question"].strip() if qas else f"What are the main facts about {title}?"

    rubric = {
        "1": f"Completely unrelated to {title} and provides no usable evidence.",
        "2": f"Mentions general background adjacent to {title} but misses key facts.",
        "3": f"Partially overlaps with {title} but omits critical details needed for the probe.",
        "4": f"Strongly relevant to {title} and covers most facts with minor omissions.",
        "5": f"Directly and thoroughly grounded in {title}, fully addressing the probe.",
    }
    rubric_block = "\n".join(f"  {k}: {v}" for k, v in rubric.items())

    prompt = (
        f"Decision Task (Rubric Scoring 1-5 - Topic: {title}):\n"
        f"Score how well the candidate input passage matches the factual content and domain "
        f"specificity of the reference excerpt below using the 5-point rubric.\n\n"
        f"Reference Excerpt ({title}):\n"
        f"{context_excerpt}\n\n"
        f"Evaluation Probe: {probe_q}\n\n"
        f"Scoring Rubric:\n"
        f"{rubric_block}\n\n"
        f"Decision Question: Assign an integer rubric score from 1 to 5 for the candidate passage."
    )
    stats = count_text_stats(prompt)
    return {
        "id": f"q{idx:02d}",
        "type": "score",
        "topic": title,
        "prompt": prompt,
        "options": ["1", "2", "3", "4", "5"],
        "rubric": rubric,
        "token_stats": stats,
    }


def build_benchmark(squad_data: dict[str, Any]) -> dict[str, Any]:
    """Construct the 40-question (>8,000 tokens) benchmark and 15 test contexts."""
    articles = squad_data["data"]
    all_titles = [a["title"].replace("_", " ") for a in articles]

    # Collect (article, paragraph) pairs with substantial paragraphs (~90-220 words)
    # so each question naturally lands around ~200-320 tokens.
    selected_for_questions: list[tuple[dict[str, Any], dict[str, Any]]] = []
    used_contexts: set[str] = set()

    # Pass 1: pick one good paragraph per article (35 articles in SQuAD v2 dev)
    for article in articles:
        best_p = None
        for p in article["paragraphs"]:
            wc = len(p["context"].split())
            if 100 <= wc <= 210 and p["context"] not in used_contexts:
                best_p = p
                break
        if best_p is None:
            for p in article["paragraphs"]:
                if p["context"] not in used_contexts:
                    best_p = p
                    break
        if best_p is not None:
            selected_for_questions.append((article, best_p))
            used_contexts.add(best_p["context"])
        if len(selected_for_questions) == 40:
            break

    # Pass 2: if fewer than 40 articles, pick a second paragraph from the first articles
    if len(selected_for_questions) < 40:
        for article in articles:
            for p in article["paragraphs"]:
                wc = len(p["context"].split())
                if 100 <= wc <= 210 and p["context"] not in used_contexts:
                    selected_for_questions.append((article, p))
                    used_contexts.add(p["context"])
                    break
            if len(selected_for_questions) == 40:
                break

    assert len(selected_for_questions) == 40, f"Expected 40 pairs, got {len(selected_for_questions)}"

    questions: list[dict[str, Any]] = []
    # 15 boolean, 15 choice, 10 score = 40 questions
    for i, (article, paragraph) in enumerate(selected_for_questions, start=1):
        title = article["title"].replace("_", " ")
        if i <= 15:
            q_obj = build_boolean_question(i, article, paragraph)
        elif i <= 30:
            distractors = [t for t in all_titles if t != title]
            d1 = distractors[(i * 3) % len(distractors)]
            d2 = distractors[(i * 7 + 1) % len(distractors)]
            q_obj = build_choice_question(i, article, paragraph, [d1, d2])
        else:
            q_obj = build_score_question(i, article, paragraph)
        questions.append(q_obj)

    # Select 15 distinct test context passages (disjoint from question excerpts)
    contexts: list[dict[str, Any]] = []
    for article in articles:
        if len(contexts) >= 15:
            break
        title = article["title"].replace("_", " ")
        for p in article["paragraphs"]:
            text = p["context"].strip()
            wc = len(text.split())
            if text not in used_contexts and 90 <= wc <= 220:
                c_stats = count_text_stats(text)
                contexts.append(
                    {
                        "id": f"ctx{len(contexts) + 1:02d}",
                        "topic": title,
                        "text": text,
                        "token_stats": c_stats,
                    }
                )
                used_contexts.add(text)
                break

    q_chars = sum(q["token_stats"]["chars"] for q in questions)
    q_words = sum(q["token_stats"]["words"] for q in questions)
    q_regex_tokens = sum(q["token_stats"]["regex_tokens"] for q in questions)
    q_est_tokens = sum(q["token_stats"]["estimated_tokens"] for q in questions)
    q_token_list = [q["token_stats"]["estimated_tokens"] for q in questions]

    c_chars = sum(c["token_stats"]["chars"] for c in contexts)
    c_words = sum(c["token_stats"]["words"] for c in contexts)
    c_est_tokens = sum(c["token_stats"]["estimated_tokens"] for c in contexts)

    type_counts = {
        "boolean": sum(1 for q in questions if q["type"] == "boolean"),
        "choice": sum(1 for q in questions if q["type"] == "choice"),
        "score": sum(1 for q in questions if q["type"] == "score"),
    }

    if q_est_tokens <= 8000:
        raise ValueError(
            f"Total estimated tokens across 40 questions ({q_est_tokens}) must exceed 8,000!"
        )

    return {
        "dataset_source": {
            "name": "SQuAD v2.0 (Stanford Question Answering Dataset, dev-v2.0)",
            "url": SQUAD_V2_DEV_URL,
            "raw_file": str(RAW_DATASET_PATH),
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "metadata": {
            "num_questions": len(questions),
            "question_type_counts": type_counts,
            "num_contexts": len(contexts),
            "questions_total_chars": q_chars,
            "questions_total_words": q_words,
            "questions_total_regex_tokens": q_regex_tokens,
            "questions_total_estimated_tokens": q_est_tokens,
            "avg_tokens_per_question": round(q_est_tokens / len(questions), 2),
            "min_tokens_per_question": min(q_token_list),
            "max_tokens_per_question": max(q_token_list),
            "contexts_total_chars": c_chars,
            "contexts_total_words": c_words,
            "contexts_total_estimated_tokens": c_est_tokens,
            "token_estimation_method": "max(ceil(words * 1.3), ceil(chars / 4))",
        },
        "questions": questions,
        "contexts": contexts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SQuAD v2.0 and generate 40-question benchmark.")
    parser.add_argument("--force", action="store_true", help="Re-download raw dataset even if cached.")
    args = parser.parse_args()

    raw_path = download_squad(SQUAD_V2_DEV_URL, RAW_DATASET_PATH, force=args.force)
    with raw_path.open("r", encoding="utf-8") as f:
        squad_data = json.load(f)

    benchmark = build_benchmark(squad_data)
    OUTPUT_BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_BENCHMARK_PATH.open("w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    meta = benchmark["metadata"]
    print("\nBenchmark generated successfully:")
    print(f"  Output file : {OUTPUT_BENCHMARK_PATH}")
    print(f"  Questions   : {meta['num_questions']} ({meta['question_type_counts']})")
    print(f"  Total chars : {meta['questions_total_chars']:,}")
    print(f"  Total words : {meta['questions_total_words']:,}")
    print(f"  Regex tokens: {meta['questions_total_regex_tokens']:,}")
    print(f"  Est. tokens : {meta['questions_total_estimated_tokens']:,} "
          f"(avg {meta['avg_tokens_per_question']}, min {meta['min_tokens_per_question']}, max {meta['max_tokens_per_question']})")
    print(f"  Contexts    : {meta['num_contexts']} ({meta['contexts_total_estimated_tokens']:,} est. tokens)")


if __name__ == "__main__":
    main()
