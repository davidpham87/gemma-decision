#!/usr/bin/env python3
"""Generate an 80-question (>16k tokens) benchmark dataset from SQuAD v2.0."""

import json
import math
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
OUT_PATH = BASE_DIR / "data" / "benchmark_80q.json"

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def stats(text: str) -> dict[str, int]:
    chars = len(text)
    words = len(text.split())
    return {
        "chars": chars,
        "words": words,
        "regex_tokens": len(TOKEN_RE.findall(text)),
        "estimated_tokens": max(math.ceil(words * 1.3), math.ceil(chars / 4)),
    }


def main() -> None:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)

    # Collect (topic, context, question_text) tuples from distinct paragraphs
    entries = []
    for article in squad["data"]:
        topic = article["title"].replace("_", " ")
        for para in article["paragraphs"]:
            ctx = para["context"].strip()
            qas = para.get("qas", [])
            if len(ctx) > 400 and qas:
                entries.append((topic, ctx, qas[0]["question"].strip()))

    # Use first 80 entries for 80 questions (30 boolean, 30 choice, 20 score), next 15 for contexts
    questions = []
    for i in range(80):
        topic, ctx, q_text = entries[i]
        qid = f"q{i + 1:02d}"
        excerpt = ctx[:900]
        if i < 30:
            prompt = (
                f"Decision Task (Boolean Verification - Topic: {topic}):\n"
                f"Evaluate whether the input passage provides direct factual evidence answering: '{q_text}'\n"
                f"Reference background for {topic}: {excerpt}\n"
                f"Return True if the passage substantively supports or answers this topic and question, otherwise False."
            )
            questions.append({
                "id": qid,
                "type": "boolean",
                "topic": topic,
                "prompt": prompt,
                "options": ["Yes", "No"],
                "token_stats": stats(prompt),
            })
        elif i < 60:
            alt1 = entries[(i + 10) % len(entries)][0]
            alt2 = entries[(i + 20) % len(entries)][0]
            prompt = (
                f"Decision Task (Multiple-Choice Classification - Topic: {topic}):\n"
                f"Classify how the input passage relates to {topic} and the question '{q_text}'.\n"
                f"Reference background: {excerpt}"
            )
            options = [
                f"A) Directly addresses {topic} and supplies concrete evidence relevant to: {q_text}",
                f"B) Primarily discusses {alt1} rather than {topic}",
                f"C) Primarily discusses {alt2} with only tangential overlap",
                f"D) Unrelated to {topic}, {alt1}, and {alt2}",
            ]
            questions.append({
                "id": qid,
                "type": "choice",
                "topic": topic,
                "prompt": prompt,
                "options": options,
                "token_stats": stats(prompt + "\n" + "\n".join(options)),
            })
        else:
            prompt = (
                f"Decision Task (Rubric Scoring 1-5 - Topic: {topic}):\n"
                f"Score how thoroughly the input passage covers {topic} and addresses '{q_text}'.\n"
                f"Reference background: {excerpt}"
            )
            rubric = {
                "1": f"Completely unrelated to {topic} and provides no information for '{q_text}'.",
                "2": f"Mentions a tangential concept loosely adjacent to {topic} without answering '{q_text}'.",
                "3": f"Partially discusses {topic} with some relevant context but omits key facts for '{q_text}'.",
                "4": f"Clearly discusses {topic} and provides strong supporting evidence for '{q_text}'.",
                "5": f"Comprehensively covers {topic} and directly, unambiguously answers '{q_text}'.",
            }
            questions.append({
                "id": qid,
                "type": "score",
                "topic": topic,
                "prompt": prompt,
                "options": ["1", "2", "3", "4", "5"],
                "rubric": rubric,
                "token_stats": stats(prompt + "\n" + "\n".join(rubric.values())),
            })

    contexts = []
    for j in range(15):
        topic, ctx, _ = entries[100 + j]
        contexts.append({
            "id": f"ctx{j + 1:02d}",
            "topic": topic,
            "text": ctx,
            "token_stats": stats(ctx),
        })

    out = {
        "dataset_source": "SQuAD v2.0 (dev-v2.0.json)",
        "metadata": {
            "num_questions": len(questions),
            "num_contexts": len(contexts),
            "total_estimated_question_tokens": sum(q["token_stats"]["estimated_tokens"] for q in questions),
        },
        "questions": questions,
        "contexts": contexts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_PATH}: {len(questions)} questions ({out['metadata']['total_estimated_question_tokens']:,} est. tokens), {len(contexts)} contexts.")


if __name__ == "__main__":
    main()
