#!/usr/bin/env python3
"""Compare 1x 5-way ChoiceQuestion vs. 5x one-vs-rest BooleanQuestions
(both zero-shot and fitted-head) across noisy text lengths + a no-age negative doc."""

from __future__ import annotations

import json
import time
from pathlib import Path

import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
OUT_PATH = BASE_DIR / "results" / "benchmark_choice_vs_binary.json"

CLASSES = ["child", "teen", "young_adult", "middle_aged", "senior"]

CRITERIA = {
    "child": "The person is a child aged 0 to 12 years old in elementary school.",
    "teen": "The person is a teenager aged 13 to 17 years old in high school.",
    "young_adult": "The person is a young adult aged 18 to 34 years old starting their career or in college.",
    "middle_aged": "The person is a middle-aged adult aged 35 to 59 years old in mid-career.",
    "senior": "The person is a retired senior citizen aged 60 or older.",
}

NEEDLES = {
    "child": "Patient note: Leo is an 8-year-old child in 3rd grade attending elementary school.",
    "teen": "Patient note: Maya is a 16-year-old teenager in high school preparing for her driver's permit.",
    "young_adult": "Patient note: Daniel is a 26-year-old young adult working his first job after college graduation.",
    "middle_aged": "Patient note: Sarah is a 47-year-old middle-aged professional with twenty years of career experience.",
    "senior": "Patient note: Arthur is a 74-year-old retired senior citizen living on his pension.",
}

TRAIN_EXAMPLES = {
    "child": [
        "Emma is a 7-year-old child learning multiplication in second grade.",
        "The 9-year-old elementary school boy loves riding his bicycle.",
        "Patient is a 6-year-old kid brought in by parents for a pediatric checkup.",
        "Lucas, age 10, plays youth soccer after grade school.",
        "A 5-year-old kindergarten child attending story time.",
    ],
    "teen": [
        "Chloe is a 15-year-old high school sophomore studying for biology.",
        "The 17-year-old teenager is applying to colleges this fall.",
        "Noah, age 14, plays varsity basketball as a high school freshman.",
        "A 16-year-old adolescent practicing driving with a learner's permit.",
        "Teenage student, 13 years old, joined the junior robotics club.",
    ],
    "young_adult": [
        "Alex is a 24-year-old recent university graduate starting as an analyst.",
        "The 29-year-old young professional rents an apartment downtown.",
        "Priya, age 22, is completing her senior year of college.",
        "A 31-year-old young adult software engineer early in their career.",
        "Jordan, 27 years old, works at a startup after grad school.",
    ],
    "middle_aged": [
        "David is a 45-year-old director with two decades of industry experience.",
        "The 52-year-old middle-aged architect manages a regional firm.",
        "Elena, age 41, balances her established career and family.",
        "A 49-year-old seasoned executive approaching twenty-five years at work.",
        "Marcus, 56 years old, is a senior partner planning future retirement.",
    ],
    "senior": [
        "Margaret is a 72-year-old retired teacher enjoying her grandchildren.",
        "The 68-year-old senior citizen collects Social Security and Medicare.",
        "Robert, age 81, lives in an assisted retirement community.",
        "A 76-year-old elderly pensioner who retired ten years ago.",
        "Evelyn, 69 years old, volunteers part-time during retirement.",
    ],
}

NO_AGE_EXAMPLES = [
    "Quarterly cloud infrastructure latency improved by 14% after upgrading the load balancer.",
    "Igneous rocks form from the cooling and solidification of magma or lava.",
    "The HTTP 502 error occurs when an upstream gateway returns an invalid response.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "Standard shipping takes three to five business days within the continental United States.",
]


def load_distractor_text(enc, target_tokens: int) -> str:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)
    buf = []
    for art in squad["data"]:
        title = art["title"].lower()
        if any(w in title for w in ("norman", "person", "child", "king", "queen", "age")):
            continue
        for p in art["paragraphs"]:
            txt = p["context"].strip()
            if not any(w in txt.lower() for w in ("year-old", "years old", "teenager", "senior", "retired")):
                buf.append(txt)
            joined = "\n\n".join(buf)
            if len(enc.encode(joined)) >= target_tokens + 100:
                toks = enc.encode(joined)[:target_tokens]
                return enc.decode(toks)
    raise RuntimeError("Not enough distractor text")


def inject_middle(enc, distractor: str, needle: str) -> str:
    toks = enc.encode(distractor)
    mid = len(toks) // 2
    return enc.decode(toks[:mid]) + "\n\n" + needle + "\n\n" + enc.decode(toks[mid:])


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    distractors = {
        300: load_distractor_text(enc, 300),
        800: load_distractor_text(enc, 800),
        1500: load_distractor_text(enc, 1500),
    }

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), max_num_tokens=2048)
    )

    choice_schema = {
        "age_choice": ChoiceQuestion(
            instructions="Determine the age group of the person described in the passage.",
            criteria=CRITERIA,
        )
    }
    bool_zs_schema = {f"is_{c}": BooleanQuestion(condition=CRITERIA[c]) for c in CLASSES}

    # Fit 5 one-vs-rest Boolean heads (positives = class c; negatives = other classes + no-age docs)
    bool_fit_train = {}
    for c in CLASSES:
        negs = []
        for other in CLASSES:
            if other != c:
                negs.extend(TRAIN_EXAMPLES[other][:2])
        negs.extend(NO_AGE_EXAMPLES)
        bool_fit_train[f"fit_{c}"] = BooleanQuestion(
            condition=CRITERIA[c],
            input_prompt=InputPrompt.CLASSIFICATION,
            positive_examples=TRAIN_EXAMPLES[c],
            negative_examples=negs,
        )

    t0 = time.perf_counter()
    heads = dm.export_fitted_heads(bool_fit_train)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    bool_fit_schema = {k: BooleanQuestion(fitted_head=v, threshold=0.5) for k, v in heads.items()}

    dm.prewarm_schema(choice_schema)
    dm.prewarm_schema(bool_zs_schema)
    dm.prewarm_schema(bool_fit_schema)
    print(f"Prewarmed all 3 schemas (fitted 5x OvR Boolean heads in {fit_ms:.0f} ms)\n", flush=True)

    conditions = [
        ("clean", 0),
        ("300_tok", 300),
        ("800_tok", 800),
        ("1500_tok", 1500),
    ]

    summary = {}
    for cond_name, dist_len in conditions:
        c_ok = 0
        bz_argmax_ok = 0
        bz_exact_ok = 0
        bf_argmax_ok = 0
        bf_exact_ok = 0
        lat_c, lat_bz, lat_bf = [], [], []
        per_class = {}

        for cls in CLASSES:
            doc = NEEDLES[cls] if dist_len == 0 else inject_middle(enc, distractors[dist_len], NEEDLES[cls])

            t0 = time.perf_counter()
            r_c = dm.evaluate_schema(doc, choice_schema)["age_choice"]
            lat_c.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            r_bz = dm.evaluate_schema(doc, bool_zs_schema)
            lat_bz.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            r_bf = dm.evaluate_schema(doc, bool_fit_schema)
            lat_bf.append((time.perf_counter() - t0) * 1000.0)

            bz_probs = {c: r_bz[f"is_{c}"].probability_true for c in CLASSES}
            bz_trues = [c for c in CLASSES if r_bz[f"is_{c}"].value]
            bz_top = max(CLASSES, key=lambda c: bz_probs[c])

            bf_probs = {c: r_bf[f"fit_{c}"].probability_true for c in CLASSES}
            bf_trues = [c for c in CLASSES if r_bf[f"fit_{c}"].value]
            bf_top = max(CLASSES, key=lambda c: bf_probs[c])

            c_ok += int(r_c.selected_key == cls)
            bz_argmax_ok += int(bz_top == cls)
            bz_exact_ok += int(bz_trues == [cls])
            bf_argmax_ok += int(bf_top == cls)
            bf_exact_ok += int(bf_trues == [cls])

            per_class[cls] = {
                "choice_pred": r_c.selected_key,
                "choice_p": round(r_c.probabilities[r_c.selected_key], 3),
                "bool_zs_top": bz_top,
                "bool_zs_trues": bz_trues,
                "bool_zs_probs": {k: round(v, 3) for k, v in bz_probs.items()},
                "bool_fit_top": bf_top,
                "bool_fit_trues": bf_trues,
                "bool_fit_probs": {k: round(v, 3) for k, v in bf_probs.items()},
            }

        row = {
            "choice_5way_acc": f"{c_ok}/5 ({c_ok * 20}%)",
            "choice_lat_ms": round(sum(lat_c) / 5, 1),
            "bool_5x_zs_argmax_acc": f"{bz_argmax_ok}/5 ({bz_argmax_ok * 20}%)",
            "bool_5x_zs_exact_set_acc": f"{bz_exact_ok}/5 ({bz_exact_ok * 20}%)",
            "bool_5x_zs_lat_ms": round(sum(lat_bz) / 5, 1),
            "bool_5x_fit_argmax_acc": f"{bf_argmax_ok}/5 ({bf_argmax_ok * 20}%)",
            "bool_5x_fit_exact_set_acc": f"{bf_exact_ok}/5 ({bf_exact_ok * 20}%)",
            "bool_5x_fit_lat_ms": round(sum(lat_bf) / 5, 1),
            "per_class": per_class,
        }
        summary[cond_name] = row
        print(
            f"[{cond_name:8s}] Choice 5-way: {row['choice_5way_acc']:10s} ({row['choice_lat_ms']:6.1f} ms) | "
            f"5x Bool ZS: argmax={row['bool_5x_zs_argmax_acc']:10s}, exact={row['bool_5x_zs_exact_set_acc']:10s} ({row['bool_5x_zs_lat_ms']:6.1f} ms) | "
            f"5x Bool Fit: argmax={row['bool_5x_fit_argmax_acc']:10s}, exact={row['bool_5x_fit_exact_set_acc']:10s} ({row['bool_5x_fit_lat_ms']:6.1f} ms)",
            flush=True,
        )

    # Abstention test: pure 300-token distractor with NO person/age mentioned at all!
    no_age_doc = distractors[300]
    r_c_none = dm.evaluate_schema(no_age_doc, choice_schema)["age_choice"]
    r_bz_none = dm.evaluate_schema(no_age_doc, bool_zs_schema)
    r_bf_none = dm.evaluate_schema(no_age_doc, bool_fit_schema)
    abstention = {
        "choice_forced_pred": r_c_none.selected_key,
        "choice_p": round(r_c_none.probabilities[r_c_none.selected_key], 3),
        "bool_zs_trues": [c for c in CLASSES if r_bz_none[f"is_{c}"].value],
        "bool_zs_max_p": round(max(r_bz_none[f"is_{c}"].probability_true for c in CLASSES), 3),
        "bool_fit_trues": [c for c in CLASSES if r_bf_none[f"fit_{c}"].value],
        "bool_fit_max_p": round(max(r_bf_none[f"fit_{c}"].probability_true for c in CLASSES), 3),
    }
    print(f"\n[No-Age 300-tok Abstention Test] {abstention}", flush=True)

    dm.close()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"conditions": summary, "abstention_no_age_300tok": abstention}, f, indent=2)
    print(f"Saved results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
