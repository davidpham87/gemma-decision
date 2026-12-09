#!/usr/bin/env python3
"""Benchmark Chunk + Gate pipeline performance across input modalities:
1. Text-only (1,500-tok noisy docs + no-age negatives, EmbeddingGemma 2 270M)
2. Image-only (5 age ID cards + 2 non-age images, EmbeddingGemma 2 440M)
3. Multimodal (Image + 1,000-tok noisy text):
   - Fused whole-input vs. Decoupled Per-Modality Chunk + Gate
   - Tests: (a) Age in Image + Noisy Text, (b) Age in Text + Noisy Image, (c) Neither (Abstention)

Key optimization: Using a 2-option ChoiceQuestion Gate (`mentions_age` vs `no_age`) shares the
EXACT SAME `task: question answering | query:` embedding with the 5-way age ChoiceQuestion —
so Stage 2 runs Gate + Classification in <0.5 ms with ZERO extra forward passes!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
)
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
RAW_SQUAD = BASE_DIR / "data" / "squad_dev_v2.0.json"
AGE_IMG_DIR = BASE_DIR / "data" / "age_images"
MISC_IMG_DIR = BASE_DIR / "data" / "images"
OUT_JSON = BASE_DIR / "results" / "benchmark_chunk_gate_modalities.json"

CLASSES = ["child", "teen", "young_adult", "middle_aged", "senior"]

AGE_CRITERIA = {
    "child": "A child aged 0 to 12 years old in elementary school.",
    "teen": "A teenager aged 13 to 17 years old in high school.",
    "young_adult": "A young adult aged 18 to 34 years old in college or early career.",
    "middle_aged": "A middle-aged adult aged 35 to 59 years old in mid-career.",
    "senior": "A retired senior citizen aged 60 or older.",
}

GATE_CRITERIA = {
    "has_age": "Explicitly mentions a specific person's age in years, grade level, retirement status, or age group (child, teenager, young adult, middle-aged, senior).",
    "no_age": "General encyclopedia, technical, financial, shipping, or server log content that does not state a specific person's age or age bracket.",
}

NEEDLES = {
    "child": "Patient note: Leo is an 8-year-old child in 3rd grade attending elementary school.",
    "teen": "Patient note: Maya is a 16-year-old teenager in high school preparing for her driver's permit.",
    "young_adult": "Patient note: Daniel is a 26-year-old young adult working his first job after college graduation.",
    "middle_aged": "Patient note: Sarah is a 47-year-old middle-aged professional with twenty years of career experience.",
    "senior": "Patient note: Arthur is a 74-year-old retired senior citizen living on his pension.",
}

AGE_IMAGES = {
    "child": AGE_IMG_DIR / "child_8yo.png",
    "teen": AGE_IMG_DIR / "teen_16yo.png",
    "young_adult": AGE_IMG_DIR / "young_adult_26yo.png",
    "middle_aged": AGE_IMG_DIR / "middle_aged_47yo.png",
    "senior": AGE_IMG_DIR / "senior_74yo.png",
}

NO_AGE_IMAGES = [
    MISC_IMG_DIR / "error_502_screen.png",
    MISC_IMG_DIR / "shipping_label.png",
]


def load_clean_distractors(enc, total_tokens: int, offset: int = 0) -> str:
    with open(RAW_SQUAD, "r", encoding="utf-8") as f:
        squad = json.load(f)
    paras = []
    for art in squad["data"]:
        t = art["title"].lower()
        if any(w in t for w in ("norman", "person", "child", "king", "queen", "age", "student", "school")):
            continue
        for p in art["paragraphs"]:
            txt = p["context"].strip()
            low = txt.lower()
            if not any(w in low for w in ("year-old", "years old", "teenager", "senior", "retired", "child", "adult")):
                paras.append(txt)
    selected = paras[offset:]
    joined = "\n\n".join(selected)
    toks = enc.encode(joined)[:total_tokens]
    return enc.decode(toks)


def chunk_text(enc, text: str, chunk_tokens: int = 200) -> list[str]:
    toks = enc.encode(text)
    return [enc.decode(toks[i : i + chunk_tokens]) for i in range(0, len(toks), chunk_tokens)]


def inject_middle(enc, distractor: str, needle: str) -> str:
    toks = enc.encode(distractor)
    mid = len(toks) // 2
    return enc.decode(toks[:mid]) + "\n\n" + needle + "\n\n" + enc.decode(toks[mid:])


def make_gate_and_age_schema() -> dict[str, Any]:
    return {
        "gate": ChoiceQuestion(
            instructions="Does this input state a specific person's age or life stage?",
            criteria=GATE_CRITERIA,
        ),
        "age_class": ChoiceQuestion(
            instructions="Classify the person's age group.",
            criteria=AGE_CRITERIA,
        ),
    }


def eval_text_chunks_with_gate(
    ue: UniversalEmbedder,
    dm: DecisionMaker,
    schema: dict[str, Any],
    enc,
    doc: str,
    chunk_tokens: int = 200,
    gate_threshold: float = 0.5,
) -> dict[str, Any]:
    chunks = chunk_text(enc, doc, chunk_tokens=chunk_tokens)
    t_emb0 = time.perf_counter()
    vecs = [
        np.asarray(
            ue.embed_text(f"task: question answering | query: {ch}").embeddings[0].embedding,
            dtype=np.float32,
        )
        for ch in chunks
    ]
    embed_ms = (time.perf_counter() - t_emb0) * 1000.0

    t_eval0 = time.perf_counter()
    best_gate_p = -1.0
    best_idx = -1
    best_age = None
    best_age_p = 0.0
    for idx, vec in enumerate(vecs):
        res = _eval_native_with_embedding(dm, vec, schema)
        gp = res["gate"].probabilities["has_age"]
        if gp > best_gate_p:
            best_gate_p = gp
            best_idx = idx
            best_age = res["age_class"].selected_key
            best_age_p = res["age_class"].probabilities[best_age]
    stage2_ms = (time.perf_counter() - t_eval0) * 1000.0

    passed = best_gate_p >= gate_threshold
    return {
        "num_chunks": len(chunks),
        "embed_ms": round(embed_ms, 1),
        "stage2_ms": round(stage2_ms, 3),
        "total_ms": round(embed_ms + stage2_ms, 1),
        "best_chunk_idx": best_idx,
        "gate_p": round(best_gate_p, 4),
        "gate_passed": passed,
        "pred": best_age if passed else None,
        "age_p": round(best_age_p, 4),
    }


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    schema = make_gate_and_age_schema()
    dist_1500_a = load_clean_distractors(enc, 1500, offset=0)
    dist_1500_b = load_clean_distractors(enc, 1500, offset=20)
    dist_1000 = load_clean_distractors(enc, 1000, offset=5)

    results: dict[str, Any] = {}

    # =========================================================================
    # MODALITY 1: TEXT-ONLY (270M) — 1,500-tok noisy docs + 2 no-age negatives
    # =========================================================================
    print("=" * 76, flush=True)
    print("MODALITY 1: TEXT-ONLY (270M) — 1,500-tok Chunk (~200t) + Gate", flush=True)
    print("=" * 76, flush=True)

    dm270 = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), max_num_tokens=2048)
    )
    dm270.prewarm_schema(schema)
    ue270 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
    )

    text_pos = []
    for cls in CLASSES:
        doc = inject_middle(enc, dist_1500_a, NEEDLES[cls])
        r = eval_text_chunks_with_gate(ue270, dm270, schema, enc, doc, chunk_tokens=200)
        r["true"] = cls
        r["correct"] = r["pred"] == cls
        text_pos.append(r)
        print(
            f"  [Text Pos {cls:11s}] gate_p={r['gate_p']:.3f} (chunk {r['best_chunk_idx']}/{r['num_chunks']}) "
            f"-> pred={str(r['pred']):11s} (ok={r['correct']}) | embed={r['embed_ms']:.0f}ms stage2={r['stage2_ms']:.2f}ms",
            flush=True,
        )

    text_neg = []
    for i, ndoc in enumerate([dist_1500_a, dist_1500_b], 1):
        r = eval_text_chunks_with_gate(ue270, dm270, schema, enc, ndoc, chunk_tokens=200)
        r["true"] = None
        r["abstained"] = r["pred"] is None
        text_neg.append(r)
        print(
            f"  [Text Neg #{i}         ] gate_p={r['gate_p']:.3f} -> pred={str(r['pred']):11s} (abstained={r['abstained']}) | total={r['total_ms']:.0f}ms",
            flush=True,
        )

    # Also measure 1 whole-doc 1,500-tok baseline on 270M for speed comparison
    t0 = time.perf_counter()
    whole_res = dm270.evaluate_schema(inject_middle(enc, dist_1500_a, NEEDLES["middle_aged"]), schema)
    whole_1500_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  [Whole-doc 1500t ref  ] gate_p={whole_res['gate'].probabilities['has_age']:.3f} "
        f"pred={whole_res['age_class'].selected_key} | {whole_1500_ms:.0f}ms\n",
        flush=True,
    )

    ue270.close()
    dm270.close()

    results["text_only_270m"] = {
        "pos_accuracy": f"{sum(x['correct'] for x in text_pos)}/{len(text_pos)}",
        "neg_abstention": f"{sum(x['abstained'] for x in text_neg)}/{len(text_neg)}",
        "mean_embed_ms": round(sum(x["embed_ms"] for x in text_pos) / len(text_pos), 1),
        "mean_stage2_ms": round(sum(x["stage2_ms"] for x in text_pos) / len(text_pos), 3),
        "mean_total_ms": round(sum(x["total_ms"] for x in text_pos) / len(text_pos), 1),
        "whole_doc_1500t_ms": round(whole_1500_ms, 1),
        "positives": text_pos,
        "negatives": text_neg,
    }

    # =========================================================================
    # MODALITY 2: IMAGE-ONLY (440M, vision_tokens_per_image=70) + Gate
    # =========================================================================
    print("=" * 76, flush=True)
    print("MODALITY 2: IMAGE-ONLY (440M, vt=70) — Gate + 5-Way Choice", flush=True)
    print("=" * 76, flush=True)

    dm440 = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_440M)), max_num_tokens=2048)
    )
    dm440.prewarm_schema(schema)
    ue440 = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            vision_tokens_per_image=70,
        )
    )

    img_cache: dict[str, tuple[np.ndarray, float]] = {}

    def embed_image_qa(key: str, img_bytes: bytes) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        vec = np.asarray(
            ue440.embed_content([
                TextPart("task: question answering | query: "),
                ImagePart(image_bytes=img_bytes),
            ]).embeddings[0].embedding,
            dtype=np.float32,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        img_cache[key] = (vec, ms)
        return vec, ms

    img_pos = []
    for cls in CLASSES:
        vec, emb_ms = embed_image_qa(cls, AGE_IMAGES[cls].read_bytes())
        t0 = time.perf_counter()
        res = _eval_native_with_embedding(dm440, vec, schema)
        s2_ms = (time.perf_counter() - t0) * 1000.0
        gp = res["gate"].probabilities["has_age"]
        passed = gp >= 0.5
        pred = res["age_class"].selected_key if passed else None
        row = {
            "true": cls,
            "gate_p": round(gp, 4),
            "gate_passed": passed,
            "pred": pred,
            "correct": pred == cls,
            "embed_ms": round(emb_ms, 1),
            "stage2_ms": round(s2_ms, 3),
        }
        img_pos.append(row)
        print(
            f"  [Img Pos  {cls:11s}] gate_p={gp:.3f} -> pred={str(pred):11s} (ok={row['correct']}) | embed={emb_ms:.0f}ms stage2={s2_ms:.2f}ms",
            flush=True,
        )

    img_neg = []
    for idx, pth in enumerate(NO_AGE_IMAGES, 1):
        vec, emb_ms = embed_image_qa(f"neg_{idx}", pth.read_bytes())
        t0 = time.perf_counter()
        res = _eval_native_with_embedding(dm440, vec, schema)
        s2_ms = (time.perf_counter() - t0) * 1000.0
        gp = res["gate"].probabilities["has_age"]
        passed = gp >= 0.5
        pred = res["age_class"].selected_key if passed else None
        row = {
            "file": pth.name,
            "gate_p": round(gp, 4),
            "gate_passed": passed,
            "pred": pred,
            "abstained": pred is None,
            "embed_ms": round(emb_ms, 1),
            "stage2_ms": round(s2_ms, 3),
        }
        img_neg.append(row)
        print(
            f"  [Img Neg  {pth.name:11s}] gate_p={gp:.3f} -> pred={str(pred):11s} (abstained={row['abstained']}) | embed={emb_ms:.0f}ms stage2={s2_ms:.2f}ms",
            flush=True,
        )

    results["image_only_440m"] = {
        "pos_accuracy": f"{sum(x['correct'] for x in img_pos)}/{len(img_pos)}",
        "neg_abstention": f"{sum(x['abstained'] for x in img_neg)}/{len(img_neg)}",
        "mean_embed_ms": round(sum(x["embed_ms"] for x in img_pos[1:]) / max(1, len(img_pos) - 1), 1),  # warm (excl. 1st vision load)
        "mean_stage2_ms": round(sum(x["stage2_ms"] for x in img_pos) / len(img_pos), 3),
        "positives": img_pos,
        "negatives": img_neg,
    }

    # =========================================================================
    # MODALITY 3: MULTIMODAL DECOUPLED CHUNK + GATE (Image + 1,000-tok Text)
    # =========================================================================
    print("\n" + "=" * 76, flush=True)
    print("MODALITY 3: MULTIMODAL DECOUPLED CHUNK + GATE (Image + 1,000-tok Text)", flush=True)
    print("=" * 76, flush=True)

    # Pre-evaluate the 1,000-tok noisy text baseline once (5 chunks of 200t using 440M text encoder)
    noisy_text_gate = eval_text_chunks_with_gate(ue440, dm440, schema, enc, dist_1000, chunk_tokens=200)
    print(f"  [Noisy 1000t text channel] chunks={noisy_text_gate['num_chunks']} gate_p={noisy_text_gate['gate_p']:.3f} total={noisy_text_gate['total_ms']:.0f}ms", flush=True)

    # Scenario 3A: Age in Image + 1,000-tok irrelevant text (all 5 classes)
    mm_3a = []
    for cls in CLASSES:
        ivec, i_emb_ms = img_cache[cls]
        ires = _eval_native_with_embedding(dm440, ivec, schema)
        igp = ires["gate"].probabilities["has_age"]
        tgp = noisy_text_gate["gate_p"]
        # Pick winning channel by gate_p
        if max(igp, tgp) < 0.5:
            pred, winner = None, "abstain"
        elif igp >= tgp:
            pred, winner = ires["age_class"].selected_key, "image"
        else:
            pred, winner = noisy_text_gate["pred"], "text_chunk"
        mm_3a.append({
            "true": cls,
            "img_gate_p": round(igp, 4),
            "txt_gate_p": round(tgp, 4),
            "winner_channel": winner,
            "pred": pred,
            "correct": pred == cls,
            "decoupled_total_ms": round(i_emb_ms + noisy_text_gate["total_ms"], 1),
        })
    print(
        f"  [3A: Age in Image + 1000t Noisy Text] Acc={sum(x['correct'] for x in mm_3a)}/5 "
        f"| winner=image:{sum(x['winner_channel']=='image' for x in mm_3a)}/5 "
        f"| mean_decoupled_ms={sum(x['decoupled_total_ms'] for x in mm_3a)/5:.0f}ms (vs ~17,900ms fused!)",
        flush=True,
    )

    # Scenario 3B: Irrelevant Image (error_502_screen.png) + 1,000-tok text with age needle (3 classes to keep fast)
    mm_3b = []
    neg_ivec, neg_i_ms = img_cache["neg_1"]
    neg_ires = _eval_native_with_embedding(dm440, neg_ivec, schema)
    neg_igp = neg_ires["gate"].probabilities["has_age"]
    for cls in ("child", "middle_aged", "senior"):
        doc = inject_middle(enc, dist_1000, NEEDLES[cls])
        tr = eval_text_chunks_with_gate(ue440, dm440, schema, enc, doc, chunk_tokens=200)
        tgp = tr["gate_p"]
        if max(neg_igp, tgp) < 0.5:
            pred, winner = None, "abstain"
        elif tgp >= neg_igp:
            pred, winner = tr["pred"], "text_chunk"
        else:
            pred, winner = neg_ires["age_class"].selected_key, "image"
        mm_3b.append({
            "true": cls,
            "img_gate_p": round(neg_igp, 4),
            "txt_gate_p": round(tgp, 4),
            "winner_channel": winner,
            "pred": pred,
            "correct": pred == cls,
            "decoupled_total_ms": round(neg_i_ms + tr["total_ms"], 1),
        })
        print(
            f"  [3B: Noisy Img + Age in 1000t ({cls:11s})] img_gp={neg_igp:.3f} txt_gp={tgp:.3f} -> winner={winner:10s} pred={str(pred):11s} (ok={pred==cls}) | {neg_i_ms + tr['total_ms']:.0f}ms",
            flush=True,
        )

    # Scenario 3C: Irrelevant Image + 1,000-tok Irrelevant Text (Full Multimodal Abstention)
    mm_3c_passed = max(neg_igp, noisy_text_gate["gate_p"]) >= 0.5
    mm_3c = {
        "img_gate_p": round(neg_igp, 4),
        "txt_gate_p": round(noisy_text_gate["gate_p"], 4),
        "abstained": not mm_3c_passed,
    }
    print(f"  [3C: Neither has age (Abstention)  ] img_gp={neg_igp:.3f} txt_gp={noisy_text_gate['gate_p']:.3f} -> abstained={mm_3c['abstained']}", flush=True)

    ue440.close()
    dm440.close()

    results["multimodal_decoupled_440m"] = {
        "scenario_3a_age_in_image": {
            "accuracy": f"{sum(x['correct'] for x in mm_3a)}/{len(mm_3a)}",
            "mean_decoupled_ms": round(sum(x["decoupled_total_ms"] for x in mm_3a) / len(mm_3a), 1),
            "fused_baseline_ms_from_prev_bench": 17897.3,
            "cases": mm_3a,
        },
        "scenario_3b_age_in_text": {
            "accuracy": f"{sum(x['correct'] for x in mm_3b)}/{len(mm_3b)}",
            "mean_decoupled_ms": round(sum(x["decoupled_total_ms"] for x in mm_3b) / len(mm_3b), 1),
            "cases": mm_3b,
        },
        "scenario_3c_neither_abstention": mm_3c,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full modality analysis to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
