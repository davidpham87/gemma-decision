#!/usr/bin/env python3
"""Benchmark MediaPipe Decision Maker (EmbeddingGemma 2 Text+Vision 440M) on multimodal
age detection: realistic ID/intake-card images paired with irrelevant SQuAD distractor text.

Evaluates 5 age classes x 3 noise levels (img_only, img_plus_300tok, img_plus_1000tok) = 15 cases
across 3 prewarmed questions in a single combined schema call per case:
  - score_age_class:  ScoreQuestion (5 ordered classes: 0=child .. 4=senior)
  - score_direct_age: ScoreQuestion (8 age decades: 10..80 -> predicted_age = (expected_score + 1) * 10)
  - choice_age_class: ChoiceQuestion (5 age classes)

Also benchmarks the 2-stage cached pipe (UniversalEmbedder with vision_tokens_per_image=70 ->
_eval_native_with_embedding) on one 1,000-token multimodal case for latency & parity comparison.
"""

from __future__ import annotations

import io
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
from PIL import Image, ImageDraw, ImageFont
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from multimodal_example import evaluate_multimodal_direct
from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = SCRIPT_DIR.parent
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
SQUAD_PATH = BASE_DIR / "data" / "squad_dev_v2.0.json"
AGE_IMG_DIR = BASE_DIR / "data" / "age_images"
RESULTS_PATH = BASE_DIR / "results" / "benchmark_age_multimodal.json"

AGE_CLASSES = ["child", "teen", "young_adult", "middle_aged", "senior"]

# Age-neutral Wikipedia articles from squad_dev_v2.0.json so distractors do not leak age cues
NEUTRAL_SQUAD_TITLES = [
    "Computational_complexity_theory",
    "Steam_engine",
    "Oxygen",
    "Amazon_rainforest",
    "Geology",
    "Packet_switching",
    "Prime_number",
    "Rhine",
    "Force",
]

CARD_SPECS: list[dict[str, Any]] = [
    {
        "filename": "child_8yo.png",
        "class_idx": 0,
        "class_key": "child",
        "true_age": 8,
        "header": "MEMBER ID CARD",
        "name": "Leo Carter",
        "initials": "LC",
        "age_line": "Age: 8 years old",
        "category_line": "Elementary School Child (Grade 3)",
        "footer_line": "ID: MEM-0803  |  Youth Library Pass",
        "accent": (37, 99, 235),       # bright blue
        "badge_bg": (219, 234, 254),
        "badge_fg": (30, 64, 175),
    },
    {
        "filename": "teen_16yo.png",
        "class_idx": 1,
        "class_key": "teen",
        "true_age": 16,
        "header": "STUDENT ID CARD",
        "name": "Maya Lin",
        "initials": "ML",
        "age_line": "Age: 16 years old",
        "category_line": "High School Teenager (Grade 11)",
        "footer_line": "ID: STU-1611  |  Westview High School",
        "accent": (13, 148, 136),      # teal
        "badge_bg": (204, 251, 241),
        "badge_fg": (17, 94, 89),
    },
    {
        "filename": "young_adult_26yo.png",
        "class_idx": 2,
        "class_key": "young_adult",
        "true_age": 26,
        "header": "EMPLOYEE BADGE",
        "name": "Daniel Brooks",
        "initials": "DB",
        "age_line": "Age: 26 years old",
        "category_line": "Young Adult Software Engineer",
        "footer_line": "ID: EMP-2604  |  Engineering Department",
        "accent": (67, 56, 202),       # indigo
        "badge_bg": (224, 231, 255),
        "badge_fg": (49, 46, 129),
    },
    {
        "filename": "middle_aged_47yo.png",
        "class_idx": 3,
        "class_key": "middle_aged",
        "true_age": 47,
        "header": "MEDICAL INTAKE",
        "name": "Sarah Vance",
        "initials": "SV",
        "age_line": "Age: 47 years old",
        "category_line": "Middle-Aged Adult (45-59)",
        "footer_line": "Patient ID: MED-4719  |  General Clinic",
        "accent": (153, 27, 27),       # clinical crimson
        "badge_bg": (254, 226, 226),
        "badge_fg": (127, 29, 29),
    },
    {
        "filename": "senior_74yo.png",
        "class_idx": 4,
        "class_key": "senior",
        "true_age": 74,
        "header": "SENIOR PASS",
        "name": "Arthur Pendelton",
        "initials": "AP",
        "age_line": "Age: 74 years old",
        "category_line": "Retired Senior Citizen (65+)",
        "footer_line": "Pass ID: SEN-7402  |  Lifetime Transit",
        "accent": (146, 64, 14),       # warm amber-brown
        "badge_bg": (254, 243, 199),
        "badge_fg": (120, 53, 15),
    },
]


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )
    try:
        return ImageFont.truetype(font_path, size)
    except Exception:
        return ImageFont.load_default()


def generate_age_card_png(spec: dict[str, Any], out_dir: Path) -> tuple[Path, bytes]:
    """Generate a clean, high-contrast 512x320 PNG profile/ID/intake card."""
    w, h = 512, 320
    img = Image.new("RGB", (w, h), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    accent = spec["accent"]
    badge_bg = spec["badge_bg"]
    badge_fg = spec["badge_fg"]

    # Outer card border
    draw.rectangle([0, 0, w - 1, h - 1], outline=(203, 213, 225), width=2)

    # Top header bar
    draw.rectangle([0, 0, w, 62], fill=accent)
    font_header = _load_font(True, 25)
    font_name = _load_font(True, 27)
    font_age = _load_font(True, 25)
    font_cat = _load_font(True, 21)
    font_footer = _load_font(False, 16)
    font_initials = _load_font(True, 30)

    draw.text((22, 16), spec["header"], fill=(255, 255, 255), font=font_header)

    # Left avatar/photo card frame
    av_x0, av_y0, av_x1, av_y1 = 22, 80, 122, 192
    draw.rounded_rectangle([av_x0, av_y0, av_x1, av_y1], radius=10, fill=badge_bg, outline=accent, width=2)
    # Stylized silhouette head & shoulders + monogram
    cx = (av_x0 + av_x1) // 2
    draw.ellipse([cx - 18, av_y0 + 14, cx + 18, av_y0 + 50], fill=accent)
    draw.chord([cx - 32, av_y0 + 54, cx + 32, av_y0 + 106], start=180, end=360, fill=accent)
    bbox = draw.textbbox((0, 0), spec["initials"], font=font_initials)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, av_y1 - 36), spec["initials"], fill=(255, 255, 255), font=font_initials)

    # Right side: Name + prominent Age pill
    draw.text((142, 82), spec["name"], fill=(15, 23, 42), font=font_name)
    draw.rounded_rectangle([142, 126, 488, 182], radius=8, fill=badge_bg, outline=accent, width=2)
    draw.text((158, 139), spec["age_line"], fill=badge_fg, font=font_age)

    # Category line (full width below photo)
    draw.line([(22, 210), (490, 210)], fill=(203, 213, 225), width=2)
    draw.text((22, 224), spec["category_line"], fill=(30, 41, 59), font=font_cat)

    # Footer metadata bar
    draw.rectangle([2, 272, w - 3, h - 3], fill=(241, 245, 249))
    draw.text((22, 285), spec["footer_line"], fill=(71, 85, 105), font=font_footer)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / spec["filename"]
    out_path.write_bytes(data)
    return out_path, data


def load_squad_distractor_pool(squad_path: Path) -> list[str]:
    """Extract age-neutral Wikipedia paragraphs from SQuAD dev v2.0."""
    with open(squad_path, "r", encoding="utf-8") as f:
        sq = json.load(f)

    by_title = {art["title"]: art for art in sq["data"]}
    paras: list[str] = []
    for title in NEUTRAL_SQUAD_TITLES:
        art = by_title.get(title)
        if not art:
            continue
        for p in art["paragraphs"]:
            ctx = p["context"].strip()
            if len(ctx) >= 200:
                paras.append(ctx)
    return paras


def build_distractor_text(
    paragraphs: list[str],
    enc: tiktoken.Encoding,
    target_tokens: int,
    start_idx: int,
) -> tuple[str, int]:
    """Assemble irrelevant Wikipedia distractor text trimmed cleanly to ~target_tokens."""
    if target_tokens <= 0:
        return "", 0

    chunks: list[str] = []
    total_toks = 0
    idx = start_idx
    while total_toks < target_tokens:
        p = paragraphs[idx % len(paragraphs)]
        idx += 1
        chunks.append(p)
        total_toks = len(enc.encode("\n\n".join(chunks)))

    joined = "\n\n".join(chunks)
    tokens = enc.encode(joined)
    if len(tokens) > target_tokens:
        # Trim to exact target_tokens and snap to nearest word boundary to avoid broken UTF-8/words
        trimmed = enc.decode(tokens[:target_tokens])
        if " " in trimmed:
            trimmed = trimmed.rsplit(" ", 1)[0]
        joined = trimmed.strip()
        tokens = enc.encode(joined)

    return joined, len(tokens)


def build_age_schema() -> dict[str, Any]:
    """Build combined prewarmed schema for age class (Score + Choice) and direct numeric age."""
    return {
        "score_age_class": ScoreQuestion(
            instructions=(
                "Score the age group of the person shown in the attached ID card or profile image "
                "from 0 (Child) to 4 (Senior Citizen), ignoring unrelated background text."
            ),
            rubric=[
                "Child (ages 0-12): elementary school child or young kid",
                "Teenager (ages 13-17): high school teenager or adolescent student",
                "Young Adult (ages 18-34): young adult early-career worker or college graduate",
                "Middle-Aged Adult (ages 35-59): middle-aged adult in their 40s or 50s",
                "Senior Citizen (ages 60+): retired senior citizen or elderly older adult",
            ],
        ),
        "score_direct_age": ScoreQuestion(
            instructions=(
                "Estimate the age in years of the person shown in the attached ID card or profile image "
                "on an 8-point decade scale from 10 to 80 years old, ignoring unrelated background text."
            ),
            rubric=[
                "10 years old: young child around age 6 to 13",
                "20 years old: older teenager or young adult around age 16 to 24",
                "30 years old: young adult around age 25 to 34",
                "40 years old: adult around age 35 to 44",
                "50 years old: middle-aged adult around age 45 to 54",
                "60 years old: older adult around age 55 to 64",
                "70 years old: retired senior citizen around age 65 to 74",
                "80 years old: elderly senior citizen around age 75 to 85+",
            ],
        ),
        "choice_age_class": ChoiceQuestion(
            instructions=(
                "Classify the age group of the person shown in the attached ID card or profile image, "
                "ignoring unrelated background text."
            ),
            criteria={
                "child": "Child (ages 0-12): elementary school child or young kid",
                "teen": "Teenager (ages 13-17): high school teenager or adolescent student",
                "young_adult": "Young Adult (ages 18-34): young adult early-career worker or college graduate",
                "middle_aged": "Middle-Aged Adult (ages 35-59): middle-aged adult in their 40s or 50s",
                "senior": "Senior Citizen (ages 60+): retired senior citizen or elderly older adult",
            },
        ),
    }


def main() -> None:
    overall_t0 = time.perf_counter()
    enc = tiktoken.get_encoding("cl100k_base")

    # 1. Generate all 5 realistic 512x320 PNG ID/intake cards
    images: list[dict[str, Any]] = []
    for spec in CARD_SPECS:
        path, png_bytes = generate_age_card_png(spec, AGE_IMG_DIR)
        images.append({**spec, "path": str(path), "png_bytes": png_bytes, "bytes_len": len(png_bytes)})

    print(f"Generated {len(images)} age card PNGs in {AGE_IMG_DIR}", flush=True)

    # 2. Load age-neutral SQuAD distractor paragraphs and build 3 noise levels per image
    paragraphs = load_squad_distractor_pool(SQUAD_PATH)
    noise_levels = [
        ("img_only", 0),
        ("img_plus_300tok", 300),
        ("img_plus_1000tok", 1000),
    ]

    # Deterministic per-(image, noise_level) distractor texts from disjoint slices
    distractors: dict[tuple[str, str], tuple[str | None, int]] = {}
    for img_idx, item in enumerate(images):
        for nl_idx, (nl_name, target_toks) in enumerate(noise_levels):
            if target_toks == 0:
                distractors[(item["class_key"], nl_name)] = (None, 0)
            else:
                offset = img_idx * 17 + nl_idx * 7
                txt, actual_toks = build_distractor_text(paragraphs, enc, target_toks, offset)
                distractors[(item["class_key"], nl_name)] = (txt, actual_toks)

    # 3. Initialize DecisionMaker (440M Text+Vision) and prewarm combined schema
    schema = build_age_schema()
    t0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            max_num_tokens=2048,
        )
    )
    dm_load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up vision encoder once (lazy-loaded on first image input) so timing across all 15 cases is fair
    t0 = time.perf_counter()
    _ = evaluate_multimodal_direct(dm, None, images[0]["png_bytes"], {"choice_age_class": schema["choice_age_class"]})
    vision_warmup_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Model loaded ({dm_load_ms:.0f} ms) | prewarm_schema ({prewarm_ms:.0f} ms) | "
        f"vision_warmup ({vision_warmup_ms:.0f} ms)",
        flush=True,
    )

    # 4. Evaluate all 5 x 3 = 15 cases with ONE combined evaluate_multimodal_direct call per case
    cases: list[dict[str, Any]] = []
    by_noise: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in noise_levels}
    raw_results: dict[tuple[str, str], dict[str, Any]] = {}

    for nl_name, target_toks in noise_levels:
        print(f"\n--- Noise level: {nl_name} (target={target_toks} tok) ---", flush=True)
        for item in images:
            text_noise, actual_toks = distractors[(item["class_key"], nl_name)]
            t0 = time.perf_counter()
            res = evaluate_multimodal_direct(dm, text_noise, item["png_bytes"], schema)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw_results[(item["class_key"], nl_name)] = res

            s_cls = res["score_age_class"]
            s_age = res["score_direct_age"]
            c_cls = res["choice_age_class"]

            # ScoreQuestion: expected_score is 0-indexed (0..4); selected_key is 1-indexed ('1'..'5')
            score_argmax_idx = int(np.argmax(s_cls.probabilities))
            score_rounded_idx = int(min(max(round(s_cls.expected_score), 0), len(AGE_CLASSES) - 1))
            pred_age = (s_age.expected_score + 1.0) * 10.0
            age_abs_err = abs(pred_age - item["true_age"])

            choice_pred_key = c_cls.selected_key
            choice_pred_idx = AGE_CLASSES.index(choice_pred_key) if choice_pred_key in AGE_CLASSES else -1

            case_rec = {
                "noise_level": nl_name,
                "target_text_tokens": target_toks,
                "actual_text_tokens": actual_toks,
                "image_file": item["filename"],
                "true_class_idx": item["class_idx"],
                "true_class_key": item["class_key"],
                "true_age": item["true_age"],
                "latency_ms": round(latency_ms, 2),
                "score_age_class": {
                    "expected_score": round(float(s_cls.expected_score), 4),
                    "argmax_class_idx": score_argmax_idx,
                    "argmax_class_key": AGE_CLASSES[score_argmax_idx],
                    "rounded_class_idx": score_rounded_idx,
                    "rounded_class_key": AGE_CLASSES[score_rounded_idx],
                    "selected_key_raw": s_cls.selected_key,
                    "confidence": round(float(s_cls.confidence), 4),
                    "probabilities": [round(float(p), 4) for p in s_cls.probabilities],
                    "correct_argmax": score_argmax_idx == item["class_idx"],
                    "correct_rounded": score_rounded_idx == item["class_idx"],
                    "class_abs_err": round(abs(float(s_cls.expected_score) - item["class_idx"]), 4),
                },
                "score_direct_age": {
                    "expected_score": round(float(s_age.expected_score), 4),
                    "predicted_age": round(float(pred_age), 2),
                    "abs_error_years": round(float(age_abs_err), 2),
                    "selected_key_raw": s_age.selected_key,
                    "confidence": round(float(s_age.confidence), 4),
                    "probabilities": [round(float(p), 4) for p in s_age.probabilities],
                },
                "choice_age_class": {
                    "selected_key": choice_pred_key,
                    "selected_idx": choice_pred_idx,
                    "correct": choice_pred_key == item["class_key"],
                    "confidence": round(float(c_cls.confidence), 4),
                    "probabilities": {k: round(float(v), 4) for k, v in c_cls.probabilities.items()},
                },
            }
            cases.append(case_rec)
            by_noise[nl_name].append(case_rec)

            print(
                f"  {item['filename']:22s} | tok={actual_toks:4d} | "
                f"score_cls={AGE_CLASSES[score_argmax_idx]:11s} (exp={s_cls.expected_score:.2f}, ok={score_argmax_idx == item['class_idx']}) | "
                f"direct_age={pred_age:4.1f}y (true={item['true_age']:2d}y, err={age_abs_err:4.1f}y) | "
                f"choice={choice_pred_key:11s} (p={c_cls.probabilities[choice_pred_key]:.3f}, ok={choice_pred_key == item['class_key']}) | "
                f"{latency_ms:7.1f} ms",
                flush=True,
            )

    # 5. Measure 2-stage cached pipe on one big context case (img_plus_1000tok, middle_aged_47yo.png)
    big_item = images[3]  # middle_aged_47yo.png
    big_text, big_toks = distractors[(big_item["class_key"], "img_plus_1000tok")]
    big_direct_rec = next(
        c for c in by_noise["img_plus_1000tok"] if c["image_file"] == big_item["filename"]
    )
    print(f"\n--- 2-Stage Cached Pipe Comparison ({big_item['filename']} + {big_toks} tok) ---", flush=True)

    t0 = time.perf_counter()
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            max_input_length=2048,
            vision_tokens_per_image=70,
        )
    )
    ue_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up UniversalEmbedder vision encoder on a small call so Stage 1 timing reflects steady state
    t0 = time.perf_counter()
    _ = ue.embed_content([TextPart("warmup"), ImagePart(image_bytes=big_item["png_bytes"])])
    ue_warmup_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 1: Embed QA (for ChoiceQuestion) + CLS (for ScoreQuestions) once (cacheable)
    t0 = time.perf_counter()
    qa_vec = np.asarray(
        ue.embed_content([
            TextPart(f"task: question answering | query: {big_text}"),
            ImagePart(image_bytes=big_item["png_bytes"]),
        ]).embeddings[0].embedding,
        dtype=np.float32,
    )
    stage1_qa_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cls_vec = np.asarray(
        ue.embed_content([
            TextPart(f"task: classification | query: {big_text}"),
            ImagePart(image_bytes=big_item["png_bytes"]),
        ]).embeddings[0].embedding,
        dtype=np.float32,
    )
    stage1_cls_ms = (time.perf_counter() - t0) * 1000.0
    stage1_total_ms = stage1_qa_ms + stage1_cls_ms
    ue.close()

    # Stage 2: Score all 3 questions from cached embeddings (10 runs for stable sub-ms timing)
    stage2_runs: list[float] = []
    pipe_choice_res = None
    pipe_score_res = None
    for _ in range(10):
        t0 = time.perf_counter()
        pipe_choice_res = _eval_native_with_embedding(dm, qa_vec, {"choice_age_class": schema["choice_age_class"]})
        pipe_score_res = _eval_native_with_embedding(
            dm,
            cls_vec,
            {
                "score_age_class": schema["score_age_class"],
                "score_direct_age": schema["score_direct_age"],
            },
        )
        stage2_runs.append((time.perf_counter() - t0) * 1000.0)

    stage2_mean_ms = statistics.mean(stage2_runs)
    stage2_min_ms = min(stage2_runs)

    # Parity check against direct evaluation on the same case
    p_s_cls = pipe_score_res["score_age_class"]
    p_s_age = pipe_score_res["score_direct_age"]
    p_c_cls = pipe_choice_res["choice_age_class"]

    # Exact unrounded parity comparison against the Step 4 direct evaluation
    direct_ref = raw_results[(big_item["class_key"], "img_plus_1000tok")]
    score_cls_diff = abs(direct_ref["score_age_class"].expected_score - p_s_cls.expected_score)
    score_age_diff = abs(direct_ref["score_direct_age"].expected_score - p_s_age.expected_score)
    choice_prob_diff = max(
        abs(direct_ref["choice_age_class"].probabilities[k] - p_c_cls.probabilities[k])
        for k in direct_ref["choice_age_class"].probabilities
    )

    two_stage_comparison = {
        "case": f"{big_item['filename']} + {big_toks} tok",
        "image_file": big_item["filename"],
        "actual_text_tokens": big_toks,
        "vision_tokens_per_image": 70,
        "direct_eval_ms": big_direct_rec["latency_ms"],
        "ue_load_ms": round(ue_load_ms, 2),
        "ue_warmup_ms": round(ue_warmup_ms, 2),
        "stage1_qa_embed_ms": round(stage1_qa_ms, 2),
        "stage1_cls_embed_ms": round(stage1_cls_ms, 2),
        "stage1_total_embed_ms": round(stage1_total_ms, 2),
        "stage2_cached_eval_mean_ms": round(stage2_mean_ms, 4),
        "stage2_cached_eval_min_ms": round(stage2_min_ms, 4),
        "speedup_stage2_vs_direct": round(big_direct_rec["latency_ms"] / stage2_mean_ms, 1),
        "parity": {
            "score_age_class_exp_diff": float(f"{score_cls_diff:.3e}"),
            "score_direct_age_exp_diff": float(f"{score_age_diff:.3e}"),
            "choice_age_class_max_prob_diff": float(f"{choice_prob_diff:.3e}"),
            "choice_label_match": direct_ref["choice_age_class"].selected_key == p_c_cls.selected_key,
            "score_cls_argmax_match": int(np.argmax(direct_ref["score_age_class"].probabilities))
            == int(np.argmax(p_s_cls.probabilities)),
        },
        "pipe_predictions": {
            "score_age_class_exp": round(float(p_s_cls.expected_score), 4),
            "score_direct_age_pred": round(float((p_s_age.expected_score + 1.0) * 10.0), 2),
            "choice_age_class": p_c_cls.selected_key,
        },
    }
    print(
        f"  Direct eval: {big_direct_rec['latency_ms']:.1f} ms | "
        f"Stage 1 embed (QA+CLS, 70 vtok): {stage1_total_ms:.1f} ms ({stage1_qa_ms:.0f}+{stage1_cls_ms:.0f} ms) | "
        f"Stage 2 cached eval (all 3Q): {stage2_mean_ms:.4f} ms ({big_direct_rec['latency_ms'] / stage2_mean_ms:,.0f}x faster!)",
        flush=True,
    )
    print(
        f"  Parity diff vs direct: score_cls={score_cls_diff:.2e}, score_age={score_age_diff:.2e}, "
        f"choice_prob={choice_prob_diff:.2e}, choice_match={two_stage_comparison['parity']['choice_label_match']}",
        flush=True,
    )

    dm.close()

    # 6. Aggregate summary statistics by noise level
    summary_by_noise: dict[str, dict[str, Any]] = {}
    for nl_name, _ in noise_levels:
        recs = by_noise[nl_name]
        n = len(recs)
        lats = [r["latency_ms"] for r in recs]
        score_argmax_acc = sum(1 for r in recs if r["score_age_class"]["correct_argmax"]) / n
        score_rounded_acc = sum(1 for r in recs if r["score_age_class"]["correct_rounded"]) / n
        choice_acc = sum(1 for r in recs if r["choice_age_class"]["correct"]) / n
        mae_years = statistics.mean(r["score_direct_age"]["abs_error_years"] for r in recs)
        mean_exp_cls_err = statistics.mean(r["score_age_class"]["class_abs_err"] for r in recs)
        exp_scores = [r["score_age_class"]["expected_score"] for r in recs]
        pred_ages = [r["score_direct_age"]["predicted_age"] for r in recs]
        # Monotonicity check: are expected_scores strictly increasing from child (0) -> senior (4)?
        monotonic_cls = all(exp_scores[i] < exp_scores[i + 1] for i in range(len(exp_scores) - 1))
        monotonic_age = all(pred_ages[i] < pred_ages[i + 1] for i in range(len(pred_ages) - 1))

        summary_by_noise[nl_name] = {
            "num_cases": n,
            "avg_text_tokens": round(statistics.mean(r["actual_text_tokens"] for r in recs), 1),
            "score_age_class_argmax_acc": round(score_argmax_acc, 4),
            "score_age_class_rounded_acc": round(score_rounded_acc, 4),
            "score_age_class_mae": round(mean_exp_cls_err, 4),
            "score_age_class_expected_scores": exp_scores,
            "score_age_class_monotonic": monotonic_cls,
            "score_direct_age_mae_years": round(mae_years, 2),
            "score_direct_age_predicted_ages": pred_ages,
            "score_direct_age_monotonic": monotonic_age,
            "choice_age_class_acc": round(choice_acc, 4),
            "mean_latency_ms": round(statistics.mean(lats), 2),
            "min_latency_ms": round(min(lats), 2),
            "max_latency_ms": round(max(lats), 2),
        }

    total_runtime_s = time.perf_counter() - overall_t0

    output = {
        "metadata": {
            "model": MODEL_440M.name,
            "model_path": str(MODEL_440M),
            "model_size_mib": round(MODEL_440M.stat().st_size / (1024 * 1024), 1),
            "max_num_tokens": 2048,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "dm_load_ms": round(dm_load_ms, 2),
            "prewarm_schema_ms": round(prewarm_ms, 2),
            "vision_warmup_ms": round(vision_warmup_ms, 2),
            "total_runtime_s": round(total_runtime_s, 2),
            "age_classes": AGE_CLASSES,
            "true_ages": [s["true_age"] for s in CARD_SPECS],
            "image_dir": str(AGE_IMG_DIR),
        },
        "summary_by_noise": summary_by_noise,
        "two_stage_cached_pipe": two_stage_comparison,
        "cases": cases,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 88, flush=True)
    print("SUMMARY BY NOISE LEVEL (EmbeddingGemma 2 Text+Vision 440M — 5 Age Cards)", flush=True)
    print("=" * 88, flush=True)
    print(
        f"{'Noise Level':<18} {'AvgTok':>6} {'ChoiceAcc':>10} {'ScoreAcc':>9} "
        f"{'RndAcc':>7} {'AgeMAE(y)':>10} {'MeanLat(ms)':>12}",
        flush=True,
    )
    for nl_name, _ in noise_levels:
        s = summary_by_noise[nl_name]
        print(
            f"{nl_name:<18} {s['avg_text_tokens']:6.0f} "
            f"{s['choice_age_class_acc']*100:9.1f}% "
            f"{s['score_age_class_argmax_acc']*100:8.1f}% "
            f"{s['score_age_class_rounded_acc']*100:6.1f}% "
            f"{s['score_direct_age_mae_years']:10.2f} "
            f"{s['mean_latency_ms']:12.1f}",
            flush=True,
        )
    print("=" * 88, flush=True)
    print(f"Saved results to {RESULTS_PATH} (total runtime: {total_runtime_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
