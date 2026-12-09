#!/usr/bin/env python3
"""Real-world multimodal benchmark for EmbeddingGemma 2 (270M text + 440M vision):

1. Single Unified Schema across Separated Modalities:
   Proves a SINGLE prewarmed DecisionMaker running lightweight `embeddinggemma-2-text-270m.litertlm`
   scores BOTH:
     - Image embeddings from `embeddinggemma-2-text-vision-440m.litertlm` (vision_tokens_per_image=70)
     - Text embeddings from `embeddinggemma-2-text-270m.litertlm`
   with ZERO model mismatch (270M and 440M share the exact same 768-dim space).

2. Matryoshka Embedding Size Impact (768d -> 512d -> 256d -> 128d -> 64d, fp32 vs int8)
   on real-world natural photographs + human captions:
     - Dataset A: Food-101 (`ethz/food101`, validation split, 5 classes x 7 real photos = 35 photos)
     - Dataset B: Flickr8k (`jxie/flickr8k`, test split, 20 real photo + human caption_0 pairs)
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = SCRIPT_DIR.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
FOOD101_DIR = BASE_DIR / "data" / "food101_real"
FLICKR8K_DIR = BASE_DIR / "data" / "flickr8k_real"
RESULTS_PATH = BASE_DIR / "results" / "benchmark_multimodal_real_mrl.json"

MRL_DIMS = [768, 512, 256, 128, 64]
MRL_DTYPES = ["fp32", "int8"]
VISION_TOKENS_PER_IMAGE = 70

# 5 distinct Food-101 validation offsets (each class has 250 contiguous validation rows)
FOOD101_OFFSETS = [500, 1000, 2000, 3000, 5000]
FOOD101_PER_CLASS = 7  # 5 classes x 7 = 35 real photos

FOOD101_CRITERIA_MAP: dict[str, str] = {
    "ramen": "A bowl of Japanese ramen noodle soup with rich broth, noodles, and savory toppings",
    "bruschetta": "Italian bruschetta appetizers of toasted bread topped with diced tomatoes, garlic, and herbs",
    "sashimi": "Japanese sashimi platter of fresh sliced raw fish and seafood",
    "guacamole": "Mexican guacamole dip made from mashed green avocado with herbs and tortilla chips",
    "carrot_cake": "A slice of layered carrot cake dessert topped with white cream cheese frosting",
}

FLICKR8K_STRIDE = 5
FLICKR8K_COUNT = 20  # rows 0, 5, 10, ..., 95 from test split

FLICKR8K_SCENE_INSTRUCTIONS = (
    "Classify the primary scene or subject shown in this photograph or caption."
)
FLICKR8K_SCENE_CRITERIA: dict[str, str] = {
    "outdoors_nature": "Outdoor natural landscape, mountains, snow, beach, forest, hiking, or wilderness scenery",
    "sports_action": "Athletic sport, football, racing, skateboarding, biking, climbing, or energetic physical action",
    "animals_pets": "Dogs, cats, pets, wildlife, or animals as the main focus of the scene",
    "people_portrait": "People, children, couples, or individuals in everyday portraits or social moments",
    "urban_street": "City street, sidewalks, buildings, urban crowds, tourists, or public monuments",
}


# ---------------------------------------------------------------------------
# HTTP / Dataset download helpers
# ---------------------------------------------------------------------------

def _http_get_bytes(url: str, retries: int = 3, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "embeddinggemma2-benchmark/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _http_get_json(url: str) -> Any:
    return json.loads(_http_get_bytes(url).decode("utf-8"))


def prepare_food101_dataset() -> tuple[list[str], list[dict[str, Any]]]:
    """Download 5 distinct classes x 7 real JPEG photographs from ethz/food101 validation."""
    FOOD101_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = FOOD101_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest["items"]
        if len(items) == len(FOOD101_OFFSETS) * FOOD101_PER_CLASS and all(
            (FOOD101_DIR / it["filename"]).exists() for it in items
        ):
            print(
                f"[Food-101] Reusing cached {len(items)} real photos across {manifest['classes']}",
                flush=True,
            )
            return manifest["classes"], items

    print("[Food-101] Fetching class info and validation rows from HuggingFace...", flush=True)
    info = _http_get_json("https://datasets-server.huggingface.co/info?dataset=ethz/food101")
    all_label_names: list[str] = info["dataset_info"]["default"]["features"]["label"]["names"]

    selected_classes: list[str] = []
    items: list[dict[str, Any]] = []

    for off in FOOD101_OFFSETS:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=ethz/food101&config=default&split=validation&offset={off}&length=100"
        )
        rows = _http_get_json(url)["rows"]
        # Pick the first class present at this offset that we haven't selected yet
        target_label_id: int | None = None
        target_label_name: str | None = None
        collected = 0
        for row_wrap in rows:
            row = row_wrap["row"]
            lbl_id = int(row["label"])
            lbl_name = all_label_names[lbl_id]
            if target_label_id is None:
                if lbl_name in selected_classes:
                    continue
                target_label_id = lbl_id
                target_label_name = lbl_name
                selected_classes.append(lbl_name)
            if lbl_id != target_label_id:
                continue
            img_meta = row["image"]
            img_bytes = _http_get_bytes(img_meta["src"])
            fname = f"{lbl_name}_{collected:02d}.jpg"
            (FOOD101_DIR / fname).write_bytes(img_bytes)
            items.append(
                {
                    "id": f"food101_{lbl_name}_{collected:02d}",
                    "row_idx": int(row_wrap["row_idx"]),
                    "label_id": lbl_id,
                    "label_name": lbl_name,
                    "filename": fname,
                    "width": int(img_meta.get("width", 0)),
                    "height": int(img_meta.get("height", 0)),
                    "bytes": len(img_bytes),
                }
            )
            collected += 1
            if collected >= FOOD101_PER_CLASS:
                break
        print(
            f"  Downloaded {collected} real photos for class '{target_label_name}' (offset={off})",
            flush=True,
        )

    manifest = {
        "dataset": "ethz/food101",
        "split": "validation",
        "classes": selected_classes,
        "per_class": FOOD101_PER_CLASS,
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return selected_classes, items


def prepare_flickr8k_dataset() -> list[dict[str, Any]]:
    """Download 20 real natural photographs + human caption_0 pairs from jxie/flickr8k test."""
    FLICKR8K_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = FLICKR8K_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest["items"]
        if len(items) == FLICKR8K_COUNT and all(
            (FLICKR8K_DIR / it["filename"]).exists() for it in items
        ):
            print(f"[Flickr8k] Reusing cached {len(items)} real photo+caption pairs", flush=True)
            return items

    print("[Flickr8k] Fetching test split rows from HuggingFace...", flush=True)
    url = (
        "https://datasets-server.huggingface.co/rows"
        "?dataset=jxie/flickr8k&config=default&split=test&offset=0&length=100"
    )
    rows = _http_get_json(url)["rows"]
    selected_rows = rows[0 : FLICKR8K_COUNT * FLICKR8K_STRIDE : FLICKR8K_STRIDE]

    items: list[dict[str, Any]] = []
    for idx, row_wrap in enumerate(selected_rows):
        row = row_wrap["row"]
        img_meta = row["image"]
        img_bytes = _http_get_bytes(img_meta["src"])
        row_idx = int(row_wrap["row_idx"])
        fname = f"flickr8k_{row_idx:03d}.jpg"
        (FLICKR8K_DIR / fname).write_bytes(img_bytes)
        cap0 = str(row["caption_0"]).strip()
        items.append(
            {
                "id": f"flickr8k_{row_idx:03d}",
                "pair_index": idx,
                "row_idx": row_idx,
                "filename": fname,
                "caption_0": cap0,
                "width": int(img_meta.get("width", 0)),
                "height": int(img_meta.get("height", 0)),
                "bytes": len(img_bytes),
            }
        )
    print(f"  Downloaded {len(items)} real Flickr8k photo+caption pairs", flush=True)

    manifest = {
        "dataset": "jxie/flickr8k",
        "split": "test",
        "selection": f"rows[0:{FLICKR8K_COUNT * FLICKR8K_STRIDE}:{FLICKR8K_STRIDE}]",
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return items


# ---------------------------------------------------------------------------
# MRL truncation, quantization, and zero-shot scoring helpers
# ---------------------------------------------------------------------------

def l2_norm(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def mrl_project(vecs: np.ndarray, dim: int, dtype: str) -> tuple[np.ndarray, int]:
    """Truncate 768d embeddings to `dim`, L2-normalize, and optionally apply symmetric int8 quantization.

    Returns (unit_fp32_vectors_for_scoring, bytes_per_vector).
    """
    v = l2_norm(vecs[..., :dim].astype(np.float32))
    if dtype == "fp32":
        return v, dim * 4
    if dtype == "int8":
        scale = np.maximum(np.max(np.abs(v), axis=-1, keepdims=True) / 127.0, 1e-12)
        q = np.clip(np.round(v / scale), -127, 127).astype(np.int8)
        v_deq = l2_norm(q.astype(np.float32) * scale)
        return v_deq, dim + 4  # 1 byte/dim + 4-byte float32 scale
    raise ValueError(f"Unsupported dtype: {dtype}")


def score_mrl_zeroshot(
    query_vecs_768: np.ndarray,
    option_vecs_768: np.ndarray,
    option_keys: list[str],
    dim: int,
    dtype: str,
) -> tuple[list[str], np.ndarray]:
    """Centroid-whitened zero-shot ChoiceQuestion scoring at MRL (dim, dtype)."""
    q_d, _ = mrl_project(query_vecs_768, dim, dtype)
    # Option prototypes are truncated/normalized (kept fp32 like schema weights), then centroid-whitened
    opt_d = l2_norm(option_vecs_768[..., :dim].astype(np.float32))
    opt_w = l2_norm(opt_d - opt_d.mean(axis=0, keepdims=True))
    sims = q_d @ opt_w.T
    pred_indices = np.argmax(sims, axis=-1)
    preds = [option_keys[int(i)] for i in pred_indices]
    return preds, sims


def compute_retrieval_metrics(
    img_vecs: np.ndarray, cap_vecs: np.ndarray
) -> dict[str, float]:
    """Compute matched vs unmatched cosine similarity and I2T / T2I Recall@1 & Recall@5."""
    sim_mat = img_vecs @ cap_vecs.T  # (N, N)
    n = sim_mat.shape[0]
    diag = np.diag(sim_mat)
    off_mask = ~np.eye(n, dtype=bool)
    off_vals = sim_mat[off_mask]

    # Image -> Caption retrieval
    i2t_ranks = np.argsort(-sim_mat, axis=1)
    i2t_r1 = float(np.mean([i2t_ranks[i, 0] == i for i in range(n)]))
    i2t_r5 = float(np.mean([i in i2t_ranks[i, :5] for i in range(n)]))

    # Caption -> Image retrieval
    t2i_ranks = np.argsort(-sim_mat.T, axis=1)
    t2i_r1 = float(np.mean([t2i_ranks[i, 0] == i for i in range(n)]))
    t2i_r5 = float(np.mean([i in t2i_ranks[i, :5] for i in range(n)]))

    return {
        "matched_cos_mean": round(float(np.mean(diag)), 4),
        "matched_cos_min": round(float(np.min(diag)), 4),
        "matched_cos_max": round(float(np.max(diag)), 4),
        "unmatched_cos_mean": round(float(np.mean(off_vals)), 4),
        "cos_margin": round(float(np.mean(diag) - np.mean(off_vals)), 4),
        "i2t_recall_at_1": round(i2t_r1, 4),
        "i2t_recall_at_5": round(i2t_r5, 4),
        "t2i_recall_at_1": round(t2i_r1, 4),
        "t2i_recall_at_5": round(t2i_r5, 4),
    }


def _top2_keys(probs: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]]


# ---------------------------------------------------------------------------
# Main Benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    overall_t0 = time.perf_counter()

    # 1. Download / verify real datasets
    food_classes, food_items = prepare_food101_dataset()
    flickr_items = prepare_flickr8k_dataset()

    # Build schemas
    food_criteria = {
        cls: FOOD101_CRITERIA_MAP.get(
            cls, f"A real photograph of {cls.replace('_', ' ')} food dish"
        )
        for cls in food_classes
    }
    food_question = ChoiceQuestion(
        instructions="Classify the food dish shown in this photograph.",
        criteria=food_criteria,
    )
    scene_question = ChoiceQuestion(
        instructions=FLICKR8K_SCENE_INSTRUCTIONS,
        criteria=FLICKR8K_SCENE_CRITERIA,
    )
    scene_keys = list(FLICKR8K_SCENE_CRITERIA.keys())

    # -----------------------------------------------------------------------
    # STAGE 1A: Embed ALL real photographs ONCE with 440M (vt=70)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print(
        f"STAGE 1A: Embedding {len(food_items)} Food-101 + {len(flickr_items)} Flickr8k "
        f"real photos with 440M (vt={VISION_TOKENS_PER_IMAGE})",
        flush=True,
    )
    print("=" * 78, flush=True)

    t0 = time.perf_counter()
    ue_440m = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            max_input_length=512,
            vision_tokens_per_image=VISION_TOKENS_PER_IMAGE,
        )
    )
    ue_440m_load_ms = (time.perf_counter() - t0) * 1000.0

    # Vision warmup on first Food-101 image so steady-state embed latencies are clean
    warmup_bytes = (FOOD101_DIR / food_items[0]["filename"]).read_bytes()
    t0 = time.perf_counter()
    _ = ue_440m.embed_content(
        [
            TextPart("task: question answering | query: "),
            ImagePart(image_bytes=warmup_bytes),
        ]
    )
    ue_440m_warmup_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  440M loaded in {ue_440m_load_ms:.0f} ms | vision warmup: {ue_440m_warmup_ms:.0f} ms",
        flush=True,
    )

    food_img_vecs: list[np.ndarray] = []
    food_embed_ms: list[float] = []
    for idx, item in enumerate(food_items):
        img_bytes = (FOOD101_DIR / item["filename"]).read_bytes()
        t0 = time.perf_counter()
        vec = np.asarray(
            ue_440m.embed_content(
                [
                    TextPart("task: question answering | query: "),
                    ImagePart(image_bytes=img_bytes),
                ]
            )
            .embeddings[0]
            .embedding,
            dtype=np.float32,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        food_img_vecs.append(vec)
        food_embed_ms.append(ms)
        if (idx + 1) % 7 == 0:
            print(
                f"  [Food-101] Embedded {idx + 1}/{len(food_items)} "
                f"(last class={item['label_name']}, mean={statistics.mean(food_embed_ms):.0f} ms/img)",
                flush=True,
            )

    flickr_img_vecs: list[np.ndarray] = []
    flickr_img_embed_ms: list[float] = []
    for idx, item in enumerate(flickr_items):
        img_bytes = (FLICKR8K_DIR / item["filename"]).read_bytes()
        t0 = time.perf_counter()
        vec = np.asarray(
            ue_440m.embed_content(
                [
                    TextPart("task: question answering | query: "),
                    ImagePart(image_bytes=img_bytes),
                ]
            )
            .embeddings[0]
            .embedding,
            dtype=np.float32,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        flickr_img_vecs.append(vec)
        flickr_img_embed_ms.append(ms)
        if (idx + 1) % 5 == 0:
            print(
                f"  [Flickr8k] Embedded {idx + 1}/{len(flickr_items)} photos "
                f"(mean={statistics.mean(flickr_img_embed_ms):.0f} ms/img)",
                flush=True,
            )

    # Embed first 3 captions on 440M text tower to prove exact 270M <-> 440M shared vector space
    parity_captions = [it["caption_0"] for it in flickr_items[:3]]
    parity_vecs_440m = [
        np.asarray(
            ue_440m.embed_text(f"task: question answering | query: {cap}")
            .embeddings[0]
            .embedding,
            dtype=np.float32,
        )
        for cap in parity_captions
    ]
    ue_440m.close()

    food_img_mat = np.stack(food_img_vecs, axis=0)      # (35, 768)
    flickr_img_mat = np.stack(flickr_img_vecs, axis=0)  # (20, 768)

    # -----------------------------------------------------------------------
    # STAGE 1B: Embed Flickr8k human captions + option prototypes with 270M
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print(
        f"STAGE 1B: Embedding {len(flickr_items)} Flickr8k human captions + schema options with 270M",
        flush=True,
    )
    print("=" * 78, flush=True)

    t0 = time.perf_counter()
    ue_270m = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_270M)),
            l2_normalize=True,
            max_input_length=512,
        )
    )
    ue_270m_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup 270M embedder
    _ = ue_270m.embed_text("task: question answering | query: warmup")

    flickr_cap_vecs: list[np.ndarray] = []
    flickr_cap_embed_ms: list[float] = []
    for item in flickr_items:
        prompt = f"task: question answering | query: {item['caption_0']}"
        t0 = time.perf_counter()
        vec = np.asarray(
            ue_270m.embed_text(prompt).embeddings[0].embedding, dtype=np.float32
        )
        ms = (time.perf_counter() - t0) * 1000.0
        flickr_cap_vecs.append(vec)
        flickr_cap_embed_ms.append(ms)

    flickr_cap_mat = np.stack(flickr_cap_vecs, axis=0)  # (20, 768)

    # Quantitatively verify 270M vs 440M shared text embedding space
    space_cos_sims = [
        float(np.dot(l2_norm(v440), l2_norm(v270)))
        for v440, v270 in zip(parity_vecs_440m, flickr_cap_vecs[:3])
    ]
    space_max_diffs = [
        float(np.max(np.abs(v440 - v270)))
        for v440, v270 in zip(parity_vecs_440m, flickr_cap_vecs[:3])
    ]
    print(
        f"  270M loaded in {ue_270m_load_ms:.0f} ms | "
        f"caption embed mean={statistics.mean(flickr_cap_embed_ms):.1f} ms/caption",
        flush=True,
    )
    print(
        f"  270M <-> 440M text-tower parity (3 captions): "
        f"min_cos={min(space_cos_sims):.6f}, max_abs_diff={max(space_max_diffs):.2e}",
        flush=True,
    )

    # Embed option descriptions for MRL sweep using 270M (`title: none | text: ...`)
    food_opt_mat = np.stack(
        [
            np.asarray(
                ue_270m.embed_text(f"title: none | text: {food_criteria[k]}")
                .embeddings[0]
                .embedding,
                dtype=np.float32,
            )
            for k in food_classes
        ],
        axis=0,
    )
    scene_opt_mat = np.stack(
        [
            np.asarray(
                ue_270m.embed_text(f"title: none | text: {FLICKR8K_SCENE_CRITERIA[k]}")
                .embeddings[0]
                .embedding,
                dtype=np.float32,
            )
            for k in scene_keys
        ],
        axis=0,
    )
    ue_270m.close()

    # -----------------------------------------------------------------------
    # STAGE 2: SINGLE lightweight 270M DecisionMaker scoring BOTH modalities!
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print(
        "STAGE 2: SINGLE 270M DecisionMaker scoring BOTH 440M Image vectors AND 270M Text vectors",
        flush=True,
    )
    print("=" * 78, flush=True)

    t0 = time.perf_counter()
    dm_270m = DecisionMaker.create_from_options(
        DecisionMakerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_270M)),
            max_num_tokens=2048,
        )
    )
    dm_270m_load_ms = (time.perf_counter() - t0) * 1000.0

    food_schema = {"food_class": food_question}
    scene_schema = {"scene_class": scene_question}

    t0 = time.perf_counter()
    dm_270m.prewarm_schema(food_schema)
    prewarm_food_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dm_270m.prewarm_schema(scene_schema)
    prewarm_scene_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"  270M DecisionMaker loaded in {dm_270m_load_ms:.0f} ms | "
        f"prewarm food_schema={prewarm_food_ms:.0f} ms, scene_schema={prewarm_scene_ms:.0f} ms",
        flush=True,
    )

    # Evaluate Dataset A (Food-101: 440M image vectors -> 270M DecisionMaker)
    food_native_records: list[dict[str, Any]] = []
    food_stage2_ms: list[float] = []
    for item, vec, emb_ms in zip(food_items, food_img_vecs, food_embed_ms):
        t0 = time.perf_counter()
        res = _eval_native_with_embedding(dm_270m, vec, food_schema)["food_class"]
        s2_ms = (time.perf_counter() - t0) * 1000.0
        food_stage2_ms.append(s2_ms)
        pred = res.selected_key
        correct = pred == item["label_name"]
        food_native_records.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "true_label": item["label_name"],
                "pred_label": pred,
                "correct": correct,
                "confidence": round(float(res.confidence), 4),
                "top_prob": round(float(res.probabilities[pred]), 4),
                "probabilities": {k: round(float(v), 4) for k, v in res.probabilities.items()},
                "embed_440m_ms": round(emb_ms, 2),
                "stage2_270m_ms": round(s2_ms, 4),
            }
        )

    food_native_correct = sum(1 for r in food_native_records if r["correct"])
    food_native_acc = food_native_correct / len(food_native_records)
    food_per_class_acc: dict[str, dict[str, Any]] = {}
    for cls in food_classes:
        cls_recs = [r for r in food_native_records if r["true_label"] == cls]
        c = sum(1 for r in cls_recs if r["correct"])
        food_per_class_acc[cls] = {
            "correct": c,
            "total": len(cls_recs),
            "accuracy": round(c / len(cls_recs), 4),
        }

    print(
        f"\n  [Dataset A — Food-101 (440M Img -> 270M DM)] "
        f"Accuracy: {food_native_correct}/{len(food_native_records)} ({food_native_acc * 100:.1f}%) | "
        f"Stage1(440M)={statistics.mean(food_embed_ms):.0f} ms | "
        f"Stage2(270M)={statistics.mean(food_stage2_ms):.4f} ms",
        flush=True,
    )
    for cls, stats in food_per_class_acc.items():
        print(
            f"    - {cls:<14}: {stats['correct']}/{stats['total']} ({stats['accuracy']*100:.1f}%)",
            flush=True,
        )

    # Evaluate Dataset B (Flickr8k: BOTH 440M photo vectors & 270M caption vectors -> SAME 270M DM schema!)
    flickr_native_records: list[dict[str, Any]] = []
    flickr_img_stage2_ms: list[float] = []
    flickr_cap_stage2_ms: list[float] = []
    for item, img_vec, cap_vec, img_emb_ms, cap_emb_ms in zip(
        flickr_items,
        flickr_img_vecs,
        flickr_cap_vecs,
        flickr_img_embed_ms,
        flickr_cap_embed_ms,
    ):
        t0 = time.perf_counter()
        img_res = _eval_native_with_embedding(dm_270m, img_vec, scene_schema)["scene_class"]
        s2_img_ms = (time.perf_counter() - t0) * 1000.0
        flickr_img_stage2_ms.append(s2_img_ms)

        t0 = time.perf_counter()
        cap_res = _eval_native_with_embedding(dm_270m, cap_vec, scene_schema)["scene_class"]
        s2_cap_ms = (time.perf_counter() - t0) * 1000.0
        flickr_cap_stage2_ms.append(s2_cap_ms)

        img_pred = img_res.selected_key
        cap_pred = cap_res.selected_key
        top1_agree = img_pred == cap_pred
        img_top2 = _top2_keys(img_res.probabilities)
        cap_top2 = _top2_keys(cap_res.probabilities)
        top2_overlap = (img_pred in cap_top2) or (cap_pred in img_top2)
        pair_cos = float(np.dot(l2_norm(img_vec), l2_norm(cap_vec)))

        flickr_native_records.append(
            {
                "id": item["id"],
                "row_idx": item["row_idx"],
                "filename": item["filename"],
                "caption_0": item["caption_0"],
                "image_pred": img_pred,
                "image_top_prob": round(float(img_res.probabilities[img_pred]), 4),
                "image_top2": img_top2,
                "caption_pred": cap_pred,
                "caption_top_prob": round(float(cap_res.probabilities[cap_pred]), 4),
                "caption_top2": cap_top2,
                "top1_agree": top1_agree,
                "top2_overlap": top2_overlap,
                "img_cap_cos_768d": round(pair_cos, 4),
                "img_embed_440m_ms": round(img_emb_ms, 2),
                "cap_embed_270m_ms": round(cap_emb_ms, 2),
                "img_stage2_270m_ms": round(s2_img_ms, 4),
                "cap_stage2_270m_ms": round(s2_cap_ms, 4),
            }
        )

    dm_270m.close()

    flickr_native_agree = sum(1 for r in flickr_native_records if r["top1_agree"])
    flickr_native_top2 = sum(1 for r in flickr_native_records if r["top2_overlap"])
    flickr_native_agree_rate = flickr_native_agree / len(flickr_native_records)
    flickr_native_top2_rate = flickr_native_top2 / len(flickr_native_records)

    print(
        f"\n  [Dataset B — Flickr8k Unified 270M Schema (440M Photo vs 270M Caption)]",
        flush=True,
    )
    print(
        f"    Cross-modal Top-1 Agreement: {flickr_native_agree}/{len(flickr_native_records)} "
        f"({flickr_native_agree_rate * 100:.1f}%) | Top-2 Overlap: "
        f"{flickr_native_top2}/{len(flickr_native_records)} ({flickr_native_top2_rate * 100:.1f}%)",
        flush=True,
    )
    print(
        f"    Stage 1 Photo (440M vt=70):  {statistics.mean(flickr_img_embed_ms):.0f} ms | "
        f"Stage 2 (270M DM): {statistics.mean(flickr_img_stage2_ms):.4f} ms",
        flush=True,
    )
    print(
        f"    Stage 1 Caption (270M):      {statistics.mean(flickr_cap_embed_ms):.1f} ms | "
        f"Stage 2 (270M DM): {statistics.mean(flickr_cap_stage2_ms):.4f} ms",
        flush=True,
    )
    for r in flickr_native_records:
        mark = "MATCH" if r["top1_agree"] else "DIFF "
        print(
            f"    [{mark}] {r['id']}: img={r['image_pred']:<15} ({r['image_top_prob']:.2f}) | "
            f"cap={r['caption_pred']:<15} ({r['caption_top_prob']:.2f}) | "
            f"cos={r['img_cap_cos_768d']:.3f} | \"{r['caption_0'][:58]}\"",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # STAGE 3: Matryoshka Embedding Size Sweep (768d -> 64d, fp32 vs int8)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print(
        "STAGE 3: Matryoshka Embedding Size Sweep (768d -> 512d -> 256d -> 128d -> 64d, fp32 vs int8)",
        flush=True,
    )
    print("=" * 78, flush=True)

    food_true_labels = [it["label_name"] for it in food_items]
    food_native_preds = [r["pred_label"] for r in food_native_records]
    flickr_native_img_preds = [r["image_pred"] for r in flickr_native_records]
    flickr_native_cap_preds = [r["caption_pred"] for r in flickr_native_records]

    food_mrl_sweep: list[dict[str, Any]] = []
    flickr_mrl_sweep: list[dict[str, Any]] = []

    for dim in MRL_DIMS:
        for dtype in MRL_DTYPES:
            _, vec_bytes = mrl_project(food_img_mat[:1], dim, dtype)
            mib_per_1m = round((vec_bytes * 1_000_000) / (1024 * 1024), 1)
            compression = round((768 * 4) / vec_bytes, 2)

            # Food-101 MRL zero-shot classification
            f_preds, _ = score_mrl_zeroshot(
                food_img_mat, food_opt_mat, food_classes, dim, dtype
            )
            f_correct = sum(p == t for p, t in zip(f_preds, food_true_labels))
            f_native_match = sum(p == n for p, n in zip(f_preds, food_native_preds))
            food_mrl_sweep.append(
                {
                    "dim": dim,
                    "dtype": dtype,
                    "bytes_per_vec": vec_bytes,
                    "mib_per_1m_vecs": mib_per_1m,
                    "compression_vs_768_fp32": compression,
                    "correct": f_correct,
                    "total": len(food_true_labels),
                    "accuracy": round(f_correct / len(food_true_labels), 4),
                    "agree_with_native_270m_dm": round(
                        f_native_match / len(food_true_labels), 4
                    ),
                }
            )

            # Flickr8k MRL cross-modal agreement + Image<->Caption cosine & retrieval
            img_d, _ = mrl_project(flickr_img_mat, dim, dtype)
            cap_d, _ = mrl_project(flickr_cap_mat, dim, dtype)
            fl_img_preds, _ = score_mrl_zeroshot(
                flickr_img_mat, scene_opt_mat, scene_keys, dim, dtype
            )
            fl_cap_preds, _ = score_mrl_zeroshot(
                flickr_cap_mat, scene_opt_mat, scene_keys, dim, dtype
            )
            cm_agree = sum(a == b for a, b in zip(fl_img_preds, fl_cap_preds))
            img_dm_match = sum(
                a == b for a, b in zip(fl_img_preds, flickr_native_img_preds)
            )
            cap_dm_match = sum(
                a == b for a, b in zip(fl_cap_preds, flickr_native_cap_preds)
            )
            ret = compute_retrieval_metrics(img_d, cap_d)

            flickr_mrl_sweep.append(
                {
                    "dim": dim,
                    "dtype": dtype,
                    "bytes_per_vec": vec_bytes,
                    "mib_per_1m_vecs": mib_per_1m,
                    "compression_vs_768_fp32": compression,
                    "cross_modal_agree_count": cm_agree,
                    "total_pairs": len(flickr_items),
                    "cross_modal_top1_agreement": round(
                        cm_agree / len(flickr_items), 4
                    ),
                    "img_agree_with_native_270m_dm": round(
                        img_dm_match / len(flickr_items), 4
                    ),
                    "cap_agree_with_native_270m_dm": round(
                        cap_dm_match / len(flickr_items), 4
                    ),
                    **ret,
                }
            )

    # Print clean summary table
    print(
        f"\n{'Dim':>5} {'Dtype':>5} {'B/vec':>6} {'Comp':>6} | "
        f"{'Food101 Acc':>11} {'vsDM':>6} | "
        f"{'Flickr Agree':>12} {'Img<>Cap Cos':>12} {'Margin':>7} {'I2T R@1':>8} {'T2I R@1':>8}",
        flush=True,
    )
    print("-" * 102, flush=True)
    for f_row, fl_row in zip(food_mrl_sweep, flickr_mrl_sweep):
        print(
            f"{f_row['dim']:>5d} {f_row['dtype']:>5s} {f_row['bytes_per_vec']:>6d} "
            f"{f_row['compression_vs_768_fp32']:>5.1f}x | "
            f"{f_row['accuracy']*100:>10.1f}% {f_row['agree_with_native_270m_dm']*100:>5.1f}% | "
            f"{fl_row['cross_modal_top1_agreement']*100:>11.1f}% "
            f"{fl_row['matched_cos_mean']:>12.4f} {fl_row['cos_margin']:>7.4f} "
            f"{fl_row['i2t_recall_at_1']*100:>7.1f}% {fl_row['t2i_recall_at_1']*100:>7.1f}%",
            flush=True,
        )

    total_runtime_s = time.perf_counter() - overall_t0

    output = {
        "metadata": {
            "text_model": MODEL_270M.name,
            "text_model_size_mib": round(MODEL_270M.stat().st_size / (1024 * 1024), 1),
            "vision_model": MODEL_440M.name,
            "vision_model_size_mib": round(MODEL_440M.stat().st_size / (1024 * 1024), 1),
            "vision_tokens_per_image": VISION_TOKENS_PER_IMAGE,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "ue_440m_load_ms": round(ue_440m_load_ms, 2),
            "ue_440m_warmup_ms": round(ue_440m_warmup_ms, 2),
            "ue_270m_load_ms": round(ue_270m_load_ms, 2),
            "dm_270m_load_ms": round(dm_270m_load_ms, 2),
            "dm_270m_prewarm_food_ms": round(prewarm_food_ms, 2),
            "dm_270m_prewarm_scene_ms": round(prewarm_scene_ms, 2),
            "total_runtime_s": round(total_runtime_s, 2),
        },
        "shared_space_parity_270m_vs_440m": {
            "num_captions_checked": len(parity_captions),
            "cosine_similarities": [round(x, 6) for x in space_cos_sims],
            "min_cosine_similarity": round(min(space_cos_sims), 6),
            "max_abs_diff": float(f"{max(space_max_diffs):.3e}"),
        },
        "dataset_a_food101": {
            "dataset": "ethz/food101",
            "split": "validation",
            "classes": food_classes,
            "num_images": len(food_items),
            "per_class_count": FOOD101_PER_CLASS,
            "native_270m_dm_on_440m_images": {
                "correct": food_native_correct,
                "total": len(food_native_records),
                "accuracy": round(food_native_acc, 4),
                "per_class": food_per_class_acc,
                "stage1_440m_embed_mean_ms": round(statistics.mean(food_embed_ms), 2),
                "stage1_440m_embed_median_ms": round(statistics.median(food_embed_ms), 2),
                "stage2_270m_dm_mean_ms": round(statistics.mean(food_stage2_ms), 4),
                "stage2_270m_dm_min_ms": round(min(food_stage2_ms), 4),
            },
            "mrl_sweep": food_mrl_sweep,
            "samples": food_native_records,
        },
        "dataset_b_flickr8k": {
            "dataset": "jxie/flickr8k",
            "split": "test",
            "num_pairs": len(flickr_items),
            "scene_classes": scene_keys,
            "native_270m_unified_schema": {
                "cross_modal_top1_agree_count": flickr_native_agree,
                "cross_modal_top1_agreement": round(flickr_native_agree_rate, 4),
                "cross_modal_top2_overlap_count": flickr_native_top2,
                "cross_modal_top2_overlap": round(flickr_native_top2_rate, 4),
                "stage1_photo_440m_mean_ms": round(
                    statistics.mean(flickr_img_embed_ms), 2
                ),
                "stage1_photo_440m_median_ms": round(
                    statistics.median(flickr_img_embed_ms), 2
                ),
                "stage1_caption_270m_mean_ms": round(
                    statistics.mean(flickr_cap_embed_ms), 2
                ),
                "stage1_caption_270m_median_ms": round(
                    statistics.median(flickr_cap_embed_ms), 2
                ),
                "stage2_photo_270m_dm_mean_ms": round(
                    statistics.mean(flickr_img_stage2_ms), 4
                ),
                "stage2_caption_270m_dm_mean_ms": round(
                    statistics.mean(flickr_cap_stage2_ms), 4
                ),
                "retrieval_768d_fp32": compute_retrieval_metrics(
                    l2_norm(flickr_img_mat), l2_norm(flickr_cap_mat)
                ),
            },
            "mrl_sweep": flickr_mrl_sweep,
            "pairs": flickr_native_records,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {RESULTS_PATH} (total runtime: {total_runtime_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
