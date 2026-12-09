#!/usr/bin/env python3
"""Download real multimodal multi-turn conversations from HuggingFaceM4/the_cauldron
(chartqa, docvqa, ai2d, aokvqa), split into images + individual text turns, and
pre-embed & cache both modalities separately with EmbeddingGemma 2 (440M vision + 270M text).

Outputs under /home/antigravity/benchmark_embeddinggemma2/data/multimodal_convs/:
  - images/<conv_id>.jpg
  - dataset.json
  - cached_embeddings.npz
  - embed_timings.json
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data" / "multimodal_convs"
IMG_DIR = OUT_DIR / "images"
DATASET_JSON = OUT_DIR / "dataset.json"
EMBEDDINGS_NPZ = OUT_DIR / "cached_embeddings.npz"
TIMINGS_JSON = OUT_DIR / "embed_timings.json"
STAGE1A_NPZ = OUT_DIR / "_stage1a_images.npz"
STAGE1A_TIMINGS = OUT_DIR / "_stage1a_timings.json"
STAGE1B_NPZ = OUT_DIR / "_stage1b_turns.npz"
STAGE1B_TIMINGS = OUT_DIR / "_stage1b_timings.json"

MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"

CONFIGS: list[tuple[str, str]] = [
    ("chartqa", "chart_data"),
    ("docvqa", "document_ocr"),
    ("ai2d", "science_diagram"),
    ("aokvqa", "natural_photo"),
]
CLASSES: list[str] = [label for _, label in CONFIGS]

PER_CLASS = 16
TRAIN_PER_CLASS = 6  # first 6 -> train (24 total), next 10 -> test (40 total)
MAX_QA_PAIRS = 4     # up to 4 QA pairs = up to 8 turns per conversation
VISION_TOKENS_PER_IMAGE = 70

PREFIX_QA = "task: question answering | query: "
PREFIX_CLS = "task: classification | query: "


def _http_get_bytes(url: str, retries: int = 4, timeout: int = 30) -> bytes:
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


def _clean_save_jpeg(raw_bytes: bytes, dest_path: Path) -> tuple[int, int, int]:
    """Decode image with PIL, composite alpha onto white if needed, and save clean RGB JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        if im.width <= 0 or im.height <= 0:
            raise ValueError(f"Invalid image dimensions: {im.size}")
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=95)
        jpg_bytes = buf.getvalue()
        dest_path.write_bytes(jpg_bytes)
        return rgb.width, rgb.height, len(jpg_bytes)


def _extract_turns(texts: Any) -> list[dict[str, str]]:
    """Split cauldron `texts` QA pairs into ordered user/assistant text turns (up to 4 QA pairs)."""
    if not isinstance(texts, list):
        return []
    turns: list[dict[str, str]] = []
    qa_pairs_kept = 0
    for pair in texts:
        if qa_pairs_kept >= MAX_QA_PAIRS:
            break
        if not isinstance(pair, dict):
            continue
        user_txt = (pair.get("user") or "").strip()
        asst_txt = (pair.get("assistant") or "").strip()
        if not user_txt or not asst_txt:
            continue
        turns.append({"role": "user", "text": user_txt})
        turns.append({"role": "assistant", "text": asst_txt})
        qa_pairs_kept += 1
    return turns


def download_dataset(force: bool = False) -> dict[str, Any]:
    """Download 64 balanced conversations (16 per class) from HuggingFaceM4/the_cauldron."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    if not force and DATASET_JSON.exists():
        ds = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
        convs = ds.get("conversations", [])
        if (
            ds.get("classes") == CLASSES
            and len(convs) == PER_CLASS * len(CLASSES)
            and all(Path(c["image_path"]).exists() for c in convs)
        ):
            print(
                f"Reusing existing {DATASET_JSON}: {len(convs)} conversations, "
                f"{sum(len(c['turns']) for c in convs)} turns.",
                flush=True,
            )
            return ds

    conversations: list[dict[str, Any]] = []

    for cfg, label in CONFIGS:
        print(f"\n[{label}] Fetching HuggingFaceM4/the_cauldron config='{cfg}'...", flush=True)
        collected = 0
        offset = 0
        page_len = 25

        while collected < PER_CLASS:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=HuggingFaceM4/the_cauldron&config={cfg}"
                f"&split=train&offset={offset}&length={page_len}"
            )
            payload = _http_get_json(url)
            rows = payload.get("rows", [])
            if not rows:
                raise RuntimeError(
                    f"Ran out of rows for config='{cfg}' after collecting {collected}/{PER_CLASS}"
                )

            for row_wrap in rows:
                if collected >= PER_CLASS:
                    break
                row = row_wrap.get("row", {})
                images = row.get("images") or []
                if not images or not isinstance(images[0], dict) or not images[0].get("src"):
                    continue

                turns = _extract_turns(row.get("texts"))
                if len(turns) < 2:
                    continue

                conv_id = f"{label}_{collected:02d}"
                split = "train" if collected < TRAIN_PER_CLASS else "test"
                img_path = IMG_DIR / f"{conv_id}.jpg"

                try:
                    raw_img = _http_get_bytes(images[0]["src"])
                    w, h, nbytes = _clean_save_jpeg(raw_img, img_path)
                except Exception as exc:
                    print(
                        f"  Skipping row_idx={row_wrap.get('row_idx')} due to image error: {exc}",
                        flush=True,
                    )
                    continue

                conversations.append(
                    {
                        "id": conv_id,
                        "split": split,
                        "label": label,
                        "source_config": cfg,
                        "image_path": str(img_path),
                        "turns": turns,
                    }
                )
                collected += 1
                if collected in (1, 6, 16):
                    print(
                        f"  [{label}] {collected}/{PER_CLASS} saved ({conv_id}, "
                        f"{w}x{h}, {nbytes // 1024} KB, {len(turns)} turns, split={split})",
                        flush=True,
                    )

            offset += page_len

    dataset = {
        "classes": CLASSES,
        "conversations": conversations,
    }
    DATASET_JSON.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    total_turns = sum(len(c["turns"]) for c in conversations)
    print(
        f"\nSaved {DATASET_JSON}: {len(conversations)} conversations "
        f"(train={sum(c['split'] == 'train' for c in conversations)}, "
        f"test={sum(c['split'] == 'test' for c in conversations)}), "
        f"{total_turns} total text turns.",
        flush=True,
    )
    return dataset


def _stats(values: list[float]) -> dict[str, float]:
    sorted_v = sorted(values)
    p95_idx = min(len(sorted_v) - 1, int(round(0.95 * (len(sorted_v) - 1))))
    return {
        "count": len(values),
        "mean_ms": round(statistics.mean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
        "p95_ms": round(sorted_v[p95_idx], 3),
        "stdev_ms": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def embed_images_stage1a(dataset: dict[str, Any]) -> None:
    """Stage 1A: Embed all 64 images with 440M (vt=70) for qa & cls prefixes and checkpoint."""
    convs: list[dict[str, Any]] = dataset["conversations"]
    n_conv = len(convs)

    print("\n" + "=" * 76, flush=True)
    print(
        f"STAGE 1A: Embedding {n_conv} conversation images with 440M "
        f"(l2_normalize=True, vision_tokens_per_image={VISION_TOKENS_PER_IMAGE})",
        flush=True,
    )
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    ue_440m = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_440M)),
            l2_normalize=True,
            vision_tokens_per_image=VISION_TOKENS_PER_IMAGE,
        )
    )
    load_440m_ms = (time.perf_counter() - t0) * 1000.0

    warmup_bytes = Path(convs[0]["image_path"]).read_bytes()
    t0 = time.perf_counter()
    _ = ue_440m.embed_content(
        [TextPart(PREFIX_QA), ImagePart(image_bytes=warmup_bytes)]
    )
    warmup_440m_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  440M loaded in {load_440m_ms:.1f} ms | warmup: {warmup_440m_ms:.1f} ms",
        flush=True,
    )

    img_qa_list: list[np.ndarray] = []
    img_cls_list: list[np.ndarray] = []
    img_qa_ms_list: list[float] = []
    img_cls_ms_list: list[float] = []

    for idx, conv in enumerate(convs):
        img_bytes = Path(conv["image_path"]).read_bytes()

        t0 = time.perf_counter()
        v_qa = np.asarray(
            ue_440m.embed_content(
                [TextPart(PREFIX_QA), ImagePart(image_bytes=img_bytes)]
            )
            .embeddings[0]
            .embedding,
            dtype=np.float32,
        )
        qa_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        v_cls = np.asarray(
            ue_440m.embed_content(
                [TextPart(PREFIX_CLS), ImagePart(image_bytes=img_bytes)]
            )
            .embeddings[0]
            .embedding,
            dtype=np.float32,
        )
        cls_ms = (time.perf_counter() - t0) * 1000.0

        img_qa_list.append(v_qa)
        img_cls_list.append(v_cls)
        img_qa_ms_list.append(qa_ms)
        img_cls_ms_list.append(cls_ms)

        if (idx + 1) % 16 == 0 or (idx + 1) == n_conv:
            print(
                f"  [Images] {idx + 1}/{n_conv} embedded "
                f"(mean qa={statistics.mean(img_qa_ms_list):.1f} ms, "
                f"cls={statistics.mean(img_cls_ms_list):.1f} ms)",
                flush=True,
            )

    ue_440m.close()

    img_qa = np.stack(img_qa_list, axis=0).astype(np.float32)
    img_cls = np.stack(img_cls_list, axis=0).astype(np.float32)
    np.savez(STAGE1A_NPZ, img_qa=img_qa, img_cls=img_cls)
    STAGE1A_TIMINGS.write_text(
        json.dumps(
            {
                "load_440m_ms": load_440m_ms,
                "warmup_440m_ms": warmup_440m_ms,
                "img_qa_ms": img_qa_ms_list,
                "img_cls_ms": img_cls_ms_list,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Checkpointed Stage 1A images to {STAGE1A_NPZ}", flush=True)


def embed_turns_stage1b(dataset: dict[str, Any]) -> None:
    """Stage 1B: Embed all individual text turns with 270M for qa & cls prefixes and checkpoint."""
    convs: list[dict[str, Any]] = dataset["conversations"]
    n_conv = len(convs)
    total_turns = sum(len(c["turns"]) for c in convs)

    print("\n" + "=" * 76, flush=True)
    print(
        f"STAGE 1B: Embedding {total_turns} individual text turns across {n_conv} "
        f"conversations with 270M (l2_normalize=True)",
        flush=True,
    )
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    ue_270m = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_270M)),
            l2_normalize=True,
        )
    )
    load_270m_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = ue_270m.embed_text(f"{PREFIX_QA}warmup turn text")
    warmup_270m_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  270M loaded in {load_270m_ms:.1f} ms | warmup: {warmup_270m_ms:.1f} ms",
        flush=True,
    )

    turn_offsets_list: list[int] = [0]
    turn_roles_list: list[str] = []
    turn_qa_list: list[np.ndarray] = []
    turn_cls_list: list[np.ndarray] = []

    all_turn_qa_ms: list[float] = []
    all_turn_cls_ms: list[float] = []
    conv_turns_qa_ms: list[float] = []
    conv_turns_cls_ms: list[float] = []
    per_conv_turn_qa_ms: list[list[float]] = []

    for idx, conv in enumerate(convs):
        c_qa_ms: list[float] = []
        c_cls_ms: list[float] = []
        for turn in conv["turns"]:
            role = turn["role"]
            text = turn["text"]
            turn_roles_list.append(role)

            t0 = time.perf_counter()
            v_qa = np.asarray(
                ue_270m.embed_text(f"{PREFIX_QA}{text}").embeddings[0].embedding,
                dtype=np.float32,
            )
            t_qa_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            v_cls = np.asarray(
                ue_270m.embed_text(f"{PREFIX_CLS}{text}").embeddings[0].embedding,
                dtype=np.float32,
            )
            t_cls_ms = (time.perf_counter() - t0) * 1000.0

            turn_qa_list.append(v_qa)
            turn_cls_list.append(v_cls)
            c_qa_ms.append(t_qa_ms)
            c_cls_ms.append(t_cls_ms)
            all_turn_qa_ms.append(t_qa_ms)
            all_turn_cls_ms.append(t_cls_ms)

        turn_offsets_list.append(len(turn_roles_list))
        conv_turns_qa_ms.append(sum(c_qa_ms))
        conv_turns_cls_ms.append(sum(c_cls_ms))
        per_conv_turn_qa_ms.append(c_qa_ms)

        if (idx + 1) % 16 == 0 or (idx + 1) == n_conv:
            print(
                f"  [Turns] {idx + 1}/{n_conv} convs ({len(turn_roles_list)}/{total_turns} turns) "
                f"| mean/turn={statistics.mean(all_turn_qa_ms):.2f} ms, "
                f"mean/conv={statistics.mean(conv_turns_qa_ms):.1f} ms",
                flush=True,
            )

    ue_270m.close()

    turn_offsets = np.asarray(turn_offsets_list, dtype=np.int32)
    turn_roles = np.asarray(turn_roles_list, dtype="U16")
    turn_qa = np.stack(turn_qa_list, axis=0).astype(np.float32)
    turn_cls = np.stack(turn_cls_list, axis=0).astype(np.float32)

    np.savez(
        STAGE1B_NPZ,
        turn_offsets=turn_offsets,
        turn_roles=turn_roles,
        turn_qa=turn_qa,
        turn_cls=turn_cls,
    )
    STAGE1B_TIMINGS.write_text(
        json.dumps(
            {
                "load_270m_ms": load_270m_ms,
                "warmup_270m_ms": warmup_270m_ms,
                "all_turn_qa_ms": all_turn_qa_ms,
                "all_turn_cls_ms": all_turn_cls_ms,
                "conv_turns_qa_ms": conv_turns_qa_ms,
                "conv_turns_cls_ms": conv_turns_cls_ms,
                "per_conv_turn_qa_ms": per_conv_turn_qa_ms,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Checkpointed Stage 1B turns to {STAGE1B_NPZ}", flush=True)


def finalize_cache(dataset: dict[str, Any], cleanup_checkpoints: bool = True) -> dict[str, Any]:
    """Assemble final cached_embeddings.npz and embed_timings.json from Stage 1A + 1B."""
    convs: list[dict[str, Any]] = dataset["conversations"]
    n_conv = len(convs)
    total_turns = sum(len(c["turns"]) for c in convs)

    with np.load(STAGE1A_NPZ, allow_pickle=False) as s1a:
        img_qa = s1a["img_qa"]
        img_cls = s1a["img_cls"]
    t1a = json.loads(STAGE1A_TIMINGS.read_text(encoding="utf-8"))

    with np.load(STAGE1B_NPZ, allow_pickle=False) as s1b:
        turn_offsets = s1b["turn_offsets"]
        turn_roles = s1b["turn_roles"]
        turn_qa = s1b["turn_qa"]
        turn_cls = s1b["turn_cls"]
    t1b = json.loads(STAGE1B_TIMINGS.read_text(encoding="utf-8"))

    conv_ids = np.asarray([c["id"] for c in convs], dtype="U32")
    labels = np.asarray([c["label"] for c in convs], dtype="U32")
    splits = np.asarray([c["split"] for c in convs], dtype="U16")
    classes_arr = np.asarray(CLASSES, dtype="U32")

    np.savez(
        EMBEDDINGS_NPZ,
        img_qa=img_qa,
        img_cls=img_cls,
        turn_offsets=turn_offsets,
        turn_roles=turn_roles,
        turn_qa=turn_qa,
        turn_cls=turn_cls,
        conv_ids=conv_ids,
        labels=labels,
        splits=splits,
        classes=classes_arr,
    )
    print(f"\nSaved {EMBEDDINGS_NPZ} ({EMBEDDINGS_NPZ.stat().st_size / 1024:.1f} KB)", flush=True)

    img_qa_ms_list = t1a["img_qa_ms"]
    img_cls_ms_list = t1a["img_cls_ms"]
    conv_turns_qa_ms = t1b["conv_turns_qa_ms"]
    conv_turns_cls_ms = t1b["conv_turns_cls_ms"]
    all_turn_qa_ms = t1b["all_turn_qa_ms"]
    all_turn_cls_ms = t1b["all_turn_cls_ms"]
    per_conv_turn_qa_ms = t1b["per_conv_turn_qa_ms"]

    total_conv_stage1_ms = [
        img_qa_ms_list[i] + conv_turns_qa_ms[i] for i in range(n_conv)
    ]

    per_conversation: list[dict[str, Any]] = []
    for i, conv in enumerate(convs):
        per_conversation.append(
            {
                "id": conv["id"],
                "split": conv["split"],
                "label": conv["label"],
                "source_config": conv["source_config"],
                "num_turns": len(conv["turns"]),
                "img_embed_ms": round(img_qa_ms_list[i], 3),
                "img_qa_ms": round(img_qa_ms_list[i], 3),
                "img_cls_ms": round(img_cls_ms_list[i], 3),
                "turns_embed_ms": round(conv_turns_qa_ms[i], 3),
                "turns_qa_ms": round(conv_turns_qa_ms[i], 3),
                "turns_cls_ms": round(conv_turns_cls_ms[i], 3),
                "total_stage1_ms": round(total_conv_stage1_ms[i], 3),
                "per_turn_qa_ms": [round(x, 3) for x in per_conv_turn_qa_ms[i]],
            }
        )

    timings: dict[str, Any] = {
        "models": {
            "image_model": str(MODEL_440M),
            "image_vision_tokens_per_image": VISION_TOKENS_PER_IMAGE,
            "image_load_ms": round(t1a["load_440m_ms"], 3),
            "image_warmup_ms": round(t1a["warmup_440m_ms"], 3),
            "text_model": str(MODEL_270M),
            "text_load_ms": round(t1b["load_270m_ms"], 3),
            "text_warmup_ms": round(t1b["warmup_270m_ms"], 3),
        },
        "counts": {
            "n_conversations": n_conv,
            "n_train": sum(c["split"] == "train" for c in convs),
            "n_test": sum(c["split"] == "test" for c in convs),
            "n_turns_total": total_turns,
            "mean_turns_per_conv": round(total_turns / n_conv, 3),
            "turns_per_class": {
                lbl: sum(len(c["turns"]) for c in convs if c["label"] == lbl)
                for lbl in CLASSES
            },
        },
        "summary_1prefix": {
            "img_embed_ms": _stats(img_qa_ms_list),
            "img_cls_ms": _stats(img_cls_ms_list),
            "turns_embed_ms": _stats(conv_turns_qa_ms),
            "turns_cls_ms": _stats(conv_turns_cls_ms),
            "per_turn_embed_ms": _stats(all_turn_qa_ms),
            "per_turn_cls_ms": _stats(all_turn_cls_ms),
            "total_conv_stage1_ms": _stats(total_conv_stage1_ms),
        },
        "per_conversation": per_conversation,
    }
    TIMINGS_JSON.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"Saved {TIMINGS_JSON}", flush=True)

    if cleanup_checkpoints:
        for p in (STAGE1A_NPZ, STAGE1A_TIMINGS, STAGE1B_NPZ, STAGE1B_TIMINGS):
            if p.exists():
                p.unlink()
    return timings


def verify_outputs() -> None:
    """Verify dataset.json, images, cached_embeddings.npz, and embed_timings.json."""
    print("\n" + "=" * 76, flush=True)
    print("VERIFICATION", flush=True)
    print("=" * 76, flush=True)

    ds = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    convs = ds["conversations"]
    assert ds["classes"] == CLASSES, f"Unexpected classes: {ds['classes']}"
    assert len(convs) == 64, f"Expected 64 convs, got {len(convs)}"

    train_convs = [c for c in convs if c["split"] == "train"]
    test_convs = [c for c in convs if c["split"] == "test"]
    assert len(train_convs) == 24, f"Expected 24 train, got {len(train_convs)}"
    assert len(test_convs) == 40, f"Expected 40 test, got {len(test_convs)}"

    for cls in CLASSES:
        n_tr = sum(1 for c in train_convs if c["label"] == cls)
        n_te = sum(1 for c in test_convs if c["label"] == cls)
        assert n_tr == 6 and n_te == 10, f"Class {cls} split mismatch: train={n_tr}, test={n_te}"

    expected_roles: list[str] = []
    for c in convs:
        p = Path(c["image_path"])
        assert p.exists() and p.stat().st_size > 0, f"Missing image: {p}"
        with Image.open(p) as im:
            assert im.width > 0 and im.height > 0
        assert len(c["turns"]) >= 2 and len(c["turns"]) <= 2 * MAX_QA_PAIRS
        for t in c["turns"]:
            assert t["role"] in ("user", "assistant")
            assert isinstance(t["text"], str) and len(t["text"]) > 0
            expected_roles.append(t["role"])

    n_turns_expected = len(expected_roles)

    with np.load(EMBEDDINGS_NPZ, allow_pickle=False) as npz:
        img_qa = npz["img_qa"]
        img_cls = npz["img_cls"]
        turn_offsets = npz["turn_offsets"]
        turn_roles = npz["turn_roles"]
        turn_qa = npz["turn_qa"]
        turn_cls = npz["turn_cls"]

        assert img_qa.shape == (64, 768) and img_qa.dtype == np.float32
        assert img_cls.shape == (64, 768) and img_cls.dtype == np.float32
        assert turn_offsets.shape == (65,) and turn_offsets.dtype == np.int32
        assert int(turn_offsets[0]) == 0 and int(turn_offsets[-1]) == n_turns_expected
        assert turn_roles.shape == (n_turns_expected,)
        assert list(turn_roles) == expected_roles
        assert turn_qa.shape == (n_turns_expected, 768) and turn_qa.dtype == np.float32
        assert turn_cls.shape == (n_turns_expected, 768) and turn_cls.dtype == np.float32

        for i, c in enumerate(convs):
            s, e = int(turn_offsets[i]), int(turn_offsets[i + 1])
            assert (e - s) == len(c["turns"]), f"Offset mismatch at conv {i}"

        for name, arr in [
            ("img_qa", img_qa),
            ("img_cls", img_cls),
            ("turn_qa", turn_qa),
            ("turn_cls", turn_cls),
        ]:
            assert np.isfinite(arr).all(), f"Found NaN/Inf in {name}"
            norms = np.linalg.norm(arr, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-3), (
                f"{name} L2 norm out of range: min={norms.min():.4f}, max={norms.max():.4f}"
            )
            print(
                f"  OK {name:10s}: shape={arr.shape}, dtype={arr.dtype}, "
                f"NaNs=0, L2=[{norms.min():.4f}, {norms.max():.4f}]",
                flush=True,
            )

        print(
            f"  OK turn_offsets: shape={turn_offsets.shape}, dtype={turn_offsets.dtype}, "
            f"range=[{turn_offsets[0]}, {turn_offsets[-1]}]",
            flush=True,
        )
        print(
            f"  OK turn_roles  : shape={turn_roles.shape}, dtype={turn_roles.dtype}",
            flush=True,
        )

    timings = json.loads(TIMINGS_JSON.read_text(encoding="utf-8"))
    assert len(timings["per_conversation"]) == 64
    s1 = timings["summary_1prefix"]
    print(
        f"  OK embed_timings.json:\n"
        f"     img_embed_ms  (1 prefix): mean={s1['img_embed_ms']['mean_ms']:.2f} ms, "
        f"median={s1['img_embed_ms']['median_ms']:.2f} ms\n"
        f"     turns_embed_ms(1 prefix): mean={s1['turns_embed_ms']['mean_ms']:.2f} ms, "
        f"median={s1['turns_embed_ms']['median_ms']:.2f} ms\n"
        f"     per_turn_ms   (1 prefix): mean={s1['per_turn_embed_ms']['mean_ms']:.2f} ms, "
        f"median={s1['per_turn_embed_ms']['median_ms']:.2f} ms\n"
        f"     total_conv_s1 (1 prefix): mean={s1['total_conv_stage1_ms']['mean_ms']:.2f} ms, "
        f"median={s1['total_conv_stage1_ms']['median_ms']:.2f} ms",
        flush=True,
    )
    print("ALL VERIFICATION CHECKS PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & pre-embed 64 balanced multimodal conversations from the_cauldron."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "download", "images", "turns", "finalize", "verify"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download dataset and images even if dataset.json already exists.",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.stage == "verify":
        verify_outputs()
        return

    dataset = download_dataset(force=args.force_download)
    if args.stage == "download":
        return

    if args.stage in ("all", "images"):
        embed_images_stage1a(dataset)
    if args.stage in ("all", "turns"):
        embed_turns_stage1b(dataset)
    if args.stage in ("all", "finalize"):
        finalize_cache(dataset)
        verify_outputs()

    print(f"\nStage '{args.stage}' completed in {time.perf_counter() - t_all:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
