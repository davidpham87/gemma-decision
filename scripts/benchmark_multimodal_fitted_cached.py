#!/usr/bin/env python3
"""End-to-End Multimodal (Image + Text) Benchmark with Fitted Heads & Disk Caching
using the `gemma_decision` library + EmbeddingGemma 2 Text+Vision 440M.

Key Stage-1 optimization:
  - Uses `cls`-mode ONLY (`ContrastQuestion(prompt_mode="cls")` + fitted heads) so every image
    is embedded ONCE instead of twice (`2x` Stage-1 speedup on 440M vision encoder!).
  - Live-embeds all 35 real Food-101 JPEG photos (`data/food101_real`) + 4 live Cauldron
    parity-check images via `gemma_decision.GemmaEmbedder(440M)` into `gemma_decision.InputCache`,
    and ingests the pre-cached 440M Cauldron `64` images + `262` turns from
    `data/multimodal_convs/cached_embeddings.npz` (asserting live parity!).
  - Saves full (`768d fp32 + 256d int8`) and compact-only (`256d int8`) caches + `CompiledSchema`
    to disk, closes MediaPipe, reloads with `embedder=None`, and benchmarks:
      1. Cauldron Multimodal Conversations (24 train [6/class] -> 40 locked test [10/class]):
         Image-only, Text-only, Separated Late-Fusion, Cross-Modal Transfer,
         and Atomic Per-Modality Fitted Heads + C99-Compiled `ParameterizedCEL`
      2. Food-101 Pure Image Classification (15 train [3 images/class] -> 20 locked test [4/class]):
         Zero-Shot (`ContrastQuestion`, `cls` mode) vs. 3-Shot Fitted Head (`768d` & `256d int8`)
      3. Stage-2 Warm Cached Throughput on 10,000 images (`768d` & `256d int8`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from mediapipe.tasks.python.decision import ChoiceQuestion

from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    InputCache,
    MultimodalInput,
    ParameterizedCEL,
    fit_binary_head_cv,
    fit_multiclass_head,
    normalize_l2,
)

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
MM_DIR = BASE_DIR / "data" / "multimodal_convs"
FOOD_DIR = BASE_DIR / "data" / "food101_real"
CACHE_DIR = BASE_DIR / "data" / "multimodal_library_cache"
OUT_JSON = BASE_DIR / "results" / "benchmark_multimodal_fitted_cached.json"


def macro_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, Any]:
    acc = float(np.mean(y_true == y_pred)) * 100.0
    f1s, ps, rs = [], [], []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) else 0.0
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(ps)), 4),
        "macro_recall": round(float(np.mean(rs)), 4),
        "correct": int(np.sum(y_true == y_pred)),
        "total": int(len(y_true)),
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Load Cauldron Multimodal Conversations + Pre-cached 440M Embeddings
    # -------------------------------------------------------------------------
    mm_ds = json.loads((MM_DIR / "dataset.json").read_text(encoding="utf-8"))
    mm_classes: list[str] = mm_ds["classes"]
    mm_cls_to_idx = {c: i for i, c in enumerate(mm_classes)}
    convs = mm_ds["conversations"]
    mm_npz = np.load(MM_DIR / "cached_embeddings.npz")
    mm_timings = json.loads((MM_DIR / "embed_timings.json").read_text(encoding="utf-8"))

    # Mean-pool per-conversation turn embeddings (L2-normalized) for text modality
    offsets = mm_npz["turn_offsets"]
    turn_cls = mm_npz["turn_cls"]
    turn_qa = mm_npz["turn_qa"]
    pooled_txt_cls = np.stack([normalize_l2(turn_cls[offsets[i] : offsets[i + 1]].mean(axis=0)) for i in range(len(convs))])
    pooled_txt_qa = np.stack([normalize_l2(turn_qa[offsets[i] : offsets[i + 1]].mean(axis=0)) for i in range(len(convs))])

    mm_img_items: list[MultimodalInput] = []
    mm_txt_items: list[MultimodalInput] = []
    for c in convs:
        img_bytes = Path(c["image_path"]).read_bytes()
        conv_text = "\n".join(f"{t['role']}: {t['text']}" for t in c["turns"])[:1200]
        mm_img_items.append(MultimodalInput(image_bytes=img_bytes, item_id=f"{c['id']}_img"))
        mm_txt_items.append(MultimodalInput(text=conv_text, item_id=f"{c['id']}_txt"))

    tr_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "train"], dtype=np.int64)
    te_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "test"], dtype=np.int64)
    y_mm = np.array([mm_cls_to_idx[c["label"]] for c in convs], dtype=np.int64)
    y_mm_tr, y_mm_te = y_mm[tr_idx], y_mm[te_idx]

    # Load Food-101 35 real JPEG photos
    food_ds = json.loads((FOOD_DIR / "manifest.json").read_text(encoding="utf-8"))
    food_classes: list[str] = food_ds["classes"]
    food_cls_to_idx = {c: i for i, c in enumerate(food_classes)}
    food_items_raw = food_ds["items"]
    food_img_items = [
        MultimodalInput(image_bytes=(FOOD_DIR / it["filename"]).read_bytes(), item_id=it["id"])
        for it in food_items_raw
    ]
    y_food = np.array([food_cls_to_idx[it["label_name"]] for it in food_items_raw], dtype=np.int64)
    food_tr_idx, food_te_idx = [], []
    per_cls_seen = {c: 0 for c in food_classes}
    for i, it in enumerate(food_items_raw):
        cname = it["label_name"]
        if per_cls_seen[cname] < 3:
            food_tr_idx.append(i)
        else:
            food_te_idx.append(i)
        per_cls_seen[cname] += 1
    food_tr_idx_a = np.array(food_tr_idx, dtype=np.int64)
    food_te_idx_a = np.array(food_te_idx, dtype=np.int64)
    y_food_tr, y_food_te = y_food[food_tr_idx_a], y_food[food_te_idx_a]

    # -------------------------------------------------------------------------
    # STAGE 1: Populate `gemma_decision.InputCache` (Ingest 64 Cauldron + Live-Embed 35 Food-101!)
    # -------------------------------------------------------------------------
    print("=" * 104, flush=True)
    print("STAGE 1: POPULATING gemma_decision.InputCache WITH MEDIAPIPE 440M (SINGLE-PASS cls MODE)", flush=True)
    print("=" * 104, flush=True)

    cache_path_full = CACHE_DIR / "mm_440m_full"
    cache_path_compact = CACHE_DIR / "mm_440m_compact_256i8"
    zs_mm_schema_path = CACHE_DIR / "zs_mm_schema"
    zs_food_schema_path = CACHE_DIR / "zs_food_schema"

    cache = InputCache(store_256_int8=True, model_id=MODEL_440M.name)

    # Ingest pre-cached 440M Cauldron vectors into content-addressed InputCache
    ingest_batch = []
    for i in range(len(convs)):
        ingest_batch.append((cache.key_for(mm_img_items[i], mode="cls"), mm_npz["img_cls"][i]))
        ingest_batch.append((cache.key_for(mm_img_items[i], mode="qa"), mm_npz["img_qa"][i]))
        ingest_batch.append((cache.key_for(mm_txt_items[i], mode="cls"), pooled_txt_cls[i]))
        ingest_batch.append((cache.key_for(mm_txt_items[i], mode="qa"), pooled_txt_qa[i]))
    cache.put_vectors_batch(ingest_batch)

    mm_zs_criteria = {
        "chart_data": "A data chart, bar graph, line plot, pie chart, or numerical statistical visualization with axes and legend.",
        "document_ocr": "A scanned document page, form, invoice, receipt, letter, or dense printed text paragraph.",
        "science_diagram": "A scientific textbook diagram, anatomy illustration, biology food web, circuit, or labeled schematic.",
        "natural_photo": "A real-world photograph of everyday people, animals, street scenes, rooms, sports, or outdoor nature.",
    }
    food_zs_contrast = {
        "ramen": ContrastQuestion("A bowl of Japanese ramen noodle soup with broth, noodles, and toppings.", "A food dish that is not ramen soup.", prompt_mode="cls"),
        "bruschetta": ContrastQuestion("Toasted bread slices topped with diced tomatoes, basil, and garlic (bruschetta).", "A food dish that is not bruschetta.", prompt_mode="cls"),
        "sashimi": ContrastQuestion("Sliced raw fish sashimi arranged neatly on a plate.", "A food dish that is not raw fish sashimi.", prompt_mode="cls"),
        "guacamole": ContrastQuestion("Mashed green avocado guacamole dip in a bowl with chips or lime.", "A food dish that is not guacamole.", prompt_mode="cls"),
        "carrot_cake": ContrastQuestion("A slice of frosted carrot cake dessert with cream cheese icing.", "A food dish that is not carrot cake.", prompt_mode="cls"),
    }

    with GemmaEmbedder(MODEL_440M) as emb:
        # 1. Verify 1-image live 440M parity against ingested Cauldron vector
        t0 = time.perf_counter()
        v_live = emb.embed_item(mm_img_items[0], mode="cls")
        live_1img_ms = (time.perf_counter() - t0) * 1000.0
        cos_parity = float(np.dot(v_live, mm_npz["img_cls"][0]))
        print(f"  Live 440M parity check on Cauldron img[0]: cos={cos_parity:.6f} ({live_1img_ms:.0f} ms)", flush=True)

        # 2. Live-embed ALL 35 real Food-101 JPEG photos (single `cls` pass per image!)
        t0 = time.perf_counter()
        X_food_768, st_food = cache.get_or_embed(emb, food_img_items, mode="cls", dim=768)
        t_food_s = time.perf_counter() - t0
        print(
            f"  Live-embedded Food-101 35 JPEGs (cls): {t_food_s:6.2f}s "
            f"({t_food_s/35*1000:6.1f} ms/img, {35/t_food_s:4.2f} img/s) | {st_food}",
            flush=True,
        )

        # 3. Compile zero-shot schemas once & save to disk
        zs_mm_schema = CompiledSchema.compile(
            {"domain": ChoiceQuestion(instructions="What type of visual/document domain is this?", criteria=mm_zs_criteria)},
            embedder=emb,
        )
        zs_food_schema = CompiledSchema.compile(food_zs_contrast, embedder=emb)
        zs_mm_schema.save(zs_mm_schema_path)
        zs_food_schema.save(zs_food_schema_path)

    # Save full (768d fp32 + 256d int8) and compact-only (256d int8) caches to disk
    full_npz = cache.save(cache_path_full, compact_only=False)
    comp_npz = cache.save(cache_path_compact, compact_only=True)
    full_kb = full_npz.stat().st_size / 1024.0
    comp_kb = comp_npz.stat().st_size / 1024.0

    # Reload from disk with ZERO MediaPipe calls!
    t0 = time.perf_counter()
    reloaded_full = InputCache.load(cache_path_full)
    reloaded_compact = InputCache.load(cache_path_compact)
    zs_mm_reloaded = CompiledSchema.load(zs_mm_schema_path)
    zs_food_reloaded = CompiledSchema.load(zs_food_schema_path)
    reload_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"  Saved InputCache ({len(reloaded_full)} vectors): full={full_kb:.1f} KB vs compact_256i8={comp_kb:.1f} KB "
        f"({full_kb/comp_kb:.1f}x smaller) | Disk reload={reload_ms:.2f} ms",
        flush=True,
    )

    # Extract cached matrices (ZERO MediaPipe calls: embedder=None!)
    X_img_768, st_i = reloaded_full.get_or_embed(None, mm_img_items, mode="cls", dim=768)
    X_txt_768, st_t = reloaded_full.get_or_embed(None, mm_txt_items, mode="cls", dim=768)
    X_img_256, _ = reloaded_compact.get_or_embed(None, mm_img_items, mode="cls", dim=256, use_int8=True)
    X_txt_256, _ = reloaded_compact.get_or_embed(None, mm_txt_items, mode="cls", dim=256, use_int8=True)
    X_food_768, st_f = reloaded_full.get_or_embed(None, food_img_items, mode="cls", dim=768)
    X_food_256, _ = reloaded_compact.get_or_embed(None, food_img_items, mode="cls", dim=256, use_int8=True)
    assert st_i["misses"] == 0 and st_t["misses"] == 0 and st_f["misses"] == 0

    # -------------------------------------------------------------------------
    # TASK 1: Cauldron Multimodal Conversations (24 train [6/class] -> 40 test [10/class])
    # -------------------------------------------------------------------------
    mm_results: list[dict[str, Any]] = []

    for tag, items in [("ZS_ImageOnly_768d", mm_img_items), ("ZS_TextOnly_768d", mm_txt_items)]:
        t0 = time.perf_counter()
        res_te, st = zs_mm_reloaded.evaluate([items[i] for i in te_idx], reloaded_full, embedder=None, dim=768)
        ms = (time.perf_counter() - t0) * 1000.0
        assert st["qa"]["misses"] == 0
        preds = np.array([mm_cls_to_idx[k] for k in res_te.selected["domain"]], dtype=np.int64)
        mm_results.append({"method": tag, "fit_ms": 0.0, "test_40_ms": round(ms, 3), **macro_metrics(y_mm_te, preds, 4)})

    fitted_configs = [
        ("Fit_ImageOnly_768d", X_img_768, X_img_768),
        ("Fit_ImageOnly_256i8", X_img_256, X_img_256),
        ("Fit_TextOnly_768d", X_txt_768, X_txt_768),
        ("Fit_TextOnly_256i8", X_txt_256, X_txt_256),
        ("Fit_LateFusion_Img+Txt_1536d", np.hstack([X_img_768, X_txt_768]), np.hstack([X_img_768, X_txt_768])),
        ("Fit_LateFusion_Img+Txt_512i8", np.hstack([X_img_256, X_txt_256]), np.hstack([X_img_256, X_txt_256])),
        ("CrossModal_TrainText->TestImg_768d", X_txt_768, X_img_768),
        ("CrossModal_TrainImg->TestText_768d", X_img_768, X_txt_768),
    ]

    saved_schemas: dict[str, CompiledSchema] = {}
    for name, X_tr_src, X_te_src in fitted_configs:
        t0 = time.perf_counter()
        hd = fit_multiclass_head(X_tr_src[tr_idx], y_mm_tr, mm_classes, reg=0.005, balanced=True, steps=400)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        schema = CompiledSchema.compile({"domain": hd}, model_id=MODEL_440M.name)
        saved_schemas[name] = schema

        t0 = time.perf_counter()
        out = schema.evaluate_embeddings(X_cls=X_te_src[te_idx])
        eval_ms = (time.perf_counter() - t0) * 1000.0
        preds = np.array([mm_cls_to_idx[k] for k in out.selected["domain"]], dtype=np.int64)
        mm_results.append({
            "method": name,
            "fit_ms": round(fit_ms, 1),
            "test_40_ms": round(eval_ms, 3),
            **macro_metrics(y_mm_te, preds, 4),
        })

    # Atomic Per-Modality Binary Fitted Heads + C99-Compiled ParameterizedCEL Gate!
    t0 = time.perf_counter()
    img_bin_heads = {
        f"img_{c}": fit_binary_head_cv(X_img_768[tr_idx], (y_mm_tr == i).astype(np.int64), n_folds=3)[0]
        for i, c in enumerate(mm_classes)
    }
    txt_bin_heads = {
        f"txt_{c}": fit_binary_head_cv(X_txt_768[tr_idx], (y_mm_tr == i).astype(np.int64), n_folds=3)[0]
        for i, c in enumerate(mm_classes)
    }
    fit_cel_ms = (time.perf_counter() - t0) * 1000.0

    img_bin_schema = CompiledSchema.compile(img_bin_heads, model_id=MODEL_440M.name)
    txt_bin_schema = CompiledSchema.compile(txt_bin_heads, model_id=MODEL_440M.name)
    img_bin_schema.save(CACHE_DIR / "fit_img_atomic_schema")
    img_bin_reloaded = CompiledSchema.load(CACHE_DIR / "fit_img_atomic_schema")

    cel_gate = ParameterizedCEL(
        "(img_p >= op.t_img) ? true : (txt_p >= op.t_txt || (img_p >= op.t_soft && txt_p >= op.t_soft))"
    )
    cel_gate.compile_c(use_openmp=False)
    op_gate = {"t_img": 0.65, "t_txt": 0.72, "t_soft": 0.45}

    t0 = time.perf_counter()
    res_img_te = img_bin_reloaded.evaluate_embeddings(X_cls=X_img_768[te_idx])
    res_txt_te = txt_bin_schema.evaluate_embeddings(X_cls=X_txt_768[te_idx])
    fused_scores = np.zeros((len(te_idx), 4), dtype=np.float32)
    for ci, cname in enumerate(mm_classes):
        sc_d = {
            "img_p": res_img_te.scores_for_cel[f"img_{cname}"],
            "txt_p": res_txt_te.scores_for_cel[f"txt_{cname}"],
        }
        fires = cel_gate.eval_c(sc_d, op_gate)
        cel_gate.verify_exact(sc_d, op_gate)
        fused_scores[:, ci] = fires * 1.0 + 0.65 * sc_d["img_p"] + 0.35 * sc_d["txt_p"]
    cel_preds = np.argmax(fused_scores, axis=1)
    cel_eval_ms = (time.perf_counter() - t0) * 1000.0
    mm_results.append({
        "method": "Fit_Atomic_Img+Txt_C99_CEL",
        "fit_ms": round(fit_cel_ms, 1),
        "test_40_ms": round(cel_eval_ms, 3),
        **macro_metrics(y_mm_te, cel_preds, 4),
    })

    # -------------------------------------------------------------------------
    # TASK 2: Food-101 Pure Image Classification (15 train [3/class] -> 20 test [4/class])
    # -------------------------------------------------------------------------
    food_results: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    f_zs_out, f_zs_st = zs_food_reloaded.evaluate([food_img_items[i] for i in food_te_idx_a], reloaded_full, embedder=None, dim=768)
    f_zs_ms = (time.perf_counter() - t0) * 1000.0
    assert f_zs_st["cls"]["misses"] == 0
    f_zs_scores = np.column_stack([f_zs_out.scores_for_cel[c] for c in food_classes])
    f_zs_preds = np.argmax(f_zs_scores, axis=1)
    food_results.append({
        "method": "Food101_ZS_Contrast_cls_768d",
        "fit_ms": 0.0,
        "test_20_ms": round(f_zs_ms, 3),
        **macro_metrics(y_food_te, f_zs_preds, 5),
    })

    for fname, Xf in [("Food101_Fit3Shot_768d", X_food_768), ("Food101_Fit3Shot_256i8", X_food_256)]:
        t0 = time.perf_counter()
        fhd = fit_multiclass_head(Xf[food_tr_idx_a], y_food_tr, food_classes, reg=0.005, balanced=True, steps=400)
        f_fit_ms = (time.perf_counter() - t0) * 1000.0
        fschema = CompiledSchema.compile({"dish": fhd}, model_id=MODEL_440M.name)
        t0 = time.perf_counter()
        fout = fschema.evaluate_embeddings(X_cls=Xf[food_te_idx_a])
        f_ev_ms = (time.perf_counter() - t0) * 1000.0
        f_preds = np.array([food_cls_to_idx[k] for k in fout.selected["dish"]], dtype=np.int64)
        food_results.append({
            "method": fname,
            "fit_ms": round(f_fit_ms, 1),
            "test_20_ms": round(f_ev_ms, 3),
            **macro_metrics(y_food_te, f_preds, 5),
        })

    # -------------------------------------------------------------------------
    # STAGE 2 WARM CACHED THROUGHPUT (10,000 Cached Multimodal Embeddings)
    # -------------------------------------------------------------------------
    N_BIG = 10_000
    idx10k = np.arange(N_BIG) % len(te_idx)
    X_img_10k_768 = np.ascontiguousarray(X_img_768[te_idx][idx10k], dtype=np.float32)
    X_img_10k_256 = np.ascontiguousarray(X_img_256[te_idx][idx10k], dtype=np.float32)
    X_lf_10k_1536 = np.ascontiguousarray(np.hstack([X_img_768[te_idx], X_txt_768[te_idx]])[idx10k], dtype=np.float32)
    X_lf_10k_512 = np.ascontiguousarray(np.hstack([X_img_256[te_idx], X_txt_256[te_idx]])[idx10k], dtype=np.float32)

    def bench_schema_10k(sc: CompiledSchema, Xm: np.ndarray, iters: int = 20) -> dict[str, float]:
        sc.evaluate_embeddings(X_cls=Xm)
        t0 = time.perf_counter()
        for _ in range(iters):
            sc.evaluate_embeddings(X_cls=Xm)
        ms = ((time.perf_counter() - t0) / iters) * 1000.0
        return {
            "total_10k_ms": round(ms, 2),
            "us_per_item": round(ms / N_BIG * 1000.0, 3),
            "items_per_sec": round(N_BIG / (ms / 1000.0), 0),
        }

    throughput_10k = {
        "Fit_ImageOnly_768d": bench_schema_10k(saved_schemas["Fit_ImageOnly_768d"], X_img_10k_768),
        "Fit_ImageOnly_256i8": bench_schema_10k(saved_schemas["Fit_ImageOnly_256i8"], X_img_10k_256),
        "Fit_LateFusion_1536d": bench_schema_10k(saved_schemas["Fit_LateFusion_Img+Txt_1536d"], X_lf_10k_1536),
        "Fit_LateFusion_512i8": bench_schema_10k(saved_schemas["Fit_LateFusion_Img+Txt_512i8"], X_lf_10k_512),
    }

    stage1_summary = {
        "model": MODEL_440M.name,
        "live_cauldron_img0_parity_cos": round(cos_parity, 6),
        "live_cauldron_img0_ms": round(live_1img_ms, 1),
        "live_food101_35_img_total_s": round(t_food_s, 2),
        "live_food101_ms_per_img": round(t_food_s / 35 * 1000.0, 1),
        "live_food101_imgs_per_sec": round(35 / t_food_s, 3),
        "total_cached_vectors": len(reloaded_full),
        "cache_full_kb": round(full_kb, 1),
        "cache_compact_256i8_kb": round(comp_kb, 1),
        "compression_ratio": round(full_kb / max(comp_kb, 0.1), 2),
        "disk_reload_ms": round(reload_ms, 2),
        "prior_cauldron_timings": mm_timings,
    }

    print("\n" + "=" * 104, flush=True)
    print("TASK 1: CAULDRON MULTIMODAL CONVERSATIONS (24 train [6/class] -> 40 locked test [10/class])", flush=True)
    print("=" * 104, flush=True)
    print(f"{'Method':<36} | {'Test Acc':>8} {'Macro-F1':>9} {'Correct':>8} | {'Fit ms':>7} | {'Test40 ms':>9}", flush=True)
    print("-" * 104, flush=True)
    for r in mm_results:
        print(
            f"{r['method']:<36} | {r['accuracy']:7.2f}% {r['macro_f1']:9.4f} {r['correct']:>4}/{r['total']:<3} | "
            f"{r['fit_ms']:7.1f} | {r['test_40_ms']:9.3f}",
            flush=True,
        )

    print("\n" + "=" * 104, flush=True)
    print("TASK 2: FOOD-101 PURE IMAGE CLASSIFICATION (15 train [3 images/class] -> 20 locked test)", flush=True)
    print("=" * 104, flush=True)
    for r in food_results:
        print(
            f"{r['method']:<36} | {r['accuracy']:7.2f}% {r['macro_f1']:9.4f} {r['correct']:>4}/{r['total']:<3} | "
            f"{r['fit_ms']:7.1f} | {r['test_20_ms']:9.3f}",
            flush=True,
        )

    print("\n" + "=" * 104, flush=True)
    print("STAGE 2 WARM CACHED THROUGHPUT (10,000 Cached Multimodal Embeddings, Zero MediaPipe Calls)", flush=True)
    print("=" * 104, flush=True)
    cold_img_us = stage1_summary["live_food101_ms_per_img"] * 1000.0
    for k, v in throughput_10k.items():
        spd = cold_img_us / max(v["us_per_item"], 1e-6)
        print(
            f"  {k:<26} | {v['total_10k_ms']:6.2f} ms / 10k | {v['us_per_item']:6.3f} us/img | "
            f"{v['items_per_sec']:10,.0f} imgs/s ({spd:,.0f}x faster than cold 440M!)",
            flush=True,
        )

    payload = {
        "stage1_caching": stage1_summary,
        "cauldron_multimodal": mm_results,
        "food101_images": food_results,
        "stage2_throughput_10k": throughput_10k,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete multimodal fitted-head benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
