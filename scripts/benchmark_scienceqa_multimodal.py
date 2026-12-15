#!/usr/bin/env python3
"""Harder, Larger Multimodal Benchmark: ScienceQA 180 (6 Confusable Topics, Real Images + Text)
with Atomic Visual/Textual Sub-Questions, Fitted Heads, Disk Caching (`768d` vs `256d int8`),
and C99-Compiled `ParameterizedCEL`.

Dataset: `derek-thomas/ScienceQA` (official disjoint train / validation / test splits)
6 confusable topics (30 real image+text items/class = 180 total):
  - `biology`
  - `physics`
  - `chemistry`
  - `earth-science`
  - `science-and-engineering-practices`
  - `geography`
Splits:
  - `train`: 96  (16/class) — fitting linear heads only
  - `eval`:  36  ( 6/class) — tuning CEL `op.*` thresholds only
  - `test`:  48  ( 8/class) — strictly held-out final evaluation
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    InputCache,
    MultimodalInput,
    ParameterizedCEL,
    fit_binary_head_cv,
    fit_multiclass_head,
    optimize_thresholds,
)

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
MODEL_440M = BASE_DIR / "models" / "embeddinggemma-2-text-vision-440m.litertlm"
DATA_DIR = BASE_DIR / "data" / "scienceqa_180"
IMG_DIR = DATA_DIR / "images"
OUT_JSON = BASE_DIR / "results" / "benchmark_scienceqa_multimodal.json"

TOPICS = [
    "biology",
    "physics",
    "chemistry",
    "earth-science",
    "science-and-engineering-practices",
    "geography",
]
TOPIC_TO_IDX = {t: i for i, t in enumerate(TOPICS)}

SPLIT_QUOTAS = {
    "train": ("train", 16),      # 96 total
    "eval": ("validation", 6),   # 36 total
    "test": ("test", 8),         # 48 total
}

# Atomic Observable Sub-Questions (zero-shot `cls` mode — single image pass!)
VISUAL_SUBQS = {
    "vis_biology": ContrastQuestion(
        "Photograph or diagram of a living organism, animal, plant, cell, habitat, or biological food web.",
        "Non-living mechanical setup, geographic map, chemical particles, or abstract chart.",
        prompt_mode="cls",
    ),
    "vis_physics": ContrastQuestion(
        "Diagram or photo showing physical forces, magnets, motion arrows, ramps, light rays, thermal heat, or electric circuits.",
        "Geographic map, biological animal photo, or pure text without physical force/energy visuals.",
        prompt_mode="cls",
    ),
    "vis_chemistry": ContrastQuestion(
        "Diagram of atoms, molecules, ball-and-stick models, particle arrangements, beakers, or chemical substance states.",
        "Geographic map, outdoor animal photo, or mechanical ramp diagram.",
        prompt_mode="cls",
    ),
    "vis_earth": ContrastQuestion(
        "Diagram or photo of rocks, fossils, landforms, volcanoes, soil layers, weather fronts, clouds, or Earth's surface.",
        "Lab glassware, electric circuit, political state map, or microscopic cell diagram.",
        prompt_mode="cls",
    ),
    "vis_experiment": ContrastQuestion(
        "Structured experimental setup, lab procedure comparison, numbered trial table, or measurement bar chart.",
        "Plain wildlife photograph or political state map without experimental trials.",
        prompt_mode="cls",
    ),
    "vis_geography": ContrastQuestion(
        "Geographic map with state or country borders, compass rose, continent outline, or highlighted map region.",
        "Microscopic diagram, lab experiment setup, or animal close-up photo.",
        prompt_mode="cls",
    ),
}

TEXT_SUBQS = {
    "txt_biology": ContrastQuestion(
        "Question about living organisms, traits, adaptations, ecosystems, food chains, cells, or species.",
        "Question about geographic maps, chemical atoms, or mechanical forces.",
        prompt_mode="cls",
    ),
    "txt_physics": ContrastQuestion(
        "Question about forces, speed, acceleration, gravity, magnets, energy transfer, thermal heat, or light waves.",
        "Question about political maps, biological traits, or rock layers.",
        prompt_mode="cls",
    ),
    "txt_chemistry": ContrastQuestion(
        "Question about atoms, molecules, chemical reactions, mixtures, solutions, phase changes, or matter properties.",
        "Question about geographic states, animal habitats, or compass directions.",
        prompt_mode="cls",
    ),
    "txt_earth": ContrastQuestion(
        "Question about rocks, minerals, fossils, weather, climate, erosion, earthquakes, volcanoes, or water cycle.",
        "Question about electrical circuits, chemical formulas, or US state capitals.",
        prompt_mode="cls",
    ),
    "txt_experiment": ContrastQuestion(
        "Question about designing an experiment, testing a hypothesis, independent variables, controls, or engineering criteria.",
        "Question asking to name a state on a map or identify an animal species.",
        prompt_mode="cls",
    ),
    "txt_geography": ContrastQuestion(
        "Question about maps, cardinal directions, states, countries, oceans, continents, or geographic regions.",
        "Question about laboratory experiments, chemical molecules, or animal biology.",
        prompt_mode="cls",
    ),
}


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_scienceqa_180() -> list[dict[str, Any]]:
    manifest_path = DATA_DIR / "dataset.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []

    for local_split, (hf_split, quota_per_topic) in SPLIT_QUOTAS.items():
        counts = {t: 0 for t in TOPICS}
        offset = 0
        while any(counts[t] < quota_per_topic for t in TOPICS) and offset < 4000:
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset=derek-thomas/ScienceQA&config=default&split={hf_split}&offset={offset}&length=100"
            )
            data = fetch_json(url)
            rows = data.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item["row"]
                topic = row.get("topic")
                img_info = row.get("image")
                if topic not in counts or counts[topic] >= quota_per_topic or not img_info or not img_info.get("src"):
                    continue
                idx_in_topic = counts[topic]
                sample_id = f"{local_split}_{topic}_{idx_in_topic:02d}"
                img_path = IMG_DIR / f"{sample_id}.png"
                try:
                    req = urllib.request.Request(img_info["src"], headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        img_bytes = r.read()
                    if len(img_bytes) < 200:
                        continue
                    img_path.write_bytes(img_bytes)
                except Exception:
                    continue

                choices_str = " | ".join(str(c) for c in row.get("choices", []))
                hint = (row.get("hint") or "").strip()
                q_text = f"Question: {row.get('question', '').strip()}"
                if hint:
                    q_text += f"\nContext: {hint[:400]}"
                if choices_str:
                    q_text += f"\nChoices: {choices_str[:300]}"

                samples.append({
                    "id": sample_id,
                    "split": local_split,
                    "topic": topic,
                    "subject": row.get("subject", ""),
                    "grade": row.get("grade", ""),
                    "text": q_text,
                    "image_path": str(img_path),
                })
                counts[topic] += 1
            offset += 100
            time.sleep(0.15)
        print(f"Downloaded {local_split}: {counts}", flush=True)

    manifest_path.write_text(json.dumps({"topics": TOPICS, "samples": samples}, indent=2), encoding="utf-8")
    return samples


def macro_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 6) -> dict[str, Any]:
    acc = float(np.mean(y_true == y_pred)) * 100.0
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        f1s.append(f1)
    return {
        "accuracy": round(acc, 2),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "correct": int(np.sum(y_true == y_pred)),
        "total": int(len(y_true)),
    }


def main() -> None:
    samples = download_scienceqa_180()
    N = len(samples)
    print(f"Loaded {N} real ScienceQA multimodal samples across {len(TOPICS)} confusable topics.", flush=True)

    img_items = [MultimodalInput(image_bytes=Path(s["image_path"]).read_bytes(), item_id=f"{s['id']}_img") for s in samples]
    txt_items = [MultimodalInput(text=s["text"], item_id=f"{s['id']}_txt") for s in samples]

    tr_idx = np.array([i for i, s in enumerate(samples) if s["split"] == "train"], dtype=np.int64)
    ev_idx = np.array([i for i, s in enumerate(samples) if s["split"] == "eval"], dtype=np.int64)
    te_idx = np.array([i for i, s in enumerate(samples) if s["split"] == "test"], dtype=np.int64)
    y_all = np.array([TOPIC_TO_IDX[s["topic"]] for s in samples], dtype=np.int64)
    y_tr, y_ev, y_te = y_all[tr_idx], y_all[ev_idx], y_all[te_idx]

    # -------------------------------------------------------------------------
    # STAGE 1: Embed Images & Texts ONCE (`cls` mode, vision_tokens_per_image=70) -> InputCache
    # -------------------------------------------------------------------------
    cache_full_p = DATA_DIR / "scienceqa_cache_full"
    cache_comp_p = DATA_DIR / "scienceqa_cache_256i8"
    zs_vis_p = DATA_DIR / "zs_vis_schema"
    zs_txt_p = DATA_DIR / "zs_txt_schema"

    if cache_full_p.with_suffix(".npz").exists() and zs_vis_p.with_suffix(".npz").exists() and (DATA_DIR / "stage1_stats.json").exists():
        print("Reusing existing disk InputCache & compiled zero-shot schemas!", flush=True)
        stage1_stats = json.loads((DATA_DIR / "stage1_stats.json").read_text(encoding="utf-8"))
    else:
        print("Stage 1: Live-embedding 180 real ScienceQA images + 180 texts via 440M (vision_tokens=70, checkpointed)...", flush=True)
        cache = InputCache.load(cache_full_p) if cache_full_p.with_suffix(".npz").exists() else InputCache(store_256_int8=True, model_id=MODEL_440M.name)
        with GemmaEmbedder(MODEL_440M, vision_tokens_per_image=70) as emb:
            t0 = time.perf_counter()
            tot_img_misses = 0
            for start in range(0, N, 30):
                _, st_chunk = cache.get_or_embed(emb, img_items[start : start + 30], mode="cls", dim=768)
                tot_img_misses += st_chunk["misses"]
                cache.save(cache_full_p, compact_only=False)
                print(f"  Checkpointed images {min(start + 30, N)}/{N} ({time.perf_counter() - t0:.1f}s, chunk={st_chunk})", flush=True)
            t_img_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            _, st_txt = cache.get_or_embed(emb, txt_items, mode="cls", dim=768)
            t_txt_s = time.perf_counter() - t0
            print(f"  180 texts  embedded in {t_txt_s:.1f}s ({t_txt_s/N*1000:.1f} ms/txt, {N/t_txt_s:.2f} txt/s) | {st_txt}", flush=True)

            CompiledSchema.compile(VISUAL_SUBQS, embedder=emb).save(zs_vis_p)
            CompiledSchema.compile(TEXT_SUBQS, embedder=emb).save(zs_txt_p)

        full_npz = cache.save(cache_full_p, compact_only=False)
        comp_npz = cache.save(cache_comp_p, compact_only=True)
        eff_imgs = max(tot_img_misses, 1)
        stage1_stats = {
            "model": MODEL_440M.name,
            "vision_tokens_per_image": 70,
            "num_samples": N,
            "unique_images_embedded": tot_img_misses,
            "img_total_s": round(t_img_s, 2),
            "img_ms_per_unique_img": round(t_img_s / eff_imgs * 1000.0, 1),
            "img_per_sec": round(eff_imgs / t_img_s, 3),
            "txt_total_s": round(t_txt_s, 2),
            "txt_ms_per_sample": round(t_txt_s / N * 1000.0, 1),
            "cache_full_kb": round(full_npz.stat().st_size / 1024.0, 1),
            "cache_compact_256i8_kb": round(comp_npz.stat().st_size / 1024.0, 1),
            "compression_ratio": round(full_npz.stat().st_size / max(comp_npz.stat().st_size, 1), 2),
        }
        (DATA_DIR / "stage1_stats.json").write_text(json.dumps(stage1_stats, indent=2), encoding="utf-8")

    # Reload strictly from disk with ZERO MediaPipe calls!
    t0 = time.perf_counter()
    c_full = InputCache.load(cache_full_p)
    c_comp = InputCache.load(cache_comp_p)
    zs_vis_sc = CompiledSchema.load(zs_vis_p)
    zs_txt_sc = CompiledSchema.load(zs_txt_p)
    reload_ms = (time.perf_counter() - t0) * 1000.0
    stage1_stats["disk_reload_ms"] = round(reload_ms, 2)

    X_img_768, _ = c_full.get_or_embed(None, img_items, mode="cls", dim=768)
    X_txt_768, _ = c_full.get_or_embed(None, txt_items, mode="cls", dim=768)
    X_img_256, _ = c_comp.get_or_embed(None, img_items, mode="cls", dim=256, use_int8=True)
    X_txt_256, _ = c_comp.get_or_embed(None, txt_items, mode="cls", dim=256, use_int8=True)

    # -------------------------------------------------------------------------
    # STAGE 2: Zero-Shot Sub-Questions vs. Fitted Heads vs. C99 CEL Gate
    # -------------------------------------------------------------------------
    vis_keys = ["vis_biology", "vis_physics", "vis_chemistry", "vis_earth", "vis_experiment", "vis_geography"]
    txt_keys = ["txt_biology", "txt_physics", "txt_chemistry", "txt_earth", "txt_experiment", "txt_geography"]

    def get_subq_mat(sc: CompiledSchema, X: np.ndarray, keys: list[str]) -> np.ndarray:
        out = sc.evaluate_embeddings(X_cls=X)
        return np.column_stack([out.scores_for_cel[k] for k in keys]).astype(np.float32)

    S_vis_768 = get_subq_mat(zs_vis_sc, X_img_768, vis_keys)
    S_txt_768 = get_subq_mat(zs_txt_sc, X_txt_768, txt_keys)
    S_vis_256 = get_subq_mat(zs_vis_sc, X_img_256, vis_keys)
    S_txt_256 = get_subq_mat(zs_txt_sc, X_txt_256, txt_keys)

    results: list[dict[str, Any]] = []

    # 1. Zero-shot atomic sub-questions (Image-only, Text-only, Multimodal Combined)
    results.append({"method": "ZS_VisualSubQ_Only_768d", "fit_ms": 0.0, **macro_metrics(y_te, np.argmax(S_vis_768[te_idx], axis=1))})
    results.append({"method": "ZS_TextSubQ_Only_768d", "fit_ms": 0.0, **macro_metrics(y_te, np.argmax(S_txt_768[te_idx], axis=1))})
    results.append({
        "method": "ZS_Visual+Text_SubQ_768d",
        "fit_ms": 0.0,
        **macro_metrics(y_te, np.argmax(0.45 * S_vis_768[te_idx] + 0.55 * S_txt_768[te_idx], axis=1)),
    })
    results.append({
        "method": "ZS_Visual+Text_SubQ_256i8",
        "fit_ms": 0.0,
        **macro_metrics(y_te, np.argmax(0.45 * S_vis_256[te_idx] + 0.55 * S_txt_256[te_idx], axis=1)),
    })

    # 2. Fitted multiclass heads on cached embeddings (768d fp32 vs 256d int8)
    for name, Xm in [
        ("Fit_ImageOnly_768d", X_img_768),
        ("Fit_ImageOnly_256i8", X_img_256),
        ("Fit_TextOnly_768d", X_txt_768),
        ("Fit_TextOnly_256i8", X_txt_256),
        ("Fit_LateFusion_Img+Txt_1536d", np.hstack([X_img_768, X_txt_768])),
        ("Fit_LateFusion_Img+Txt_512i8", np.hstack([X_img_256, X_txt_256])),
    ]:
        t0 = time.perf_counter()
        hd = fit_multiclass_head(Xm[tr_idx], y_tr, TOPICS, reg=0.005, balanced=True, steps=400)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        sc = CompiledSchema.compile({"topic": hd}, model_id=MODEL_440M.name)
        out = sc.evaluate_embeddings(X_cls=Xm[te_idx])
        preds = np.array([TOPIC_TO_IDX[k] for k in out.selected["topic"]], dtype=np.int64)
        results.append({"method": name, "fit_ms": round(fit_ms, 1), **macro_metrics(y_te, preds)})

    # 3. Hybrid Atomic Sub-Questions (Fitted Visual + Fitted Textual + Zero-Shot Visual/Text) + C99 CEL!
    for tag, Xi, Xt, Sv, St in [
        ("768d", X_img_768, X_txt_768, S_vis_768, S_txt_768),
        ("256i8", X_img_256, X_txt_256, S_vis_256, S_txt_256),
    ]:
        t0 = time.perf_counter()
        fit_v = np.zeros((N, 6), dtype=np.float32)
        fit_t = np.zeros((N, 6), dtype=np.float32)
        for ci in range(6):
            yi_tr = (y_tr == ci).astype(np.int64)
            hv, _ = fit_binary_head_cv(Xi[tr_idx], yi_tr, n_folds=4)
            ht, _ = fit_binary_head_cv(Xt[tr_idx], yi_tr, n_folds=4)
            fit_v[:, ci] = 1.0 / (1.0 + np.exp(-np.clip(Xi @ hv.weights[0] + hv.biases[0], -30, 30)))
            fit_t[:, ci] = 1.0 / (1.0 + np.exp(-np.clip(Xt @ ht.weights[0] + ht.biases[0], -30, 30)))
        fit_ms = (time.perf_counter() - t0) * 1000.0

        # Parameterized CEL per class: strong fitted visual/text OR corroborated (fitted + zero-shot subq)
        cel = ParameterizedCEL(
            "(f_img >= op.t_hi || f_txt >= op.t_hi) ? true : "
            "((f_img >= op.t_cor && f_txt >= op.t_cor) || "
            "((f_img >= op.t_zs_cor && zs_img >= op.t_zs) || (f_txt >= op.t_zs_cor && zs_txt >= op.t_zs)))"
        )
        cel.compile_c(use_openmp=False)

        # Tune shared op.* thresholds strictly on flattened 6-class Eval (36 x 6 = 216 binary decisions)
        ev_flat = {
            "f_img": fit_v[ev_idx].reshape(-1),
            "f_txt": fit_t[ev_idx].reshape(-1),
            "zs_img": Sv[ev_idx].reshape(-1),
            "zs_txt": St[ev_idx].reshape(-1),
        }
        y_ev_flat = np.eye(6, dtype=np.int64)[y_ev].reshape(-1)
        best_op, _ = optimize_thresholds(cel, ev_flat, y_ev_flat, objective="max_f1", n_restarts=8, max_passes=4)

        # Evaluate on locked Test (48) via C99 CEL + verify 0-diff vs cel-python
        te_scores = np.zeros((len(te_idx), 6), dtype=np.float32)
        for ci in range(6):
            sc_d = {
                "f_img": fit_v[te_idx, ci],
                "f_txt": fit_t[te_idx, ci],
                "zs_img": Sv[te_idx, ci],
                "zs_txt": St[te_idx, ci],
            }
            fires = cel.eval_c(sc_d, best_op)
            if ci == 0:
                cel.verify_exact(sc_d, best_op)
            te_scores[:, ci] = fires * 1.0 + 0.40 * sc_d["f_img"] + 0.45 * sc_d["f_txt"] + 0.075 * sc_d["zs_img"] + 0.075 * sc_d["zs_txt"]

        preds = np.argmax(te_scores, axis=1)
        results.append({
            "method": f"Hybrid_AtomicSubQ_C99_CEL_{tag}",
            "fit_ms": round(fit_ms, 1),
            "tuned_op": best_op,
            **macro_metrics(y_te, preds),
        })

    # 4. Few-shot Image-Only & Late-Fusion sample-efficiency curve (`k = 2, 4, 8, 16` images/class)
    fewshot_curve = []
    for k in (2, 4, 8, 16):
        img_accs, lf_accs = [], []
        seeds = [0] if k == 16 else [0, 1, 2]
        for sd in seeds:
            rng = np.random.default_rng(42 + sd)
            pick = []
            for ci in range(6):
                c_idx = tr_idx[y_tr == ci]
                pick.extend(rng.choice(c_idx, size=min(k, len(c_idx)), replace=False).tolist())
            p_arr = np.array(pick, dtype=np.int64)
            yk = y_all[p_arr]

            h_i = fit_multiclass_head(X_img_768[p_arr], yk, TOPICS, reg=0.005, balanced=True, steps=350)
            p_i = np.argmax(X_img_768[te_idx] @ h_i.weights.T + h_i.biases, axis=1)
            img_accs.append(float(np.mean(p_i == y_te)) * 100.0)

            X_lf = np.hstack([X_img_768, X_txt_768])
            h_lf = fit_multiclass_head(X_lf[p_arr], yk, TOPICS, reg=0.005, balanced=True, steps=350)
            p_lf = np.argmax(X_lf[te_idx] @ h_lf.weights.T + h_lf.biases, axis=1)
            lf_accs.append(float(np.mean(p_lf == y_te)) * 100.0)
        fewshot_curve.append({
            "k_per_class": k,
            "total_train_imgs": k * 6,
            "image_only_test_acc": round(float(np.mean(img_accs)), 2),
            "late_fusion_test_acc": round(float(np.mean(lf_accs)), 2),
        })

    # Print Clean Summary Tables
    print("\n" + "=" * 96, flush=True)
    print(f"SCIENCEQA 180 (6 CONFUSABLE TOPICS: 96 train / 36 eval / 48 locked test)", flush=True)
    print(f"Stage 1 Cache: full={stage1_stats['cache_full_kb']} KB vs 256d_i8={stage1_stats['cache_compact_256i8_kb']} KB ({stage1_stats['compression_ratio']}x) | Reload={stage1_stats['disk_reload_ms']} ms", flush=True)
    print("=" * 96, flush=True)
    print(f"{'Method':<36} | {'Test Acc':>8} {'Macro-F1':>9} {'Correct':>8} | {'Fit ms':>7}", flush=True)
    print("-" * 96, flush=True)
    for r in results:
        print(f"{r['method']:<36} | {r['accuracy']:7.2f}% {r['macro_f1']:9.4f} {r['correct']:>4}/{r['total']:<3} | {r['fit_ms']:7.1f}", flush=True)

    print("\nFEW-SHOT LEARNING CURVE (Locked Test 48):", flush=True)
    for fc in fewshot_curve:
        print(
            f"  k={fc['k_per_class']:>2}/class ({fc['total_train_imgs']:>2} train imgs) | "
            f"Image-Only Acc={fc['image_only_test_acc']:5.2f}% | Late-Fusion Img+Txt Acc={fc['late_fusion_test_acc']:5.2f}%",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "derek-thomas/ScienceQA (180 real image+text, 6 confusable topics)",
                "topics": TOPICS,
                "stage1_caching": stage1_stats,
                "results": results,
                "fewshot_curve": fewshot_curve,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved ScienceQA 180 multimodal benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
