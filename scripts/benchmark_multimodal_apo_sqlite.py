#!/usr/bin/env python3
"""Live Multimodal APO + SqliteAssetCache Benchmark (EmbeddingGemma 2 440M, vt=70).

Runs:
  - Stage 1: Cold population into SqliteAssetCache (48 cls + 32 qa for img & text).
  - Part A: 6-stage APO trajectory (S0 Zero-Shot -> S1 PromptOpt -> S2 Multi-SubQ
    Contrast -> S3 Image Prototypes -> S4 Fitted Examples -> S5 Hybrid + C99 CEL).
  - Part B: Tiled N=2,000 / N=10,000 SQLite per-row vs DatasetBatch slab vs L1 RAM,
    plus zero-copy slice vs fancy-index copy and class-bias shuffling check.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from gemma_decision import GemmaEmbedder, SqliteAssetCache
from scripts._apo_bench_helpers import (
    measure_single_item_latency,
    populate_cold_cache,
    remove_sqlite_files,
    resolve_paths,
    run_s0_zs_mono,
    run_s1_prompt_opt,
    run_s2_multi_subq,
    run_s3_img_proto,
    split_items,
)
from scripts._apo_multimodal_prompts import ensure_cauldron_48
from scripts._apo_stage45_partb import (
    run_part_b_study,
    run_s4_fitted_apo,
    run_s5_hybrid_cel,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def _print_summary(report: dict[str, Any]) -> None:
    s1 = report["stage1_cold_population"]
    print(f"Stage 1 Cold: img_cls={s1['img_cls_48_ms']}ms txt_cls={s1['txt_cls_48_ms']}ms")
    for st in report["part_a_trajectory"]:
        print(
            f"  {st['stage']}: eval_acc={st['eval_acc']} eval_f1={st['eval_macro_f1']} "
            f"test_acc={st['test_acc']} test_f1={st['test_macro_f1']}"
        )
    pb = report["part_b_efficiency"]
    print(f"Part B 10k: per_row={pb['retrieval_10k']['per_row_sqlite_ms']}ms "
          f"slab768={pb['retrieval_10k']['slab_768_fp32_ms']}ms "
          f"slab256={pb['retrieval_10k']['slab_256_int8_ms']}ms")


def _run_pipeline(
    emb: GemmaEmbedder, cache: SqliteAssetCache,
    items: list[dict[str, Any]], data_dir: Path,
) -> dict[str, Any]:
    splits = split_items(items)
    cold = populate_cold_cache(cache, emb, items)
    s0, _ = run_s0_zs_mono(emb, cache, splits, cold["txt_cls_per_item_ms"])
    s1 = run_s1_prompt_opt(emb, cache, splits, cold["txt_cls_per_item_ms"])
    s2, best_s2, _ = run_s2_multi_subq(emb, cache, splits, cold["txt_cls_per_item_ms"])
    s3 = run_s3_img_proto(cache, splits, best_s2)
    s4, best_s4 = run_s4_fitted_apo(cache, splits, cold["img_cls_per_item_ms"], cold["txt_cls_per_item_ms"])
    s5 = run_s5_hybrid_cel(cache, splits, best_s2, best_s4)
    return {
        "stage1_cold_population": cold,
        "single_item_latency_ms": measure_single_item_latency(cache, items, cold, emb.model_id),
        "part_a_trajectory": [s0, s1, s2, s3, s4, s5],
        "part_b_efficiency": run_part_b_study(cache, items, data_dir),
        "sqlite_db_stats": cache.stats(),
    }


def main() -> None:
    model_p, data_dir, out_json = resolve_paths(BASE_DIR)
    items = ensure_cauldron_48(data_dir)["items"]
    db_path = data_dir / "apo_cache.sqlite"
    remove_sqlite_files(db_path)
    with (
        GemmaEmbedder(model_p, l2_normalize=True, vision_tokens_per_image=70) as emb,
        SqliteAssetCache(db_path=db_path, store_256_int8=True, embedding_dim=768, embedding_dtype="float32") as cache,
    ):
        body = _run_pipeline(emb, cache, items, data_dir)
    report = {
        "model": str(model_p.name), "vision_tokens_per_image": 70,
        "dataset": {"total": len(items), "train": 16, "eval": 16, "test": 16},
        **body,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
