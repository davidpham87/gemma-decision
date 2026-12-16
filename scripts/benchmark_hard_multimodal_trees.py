#!/usr/bin/env python3
"""End-to-end Hard Multimodal Trees (MMSD2.0) + Images-Help-Text (Cauldron & MMSD2.0).

Reads pre-populated datasets & SQLite caches from:
  - data/mmsd2_300/{dataset.json,mmsd2_cache.sqlite}
  - data/cauldron_120/{dataset.json,cauldron_cache.sqlite}
Embeds ~15 short zero-shot option prompts via GemmaEmbedder (vt=70) into cache,
then runs Experiments 1 & 2 and writes JSON results to results/.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SHARED_ROOT = Path("/home/antigravity/davidpham87/gemma-decision")
for p in (str(BASE_DIR), str(BASE_DIR / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import (
    CompiledSchema,
    GemmaEmbedder,
    SqliteAssetCache,
    normalize_l2,
)
from scripts._mm_image_helps_text import (
    fit_full_pure_text_heads,
    predict_head,
    run_cauldron_fusion_comparison,
    run_images_help_text_curve,
)
from scripts._mm_schema_defs import (
    CAULDRON_CLASSES,
    build_incongruity_features,
    build_mmsd2_specs,
)
from scripts._mm_tree_eval import (
    binary_metrics,
    collect_error_examples,
    compute_oof_features,
    mcnemar_exact_p,
    paired_bootstrap_ci,
    run_decision_tree_apo_sweep,
    train_xgb_to_c99_cel,
    tune_1d_operating_points,
)

MODEL_NAME = "embeddinggemma-2-text-vision-440m.litertlm"


def _resolve_model() -> Path:
    local_m = BASE_DIR / "models" / MODEL_NAME
    return local_m if local_m.exists() else SHARED_ROOT / "models" / MODEL_NAME


def _resolve_data(sub: str) -> Path:
    local_d = BASE_DIR / "data" / sub
    return local_d if local_d.exists() else SHARED_ROOT / "data" / sub


def _load_splits(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    raw = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    items = raw["items"]
    return {
        "train": [it for it in items if it["split"] == "train"],
        "val": [it for it in items if it["split"] in ("eval", "val")],
        "test": [it for it in items if it["split"] == "test"],
    }


def _bin_label(v: Any) -> int:
    if isinstance(v, (bool, int)):
        return int(v)
    return 1 if str(v).lower() in ("1", "true", "sarcastic", "sarcasm", "yes") else 0


def _fetch_split_emb(
    cache: SqliteAssetCache, items: list[dict[str, Any]],
    dim: int, use_int8: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt = "int8" if use_int8 else "float32"
    t_ids = [it.get("text_asset_id", f"{it['id']}::txt") for it in items]
    i_ids = [it.get("image_asset_id", f"{it['id']}::img") for it in items]
    Xt, _ = cache.get_or_embed_examples(None, t_ids, mode="cls", dim=dim, use_int8=use_int8, dtype=dt)
    Xi, _ = cache.get_or_embed_examples(None, i_ids, mode="cls", dim=dim, use_int8=use_int8, dtype=dt)
    try:
        m_ids = [it.get("mm_asset_id", f"{it['id']}::mm") for it in items]
        Xm, _ = cache.get_or_embed_examples(None, m_ids, mode="cls", dim=dim, use_int8=use_int8, dtype=dt)
    except KeyError:
        Xm = normalize_l2(0.5 * Xt + 0.5 * Xi).astype(np.float32)
    return Xt, Xi, Xm


def _load_mmsd2_mats(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]],
    dim: int, use_int8: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        Xt, Xi, Xm = _fetch_split_emb(cache, splits[sp], dim, use_int8)
        y = np.array([_bin_label(it["label"]) for it in splits[sp]], dtype=np.int64)
        out[sp] = {"Xt": Xt, "Xi": Xi, "Xm": Xm, "y": y}
    return out


def _compile_mmsd2_schemas(
    emb: GemmaEmbedder | None, cache: SqliteAssetCache
) -> tuple[CompiledSchema, CompiledSchema, CompiledSchema]:
    txt_spec, img_spec, mono_spec = build_mmsd2_specs()
    sc_txt, _ = CompiledSchema.compile_with_stats(txt_spec, embedder=emb, cache=cache, dim=768, dtype="float32")
    sc_img, _ = CompiledSchema.compile_with_stats(img_spec, embedder=emb, cache=cache, dim=768, dtype="float32")
    sc_mono, _ = CompiledSchema.compile_with_stats(mono_spec, embedder=emb, cache=cache, dim=768, dtype="float32")
    return sc_txt, sc_img, sc_mono


def _stack_sorted(d: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    keys = sorted(d)
    return np.column_stack([d[k] for k in keys]), keys


def _zs_block(
    Xt: np.ndarray, Xi: np.ndarray, sc_txt: CompiledSchema, sc_img: CompiledSchema
) -> tuple[np.ndarray, list[str], np.ndarray, list[str], np.ndarray, list[str]]:
    st = sc_txt.evaluate_embeddings(X_cls=Xt).scores_for_cel
    si = sc_img.evaluate_embeddings(X_cls=Xi).scores_for_cel
    t_mat, t_names = _stack_sorted(st)
    i_mat, i_names = _stack_sorted(si)
    inc_mat, inc_names = _stack_sorted(build_incongruity_features(Xt, Xi, st, si))
    return t_mat, t_names, i_mat, i_names, inc_mat, inc_names


def _build_split_features(
    Xt: np.ndarray, Xi: np.ndarray,
    schemas: tuple[CompiledSchema, CompiledSchema, CompiledSchema],
    oofs: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, tuple[np.ndarray, list[str]]]:
    t_mat, t_names, i_mat, i_names, inc_mat, inc_names = _zs_block(Xt, Xi, schemas[0], schemas[1])
    sm = schemas[2].evaluate_embeddings(X_cls=Xt).scores_for_cel
    oof_t, oof_i, oof_m = oofs
    zs_mat, zs_names = np.hstack([t_mat, i_mat, inc_mat]), t_names + i_names + inc_names
    return {
        "text_only": (np.column_stack([oof_t, t_mat]), ["oof_txt"] + t_names),
        "image_only": (np.column_stack([oof_i, i_mat]), ["oof_img"] + i_names),
        "joint_mm": (oof_m[:, None], ["oof_joint_mm"]),
        "late_fusion_linear": (np.column_stack([oof_t, oof_i]), ["oof_txt", "oof_img"]),
        "mm_tree_zs": (zs_mat, zs_names),
        "mm_tree_hybrid": (np.column_stack([oof_t, oof_i, oof_m, zs_mat]), ["oof_txt", "oof_img", "oof_joint_mm"] + zs_names),
        "raw_emb_xgb": (np.hstack([Xt, Xi]), [f"f{j}" for j in range(Xt.shape[1] + Xi.shape[1])]),
        "mono_zs_score": (sm["txt_monolithic_sarcasm"][:, None], ["txt_monolithic_sarcasm"]),
    }


def _assemble_feature_sets(
    mats: dict[str, Any],
    sc_txt: CompiledSchema, sc_img: CompiledSchema, sc_mono: CompiledSchema,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    tr, va, te = mats["train"], mats["val"], mats["test"]
    ot_tr, ot_va, ot_te, _ = compute_oof_features(tr["Xt"], tr["y"], va["Xt"], te["Xt"])
    oi_tr, oi_va, oi_te, _ = compute_oof_features(tr["Xi"], tr["y"], va["Xi"], te["Xi"])
    om_tr, om_va, om_te, _ = compute_oof_features(tr["Xm"], tr["y"], va["Xm"], te["Xm"])
    schemas = (sc_txt, sc_img, sc_mono)
    f_tr = _build_split_features(tr["Xt"], tr["Xi"], schemas, (ot_tr, oi_tr, om_tr))
    f_va = _build_split_features(va["Xt"], va["Xi"], schemas, (ot_va, oi_va, om_va))
    f_te = _build_split_features(te["Xt"], te["Xi"], schemas, (ot_te, oi_te, om_te))
    return {k: (f_tr[k][0], f_va[k][0], f_te[k][0], f_tr[k][1]) for k in f_tr}


def _slab_bench(
    cache: SqliteAssetCache, items: list[dict[str, Any]], dim: int, use_int8: bool
) -> dict[str, Any]:
    dt = "int8" if use_int8 else "float32"
    ids = [it.get("text_asset_id", f"{it['id']}::txt") for it in items]
    t0 = time.perf_counter()
    batch = cache.materialize_batch(None, ids, dim=dim, use_int8=use_int8, dtype=dt, slab_name=f"bench_{dim}")
    ms = (time.perf_counter() - t0) * 1000.0
    nbytes = int(batch.X_cls.nbytes) if batch.X_cls is not None else 0
    return {"dim": dim, "use_int8": use_int8, "slab_load_ms": round(ms, 3), "slab_kb": round(nbytes / 1024.0, 2)}


def _eval_mono_zs_baseline(
    mono_fs: tuple[np.ndarray, np.ndarray, np.ndarray, list[str]],
    y_val: np.ndarray, y_te: np.ndarray,
) -> dict[str, Any]:
    sc_val, sc_te = mono_fs[1][:, 0], mono_fs[2][:, 0]
    ops = tune_1d_operating_points(sc_val, y_val)
    return {
        "operating_points": ops,
        "val_metrics": {k: binary_metrics(y_val, (sc_val >= t).astype(np.int64)) for k, t in ops.items()},
        "test_metrics": {k: binary_metrics(y_te, (sc_te >= t).astype(np.int64)) for k, t in ops.items()},
        "test_preds_max_f1": (sc_te >= ops["max_f1"]).astype(np.int64),
    }


def _run_exp1_for_dim(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]],
    sc_txt: CompiledSchema, sc_img: CompiledSchema, sc_mono: CompiledSchema,
    dim: int, use_int8: bool,
) -> dict[str, Any]:
    mats = _load_mmsd2_mats(cache, splits, dim, use_int8)
    fs = _assemble_feature_sets(mats, sc_txt, sc_img, sc_mono)
    sweep_fs = {k: v for k, v in fs.items() if k != "mono_zs_score"}
    sweep = run_decision_tree_apo_sweep(sweep_fs, mats["train"]["y"], mats["val"]["y"])
    cel_models = {
        fn: train_xgb_to_c99_cel(
            fs[fn][0], mats["train"]["y"], fs[fn][1], mats["val"]["y"],
            fs[fn][2], mats["test"]["y"], fs[fn][3],
            {k: sweep["best_by_feature_set"][fn][k] for k in ("max_depth", "num_boost_round", "reg_lambda")},
        )
        for fn in sweep_fs
    }
    mono = _eval_mono_zs_baseline(fs["mono_zs_score"], mats["val"]["y"], mats["test"]["y"])
    return {"mats": mats, "sweep": sweep, "cel_models": cel_models, "mono": mono, "slab": _slab_bench(cache, splits["test"], dim, use_int8)}


def _strip_preds(cel_res: dict[str, Any]) -> dict[str, Any]:
    return {
        fn: {k: v for k, v in res.items() if k not in ("test_preds_max_f1", "test_scores")}
        for fn, res in cel_res.items()
    }


def _pair_stat(y_te: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, Any]:
    return {**paired_bootstrap_ci(y_te, p_a, p_b), "mcnemar_exact_p": round(mcnemar_exact_p(y_te, p_a, p_b), 6)}


def _stat_comparisons(
    y_te: np.ndarray, cel_models: dict[str, Any], mono: dict[str, Any]
) -> dict[str, Any]:
    p_txt = cel_models["text_only"]["test_preds_max_f1"]
    p_img = cel_models["image_only"]["test_preds_max_f1"]
    p_jnt = cel_models["joint_mm"]["test_preds_max_f1"]
    p_lf = cel_models["late_fusion_linear"]["test_preds_max_f1"]
    p_hyb = cel_models["mm_tree_hybrid"]["test_preds_max_f1"]
    p_mono = mono["test_preds_max_f1"]
    return {
        "joint_mm_vs_text_only": _pair_stat(y_te, p_txt, p_jnt),
        "joint_mm_vs_image_only": _pair_stat(y_te, p_img, p_jnt),
        "joint_mm_vs_mono_zs": _pair_stat(y_te, p_mono, p_jnt),
        "late_fusion_vs_text_only": _pair_stat(y_te, p_txt, p_lf),
        "hybrid_vs_text_only": _pair_stat(y_te, p_txt, p_hyb),
        "hybrid_vs_mono_zs": _pair_stat(y_te, p_mono, p_hyb),
        "hybrid_vs_image_only": _pair_stat(y_te, p_img, p_hyb),
    }


def _error_analyses(
    items_te: list[dict[str, Any]], y_te: np.ndarray, cel_models: dict[str, Any]
) -> dict[str, Any]:
    p_txt = cel_models["text_only"]["test_preds_max_f1"]
    p_jnt = cel_models["joint_mm"]["test_preds_max_f1"]
    p_hyb = cel_models["mm_tree_hybrid"]["test_preds_max_f1"]
    return {
        "joint_mm_vs_text_only": collect_error_examples(
            items_te, y_te, p_txt, p_jnt, cel_models["joint_mm"]["test_scores"],
            win_key="txt_fail_joint_win", lose_key="joint_fail_txt_win", max_n=6,
        ),
        "hybrid_vs_text_only": collect_error_examples(
            items_te, y_te, p_txt, p_hyb, cel_models["mm_tree_hybrid"]["test_scores"],
            win_key="txt_fail_hybrid_win", lose_key="hybrid_fail_txt_win", max_n=6,
        ),
    }


def _avg_call_ms(fn: Any, items: list[Any]) -> float:
    t0 = time.perf_counter()
    for x in items:
        fn(x)
    return (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)


def _measure_cold_latency_5item(
    emb: GemmaEmbedder | None, items: list[dict[str, Any]]
) -> dict[str, float]:
    if emb is None:
        return {"n_items": 0, "txt_ms": 0.0, "img_ms": 0.0, "joint_mm_ms": 0.0, "sum3_ms": 0.0}
    sample = items[:5]
    pairs = [(it["text"], Path(it["image_path"]).read_bytes()) for it in sample]
    txt_ms = _avg_call_ms(lambda p: emb.embed_text(p[0], mode="cls"), pairs)
    img_ms = _avg_call_ms(lambda p: emb.embed_image(p[1], mode="cls"), pairs)
    jnt_ms = _avg_call_ms(lambda p: emb.embed_image(p[1], prompt_text=p[0], mode="cls"), pairs)
    return {
        "n_items": len(sample), "txt_ms": round(txt_ms, 2),
        "img_ms": round(img_ms, 2), "joint_mm_ms": round(jnt_ms, 2),
        "sum3_ms": round(txt_ms + img_ms + jnt_ms, 2),
    }


def _build_cold_latency_summary(
    lat: dict[str, float], n_total: int, r768: dict[str, Any], r256: dict[str, Any]
) -> dict[str, Any]:
    n_iters = int(r768["sweep"]["n_configs"])
    sw768, sw256 = float(r768["sweep"]["total_sweep_ms"]), float(r256["sweep"]["total_sweep_ms"])
    ms_3mode, ms_jnt = n_iters * n_total * lat["sum3_ms"], n_iters * n_total * lat["joint_mm_ms"]
    return {
        **lat, "n_total_items": n_total, "n_sweep_iters": n_iters,
        "proj_1pass_3mode_min": round(n_total * lat["sum3_ms"] / 60000.0, 3),
        "proj_132iter_3mode_hours": round(ms_3mode / 3600000.0, 3),
        "proj_132iter_joint_hours": round(ms_jnt / 3600000.0, 3),
        "fp32_768d_sweep_ms": round(sw768, 2), "int8_256d_sweep_ms": round(sw256, 2),
        "fp32_768d_speedup_vs_3mode": round(ms_3mode / max(sw768, 1e-6), 1),
        "int8_256d_speedup_vs_3mode": round(ms_3mode / max(sw256, 1e-6), 1),
        "fp32_768d_speedup_vs_joint": round(ms_jnt / max(sw768, 1e-6), 1),
        "int8_256d_speedup_vs_joint": round(ms_jnt / max(sw256, 1e-6), 1),
    }


def _populate_temp_db(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]], mats768: dict[str, Any]
) -> int:
    count = 0
    for sp in ("train", "val", "test"):
        for i, it in enumerate(splits[sp]):
            cache.register(id=it.get("text_asset_id", f"{it['id']}::txt"), embedding=mats768[sp]["Xt"][i])
            cache.register(id=it.get("image_asset_id", f"{it['id']}::img"), embedding=mats768[sp]["Xi"][i])
            cache.register(id=it.get("mm_asset_id", f"{it['id']}::mm"), embedding=mats768[sp]["Xm"][i])
            count += 3
    return count


def _measure_db_size_comparison(
    splits: dict[str, list[dict[str, Any]]], mats768: dict[str, Any]
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        p256, p768 = Path(td) / "mmsd2_256_int8.sqlite", Path(td) / "mmsd2_768_fp32.sqlite"
        with SqliteAssetCache(p256) as c256:
            n_emb = _populate_temp_db(c256, splits, mats768)
        with SqliteAssetCache(p768, embedding_dim=768, embedding_dtype="float32", store_256_int8=False) as c768:
            _populate_temp_db(c768, splits, mats768)
        kb256 = round(p256.stat().st_size / 1024.0, 2)
        kb768 = round(p768.stat().st_size / 1024.0, 2)
    return {
        "n_embeddings": n_emb, "int8_256d_kb": kb256, "fp32_768d_only_kb": kb768,
        "compression_ratio": round(kb768 / max(kb256, 1e-6), 2),
    }


def _pack_exp1_dim(
    r_dim: dict[str, Any], items_te: list[dict[str, Any]]
) -> dict[str, Any]:
    mono_clean = {k: v for k, v in r_dim["mono"].items() if k != "test_preds_max_f1"}
    y_te = r_dim["mats"]["test"]["y"]
    return {
        "sweep": r_dim["sweep"],
        "cel_models": _strip_preds(r_dim["cel_models"]),
        "mono_zs_baseline": mono_clean,
        "slab": r_dim["slab"],
        "stats": _stat_comparisons(y_te, r_dim["cel_models"], r_dim["mono"]),
        "error_analysis": _error_analyses(items_te, y_te, r_dim["cel_models"]),
    }


def run_experiment_1(emb: GemmaEmbedder | None) -> dict[str, Any]:
    """Run Experiment 1: MMSD2.0 Hard Multimodal Trees + 768d vs 256d."""
    data_dir = _resolve_data("mmsd2_300")
    splits, db_path = _load_splits(data_dir), data_dir / "mmsd2_cache.sqlite"
    with SqliteAssetCache(db_path=db_path, embedding_dim=768, embedding_dtype="float32", store_256_int8=True) as cache:
        sc_txt, sc_img, sc_mono = _compile_mmsd2_schemas(emb, cache)
        r768 = _run_exp1_for_dim(cache, splits, sc_txt, sc_img, sc_mono, 768, False)
        r256 = _run_exp1_for_dim(cache, splits, sc_txt, sc_img, sc_mono, 256, True)
        db_kb = round(db_path.stat().st_size / 1024.0, 2)
    n_total = sum(len(splits[sp]) for sp in ("train", "val", "test"))
    lat = _measure_cold_latency_5item(emb, splits["test"])
    return {
        "dataset": "MMSD2.0_300", "sqlite_db_kb": db_kb,
        "cold_latency_5item": _build_cold_latency_summary(lat, n_total, r768, r256),
        "db_size_comparison": _measure_db_size_comparison(splits, r768["mats"]),
        "fp32_768d": _pack_exp1_dim(r768, splits["test"]),
        "int8_256d": _pack_exp1_dim(r256, splits["test"]),
    }


def load_cls_idx(splits: dict[str, list[dict[str, Any]]], classes: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Convert split labels (int or str) into integer class index arrays."""
    cmap = {c: i for i, c in enumerate(classes)}
    return {
        sp: np.array([int(it["label"]) if isinstance(it["label"], int) else cmap[str(it["label"])] for it in splits[sp]], dtype=np.int64)
        for sp in splits
    }


def _aug_stats_for_dim(mats: dict[str, Any]) -> dict[str, Any]:
    classes = ("non_sarcastic", "sarcastic")
    tr, va, te = mats["train"], mats["val"], mats["test"]
    heads = fit_full_pure_text_heads(
        tr["Xt"], tr["Xi"], tr["y"], va["Xt"], va["Xi"], va["y"],
        classes, X_mm_tr=tr["Xm"], X_mm_val=va["Xm"],
    )
    p_txt = predict_head(heads["text_only"], te["Xt"])[0]
    targets = ("naive_text_plus_images", "centered_text_plus_images", "lupi_distilled_text_student")
    return {f"{m}_vs_text_only": _pair_stat(te["y"], p_txt, predict_head(heads[m], te["Xt"])[0]) for m in targets}


def _run_mmsd2_b2(mats: dict[str, Any]) -> dict[str, Any]:
    tr, va, te = mats["train"], mats["val"], mats["test"]
    return run_images_help_text_curve(
        tr["Xt"], tr["Xi"], tr["y"], va["Xt"], va["Xi"], va["y"],
        te["Xt"], te["y"], ("non_sarcastic", "sarcastic"),
        (0, 4, 8, 16, 40, 80), X_mm_tr=tr["Xm"], X_mm_val=va["Xm"],
    )


def run_experiment_2() -> dict[str, Any]:
    """Run Experiment 2: Regime B1 (the_cauldron) & Regime B2 (MMSD2.0)."""
    caul_dir, mmsd_dir = _resolve_data("cauldron_120"), _resolve_data("mmsd2_300")
    caul_splits, m_splits = _load_splits(caul_dir), _load_splits(mmsd_dir)
    with SqliteAssetCache(db_path=caul_dir / "cauldron_cache.sqlite", embedding_dim=768, embedding_dtype="float32", store_256_int8=True) as cc:
        c_768 = {sp: _fetch_split_emb(cc, caul_splits[sp], 768, False) for sp in caul_splits}
        c_256 = {sp: _fetch_split_emb(cc, caul_splits[sp], 256, True) for sp in caul_splits}
    yc = load_cls_idx(caul_splits, CAULDRON_CLASSES)
    b1_768 = run_images_help_text_curve(c_768["train"][0], c_768["train"][1], yc["train"], c_768["val"][0], c_768["val"][1], yc["val"], c_768["test"][0], yc["test"], CAULDRON_CLASSES, (0, 1, 2, 4, 8, 16))
    b1_256 = run_images_help_text_curve(c_256["train"][0], c_256["train"][1], yc["train"], c_256["val"][0], c_256["val"][1], yc["val"], c_256["test"][0], yc["test"], CAULDRON_CLASSES, (0, 1, 2, 4, 8, 16))
    fus_768 = run_cauldron_fusion_comparison(c_768["train"][0], c_768["train"][1], yc["train"], c_768["val"][0], c_768["val"][1], yc["val"], c_768["test"][0], c_768["test"][1], yc["test"], CAULDRON_CLASSES)
    fus_256 = run_cauldron_fusion_comparison(c_256["train"][0], c_256["train"][1], yc["train"], c_256["val"][0], c_256["val"][1], yc["val"], c_256["test"][0], c_256["test"][1], yc["test"], CAULDRON_CLASSES)
    with SqliteAssetCache(db_path=mmsd_dir / "mmsd2_cache.sqlite", embedding_dim=768, embedding_dtype="float32", store_256_int8=True) as mc:
        m_768, m_256 = _load_mmsd2_mats(mc, m_splits, 768, False), _load_mmsd2_mats(mc, m_splits, 256, True)
    return {
        "regime_b1_cauldron_768d": b1_768, "regime_b1_cauldron_256d": b1_256,
        "cauldron_fusion_768d": fus_768, "cauldron_fusion_256d": fus_256,
        "regime_b2_mmsd2_768d": _run_mmsd2_b2(m_768), "regime_b2_mmsd2_256d": _run_mmsd2_b2(m_256),
        "pure_text_vs_image_aug_stats": {"fp32_768d": _aug_stats_for_dim(m_768), "int8_256d": _aug_stats_for_dim(m_256)},
    }


def main() -> None:
    model_p = _resolve_model()
    with GemmaEmbedder(model_p, l2_normalize=True, vision_tokens_per_image=70) as emb:
        exp1 = run_experiment_1(emb)
    exp2 = run_experiment_2()
    res_dir = BASE_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    p1 = res_dir / "benchmark_hard_multimodal_trees.json"
    p2 = res_dir / "benchmark_images_help_text.json"
    p1.write_text(json.dumps(exp1, indent=2), encoding="utf-8")
    p2.write_text(json.dumps(exp2, indent=2), encoding="utf-8")
    print(f"Saved: {p1}\nSaved: {p2}")


if __name__ == "__main__":
    main()
