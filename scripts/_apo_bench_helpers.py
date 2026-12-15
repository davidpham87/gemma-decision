"""Helper functions for Stage 1 cache population and Part A (S0-S3) APO."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from mediapipe.tasks.python.decision import ChoiceQuestion
import numpy as np

from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    SqliteAssetCache,
    normalize_l2,
)
from scripts._apo_multimodal_prompts import (
    CLASSES,
    S0_TERSE_CRITERIA,
    S1_PROMPT_VARIANTS,
    S2_BASE_CONTRASTS,
    S2_MUTATIONS,
    SUB_KEYS,
)

SHARED_ROOT = Path("/home/antigravity/davidpham87/gemma-decision")
MODEL_NAME = "embeddinggemma-2-text-vision-440m.litertlm"


def resolve_paths(base_dir: Path) -> tuple[Path, Path, Path]:
    """Resolve model, data_dir, and output json paths across worktrees."""
    local_m = base_dir / "models" / MODEL_NAME
    model_p = local_m if local_m.exists() else SHARED_ROOT / "models" / MODEL_NAME
    data_dir = SHARED_ROOT / "data" / "multimodal_apo_48"
    out_json = base_dir / "results" / "benchmark_multimodal_apo_sqlite.json"
    return model_p, data_dir, out_json


def remove_sqlite_files(db_path: Path) -> None:
    """Remove existing SQLite DB + WAL/SHM files for a clean cold run."""
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def split_items(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Partition 48 items into train / eval / test lists."""
    return {
        sp: [it for it in items if it["split"] == sp]
        for sp in ("train", "eval", "test")
    }


def compute_acc_macro_f1(
    y_true: list[str], y_pred: list[str], classes: tuple[str, ...] = CLASSES
) -> tuple[float, float]:
    """Compute accuracy and macro-F1 over fixed class tuple."""
    n = max(len(y_true), 1)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    f1s: list[float] = []
    for cls_name in classes:
        tp = sum(t == cls_name and p == cls_name for t, p in zip(y_true, y_pred))
        fp = sum(t != cls_name and p == cls_name for t, p in zip(y_true, y_pred))
        fn = sum(t == cls_name and p != cls_name for t, p in zip(y_true, y_pred))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(acc, 4), round(float(np.mean(f1s)), 4)


def register_all_assets(
    cache: SqliteAssetCache, items: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Register image-only and text-only assets in SqliteAssetCache."""
    img_ids: list[str] = []
    txt_ids: list[str] = []
    for it in items:
        iid = f"{it['id']}__img"
        tid = f"{it['id']}__txt"
        cache.register(id=iid, path=it["image_path"])
        cache.register(id=tid, description=it["text"])
        img_ids.append(iid)
        txt_ids.append(tid)
    return img_ids, txt_ids


def _timed_embed_batch(
    cache: SqliteAssetCache,
    embedder: GemmaEmbedder,
    ids: list[str],
    mode: str,
) -> tuple[np.ndarray, float, dict[str, int]]:
    t0 = time.perf_counter()
    mat, st = cache.get_or_embed_examples(embedder, ids, mode=mode)  # type: ignore[arg-type]
    ms = (time.perf_counter() - t0) * 1000.0
    return mat, ms, st


def populate_cold_cache(
    cache: SqliteAssetCache,
    embedder: GemmaEmbedder,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cold-populate 48 cls + 32 eval/test qa embeddings for images and texts."""
    img_ids, txt_ids = register_all_assets(cache, items)
    et_img = [f"{it['id']}__img" for it in items if it["split"] != "train"]
    et_txt = [f"{it['id']}__txt" for it in items if it["split"] != "train"]
    _, ic_ms, _ = _timed_embed_batch(cache, embedder, img_ids, "cls")
    _, iq_ms, _ = _timed_embed_batch(cache, embedder, et_img, "qa")
    _, tc_ms, _ = _timed_embed_batch(cache, embedder, txt_ids, "cls")
    _, tq_ms, _ = _timed_embed_batch(cache, embedder, et_txt, "qa")
    return _format_cold_stats(ic_ms, iq_ms, tc_ms, tq_ms, len(img_ids), len(et_img))


def _format_cold_stats(
    ic: float, iq: float, tc: float, tq: float, n_all: int, n_et: int
) -> dict[str, Any]:
    return {
        "img_cls_48_ms": round(ic, 2), "img_cls_per_item_ms": round(ic / n_all, 2),
        "img_qa_32_ms": round(iq, 2), "img_qa_per_item_ms": round(iq / n_et, 2),
        "txt_cls_48_ms": round(tc, 2), "txt_cls_per_item_ms": round(tc / n_all, 2),
        "txt_qa_32_ms": round(tq, 2), "txt_qa_per_item_ms": round(tq / n_et, 2),
        "total_cold_embed_ms": round(ic + iq + tc + tq, 2),
    }


def _bench_l1_lookup(cache: SqliteAssetCache, aid: str, n_runs: int) -> float:
    cache.get_or_embed_examples(None, [aid], mode="cls")
    t0 = time.perf_counter()
    for _ in range(n_runs):
        cache.get_or_embed_examples(None, [aid], mode="cls")
    return ((time.perf_counter() - t0) * 1000.0) / n_runs


def _bench_l2_lookup(
    cache: SqliteAssetCache, key: str, model_id: str, n_runs: int
) -> float:
    t0 = time.perf_counter()
    for _ in range(n_runs):
        cache.get_rows_from_db_only([key], model_id=model_id)
    return ((time.perf_counter() - t0) * 1000.0) / n_runs


def measure_single_item_latency(
    cache: SqliteAssetCache,
    items: list[dict[str, Any]],
    cold_stats: dict[str, Any],
    model_id: str,
) -> dict[str, float]:
    """Compare single-item cold embed vs SQLite L2 vs L1 RAM latency."""
    img_id = f"{items[0]['id']}__img"
    txt_id = f"{items[0]['id']}__txt"
    img_key = cache.get(img_id).content_key(mode="cls")
    txt_key = cache.get(txt_id).content_key(mode="cls")
    return {
        "img_cold_ms": cold_stats["img_cls_per_item_ms"],
        "txt_cold_ms": cold_stats["txt_cls_per_item_ms"],
        "img_l2_sqlite_ms": round(_bench_l2_lookup(cache, img_key, model_id, 100), 4),
        "txt_l2_sqlite_ms": round(_bench_l2_lookup(cache, txt_key, model_id, 100), 4),
        "img_l1_ram_ms": round(_bench_l1_lookup(cache, img_id, 500), 5),
        "txt_l1_ram_ms": round(_bench_l1_lookup(cache, txt_id, 500), 5),
    }


def fetch_split_matrices(
    cache: SqliteAssetCache, items: list[dict[str, Any]], mode: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fetch cached image and text embedding matrices + labels for a split."""
    img_ids = [f"{it['id']}__img" for it in items]
    txt_ids = [f"{it['id']}__txt" for it in items]
    X_img, _ = cache.get_or_embed_examples(None, img_ids, mode=mode)  # type: ignore[arg-type]
    X_txt, _ = cache.get_or_embed_examples(None, txt_ids, mode=mode)  # type: ignore[arg-type]
    labels = [it["label"] for it in items]
    return X_img, X_txt, labels


def _eval_choice_blended(
    schema: CompiledSchema,
    X_img: np.ndarray,
    X_txt: np.ndarray,
    w_img: float,
    q_name: str,
    mode: str,
) -> tuple[list[str], float]:
    kw_i = {"X_qa": X_img} if mode == "qa" else {"X_cls": X_img}
    kw_t = {"X_qa": X_txt} if mode == "qa" else {"X_cls": X_txt}
    t0 = time.perf_counter()
    p_img = schema.evaluate_embeddings(**kw_i).probs[q_name]
    p_txt = schema.evaluate_embeddings(**kw_t).probs[q_name]
    p_mix = w_img * p_img + (1.0 - w_img) * p_txt
    preds = [CLASSES[int(j)] for j in np.argmax(p_mix, axis=1)]
    return preds, (time.perf_counter() - t0) * 1000.0


def _eval_subq_blended(
    schema: CompiledSchema,
    X_img: np.ndarray,
    X_txt: np.ndarray,
    w_img: float,
    keys: tuple[str, ...],
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    r_img = schema.evaluate_embeddings(X_cls=X_img).probs
    r_txt = schema.evaluate_embeddings(X_cls=X_txt).probs
    cols = [w_img * r_img[k] + (1.0 - w_img) * r_txt[k] for k in keys]
    mat = np.stack(cols, axis=1)
    preds = [CLASSES[int(j)] for j in np.argmax(mat, axis=1)]
    return preds, (time.perf_counter() - t0) * 1000.0


def _compile_timed(
    spec: dict[str, Any], embedder: GemmaEmbedder | None, cache: SqliteAssetCache
) -> tuple[CompiledSchema, dict[str, Any], float]:
    t0 = time.perf_counter()
    sc, st = CompiledSchema.compile_with_stats(spec, embedder=embedder, cache=cache)
    return sc, st, (time.perf_counter() - t0) * 1000.0


def _build_choice_spec(criteria: dict[str, str]) -> dict[str, Any]:
    return {
        "domain": ChoiceQuestion(
            instructions="Classify the image and question into one category.",
            criteria=criteria,
        )
    }


def run_s0_zs_mono(
    embedder: GemmaEmbedder, cache: SqliteAssetCache,
    splits: dict[str, list[dict[str, Any]]], txt_cold_ms: float,
) -> tuple[dict[str, Any], CompiledSchema]:
    """S0: Single zero-shot 4-way ChoiceQuestion (qa mode, w_img=0.5)."""
    spec = _build_choice_spec(S0_TERSE_CRITERIA)
    sc, st_cold, cold_ms = _compile_timed(spec, embedder, cache)
    _, st_warm, warm_ms = _compile_timed(spec, None, cache)
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "qa")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "qa")
    pred_e, eval_ms = _eval_choice_blended(sc, Xi_e, Xt_e, 0.5, "domain", "qa")
    acc_e, f1_e = compute_acc_macro_f1(y_e, pred_e)
    acc_t, f1_t = compute_acc_macro_f1(y_t, _eval_choice_blended(sc, Xi_t, Xt_t, 0.5, "domain", "qa")[0])
    return {
        "stage": "S0_ZS_Mono_Terse", "compile_uncached_ms": round(cold_ms, 2),
        "compile_uncached_proj_ms": round(4 * txt_cold_ms, 2), "compile_sqlite_cached_ms": round(warm_ms, 3),
        "cold_stats": st_cold, "warm_stats": st_warm, "eval_acc": acc_e, "eval_macro_f1": f1_e,
        "test_acc": acc_t, "test_macro_f1": f1_t, "stage2_eval_ms": round(eval_ms, 4),
    }, sc


def _run_s1_trial(
    embedder: GemmaEmbedder, cache: SqliteAssetCache, name: str, crit: dict[str, str],
    Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str],
) -> tuple[dict[str, Any], CompiledSchema]:
    sc, st, cold_ms = _compile_timed(_build_choice_spec(crit), embedder, cache)
    _, st_w, warm_ms = _compile_timed(_build_choice_spec(crit), None, cache)
    pred_e, eval_ms = _eval_choice_blended(sc, Xi_e, Xt_e, 0.5, "domain", "qa")
    acc_e, f1_e = compute_acc_macro_f1(y_e, pred_e)
    row = {
        "variant": name, "cold_ms": round(cold_ms, 2), "warm_ms": round(warm_ms, 3),
        "cold_option_hits": st["option_hits"], "cold_option_misses": st["option_misses"],
        "warm_option_hits": st_w["option_hits"], "eval_acc": acc_e,
        "eval_macro_f1": f1_e, "eval_ms": round(eval_ms, 4),
    }
    return row, sc


def run_s1_prompt_opt(
    embedder: GemmaEmbedder, cache: SqliteAssetCache,
    splits: dict[str, list[dict[str, Any]]], txt_cold_ms: float,
) -> dict[str, Any]:
    """S1: APO over 4 prompt variants on eval with SQLite option cache."""
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "qa")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "qa")
    res_list = [_run_s1_trial(embedder, cache, n, c, Xi_e, Xt_e, y_e) for n, c in S1_PROMPT_VARIANTS.items()]
    trials = [r for r, _ in res_list]
    best_row, best_sc = max(res_list, key=lambda x: (x[0]["eval_macro_f1"], x[0]["eval_acc"]))
    acc_t, f1_t = compute_acc_macro_f1(y_t, _eval_choice_blended(best_sc, Xi_t, Xt_t, 0.5, "domain", "qa")[0])
    return {
        "stage": "S1_APO_ZS_PromptOpt", "best_variant": best_row["variant"],
        "compile_uncached_proj_ms": round(len(S1_PROMPT_VARIANTS) * 4 * txt_cold_ms, 2),
        "compile_sqlite_cached_ms": round(sum(t["warm_ms"] for t in trials), 3),
        "eval_acc": best_row["eval_acc"], "eval_macro_f1": best_row["eval_macro_f1"],
        "test_acc": acc_t, "test_macro_f1": f1_t, "stage2_eval_ms": best_row["eval_ms"], "trials": trials,
    }


def _contrast_spec(contrasts: dict[str, tuple[str, str]]) -> dict[str, Any]:
    return {
        k: ContrastQuestion(positive=pos, negative=neg, prompt_mode="cls")
        for k, (pos, neg) in contrasts.items()
    }


def _tune_w_img_subq(
    sc: CompiledSchema, Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str], keys: tuple[str, ...]
) -> tuple[float, float, float, float]:
    best = (-1.0, -1.0, 0.5, 0.0)
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        pred, ms = _eval_subq_blended(sc, Xi_e, Xt_e, w, keys)
        acc, f1 = compute_acc_macro_f1(y_e, pred)
        if (f1, acc) > (best[0], best[1]):
            best = (f1, acc, w, ms)
    return best[2], best[1], best[0], best[3]


def _run_s2_trial(
    embedder: GemmaEmbedder, cache: SqliteAssetCache, cname: str,
    cmap: dict[str, tuple[str, str]], Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str],
) -> tuple[dict[str, Any], CompiledSchema, dict[str, tuple[str, str]]]:
    sc, st, c_ms = _compile_timed(_contrast_spec(cmap), embedder, cache)
    _, st_w, w_ms = _compile_timed(_contrast_spec(cmap), None, cache)
    w, acc_e, f1_e, ev_ms = _tune_w_img_subq(sc, Xi_e, Xt_e, y_e, SUB_KEYS)
    row = {
        "candidate": cname, "w_img": w, "cold_ms": round(c_ms, 2),
        "warm_ms": round(w_ms, 3), "cold_option_hits": st["option_hits"],
        "cold_option_misses": st["option_misses"], "warm_option_hits": st_w["option_hits"],
        "eval_acc": acc_e, "eval_macro_f1": f1_e, "eval_ms": round(ev_ms, 4),
    }
    return row, sc, cmap


def run_s2_multi_subq(
    embedder: GemmaEmbedder, cache: SqliteAssetCache,
    splits: dict[str, list[dict[str, Any]]], txt_cold_ms: float,
) -> tuple[dict[str, Any], dict[str, tuple[str, str]], float]:
    """S2: 4 zero-shot ContrastQuestions (cls mode) + 6 single-subq mutations."""
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "cls")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "cls")
    cands = [("base", dict(S2_BASE_CONTRASTS))] + [(m, {**S2_BASE_CONTRASTS, k: p}) for m, k, p in S2_MUTATIONS]
    res_list = [_run_s2_trial(embedder, cache, n, cm, Xi_e, Xt_e, y_e) for n, cm in cands]
    trials = [r for r, _, _ in res_list]
    best_r, best_sc, best_cm = max(res_list, key=lambda x: (x[0]["eval_macro_f1"], x[0]["eval_acc"]))
    acc_t, f1_t = compute_acc_macro_f1(y_t, _eval_subq_blended(best_sc, Xi_t, Xt_t, best_r["w_img"], SUB_KEYS)[0])
    return {
        "stage": "S2_APO_MultiSubQ_ZS_4Contrast", "best_candidate": best_r["candidate"],
        "best_w_img": best_r["w_img"], "compile_uncached_proj_ms": round(len(cands) * 8 * txt_cold_ms, 2),
        "compile_sqlite_cached_ms": round(sum(t["warm_ms"] for t in trials), 3),
        "eval_acc": best_r["eval_acc"], "eval_macro_f1": best_r["eval_macro_f1"],
        "test_acc": acc_t, "test_macro_f1": f1_t, "stage2_eval_ms": best_r["eval_ms"], "trials": trials,
    }, best_cm, best_r["w_img"]


def _build_img_proto_spec(
    cache: SqliteAssetCache, train_items: list[dict[str, Any]],
    best_s2: dict[str, tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    Xi_tr, _, y_tr = fetch_split_matrices(cache, train_items, "cls")
    y_arr = np.asarray(y_tr)
    spec: dict[str, Any] = _contrast_spec(best_s2)
    rep_ids: list[str] = []
    for cls_name, skey in zip(CLASSES, SUB_KEYS):
        mask = y_arr == cls_name
        pos_c = normalize_l2(np.mean(Xi_tr[mask], axis=0))
        neg_c = normalize_l2(np.mean(Xi_tr[~mask], axis=0))
        spec[f"img_{skey}"] = ContrastQuestion(positive=pos_c, negative=neg_c, prompt_mode="cls")
        rep_ids.append(f"{train_items[int(np.where(mask)[0][0])]['id']}__img")
    id_spec = {
        f"id_{c}": ContrastQuestion(positive=rep_ids[i], negative=rep_ids[(i + 1) % 4], prompt_mode="cls")
        for i, c in enumerate(CLASSES)
    }
    return spec, _compile_timed(id_spec, None, cache)[1]


def _eval_img_proto_blended(
    schema: CompiledSchema, Xi: np.ndarray, Xt: np.ndarray,
    w_img: float, alpha_proto: float,
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    ri = schema.evaluate_embeddings(X_cls=Xi).probs
    rt = schema.evaluate_embeddings(X_cls=Xt).probs
    cols = []
    for sk in SUB_KEYS:
        p_txt = w_img * ri[sk] + (1.0 - w_img) * rt[sk]
        cols.append(alpha_proto * ri[f"img_{sk}"] + (1.0 - alpha_proto) * p_txt)
    preds = [CLASSES[int(j)] for j in np.argmax(np.stack(cols, axis=1), axis=1)]
    return preds, (time.perf_counter() - t0) * 1000.0


def _tune_img_proto(
    sc: CompiledSchema, Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str]
) -> tuple[float, float, float, float, float]:
    best = (-1.0, -1.0, 0.5, 0.5, 0.0)
    for w in (0.35, 0.5, 0.65):
        for alpha in (0.25, 0.5, 0.75):
            pred, ev_ms = _eval_img_proto_blended(sc, Xi_e, Xt_e, w, alpha)
            acc, f1 = compute_acc_macro_f1(y_e, pred)
            if (f1, acc) > (best[0], best[1]):
                best = (f1, acc, w, alpha, ev_ms)
    return best


def run_s3_img_proto(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]],
    best_s2: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    """S3: 4 ContrastQuestions using cached train image prototypes + text contrast."""
    spec, id_st = _build_img_proto_spec(cache, splits["train"], best_s2)
    sc, st, c_ms = _compile_timed(spec, None, cache)
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "cls")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "cls")
    f1_e, acc_e, w, alpha, ev_ms = _tune_img_proto(sc, Xi_e, Xt_e, y_e)
    pred_t, _ = _eval_img_proto_blended(sc, Xi_t, Xt_t, w, alpha)
    acc_t, f1_t = compute_acc_macro_f1(y_t, pred_t)
    return {
        "stage": "S3_APO_MultiSubQ_ImgProto", "best_w_img": w,
        "best_alpha_proto": alpha, "compile_sqlite_cached_ms": round(c_ms, 3),
        "compile_stats": st, "id_proto_cache_hits": id_st["example_hits"],
        "eval_acc": acc_e, "eval_macro_f1": f1_e, "test_acc": acc_t,
        "test_macro_f1": f1_t, "stage2_eval_ms": round(ev_ms, 4),
    }
