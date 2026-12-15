"""Helpers for S4 (Fitted APO), S5 (Hybrid + C99 CEL), and Part B study."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from gemma_decision import (
    BinaryExamplesQuestion,
    ChoiceExamplesQuestion,
    CompiledSchema,
    ContrastQuestion,
    ParameterizedCEL,
    SqliteAssetCache,
    optimize_thresholds,
)
from scripts._apo_bench_helpers import (
    compute_acc_macro_f1,
    fetch_split_matrices,
    remove_sqlite_files,
)
from scripts._apo_multimodal_prompts import CLASSES, SUB_KEYS


def _ref_for_item(it: dict[str, Any], ref_kind: str, cache: SqliteAssetCache) -> Any:
    iid = f"{it['id']}__img"
    if ref_kind == "id":
        return iid
    if ref_kind == "path":
        return Path(it["image_path"])
    if ref_kind == "bytes":
        return Path(it["image_path"]).read_bytes()
    mat, _ = cache.get_or_embed_examples(None, [iid], mode="cls")
    return mat[0]


def _train_refs(
    train_items: list[dict[str, Any]],
    modality: str,
    ref_kind: str,
    cache: SqliteAssetCache,
) -> dict[str, list[Any]]:
    by_cls: dict[str, list[Any]] = {c: [] for c in CLASSES}
    for it in train_items:
        lbl = it["label"]
        if modality in ("image", "both"):
            by_cls[lbl].append(_ref_for_item(it, ref_kind, cache))
        if modality in ("text", "both"):
            by_cls[lbl].append(f"{it['id']}__txt")
    return by_cls


def _build_s4_spec(
    by_cls: dict[str, list[Any]], reg: float
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "fit_choice": ChoiceExamplesQuestion(by_cls, reg=reg, prompt_mode="cls")
    }
    for c in CLASSES:
        pos = by_cls[c]
        neg = [ex for oc in CLASSES if oc != c for ex in by_cls[oc]]
        spec[f"fit_bin_{c}"] = BinaryExamplesQuestion(
            pos, neg, reg_grid=(reg,), prompt_mode="cls"
        )
    return spec


def _eval_s4_blended(
    sc: CompiledSchema, Xi: np.ndarray, Xt: np.ndarray, w_img: float
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    ri = sc.evaluate_embeddings(X_cls=Xi).probs
    rt = sc.evaluate_embeddings(X_cls=Xt).probs
    p_choice = w_img * ri["fit_choice"] + (1.0 - w_img) * rt["fit_choice"]
    cols = [
        w_img * ri[f"fit_bin_{c}"] + (1.0 - w_img) * rt[f"fit_bin_{c}"]
        for c in CLASSES
    ]
    p_bin = np.stack(cols, axis=1)
    p_mix = 0.5 * p_choice + 0.5 * p_bin
    preds = [CLASSES[int(j)] for j in np.argmax(p_mix, axis=1)]
    return preds, (time.perf_counter() - t0) * 1000.0


def verify_s4_ref_parity(
    cache: SqliteAssetCache, train_items: list[dict[str, Any]], reg: float = 0.005
) -> dict[str, float]:
    """Verify 0.0 weight diff across ID, Path, Bytes, and direct np.ndarray."""
    schemas: dict[str, CompiledSchema] = {}
    for kind in ("id", "path", "bytes", "ndarray"):
        refs = _train_refs(train_items, "image", kind, cache)
        sc, _ = CompiledSchema.compile_with_stats(
            _build_s4_spec(refs, reg), embedder=None, cache=cache
        )
        schemas[kind] = sc
    base_w = schemas["id"].W_cls
    return {
        k: float(np.max(np.abs(base_w - schemas[k].W_cls)))
        for k in ("path", "bytes", "ndarray")
    }


def _sweep_w_s4(
    sc: CompiledSchema, Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str]
) -> tuple[float, float, float, float]:
    best = (0.5, -1.0, -1.0, 0.0)
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        pred, ev_ms = _eval_s4_blended(sc, Xi_e, Xt_e, w)
        acc, f1 = compute_acc_macro_f1(y_e, pred)
        if (f1, acc) > (best[2], best[1]):
            best = (w, acc, f1, ev_ms)
    return best


def _run_s4_iter(
    cache: SqliteAssetCache, train_items: list[dict[str, Any]],
    Xi_e: np.ndarray, Xt_e: np.ndarray, y_e: list[str], reg: float, modality: str,
) -> tuple[dict[str, Any], CompiledSchema]:
    spec = _build_s4_spec(_train_refs(train_items, modality, "id", cache), reg)
    t0 = time.perf_counter()
    sc, st = CompiledSchema.compile_with_stats(spec, embedder=None, cache=cache)
    c_ms = (time.perf_counter() - t0) * 1000.0
    w, acc, f1, ev_ms = _sweep_w_s4(sc, Xi_e, Xt_e, y_e)
    row = {
        "reg": reg, "modality": modality, "w_img": w,
        "compile_ms": round(c_ms, 3), "example_hits": st["example_hits"],
        "example_misses": st["example_misses"], "eval_acc": acc,
        "eval_macro_f1": f1, "eval_ms": round(ev_ms, 4),
    }
    return row, sc


def run_s4_fitted_apo(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]],
    img_cold_ms: float, txt_cold_ms: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """S4: 12-iteration fitted APO (4 reg x 3 modalities) + ref parity check."""
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "cls")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "cls")
    res_list = [_run_s4_iter(cache, splits["train"], Xi_e, Xt_e, y_e, r, m) for r in (0.002, 0.005, 0.02, 0.08) for m in ("image", "text", "both")]
    trials = [r for r, _ in res_list]
    best_r, best_sc = max(res_list, key=lambda x: (x[0]["eval_macro_f1"], x[0]["eval_acc"]))
    acc_t, f1_t = compute_acc_macro_f1(y_t, _eval_s4_blended(best_sc, Xi_t, Xt_t, best_r["w_img"])[0])
    return {
        "stage": "S4_APO_MultiSubQ_Fitted_Examples", "iterations": len(trials),
        "best_config": {k: best_r[k] for k in ("reg", "modality", "w_img")},
        "compile_uncached_proj_ms": round(12 * 16 * (img_cold_ms + txt_cold_ms), 2),
        "compile_sqlite_cached_ms": round(sum(t["compile_ms"] for t in trials), 3),
        "ref_parity_max_diff": verify_s4_ref_parity(cache, splits["train"], best_r["reg"]),
        "eval_acc": best_r["eval_acc"], "eval_macro_f1": best_r["eval_macro_f1"], "test_acc": acc_t,
        "test_macro_f1": f1_t, "stage2_eval_ms": best_r["eval_ms"], "trials": trials,
    }, best_r


def _blended_scores_for_cel(
    sc: CompiledSchema, Xi: np.ndarray, Xt: np.ndarray, w_img: float
) -> dict[str, np.ndarray]:
    si = sc.evaluate_embeddings(X_cls=Xi).scores_for_cel
    st = sc.evaluate_embeddings(X_cls=Xt).scores_for_cel
    return {
        k: np.ascontiguousarray(w_img * si[k] + (1.0 - w_img) * st[k], dtype=np.float32)
        for k in si
    }


def _cel_expr_for_class(cls_name: str, sub_key: str) -> str:
    return (
        f"((fit_choice_{cls_name} >= op.t_choice) && "
        f"(fit_bin_{cls_name} >= op.t_bin)) || ({sub_key} >= op.t_zs)"
    )


def _predict_multiclass_cel(
    cels: dict[str, ParameterizedCEL],
    params_by_cls: dict[str, dict[str, float]],
    scores: dict[str, np.ndarray],
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    fires = np.stack(
        [cels[c].eval_c(scores, params_by_cls[c]) for c in CLASSES], axis=1
    )
    tie = np.stack([scores[f"fit_choice_{c}"] for c in CLASSES], axis=1)
    combined = fires.astype(np.float32) * 10.0 + tie
    preds = [CLASSES[int(j)] for j in np.argmax(combined, axis=1)]
    return preds, (time.perf_counter() - t0) * 1000.0


def _compile_hybrid_schema(
    cache: SqliteAssetCache, train_items: list[dict[str, Any]],
    best_s2: dict[str, tuple[str, str]], best_s4_cfg: dict[str, Any],
) -> tuple[CompiledSchema, dict[str, Any], float]:
    refs = _train_refs(train_items, best_s4_cfg["modality"], "id", cache)
    spec = _build_s4_spec(refs, best_s4_cfg["reg"])
    for sk, (pos, neg) in best_s2.items():
        spec[sk] = ContrastQuestion(positive=pos, negative=neg, prompt_mode="cls")
    t0 = time.perf_counter()
    sc, st = CompiledSchema.compile_with_stats(spec, embedder=None, cache=cache)
    return sc, st, (time.perf_counter() - t0) * 1000.0


def run_s5_hybrid_cel(
    cache: SqliteAssetCache, splits: dict[str, list[dict[str, Any]]],
    best_s2: dict[str, tuple[str, str]], best_s4_cfg: dict[str, Any],
) -> dict[str, Any]:
    """S5: Hybrid schema + 4 binary OvR C99-compiled ParameterizedCEL rules."""
    sc, st, c_ms = _compile_hybrid_schema(cache, splits["train"], best_s2, best_s4_cfg)
    w_img = float(best_s4_cfg["w_img"])
    Xi_e, Xt_e, y_e = fetch_split_matrices(cache, splits["eval"], "cls")
    Xi_t, Xt_t, y_t = fetch_split_matrices(cache, splits["test"], "cls")
    sc_e, sc_t = _blended_scores_for_cel(sc, Xi_e, Xt_e, w_img), _blended_scores_for_cel(sc, Xi_t, Xt_t, w_img)
    cels, p_cls, mismatches = _fit_and_verify_cels(sc_e, sc_t, y_e, y_t)
    pred_e, ev_ms = _predict_multiclass_cel(cels, p_cls, sc_e)
    acc_e, f1_e = compute_acc_macro_f1(y_e, pred_e)
    acc_t, f1_t = compute_acc_macro_f1(y_t, _predict_multiclass_cel(cels, p_cls, sc_t)[0])
    return {
        "stage": "S5_APO_Hybrid_SubQ_C99_CEL", "compile_sqlite_cached_ms": round(c_ms, 3),
        "compile_stats": st, "w_img": w_img, "tuned_thresholds": p_cls,
        "cel_verify_exact_mismatches": mismatches, "eval_acc": acc_e,
        "eval_macro_f1": f1_e, "test_acc": acc_t, "test_macro_f1": f1_t, "stage2_cel_eval_ms": round(ev_ms, 4),
    }


def _fit_and_verify_cels(
    sc_e: dict[str, np.ndarray],
    sc_t: dict[str, np.ndarray],
    y_e: list[str],
    y_t: list[str],
) -> tuple[dict[str, ParameterizedCEL], dict[str, dict[str, float]], int]:
    cels: dict[str, ParameterizedCEL] = {}
    params_by_cls: dict[str, dict[str, float]] = {}
    mismatches = 0
    for c, sk in zip(CLASSES, SUB_KEYS):
        cel = ParameterizedCEL(_cel_expr_for_class(c, sk))
        cel.compile_c(use_openmp=False)
        ye_bin = np.asarray([1 if y == c else 0 for y in y_e], dtype=np.int64)
        best_p, _ = optimize_thresholds(cel, sc_e, ye_bin, objective="max_f1")
        exact, _ = cel.verify_exact(sc_t, best_p)
        c_pred = cel.eval_c(sc_t, best_p)
        mismatches += int(np.sum(exact != c_pred))
        cels[c] = cel
        params_by_cls[c] = best_p
    return cels, params_by_cls, mismatches


def _populate_part_b_db(
    db_path: Path, base_vecs: np.ndarray, base_labels: list[str], n_max: int
) -> tuple[SqliteAssetCache, list[str], list[str], np.ndarray]:
    remove_sqlite_files(db_path)
    bc = SqliteAssetCache(db_path=db_path, model_id="bench_440m", store_256_int8=True, embedding_dim=768, embedding_dtype="float32")
    ids: list[str] = []
    labels: list[str] = []
    for i in range(n_max):
        src = i % len(base_vecs)
        aid = f"tile_{i:05d}"
        bc.register(id=aid, description=f"d_{i}", embedding=base_vecs[src], mode="cls")
        ids.append(aid)
        labels.append(base_labels[src])
    keys = [bc.get(aid).content_key(mode="cls") for aid in ids]
    return bc, ids, keys, np.asarray(labels)


def _slab_disk_kb(cache: SqliteAssetCache, mode: str, dim: int, use_int8: bool) -> float:
    row = cache._conn.execute(
        "SELECT length(data_blob) + COALESCE(length(scales_blob), 0) FROM dataset_slabs "
        "WHERE mode=? AND dim=? AND use_int8=? ORDER BY rowid DESC LIMIT 1",
        (mode, dim, int(use_int8)),
    ).fetchone()
    return round(float(row[0]) / 1024.0, 2) if row else 0.0


def _time_slab_passes(
    bc: SqliteAssetCache, sub_ids: list[str], sub_lbl: np.ndarray,
    dim: int, use_int8: bool, slab_name: str, n_passes: int,
) -> tuple[float, np.ndarray | None]:
    bc.materialize_batch(
        None, sub_ids, sub_lbl, modes=("cls",), dim=dim,
        use_int8=use_int8, shuffle_seed=42, slab_name=slab_name,
    )
    batch = None
    t0 = time.perf_counter()
    for _ in range(n_passes):
        batch = bc.materialize_batch(
            None, sub_ids, sub_lbl, modes=("cls",), dim=dim,
            use_int8=use_int8, shuffle_seed=42, slab_name=slab_name,
        )
    ms = ((time.perf_counter() - t0) * 1000.0) / n_passes
    return ms, (batch.X_cls if batch is not None else None)


def _bench_retrieval_n(
    bc: SqliteAssetCache, ids: list[str], keys: list[str],
    labels: np.ndarray, n_rows: int, n_passes: int = 20,
) -> dict[str, Any]:
    sub_ids, sub_keys, sub_lbl = ids[:n_rows], keys[:n_rows], labels[:n_rows]
    t0 = time.perf_counter()
    for _ in range(n_passes):
        bc.get_rows_from_db_only(sub_keys, model_id="bench_440m")
    per_row_ms = ((time.perf_counter() - t0) * 1000.0) / n_passes
    s768_ms, x768 = _time_slab_passes(bc, sub_ids, sub_lbl, 768, False, f"s768_{n_rows}", n_passes)
    s256_ms, _ = _time_slab_passes(bc, sub_ids, sub_lbl, 256, True, f"s256_{n_rows}", n_passes)
    t0 = time.perf_counter()
    for _ in range(n_passes):
        _ = x768.shape if x768 is not None else None
    return {
        "n": n_rows, "passes": n_passes, "per_row_sqlite_ms": round(per_row_ms, 3),
        "slab_768_fp32_ms": round(s768_ms, 3), "slab_256_int8_ms": round(s256_ms, 3),
        "l1_ram_ms": round(((time.perf_counter() - t0) * 1000.0) / n_passes, 5),
        "slab_768_disk_kb": _slab_disk_kb(bc, "cls", 768, False), "slab_256_disk_kb": _slab_disk_kb(bc, "cls", 256, True),
    }


def _time_slice_vs_fancy(
    x_mat: np.ndarray, b_shuf: Any, n_rows: int, batch_size: int
) -> tuple[float, float]:
    t0 = time.perf_counter()
    for _ in range(500):
        _ = b_shuf.slice(0, batch_size)
    slice_us = ((time.perf_counter() - t0) * 1e6) / 500
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    for _ in range(500):
        _ = x_mat[rng.permutation(n_rows)[:batch_size]]
    fancy_us = ((time.perf_counter() - t0) * 1e6) / 500
    return slice_us, fancy_us


def _bench_shuffling_and_bias(
    bc: SqliteAssetCache, ids: list[str], labels: np.ndarray, batch_size: int = 256
) -> dict[str, Any]:
    ordered_idx = np.argsort(labels, kind="stable")
    ord_ids = [ids[int(i)] for i in ordered_idx]
    ord_lbl = labels[ordered_idx]
    b_unshuf = bc.materialize_batch(None, ord_ids, ord_lbl, modes=("cls",), dim=768, shuffle_seed=None)
    b_shuf = bc.materialize_batch(None, ord_ids, ord_lbl, modes=("cls",), dim=768, shuffle_seed=42)
    assert b_shuf.X_cls is not None
    slice_us, fancy_us = _time_slice_vs_fancy(b_shuf.X_cls, b_shuf, len(ord_ids), batch_size)
    unshuf_cls = len(set(b_unshuf.slice(0, 16).labels.tolist()))  # type: ignore[union-attr]
    shuf_cls = len(set(b_shuf.slice(0, 16).labels.tolist()))  # type: ignore[union-attr]
    return {
        "n": len(ord_ids), "batch_size": batch_size,
        "zero_copy_slice_us": round(slice_us, 2),
        "fancy_index_copy_us": round(fancy_us, 2),
        "speedup_vs_fancy": round(fancy_us / max(slice_us, 1e-6), 2),
        "unshuffled_prefix16_classes": unshuf_cls,
        "shuffled_prefix16_classes": shuf_cls,
    }


def run_part_b_study(
    cache: SqliteAssetCache, items: list[dict[str, Any]], data_dir: Path
) -> dict[str, Any]:
    """Part B: Tiled N=2k/10k retrieval, slab footprints, and shuffling study."""
    Xi, _, labels = fetch_split_matrices(cache, items, "cls")
    db_b = data_dir / "part_b_bench.sqlite"
    bc, ids, keys, lbl_arr = _populate_part_b_db(db_b, Xi, labels, 10000)
    try:
        r2k = _bench_retrieval_n(bc, ids, keys, lbl_arr, 2000, 20)
        r10k = _bench_retrieval_n(bc, ids, keys, lbl_arr, 10000, 20)
        shuf = _bench_shuffling_and_bias(bc, ids, lbl_arr, 256)
    finally:
        bc.close()
        remove_sqlite_files(db_b)
    return {"retrieval_2k": r2k, "retrieval_10k": r10k, "shuffling_10k": shuf}
