#!/usr/bin/env python3
"""Benchmark XGBoost Trained DIRECTLY on Cached EmbeddingGemma 2 Embeddings
(NO schema / NO sub-questions in between!) on Jigsaw 2,000 & GoEmotions 2,000.

Evaluates strictly on `train (1,600)` -> tuned on `eval (200)` -> reported on locked `test (200)`:
  - Embedding MRL dimensions / formats: `768d fp32`, `256d int8` (dequantized), `128d fp32`, `64d fp32`
  - XGBoost boosters & depths (with early stopping on eval logloss):
      * `gbtree` shallow (`max_depth=2`, `lr=0.05`, `colsample=0.2`, `reg_lambda=10`)
      * `gbtree` medium  (`max_depth=3`, `lr=0.05`, `colsample=0.25`, `reg_lambda=5`)
      * `gbtree` default (`max_depth=4`, `lr=0.05`, `colsample=0.3`, `reg_lambda=5`)
      * `gbtree` deep    (`max_depth=6`, `lr=0.05`, `colsample=0.3`, `reg_lambda=5`)
      * `gblinear`       (XGBoost's L2 linear booster on the exact same cached vectors)
  - Baseline comparison: `gemma_decision` L2 Linear Head (`CompiledSchema` OpenBLAS SGEMM)
    directly on the exact same cached embeddings.

Reports: ROC-AUC, PR-AUC, Locked Test F1 (P/R) across 3 operating points
(`Max-F1`, `High-Precision P>=0.95`, `High-Recall R>=0.90`), train ms, serialized model KB,
and 10,000-doc inference latency!
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from benchmark_cel_operating_points import roc_auc_and_ap
from benchmark_goemotions_and_sample_efficiency import load_goemotions_cache
from benchmark_xgboost_vs_cel import tune_1d_operating_points
from gemma_decision import compress_mrl, fit_binary_head_cv
from jigsaw_cel_engine import binary_metrics, load_jigsaw_cache

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
OUT_JSON = BASE_DIR / "results" / "benchmark_xgboost_direct_embeddings.json"


def eval_direct_xgb(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    xgb_params: dict[str, Any],
    max_rounds: int = 400,
    early_stopping: int = 30,
) -> tuple[dict[str, Any], xgb.Booster]:
    n_pos = max(int(np.sum(y_tr == 1)), 1)
    n_neg = max(int(np.sum(y_tr == 0)), 1)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": n_neg / n_pos,
        "seed": 42,
        "nthread": 4,
        **xgb_params,
    }
    d_tr = xgb.DMatrix(X_tr, label=y_tr)
    d_ev = xgb.DMatrix(X_ev, label=y_ev)
    d_te = xgb.DMatrix(X_te)

    t0 = time.perf_counter()
    bst = xgb.train(
        params,
        d_tr,
        num_boost_round=max_rounds,
        evals=[(d_ev, "eval")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )
    train_ms = (time.perf_counter() - t0) * 1000.0
    best_it = int(getattr(bst, "best_iteration", max_rounds - 1)) + 1

    # Use best_iteration for gbtree; gblinear ignores iteration_range cleanly if not passed
    if params.get("booster") == "gblinear":
        p_ev = bst.predict(d_ev)
        p_te = bst.predict(d_te)
    else:
        p_ev = bst.predict(d_ev, iteration_range=(0, best_it))
        p_te = bst.predict(d_te, iteration_range=(0, best_it))

    auc, ap = roc_auc_and_ap(y_te, p_te)
    ths = tune_1d_operating_points(p_ev, y_ev)
    ops = {
        obj: {
            "threshold": t,
            "eval": binary_metrics(y_ev, (p_ev >= t).astype(np.int64)),
            "test": binary_metrics(y_te, (p_te >= t).astype(np.int64)),
        }
        for obj, t in ths.items()
    }

    # Measure serialized model size (UBJSON) and 10,000-doc inference latency
    with tempfile.TemporaryDirectory() as tmp:
        mp = Path(tmp) / "m.ubj"
        bst.save_model(mp)
        size_kb = mp.stat().st_size / 1024.0

    idx10k = np.arange(10_000) % X_te.shape[0]
    X10k = np.ascontiguousarray(X_te[idx10k], dtype=np.float32)
    d10k = xgb.DMatrix(X10k)
    if params.get("booster") == "gblinear":
        _ = bst.predict(d10k)
        t0 = time.perf_counter()
        for _ in range(15):
            _ = bst.predict(d10k)
        inf_10k_ms = ((time.perf_counter() - t0) / 15.0) * 1000.0
    else:
        _ = bst.predict(d10k, iteration_range=(0, best_it))
        t0 = time.perf_counter()
        for _ in range(15):
            _ = bst.predict(d10k, iteration_range=(0, best_it))
        inf_10k_ms = ((time.perf_counter() - t0) / 15.0) * 1000.0

    return {
        "name": name,
        "dim": int(X_tr.shape[1]),
        "best_trees": best_it,
        "train_ms": round(train_ms, 1),
        "model_kb": round(size_kb, 1),
        "infer_10k_ms": round(inf_10k_ms, 2),
        "test_roc_auc": auc,
        "test_pr_auc": ap,
        "operating_points": ops,
    }, bst


def eval_direct_linear(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    hd, reg = fit_binary_head_cv(X_tr, y_tr, n_folds=4)
    train_ms = (time.perf_counter() - t0) * 1000.0

    w = hd.weights[0]
    b = float(hd.biases[0])
    p_ev = 1.0 / (1.0 + np.exp(-np.clip(X_ev @ w + b, -30, 30)))
    p_te = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w + b, -30, 30)))
    auc, ap = roc_auc_and_ap(y_te, p_te)
    ths = tune_1d_operating_points(p_ev, y_ev)
    ops = {
        obj: {
            "threshold": t,
            "eval": binary_metrics(y_ev, (p_ev >= t).astype(np.int64)),
            "test": binary_metrics(y_te, (p_te >= t).astype(np.int64)),
        }
        for obj, t in ths.items()
    }

    idx10k = np.arange(10_000) % X_te.shape[0]
    X10k = np.ascontiguousarray(X_te[idx10k], dtype=np.float32)
    _ = X10k @ w + b
    t0 = time.perf_counter()
    for _ in range(50):
        _ = 1.0 / (1.0 + np.exp(-np.clip(X10k @ w + b, -30, 30)))
    inf_10k_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

    return {
        "name": name,
        "dim": int(X_tr.shape[1]),
        "best_trees": 1,
        "chosen_reg": reg,
        "train_ms": round(train_ms, 1),
        "model_kb": round((w.nbytes + 4) / 1024.0, 2),
        "infer_10k_ms": round(inf_10k_ms, 2),
        "test_roc_auc": auc,
        "test_pr_auc": ap,
        "operating_points": ops,
    }


def run_for_dataset(
    ds_name: str,
    X_tr_768: np.ndarray,
    X_ev_768: np.ndarray,
    X_te_768: np.ndarray,
    X_tr_256i8: np.ndarray,
    X_ev_256i8: np.ndarray,
    X_te_256i8: np.ndarray,
    y_tr: np.ndarray,
    y_ev: np.ndarray,
    y_te: np.ndarray,
) -> list[dict[str, Any]]:
    X_tr_128, _ = compress_mrl(X_tr_768, 128, False)
    X_ev_128, _ = compress_mrl(X_ev_768, 128, False)
    X_te_128, _ = compress_mrl(X_te_768, 128, False)

    X_tr_64, _ = compress_mrl(X_tr_768, 64, False)
    X_ev_64, _ = compress_mrl(X_ev_768, 64, False)
    X_te_64, _ = compress_mrl(X_te_768, 64, False)

    configs = [
        # Direct XGBoost gbtree across depths & MRL dims
        ("XGB_gbtree_d2_768d", X_tr_768, X_ev_768, X_te_768, {"booster": "gbtree", "tree_method": "hist", "max_depth": 2, "learning_rate": 0.05, "colsample_bytree": 0.2, "subsample": 0.8, "reg_lambda": 10.0, "min_child_weight": 5.0}),
        ("XGB_gbtree_d3_768d", X_tr_768, X_ev_768, X_te_768, {"booster": "gbtree", "tree_method": "hist", "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.25, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 5.0}),
        ("XGB_gbtree_d4_768d", X_tr_768, X_ev_768, X_te_768, {"booster": "gbtree", "tree_method": "hist", "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.3, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 4.0}),
        ("XGB_gbtree_d6_768d", X_tr_768, X_ev_768, X_te_768, {"booster": "gbtree", "tree_method": "hist", "max_depth": 6, "learning_rate": 0.05, "colsample_bytree": 0.3, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 4.0}),
        # MRL compressed cached embeddings -> direct XGBoost gbtree
        ("XGB_gbtree_d3_256i8", X_tr_256i8, X_ev_256i8, X_te_256i8, {"booster": "gbtree", "tree_method": "hist", "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.3, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 5.0}),
        ("XGB_gbtree_d4_256i8", X_tr_256i8, X_ev_256i8, X_te_256i8, {"booster": "gbtree", "tree_method": "hist", "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.3, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 4.0}),
        ("XGB_gbtree_d3_128d", X_tr_128, X_ev_128, X_te_128, {"booster": "gbtree", "tree_method": "hist", "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.4, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 5.0}),
        ("XGB_gbtree_d3_64d", X_tr_64, X_ev_64, X_te_64, {"booster": "gbtree", "tree_method": "hist", "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.5, "subsample": 0.8, "reg_lambda": 5.0, "min_child_weight": 5.0}),
        # XGBoost gblinear directly on cached embeddings
        ("XGB_gblinear_768d", X_tr_768, X_ev_768, X_te_768, {"booster": "gblinear", "learning_rate": 0.1, "reg_lambda": 0.05, "reg_alpha": 0.0}),
        ("XGB_gblinear_256i8", X_tr_256i8, X_ev_256i8, X_te_256i8, {"booster": "gblinear", "learning_rate": 0.1, "reg_lambda": 0.05, "reg_alpha": 0.0}),
    ]

    rows: list[dict[str, Any]] = []
    for name, xtr, xev, xte, params in configs:
        r, _ = eval_direct_xgb(name, xtr, y_tr, xev, y_ev, xte, y_te, params)
        rows.append(r)

    # Direct L2 Linear Head baselines on exact same cached embeddings
    rows.append(eval_direct_linear("LinearHead_CV_768d", X_tr_768, y_tr, X_ev_768, y_ev, X_te_768, y_te))
    rows.append(eval_direct_linear("LinearHead_CV_256i8", X_tr_256i8, y_tr, X_ev_256i8, y_ev, X_te_256i8, y_te))

    print("\n" + "=" * 136, flush=True)
    print(f"DIRECT FROM CACHED EMBEDDINGS (NO SCHEMA): {ds_name.upper()} (1,600 train / 200 eval / 200 locked test)", flush=True)
    print("=" * 136, flush=True)
    print(
        f"{'Model':<22} {'It':>4} | {'AUC / AP':>13} | {'Max-F1 (P/R)':<18} | {'High-P (P/R)':<18} | "
        f"{'High-R (P/R)':<18} | {'Size KB':>7} | {'10k ms':>7}",
        flush=True,
    )
    print("-" * 136, flush=True)
    for r in rows:
        def fop(obj: str) -> str:
            t = r["operating_points"][obj]["test"]
            return f"{t['pos_f1']:.4f} ({t['pos_precision']:.2f}/{t['pos_recall']:.2f})"
        print(
            f"{r['name']:<22} {r['best_trees']:>4} | {r['test_roc_auc']:.3f} / {r['test_pr_auc']:.3f} | "
            f"{fop('max_f1'):<18} | {fop('high_precision'):<18} | {fop('high_recall'):<18} | "
            f"{r['model_kb']:7.1f} | {r['infer_10k_ms']:7.2f}",
            flush=True,
        )
    return rows


def main() -> None:
    jig = load_jigsaw_cache()
    jtr, jev, jte = jig["splits"]["train"], jig["splits"]["eval"], jig["splits"]["test"]
    j_rows = run_for_dataset(
        "jigsaw_2000",
        jtr["X768"], jev["X768"], jte["X768"],
        (jtr["X256_i8"].astype(np.float32) * jtr["sc256"][:, None]).astype(np.float32),
        (jev["X256_i8"].astype(np.float32) * jev["sc256"][:, None]).astype(np.float32),
        (jte["X256_i8"].astype(np.float32) * jte["sc256"][:, None]).astype(np.float32),
        jtr["y_toxic"], jev["y_toxic"], jte["y_toxic"],
    )

    go = load_goemotions_cache()
    gtr, gev, gte = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    g_rows = run_for_dataset(
        "goemotions_2000",
        gtr["X768"], gev["X768"], gte["X768"],
        (gtr["X256_i8"].astype(np.float32) * gtr["sc256"][:, None]).astype(np.float32),
        (gev["X256_i8"].astype(np.float32) * gev["sc256"][:, None]).astype(np.float32),
        (gte["X256_i8"].astype(np.float32) * gte["sc256"][:, None]).astype(np.float32),
        gtr["y_overall"], gev["y_overall"], gte["y_overall"],
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"jigsaw_2000": j_rows, "goemotions_2000": g_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved direct-embedding XGBoost benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
