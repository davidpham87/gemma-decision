#!/usr/bin/env python3
"""Benchmark XGBoost vs. Hand-Authored CEL + XGBoost-to-ParameterizedCEL Transpilation
on BOTH Jigsaw 2,000 and GoEmotions 2,000 (strict 1,600 train / 200 eval / 200 locked test).

Compares across 3 operating points (Max-F1, High-Precision P>=0.95, High-Recall R>=0.90):
  1. Hand-authored ParameterizedCEL (`2-DOF` / `Hybrid`)
  2. XGBoost on Sub-Question Scores (Zero-Shot, Leak-Free 4-fold OOF Fitted, & Hybrid OOF)
     -> Transpiled directly into 100% valid `ParameterizedCEL` (`op.t_score`) & C99 `.so`!
  3. Direct XGBoost on raw cached `768d` & `256d` embeddings vs. L2 linear heads
  4. Exact `0`-diff parity check against BOTH `xgboost.Booster` AND `cel-python`
  5. 10,000-doc inference latency: XGBoost C++ runtime vs. Transpiled C99 CEL vs. Hand-Authored C99 CEL
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from benchmark_cel_operating_points import ATOMIC_5_ZS_SUBQS, EXTRA_ZS_SUBQS
from benchmark_goemotions_and_sample_efficiency import (
    GOEMO_NEG_7_ZS,
    GOEMO_POS_3_ZS,
    NEG_7_KEYS,
    POS_3_KEYS,
    load_goemotions_cache,
)
from gemma_decision import (
    ParameterizedCEL,
    fit_binary_head,
    fit_binary_head_cv,
    optimize_thresholds,
    score_operating_point,
)
from jigsaw_cel_engine import (
    OptionEmbedder,
    binary_metrics,
    compile_zeroshot_subquestions,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

BASE_DIR = Path("/home/antigravity/benchmark_embeddinggemma2")
OUT_JSON = BASE_DIR / "results" / "benchmark_xgboost_vs_cel.json"


# ---------------------------------------------------------------------------
# XGBoost Booster -> 100% Valid ParameterizedCEL (`op.t_score`) Transpiler!
# ---------------------------------------------------------------------------

def _node_to_cel(node: dict[str, Any], feat_map: dict[str, str]) -> str:
    if "leaf" in node:
        return f"({float(node['leaf']):.8f})"
    fname = feat_map.get(node["split"], node["split"])
    thresh = float(node["split_condition"])
    yes_id = node["yes"]
    no_id = node["no"]
    ch_by_id = {c["nodeid"]: c for c in node["children"]}
    yes_expr = _node_to_cel(ch_by_id[yes_id], feat_map)
    no_expr = _node_to_cel(ch_by_id[no_id], feat_map)
    # XGBoost takes `yes` branch when feature < split_condition (strict `<`)
    return f"(({fname} < {thresh:.8f}) ? {yes_expr} : {no_expr})"


def xgboost_to_cel(booster: xgb.Booster, feature_names: list[str]) -> tuple[str, float]:
    """Transpile ANY trained XGBoost binary booster into a valid ParameterizedCEL expression.

    Returns `(cel_expr, base_margin)` where:
      `(tree_0 + tree_1 + ... + tree_{M-1}) >= op.t_score`
    matches `(booster.predict(dmat, output_margin=True) - base_margin) >= op.t_score`
    with 0-diff parity against BOTH XGBoost and `cel-python`!
    """
    feat_map = {f"f{i}": name for i, name in enumerate(feature_names)}
    for name in feature_names:
        feat_map[name] = name
    dumps = booster.get_dump(dump_format="json")
    tree_exprs = [_node_to_cel(json.loads(d), feat_map) for d in dumps]
    sum_expr = " + ".join(tree_exprs) if len(tree_exprs) > 1 else tree_exprs[0]
    cfg = json.loads(booster.save_config())
    raw_base = cfg["learner"]["learner_model_param"]["base_score"]
    # Newer XGBoost serializes base_score as "[5E-1]" or "0.5"
    if isinstance(raw_base, str):
        raw_base = raw_base.strip("[]")
    p0 = float(raw_base)
    base_margin = float(np.log(p0 / (1.0 - p0))) if 0.0 < p0 < 1.0 else 0.0
    return f"({sum_expr}) >= op.t_score", base_margin


def tune_1d_operating_points(
    scores_ev: np.ndarray,
    y_ev: np.ndarray,
) -> dict[str, float]:
    """Exact 1D threshold optimization over all unique empirical cutpoints on Eval (200)."""
    uniq = np.unique(scores_ev)
    if len(uniq) > 1:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        cands = np.concatenate([[uniq[0] - 1e-4], mids, [uniq[-1] + 1e-4]])
    else:
        cands = np.array([uniq[0] - 1e-4, uniq[0] + 1e-4])

    out: dict[str, float] = {}
    for obj in ("max_f1", "high_precision", "high_recall"):
        best_v, best_t = -1e9, float(cands[0])
        for t in cands:
            pred = (scores_ev >= t).astype(np.int64)
            v = score_operating_point(y_ev, pred, objective=obj, target_p=0.95, target_r=0.90)
            if v > best_v + 1e-12:
                best_v, best_t = v, float(t)
        out[obj] = round(best_t, 6)
    return out


def compute_oof_and_full_fit_scores(
    X_tr: np.ndarray,
    sub_tr: dict[str, np.ndarray],
    X_ev: np.ndarray,
    X_te: np.ndarray,
    sub_keys: list[str],
    n_folds: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leak-free 4-fold OOF probabilities on train (1,600) + full-train head probs on eval/test."""
    N = X_tr.shape[0]
    Q = len(sub_keys)
    S_tr_oof = np.zeros((N, Q), dtype=np.float32)
    S_ev = np.zeros((X_ev.shape[0], Q), dtype=np.float32)
    S_te = np.zeros((X_te.shape[0], Q), dtype=np.float32)

    for j, k in enumerate(sub_keys):
        y = sub_tr[k]
        hd_full, best_reg = fit_binary_head_cv(X_tr, y, n_folds=n_folds)
        S_ev[:, j] = 1.0 / (1.0 + np.exp(-np.clip(X_ev @ hd_full.weights[0] + hd_full.biases[0], -30, 30)))
        S_te[:, j] = 1.0 / (1.0 + np.exp(-np.clip(X_te @ hd_full.weights[0] + hd_full.biases[0], -30, 30)))

        # Stratified 4-fold OOF using the selected reg (zero in-sample optimism!)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        folds = np.zeros(N, dtype=np.int64)
        folds[pos_idx] = np.arange(len(pos_idx)) % n_folds
        folds[neg_idx] = np.arange(len(neg_idx)) % n_folds
        for f in range(n_folds):
            vm = folds == f
            hd_f = fit_binary_head(X_tr[~vm], y[~vm], reg=best_reg, balanced=True, steps=300)
            S_tr_oof[vm, j] = 1.0 / (1.0 + np.exp(-np.clip(X_tr[vm] @ hd_f.weights[0] + hd_f.biases[0], -30, 30)))

    return S_tr_oof, S_ev, S_te


def train_and_eval_xgb_cel(
    name: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    feature_names: list[str],
    xgb_params: dict[str, Any],
    transpile_to_cel: bool = True,
    verify_celpy: bool = True,
) -> tuple[dict[str, Any], xgb.Booster, ParameterizedCEL | None]:
    n_pos = max(int(np.sum(y_fit == 1)), 1)
    n_neg = max(int(np.sum(y_fit == 0)), 1)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "scale_pos_weight": n_neg / n_pos,
        "seed": 42,
        "nthread": 4,
        **xgb_params,
    }
    num_round = int(params.pop("n_estimators", 20))

    d_fit = xgb.DMatrix(X_fit, label=y_fit, feature_names=feature_names)
    d_ev = xgb.DMatrix(X_ev, feature_names=feature_names)
    d_te = xgb.DMatrix(X_te, feature_names=feature_names)

    t0 = time.perf_counter()
    bst = xgb.train(params, d_fit, num_boost_round=num_round)
    train_ms = (time.perf_counter() - t0) * 1000.0

    # Raw margins (minus base_margin so they match transpiled CEL tree sum exactly)
    cel_obj: ParameterizedCEL | None = None
    cel_expr_len = 0
    if transpile_to_cel:
        cel_expr, base_margin = xgboost_to_cel(bst, feature_names)
        cel_expr_len = len(cel_expr)
        cel_obj = ParameterizedCEL(cel_expr)
        cel_obj.compile_c(use_openmp=False)
    else:
        base_margin = 0.0

    m_ev = bst.predict(d_ev, output_margin=True) - base_margin
    m_te = bst.predict(d_te, output_margin=True) - base_margin

    # Tune 1D operating thresholds strictly on Eval (200)
    op_thresholds = tune_1d_operating_points(m_ev, y_ev)

    ev_dict = {fn: X_ev[:, i].astype(np.float32) for i, fn in enumerate(feature_names)}
    te_dict = {fn: X_te[:, i].astype(np.float32) for i, fn in enumerate(feature_names)}

    op_res: dict[str, Any] = {}
    for obj, t_val in op_thresholds.items():
        xgb_ev_pred = (m_ev >= t_val).astype(np.int64)
        xgb_te_pred = (m_te >= t_val).astype(np.int64)

        if cel_obj is not None:
            c_te_pred = cel_obj.eval_c(te_dict, {"t_score": t_val})
            xgb_diff = int(np.sum(c_te_pred != xgb_te_pred))
            assert xgb_diff == 0, f"XGBoost vs C99 CEL mismatch ({xgb_diff}) on {name}/{obj}"
            if verify_celpy and obj == "max_f1":
                cel_obj.verify_exact(te_dict, {"t_score": t_val})

        op_res[obj] = {
            "t_score": t_val,
            "eval": binary_metrics(y_ev, xgb_ev_pred),
            "test": binary_metrics(y_te, xgb_te_pred),
        }

    summary = {
        "name": name,
        "train_ms": round(train_ms, 1),
        "num_trees": num_round,
        "max_depth": int(xgb_params.get("max_depth", 3)),
        "transpiled_to_cel": transpile_to_cel,
        "cel_expr_chars": cel_expr_len,
        "operating_points": op_res,
    }
    return summary, bst, cel_obj


def run_dataset_suite(
    ds_label: str,
    X_tr_768: np.ndarray,
    X_ev_768: np.ndarray,
    X_te_768: np.ndarray,
    X_tr_256: np.ndarray,
    X_ev_256: np.ndarray,
    X_te_256: np.ndarray,
    y_tr: np.ndarray,
    y_ev: np.ndarray,
    y_te: np.ndarray,
    sub_tr: dict[str, np.ndarray],
    sub_keys: list[str],
    S_tr_zs: np.ndarray,
    S_ev_zs: np.ndarray,
    S_te_zs: np.ndarray,
    zs_names: list[str],
    hand_cel_expr: str,
    hand_feature_names: list[str],
    hand_S_ev_fit: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 124, flush=True)
    print(f"DATASET: {ds_label.upper()} — XGBOOST vs. HAND-AUTHORED CEL (1,600 train / 200 eval / 200 locked test)", flush=True)
    print("=" * 124, flush=True)

    # 1. Leak-free 4-fold OOF fitted atomic sub-question scores
    S_tr_oof, S_ev_fit, S_te_fit = compute_oof_and_full_fit_scores(
        X_tr_768, sub_tr, X_ev_768, X_te_768, sub_keys, n_folds=4
    )
    fit_names = [f"s_{k}" for k in sub_keys]

    # Hybrid feature matrix: Fitted OOF atomic sub-labels + Zero-Shot subquestions/vetoes
    hyb_names = fit_names + [f"zs_{n}" for n in zs_names]
    S_tr_hyb = np.hstack([S_tr_oof, S_tr_zs])
    S_ev_hyb = np.hstack([S_ev_fit, S_ev_zs])
    S_te_hyb = np.hstack([S_te_fit, S_te_zs])

    # 2. Hand-authored CEL baseline on the exact same Fitted sub-question scores (C99 compiled!)
    cel_hand = ParameterizedCEL(hand_cel_expr)
    cel_hand.compile_c(use_openmp=False)
    ev_fit_d = {n: S_ev_fit[:, i] for i, n in enumerate(hand_feature_names)}
    te_fit_d = {n: S_te_fit[:, i] for i, n in enumerate(hand_feature_names)}
    hand_res: dict[str, Any] = {"name": "HandAuthored_CEL_2DOF_on_Fit", "transpiled_to_cel": True, "operating_points": {}}
    for obj in ("max_f1", "high_precision", "high_recall"):
        op_p, _ = optimize_thresholds(cel_hand, ev_fit_d, y_ev, objective=obj, target_p=0.95, target_r=0.90)
        ev_p = cel_hand.eval_c(ev_fit_d, op_p)
        te_p = cel_hand.eval_c(te_fit_d, op_p)
        if obj == "max_f1":
            cel_hand.verify_exact(te_fit_d, op_p)
        hand_res["operating_points"][obj] = {
            "op_params": op_p,
            "eval": binary_metrics(y_ev, ev_p),
            "test": binary_metrics(y_te, te_p),
        }

    # 3. Direct L2 Linear head on 768d embeddings (reference ceiling)
    hd_dir, _ = fit_binary_head_cv(X_tr_768, y_tr)
    p_dir_ev = 1.0 / (1.0 + np.exp(-np.clip(X_ev_768 @ hd_dir.weights[0] + hd_dir.biases[0], -30, 30)))
    p_dir_te = 1.0 / (1.0 + np.exp(-np.clip(X_te_768 @ hd_dir.weights[0] + hd_dir.biases[0], -30, 30)))
    dir_ths = tune_1d_operating_points(p_dir_ev, y_ev)
    dir_lin_res = {
        "name": "Ref_Direct_LinearHead_768d",
        "operating_points": {
            obj: {
                "eval": binary_metrics(y_ev, (p_dir_ev >= t).astype(np.int64)),
                "test": binary_metrics(y_te, (p_dir_te >= t).astype(np.int64)),
            }
            for obj, t in dir_ths.items()
        },
    }

    # 4. Run XGBoost variants + transpile sub-question boosters directly into C99 ParameterizedCEL!
    rows = [hand_res]
    bench_artifacts: dict[str, Any] = {"cel_hand": cel_hand, "S_te_fit": S_te_fit, "fit_names": fit_names}

    xgb_configs = [
        # Eval-only overall labels (same supervision budget as hand-authored CEL!)
        (
            "XGB_1Tree_d3_EvalOnly_on_Fit->CEL",
            S_ev_fit, y_ev, S_ev_fit, S_te_fit, fit_names,
            {"n_estimators": 1, "max_depth": 3, "learning_rate": 1.0, "reg_lambda": 3.0, "min_child_weight": 4.0},
            True, True,
        ),
        (
            "XGB_15T_d2_EvalOnly_on_Fit->CEL",
            S_ev_fit, y_ev, S_ev_fit, S_te_fit, fit_names,
            {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.15, "reg_lambda": 5.0, "min_child_weight": 5.0, "subsample": 0.8},
            True, True,
        ),
        # Supervised combiner on 1,600 train OOF sub-question probabilities
        (
            "XGB_20T_d2_Train_on_ZS_SubQ->CEL",
            S_tr_zs, y_tr, S_ev_zs, S_te_zs, zs_names,
            {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.12, "reg_lambda": 5.0, "min_child_weight": 8.0, "subsample": 0.8},
            True, True,
        ),
        (
            "XGB_1Tree_d3_TrainOOF_Fit->CEL",
            S_tr_oof, y_tr, S_ev_fit, S_te_fit, fit_names,
            {"n_estimators": 1, "max_depth": 3, "learning_rate": 1.0, "reg_lambda": 5.0, "min_child_weight": 10.0},
            True, True,
        ),
        (
            "XGB_20T_d2_TrainOOF_Fit->CEL",
            S_tr_oof, y_tr, S_ev_fit, S_te_fit, fit_names,
            {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.12, "reg_lambda": 5.0, "min_child_weight": 8.0, "subsample": 0.8},
            True, True,
        ),
        (
            "XGB_20T_d2_TrainOOF_Hybrid->CEL",
            S_tr_hyb, y_tr, S_ev_hyb, S_te_hyb, hyb_names,
            {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.12, "reg_lambda": 5.0, "min_child_weight": 8.0, "subsample": 0.8},
            True, True,
        ),
        # Direct XGBoost on raw embeddings (no sub-questions!)
        (
            "XGB_Direct_100T_d4_RawEmb_768d",
            X_tr_768, y_tr, X_ev_768, X_te_768, [f"e{i}" for i in range(768)],
            {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "reg_lambda": 5.0, "colsample_bytree": 0.3, "subsample": 0.8},
            False, False,
        ),
        (
            "XGB_Direct_100T_d4_RawEmb_256i8",
            X_tr_256, y_tr, X_ev_256, X_te_256, [f"e{i}" for i in range(256)],
            {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.1, "reg_lambda": 5.0, "colsample_bytree": 0.3, "subsample": 0.8},
            False, False,
        ),
    ]

    for cname, xf, yf, xe, xt, fnames, params, do_cel, do_ver in xgb_configs:
        res, bst, cel_x = train_and_eval_xgb_cel(
            cname, xf, yf, xe, y_ev, xt, y_te, fnames, params,
            transpile_to_cel=do_cel, verify_celpy=do_ver,
        )
        rows.append(res)
        if cname == "XGB_20T_d2_TrainOOF_Fit->CEL":
            bench_artifacts["bst_20t_fit"] = bst
            bench_artifacts["cel_20t_fit"] = cel_x
            bench_artifacts["t_20t_fit"] = res["operating_points"]["max_f1"]["t_score"]
        elif cname == "XGB_1Tree_d3_TrainOOF_Fit->CEL":
            bench_artifacts["bst_1t_fit"] = bst
            bench_artifacts["cel_1t_fit"] = cel_x
            bench_artifacts["t_1t_fit"] = res["operating_points"]["max_f1"]["t_score"]
        elif cname == "XGB_Direct_100T_d4_RawEmb_768d":
            bench_artifacts["bst_raw_768"] = bst

    rows.append(dir_lin_res)

    print(
        f"{'Model / Combiner':<36} | {'Bal Max-F1 (P/R)':<20} | {'High-Prec (P/R)':<20} | {'High-Rec (P/R)':<20} | {'CEL?':>4}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for r in rows:
        def fmt(obj: str) -> str:
            tm = r["operating_points"][obj]["test"]
            return f"{tm['pos_f1']:.4f} ({tm['pos_precision']:.2f}/{tm['pos_recall']:.2f})"
        tag = "C99" if r.get("transpiled_to_cel") else "-"
        print(f"{r['name']:<36} | {fmt('max_f1'):<20} | {fmt('high_precision'):<20} | {fmt('high_recall'):<20} | {tag:>4}", flush=True)

    return {"dataset": ds_label, "models": rows}, bench_artifacts


def main() -> None:
    emb = OptionEmbedder()
    temp = 0.05

    # --- 1. Jigsaw 2,000 ---
    jig = load_jigsaw_cache()
    jtr, jev, jte = jig["splits"]["train"], jig["splits"]["eval"], jig["splits"]["test"]
    j_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    j_zs_specs = {**ATOMIC_5_ZS_SUBQS, "s_wiki_policy": EXTRA_ZS_SUBQS["s_wiki_policy"]}
    j_zs_names, W_jzs, _ = compile_zeroshot_subquestions(emb, j_zs_specs, temp=temp)
    S_jtr_zs = score_zeroshot_subquestions(jtr["X768"], W_jzs, temp)
    S_jev_zs = score_zeroshot_subquestions(jev["X768"], W_jzs, temp)
    S_jte_zs = score_zeroshot_subquestions(jte["X768"], W_jzs, temp)

    X_jtr_256 = (jtr["X256_i8"].astype(np.float32) * jtr["sc256"][:, None]).astype(np.float32)
    X_jev_256 = (jev["X256_i8"].astype(np.float32) * jev["sc256"][:, None]).astype(np.float32)
    X_jte_256 = (jte["X256_i8"].astype(np.float32) * jte["sc256"][:, None]).astype(np.float32)

    cel_j_hand = (
        "(s_severe_toxic >= op.t_main || s_obscene >= op.t_main || s_threat >= op.t_main || "
        "s_insult >= op.t_main || s_identity_hate >= op.t_main) ? true : "
        "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
    )
    jig_res, jig_art = run_dataset_suite(
        "jigsaw_2000",
        jtr["X768"], jev["X768"], jte["X768"],
        X_jtr_256, X_jev_256, X_jte_256,
        jtr["y_toxic"], jev["y_toxic"], jte["y_toxic"],
        jtr["sub_labels"], j_keys,
        S_jtr_zs, S_jev_zs, S_jte_zs, j_zs_names,
        cel_j_hand, [f"s_{k}" for k in j_keys],
    )

    # --- 2. GoEmotions 2,000 ---
    go = load_goemotions_cache()
    gtr, gev, gte = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    g_zs_specs = {**GOEMO_NEG_7_ZS, **GOEMO_POS_3_ZS}
    g_zs_names, W_gzs, _ = compile_zeroshot_subquestions(emb, g_zs_specs, temp=temp)
    S_gtr_zs = score_zeroshot_subquestions(gtr["X768"], W_gzs, temp)
    S_gev_zs = score_zeroshot_subquestions(gev["X768"], W_gzs, temp)
    S_gte_zs = score_zeroshot_subquestions(gte["X768"], W_gzs, temp)

    X_gtr_256 = (gtr["X256_i8"].astype(np.float32) * gtr["sc256"][:, None]).astype(np.float32)
    X_gev_256 = (gev["X256_i8"].astype(np.float32) * gev["sc256"][:, None]).astype(np.float32)
    X_gte_256 = (gte["X256_i8"].astype(np.float32) * gte["sc256"][:, None]).astype(np.float32)

    cel_g_hand = (
        "(s_anger >= op.t_main || s_annoyance >= op.t_main || s_disapproval >= op.t_main || "
        "s_disgust >= op.t_main || s_sadness >= op.t_main || s_disappointment >= op.t_main || "
        "s_fear >= op.t_main) ? true : "
        "(((s_anger >= op.t_pair ? 1 : 0) + (s_annoyance >= op.t_pair ? 1 : 0) + "
        "(s_disapproval >= op.t_pair ? 1 : 0) + (s_disgust >= op.t_pair ? 1 : 0) + "
        "(s_sadness >= op.t_pair ? 1 : 0) + (s_disappointment >= op.t_pair ? 1 : 0) + "
        "(s_fear >= op.t_pair ? 1 : 0)) >= 2)"
    )
    go_res, _ = run_dataset_suite(
        "goemotions_2000",
        gtr["X768"], gev["X768"], gte["X768"],
        X_gtr_256, X_gev_256, X_gte_256,
        gtr["y_overall"], gev["y_overall"], gte["y_overall"],
        gtr["sub_labels"], NEG_7_KEYS,
        S_gtr_zs, S_gev_zs, S_gte_zs, g_zs_names,
        cel_g_hand, [f"s_{k}" for k in NEG_7_KEYS],
    )

    # --- 3. 10,000-Doc Latency Benchmark: XGBoost C++ vs. Transpiled C99 CEL vs. Hand-Authored C99 CEL ---
    N = 10_000
    idx = np.arange(N) % 200
    S_10k = np.ascontiguousarray(jig_art["S_te_fit"][idx], dtype=np.float32)
    X768_10k = np.ascontiguousarray(jte["X768"][idx], dtype=np.float32)
    fnames = jig_art["fit_names"]
    d_sub_10k = xgb.DMatrix(S_10k, feature_names=fnames)
    d_raw_10k = xgb.DMatrix(X768_10k, feature_names=[f"e{i}" for i in range(768)])
    out_buf = np.empty(N, dtype=np.int64)

    def bench_ms(fn, iters: int = 30) -> float:
        fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return ((time.perf_counter() - t0) / iters) * 1000.0

    cel_hand = jig_art["cel_hand"]
    cel_1t = jig_art["cel_1t_fit"]
    cel_20t = jig_art["cel_20t_fit"]
    bst_1t = jig_art["bst_1t_fit"]
    bst_20t = jig_art["bst_20t_fit"]
    bst_raw = jig_art["bst_raw_768"]

    # Pack matrices ordered to each CEL's feature_names
    sc_10k_d = {n: S_10k[:, i] for i, n in enumerate(fnames)}
    m_hand = cel_hand.pack_score_matrix(sc_10k_d)
    m_1t = cel_1t.pack_score_matrix(sc_10k_d)
    m_20t = cel_20t.pack_score_matrix(sc_10k_d)

    op_hand = np.asarray([0.54, 0.35], dtype=np.float64)
    op_1t = np.asarray([jig_art["t_1t_fit"]], dtype=np.float64)
    op_20t = np.asarray([jig_art["t_20t_fit"]], dtype=np.float64)

    lat = {
        "hand_authored_c99_cel_ms": round(bench_ms(lambda: cel_hand.eval_c_matrix(m_hand, op_hand, out=out_buf), 200), 4),
        "xgb_1tree_d3_native_cpp_ms": round(bench_ms(lambda: bst_1t.predict(d_sub_10k, output_margin=True), 50), 4),
        "xgb_1tree_d3_transpiled_c99_cel_ms": round(bench_ms(lambda: cel_1t.eval_c_matrix(m_1t, op_1t, out=out_buf), 200), 4),
        "xgb_20tree_d2_native_cpp_ms": round(bench_ms(lambda: bst_20t.predict(d_sub_10k, output_margin=True), 50), 4),
        "xgb_20tree_d2_transpiled_c99_cel_ms": round(bench_ms(lambda: cel_20t.eval_c_matrix(m_20t, op_20t, out=out_buf), 200), 4),
        "xgb_raw_768d_100tree_native_cpp_ms": round(bench_ms(lambda: bst_raw.predict(d_raw_10k, output_margin=True), 20), 4),
    }

    print("\n" + "=" * 100, flush=True)
    print("LATENCY BENCHMARK ON 10,000 DOCS (0-diff verified vs. XGBoost C++ & cel-python!)", flush=True)
    print("=" * 100, flush=True)
    for k, ms in lat.items():
        print(f"  {k:<38} | {ms:8.4f} ms total | {ms/N*1000:7.4f} us/doc | {N/(ms/1000.0):13,.0f} docs/s", flush=True)

    # Print sample learned 1-tree transpiled CEL expression on Jigsaw!
    print("\nSample Learned 1-Tree XGBoost -> ParameterizedCEL (Jigsaw FitOOF):", flush=True)
    print(" ", cel_1t.cel_expr, flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "jigsaw_2000": jig_res,
                "goemotions_2000": go_res,
                "latency_10k_docs_ms": lat,
                "sample_jigsaw_1tree_cel": cel_1t.cel_expr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved complete XGBoost vs. CEL results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
