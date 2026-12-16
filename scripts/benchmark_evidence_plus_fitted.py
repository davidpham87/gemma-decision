#!/usr/bin/env python3
"""Benchmark: Fitted Heads Combined with Evidence-Only Sub-Questions on Jigsaw 2,000.

Evaluates 7 architectures strictly on cached 768d fp32 & 256d int8 embeddings:
  1. Ev16_ZS_Only -> XGB->C99 CEL (zero-shot observable evidence baseline)
  2. LinearStack_on_Ev16 -> C99 CEL (logistic head over 16 evidence scores)
  3. Direct_FitHead_768d (single CV-tuned linear head on X768)
  4. Fit5Subtypes -> XGB->C99 CEL (5 OOF fitted subtype heads)
  5. Ev16_PseudoFit -> XGB->C99 CEL (self-distilled evidence heads, 0 target labels)
  6. Hybrid_Ev16 + Fit5Subtypes -> XGB->C99 CEL (no direct main head)
  7. Hybrid_Ev16 + Fit5Subtypes + FitMain -> XGB->C99 CEL (768d & 256d int8)

Strict hygiene: 5-fold out-of-fold (OOF) head predictions on train (1,600) so
XGBoost never overfits to in-sample linear head confidence; thresholds tuned
strictly on eval (200); final metrics strictly on locked test (200).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
for _p in (str(BASE_DIR / "scripts"), str(BASE_DIR / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_evidence_jigsaw import (
    CKPT_DIR,
    V2_EVIDENCE_SPECS,
    extract_feature_importances,
    score_splits_256_i8,
    train_and_eval_xgb_cel,
    tune_1d_operating_points,
)
from evidence_checkpoint import atomic_write_text
from gemma_decision import FittedLinearHead, ParameterizedCEL, fit_binary_head_cv
from jigsaw_cel_engine import (
    binary_metrics,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

OUT_JSON = BASE_DIR / "results" / "benchmark_evidence_plus_fitted.json"
SUBTYPE_KEYS = ("severe_toxic", "obscene", "threat", "insult", "identity_hate")
XGB_CFG = {
    "n_estimators": 15,
    "max_depth": 2,
    "learning_rate": 0.12,
    "reg_lambda": 5.0,
    "min_child_weight": 8.0,
    "subsample": 0.8,
}


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    zc = np.clip(z, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-zc))).astype(np.float32)


def score_head(X: np.ndarray, head: FittedLinearHead) -> np.ndarray:
    """Score `[N, D]` embeddings with a binary `FittedLinearHead` -> `[N]` probs."""
    w = head.weights.reshape(-1).astype(np.float32)
    b = float(head.biases.reshape(-1)[0])
    return sigmoid(X.astype(np.float32) @ w + b)


def oof_binary_head_probs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    X_te: np.ndarray,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, FittedLinearHead]:
    """Compute leak-free OOF probs on train and full-train head probs on eval/test."""
    n = len(y_tr)
    oof = np.zeros(n, dtype=np.float32)
    folds = np.arange(n) % n_folds
    for f in range(n_folds):
        tr_m, va_m = folds != f, folds == f
        h_f, _ = fit_binary_head_cv(X_tr[tr_m], y_tr[tr_m])
        oof[va_m] = score_head(X_tr[va_m], h_f)
    full_h, _ = fit_binary_head_cv(X_tr, y_tr)
    return oof, score_head(X_ev, full_h), score_head(X_te, full_h), full_h


def build_subtype_features(
    X_tr: np.ndarray,
    sub_tr: dict[str, np.ndarray],
    X_ev: np.ndarray,
    X_te: np.ndarray,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Build OOF fitted head features for all 5 Jigsaw subtypes."""
    names = [f"fit_{k}" for k in SUBTYPE_KEYS]
    tr_cols, ev_cols, te_cols = [], [], []
    for k in SUBTYPE_KEYS:
        p_tr, p_ev, p_te, _ = oof_binary_head_probs(X_tr, sub_tr[k], X_ev, X_te)
        tr_cols.append(p_tr)
        ev_cols.append(p_ev)
        te_cols.append(p_te)
    return names, {
        "train": np.column_stack(tr_cols),
        "eval": np.column_stack(ev_cols),
        "test": np.column_stack(te_cols),
    }


def build_pseudofit_evidence(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    X_ev: np.ndarray,
    X_te: np.ndarray,
    ev_names: list[str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Self-distill fitted heads per evidence sub-question using 0 target labels."""
    out_names = [f"pfit_{n}" for n in ev_names]
    tr_cols, ev_cols, te_cols = [], [], []
    for j in range(len(ev_names)):
        s = S_tr[:, j]
        hi, lo = np.quantile(s, 0.90), np.quantile(s, 0.40)
        keep = (s >= hi) | (s <= lo)
        y_pseudo = (s[keep] >= hi).astype(np.int64)
        h, _ = fit_binary_head_cv(X_tr[keep], y_pseudo)
        tr_cols.append(score_head(X_tr, h))
        ev_cols.append(score_head(X_ev, h))
        te_cols.append(score_head(X_te, h))
    return out_names, {
        "train": np.column_stack(tr_cols),
        "eval": np.column_stack(ev_cols),
        "test": np.column_stack(te_cols),
    }


def eval_1d_model(
    name: str,
    p_ev: np.ndarray,
    y_ev: np.ndarray,
    p_te: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a 1D score model across all 3 operating points (eval-tuned)."""
    ops = tune_1d_operating_points(p_ev, y_ev)
    op_res = {
        obj: {
            "t_score": t,
            "eval": binary_metrics(y_ev, (p_ev >= t).astype(np.int64)),
            "test": binary_metrics(y_te, (p_te >= t).astype(np.int64)),
        }
        for obj, t in ops.items()
    }
    return {"name": name, "operating_points": op_res}


def eval_linear_stack_cel(
    name: str,
    S_tr: np.ndarray,
    y_tr: np.ndarray,
    S_ev: np.ndarray,
    y_ev: np.ndarray,
    S_te: np.ndarray,
    y_te: np.ndarray,
    names: list[str],
) -> dict[str, Any]:
    """Fit logistic head over evidence sub-questions and compile to 1-line C99 CEL."""
    head, _ = fit_binary_head_cv(S_tr, y_tr)
    w = head.weights.reshape(-1)
    terms = [f"({float(w[i]):.8f} * {names[i]})" for i in range(len(names))]
    expr = "(" + " + ".join(terms) + ") >= op.t_score"
    cel = ParameterizedCEL(expr)
    cel.compile_c(use_openmp=False)
    ev_d = {fn: S_ev[:, i] for i, fn in enumerate(names)}
    te_d = {fn: S_te[:, i] for i, fn in enumerate(names)}
    ops = tune_1d_operating_points(S_ev @ w, y_ev)
    op_res = {}
    for obj, t in ops.items():
        cel.verify_exact(te_d, {"t_score": t})
        op_res[obj] = {
            "t_score": t,
            "eval": binary_metrics(y_ev, cel.eval_c(ev_d, {"t_score": t})),
            "test": binary_metrics(y_te, cel.eval_c(te_d, {"t_score": t})),
        }
    return {"name": name, "cel_expr": expr, "zero_diff_verified": True, "operating_points": op_res}


def dequant_256(splits: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Dequantize cached 256d int8 embeddings for train/eval/test."""
    return {
        sp: (splits[sp]["X256_i8"].astype(np.float32) * splits[sp]["sc256"][:, None]).astype(np.float32)
        for sp in ("train", "eval", "test")
    }


def concat_features(
    parts: list[tuple[list[str], dict[str, np.ndarray]]],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Horizontally concatenate multiple feature blocks for train/eval/test."""
    names = [n for ns, _ in parts for n in ns]
    feats = {
        sp: np.column_stack([blk[sp] for _, blk in parts])
        for sp in ("train", "eval", "test")
    }
    return names, feats


def run_all_models(
    splits: dict[str, dict[str, Any]],
    ev_names: list[str],
    W_v2: np.ndarray,
    ev_768: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run all 7 architectures (plus 256d int8 hybrid) on cached Jigsaw 2,000."""
    y_tr, y_ev, y_te = splits["train"]["y_toxic"], splits["eval"]["y_toxic"], splits["test"]["y_toxic"]
    X_tr, X_ev, X_te = splits["train"]["X768"], splits["eval"]["X768"], splits["test"]["X768"]
    models: list[dict[str, Any]] = []
    res_ev, _, _ = train_and_eval_xgb_cel("1_Ev16_ZS_Only->XGB_CEL", ev_768["train"], y_tr, ev_768["eval"], y_ev, ev_768["test"], y_te, ev_names, XGB_CFG)
    models.append(res_ev)
    models.append(eval_linear_stack_cel("2_LinearStack_on_Ev16->CEL", ev_768["train"], y_tr, ev_768["eval"], y_ev, ev_768["test"], y_te, ev_names))
    m_tr, m_ev, m_te, _ = oof_binary_head_probs(X_tr, y_tr, X_ev, X_te)
    models.append(eval_1d_model("3_Direct_FitHead_768d", m_ev, y_ev, m_te, y_te))
    sub_names, sub_768 = build_subtype_features(X_tr, splits["train"]["sub_labels"], X_ev, X_te)
    res_sub, _, _ = train_and_eval_xgb_cel("4_Fit5Subtypes_OOF->XGB_CEL", sub_768["train"], y_tr, sub_768["eval"], y_ev, sub_768["test"], y_te, sub_names, XGB_CFG)
    models.append(res_sub)
    pf_names, pf_768 = build_pseudofit_evidence(X_tr, ev_768["train"], X_ev, X_te, ev_names)
    res_pf, _, _ = train_and_eval_xgb_cel("5_Ev16_PseudoFit(0Label)->XGB_CEL", pf_768["train"], y_tr, pf_768["eval"], y_ev, pf_768["test"], y_te, pf_names, XGB_CFG)
    models.append(res_pf)
    h1_names, h1 = concat_features([(ev_names, ev_768), (sub_names, sub_768)])
    res_h1, bst_h1, _ = train_and_eval_xgb_cel("6_Hybrid_Ev16+Fit5Sub->XGB_CEL", h1["train"], y_tr, h1["eval"], y_ev, h1["test"], y_te, h1_names, XGB_CFG)
    models.append(res_h1)
    main_blk = {"train": m_tr[:, None], "eval": m_ev[:, None], "test": m_te[:, None]}
    h2_names, h2 = concat_features([(ev_names, ev_768), (sub_names, sub_768), (["fit_main"], main_blk)])
    res_h2, bst_h2, _ = train_and_eval_xgb_cel("7_Hybrid_Ev16+Fit5+Main->XGB_CEL", h2["train"], y_tr, h2["eval"], y_ev, h2["test"], y_te, h2_names, XGB_CFG)
    models.append(res_h2)
    X256 = dequant_256(splits)
    ev_256 = score_splits_256_i8(W_v2, splits)
    s256_n, s256 = build_subtype_features(X256["train"], splits["train"]["sub_labels"], X256["eval"], X256["test"])
    m2_tr, m2_ev, m2_te, _ = oof_binary_head_probs(X256["train"], y_tr, X256["eval"], X256["test"])
    m2_blk = {"train": m2_tr[:, None], "eval": m2_ev[:, None], "test": m2_te[:, None]}
    h3_n, h3 = concat_features([(ev_names, ev_256), (s256_n, s256), (["fit_main"], m2_blk)])
    res_h3, _, _ = train_and_eval_xgb_cel("8_Hybrid_256i8_All->XGB_CEL", h3["train"], y_tr, h3["eval"], y_ev, h3["test"], y_te, h3_n, XGB_CFG)
    models.append(res_h3)
    return models, extract_feature_importances(bst_h1, h1_names), extract_feature_importances(bst_h2, h2_names)


def print_table(models: list[dict[str, Any]]) -> None:
    """Print locked test (200) comparison across Max-F1, High-Prec, High-Rec."""
    print(f"\n{'Model':<36} | {'Max-F1 (P/R)':<20} | {'High-Prec (P/R)':<20} | {'High-Rec (P/R)':<20}")
    print("-" * 104)
    for m in models:
        op = m["operating_points"]
        cols = [
            f"{op[k]['test']['pos_f1']:.4f} ({op[k]['test']['pos_precision']:.2f}/{op[k]['test']['pos_recall']:.2f})"
            for k in ("max_f1", "high_precision", "high_recall")
        ]
        print(f"{m['name']:<36} | {cols[0]:<20} | {cols[1]:<20} | {cols[2]:<20}")


def main() -> None:
    """Load cached Jigsaw 2,000 + V2 evidence weights and run all fitted+subQ combos."""
    splits = load_jigsaw_cache()["splits"]
    w_data = np.load(CKPT_DIR / "weights_V2.npz", allow_pickle=False)
    ev_names = list(V2_EVIDENCE_SPECS.keys())
    W_v2 = np.asarray(w_data["W"], dtype=np.float32)
    ev_768 = {sp: score_zeroshot_subquestions(splits[sp]["X768"], W_v2, 0.05) for sp in ("train", "eval", "test")}
    models, imp_h1, imp_h2 = run_all_models(splits, ev_names, W_v2, ev_768)
    print_table(models)
    print("\nTop Features (6_Hybrid_Ev16+Fit5Sub, no direct main head):")
    for r in imp_h1[:8]:
        print(f"  {r['feature']:<28s} | splits={r['splits']:2d} | gain_pct={r['total_gain_pct']:5.2f}%")
    print("\nTop Features (7_Hybrid_Ev16+Fit5+Main):")
    for r in imp_h2[:8]:
        print(f"  {r['feature']:<28s} | splits={r['splits']:2d} | gain_pct={r['total_gain_pct']:5.2f}%")
    payload = {"dataset": "jigsaw_2000", "models": models, "imp_hybrid_no_main": imp_h1, "imp_hybrid_with_main": imp_h2}
    atomic_write_text(OUT_JSON, json.dumps(payload, indent=2))
    print(f"\nSaved report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
