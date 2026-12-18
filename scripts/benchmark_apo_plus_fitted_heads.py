"""Benchmark adding fitted heads on top of final positive-terms APO prompts.

Evaluates 4 leak-free stages (all fitted heads use 5-fold OOF on train when
feeding into Stage-2 combiners; val tunes C & thresholds; test is locked):
  1. APO_Prompts_Only            (final positive-terms bank + train medoids)
  2. Fitted_Direct_Head          (L2 linear head(s) on 256d embeddings)
  3. Fitted_Atomic_Sublabel_Heads (GoEmotions 11 atomic + sibling contrast heads)
  4. Hybrid_APO_Plus_Fitted      (APO prompts + OOF fitted heads -> LR & C99 XGB)

Covers GoEmotions `neg7` & `anger` (54,263 rows) and MMSD2.0 `vt=280` (24,635 rows).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import ParameterizedCEL, xgboost_to_cel
from scripts.benchmark_goemotions_positive_apo import (
    _bench_c99_mat_speed,
    _eval_lr_subset,
    _fit_tuned_logreg,
    _fit_unweighted_xgb_c99,
    build_goemo_feature_matrix,
    load_goemo_data,
)
from scripts.benchmark_mmsd2_positive_apo import (
    build_positive_feature_specs,
    fit_train_image_medoids,
    load_full_and_prompts,
    score_positive_features,
)
from scripts._mm_tree_eval import tune_1d_operating_points
from scripts._mmsd2_tree_cel import binary_metrics, scores_matrix_to_dict

OUT_JSON = ROOT / "results" / "benchmark_apo_plus_fitted_heads.json"
MMSD2_VT280_NPZ = ROOT / "data" / "mmsd2_full_vt280_256d_int8" / "embeddings_full_vt280_256d_int8.npz"

GOEMO_SUBLABEL_COLS: tuple[tuple[str, int], ...] = (
    ("fit_anger", 2), ("fit_annoyance", 3), ("fit_disappointment", 9),
    ("fit_disapproval", 10), ("fit_disgust", 11), ("fit_fear", 14),
    ("fit_sadness", 25), ("fit_admiration", 0), ("fit_gratitude", 15),
    ("fit_joy", 17), ("fit_neutral", 27),
)
GOEMO_ANGER_SIBLINGS: tuple[tuple[str, int], ...] = (
    ("fit_ang_vs_annoyance", 3),
    ("fit_ang_vs_disapproval", 10),
    ("fit_ang_vs_disgust", 11),
)


def _oof_binary_head(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    c_val: float = 2.0, subset_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return leak-free 5-fold OOF probs on train and full-train probs on val/test."""
    tr = splits == 0
    tr_idx = np.where(tr)[0]
    fit_mask = np.ones(len(tr_idx), dtype=bool) if subset_mask is None else subset_mask[tr]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros(len(y), dtype=np.float32)
    for fi_tr, fi_va in skf.split(X[tr_idx], y[tr_idx]):
        sub = fi_tr[fit_mask[fi_tr]]
        clf = LogisticRegression(C=c_val, max_iter=500)
        clf.fit(X[tr_idx[sub]], y[tr_idx[sub]])
        probs[tr_idx[fi_va]] = clf.predict_proba(X[tr_idx[fi_va]])[:, 1]
    clf_full = LogisticRegression(C=c_val, max_iter=500)
    clf_full.fit(X[tr_idx[fit_mask]], y[tr_idx[fit_mask]])
    probs[~tr] = clf_full.predict_proba(X[~tr])[:, 1]
    return probs


def _eval_1d_probs(probs: np.ndarray, y: np.ndarray, splits: np.ndarray) -> dict[str, Any]:
    """Tune max_f1 threshold on val for a 1D probability vector and eval test."""
    va, te = splits == 1, splits == 2
    th = tune_1d_operating_points(probs[va], y[va])
    return {
        "val": binary_metrics(y[va], (probs[va] >= th["max_f1"]).astype(np.int64), y_score=probs[va]),
        "test": binary_metrics(y[te], (probs[te] >= th["max_f1"]).astype(np.int64), y_score=probs[te]),
    }


def _build_goemo_fitted_features(
    txt: np.ndarray, labels_28: np.ndarray, y_target: np.ndarray,
    splits: np.ndarray, include_anger_siblings: bool,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build OOF direct head + 11 atomic sub-label heads (+ anger sibling heads)."""
    p_direct = _oof_binary_head(txt, y_target, splits, c_val=2.0)
    cols, names = [p_direct], ["fit_direct"]
    for name, col_idx in GOEMO_SUBLABEL_COLS:
        y_sub = (labels_28[:, col_idx] > 0).astype(np.int64)
        cols.append(_oof_binary_head(txt, y_sub, splits, c_val=2.0))
        names.append(name)
    if include_anger_siblings:
        y_ang = (labels_28[:, 2] > 0).astype(np.int64)
        for name, sib_idx in GOEMO_ANGER_SIBLINGS:
            y_sib = (labels_28[:, sib_idx] > 0).astype(np.int64)
            mask = (y_ang == 1) | ((y_sib == 1) & (y_ang == 0))
            cols.append(_oof_binary_head(txt, y_ang, splits, c_val=2.0, subset_mask=mask))
            names.append(name)
    return np.column_stack(cols).astype(np.float32), names, p_direct


def _eval_stage(
    X: np.ndarray, names: Sequence[str], y: np.ndarray, splits: np.ndarray
) -> dict[str, Any]:
    """Evaluate one feature matrix with val-tuned LogReg + 0-diff C99 XGBoost."""
    return {
        "n_features": len(names),
        "logreg": _fit_tuned_logreg(X, y, splits),
        "xgb_c99_cel": _fit_unweighted_xgb_c99(X, names, y, splits),
    }


def run_goemo_fitted_study(
    task_name: str, txt: np.ndarray, labels_28: np.ndarray,
    y: np.ndarray, splits: np.ndarray, prompts: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run 4-stage APO vs Fitted vs Hybrid comparison on one GoEmotions task."""
    X_apo, apo_names, _ = build_goemo_feature_matrix(txt, splits, y, prompts)
    X_fit, fit_names, p_direct = _build_goemo_fitted_features(
        txt, labels_28, y, splits, include_anger_siblings=(task_name == "goemotions_anger"),
    )
    X_hyb = np.hstack([X_apo, X_fit])
    hyb_names = list(apo_names) + list(fit_names)
    out = {
        "S1_apo_prompts_only": _eval_stage(X_apo, apo_names, y, splits),
        "S2_fitted_direct_head": _eval_1d_probs(p_direct, y, splits),
        "S3_fitted_atomic_heads": _eval_stage(X_fit, fit_names, y, splits),
        "S4_hybrid_apo_plus_fitted": _eval_stage(X_hyb, hyb_names, y, splits),
    }
    _print_task_summary(task_name, out)
    return out


def run_mmsd2_vt280_fitted_study() -> dict[str, Any]:
    """Run 4-stage APO vs Modality Fitted Heads vs Hybrid on full 24k vt=280 MMSD2.0."""
    b = load_full_and_prompts(full_npz=MMSD2_VT280_NPZ)
    tr, y, splits = b["splits"] == 0, b["labels"], b["splits"]
    meds = fit_train_image_medoids(b["img"][tr], y[tr], k_per_class=8)
    specs, meta = build_positive_feature_specs(b["prompts"], b["img"][tr], b["txt"][tr], b["mm"][tr], meds)
    X_apo, apo_names, _ = score_positive_features(specs, meta, b["txt"], b["img"], b["mm"])
    p_cat = _oof_binary_head(np.hstack([b["txt"], b["img"]]), y, splits, c_val=1.0)
    fit_cols = [_oof_binary_head(b[k], y, splits, 2.0) for k in ("txt", "img", "mm")] + [p_cat]
    X_fit, fit_names = np.column_stack(fit_cols).astype(np.float32), ["fit_txt", "fit_img", "fit_mm", "fit_concat_512d"]
    out = {
        "S1_apo_prompts_only": _eval_stage(X_apo, apo_names, y, splits),
        "S2_fitted_direct_head": _eval_1d_probs(p_cat, y, splits),
        "S3_fitted_modality_heads": _eval_stage(X_fit, fit_names, y, splits),
        "S4_hybrid_apo_plus_fitted": _eval_stage(np.hstack([X_apo, X_fit]), list(apo_names) + fit_names, y, splits),
    }
    _print_task_summary("mmsd2_vt280", out)
    return out


def _print_task_summary(name: str, out: dict[str, Any]) -> None:
    """Print compact locked-test summary table for one task."""
    print(f"\n=== {name} (LOCKED TEST) ===", flush=True)
    for stage, res in out.items():
        if "test" in res:
            t = res["test"]
            print(f"  {stage:28s}: F1={t['f1']:.4f} PR={t['pr_auc']:.4f} AUC={t['roc_auc']:.4f}", flush=True)
        else:
            lr, xg = res["logreg"]["test"], res["xgb_c99_cel"]["test"]
            sp = res["xgb_c99_cel"]["c99_mat_m_docs_s"]
            print(f"  {stage:28s}: LR_F1={lr['f1']:.4f} LR_PR={lr['pr_auc']:.4f} "
                  f"XGB_C99_F1={xg['f1']:.4f} ({sp:.2f}M/s)", flush=True)


def main() -> None:
    d = load_goemo_data()
    with np.load(ROOT / "data" / "full_256d_int8" / "goemotions" / "embeddings_256d_int8.npz") as z:
        labels_28 = z["labels_28"].astype(np.int64)
    report = {
        "goemotions_neg7": run_goemo_fitted_study(
            "goemotions_neg7", d["txt"], labels_28, d["y_neg7"], d["splits"], d["prompts"],
        ),
        "goemotions_anger": run_goemo_fitted_study(
            "goemotions_anger", d["txt"], labels_28, d["y_anger"], d["splits"], d["prompts"],
        ),
        "mmsd2_vt280": run_mmsd2_vt280_fitted_study(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
