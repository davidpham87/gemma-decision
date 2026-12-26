"""Dual-XGBoost benchmark: XGBoost on raw embeddings vs XGBoost on question results.

Compares on identical train/val/test splits with zero test leakage:
1. `xgb_embeddings`: XGBClassifier directly on raw 256d (text) or 768d (img+txt+mm)
   EmbeddingGemma 2 vectors.
2. `xgb_questions`: XGBClassifier on the final policy's decision-question & rubric
   outputs (`F_all` = exact feature columns evaluated by the policy).
3. `xgb_prompt_only`: XGBClassifier strictly on zero-shot prompt question outputs
   (`p_j`, `r_j`) without any linear heads.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
from xgboost import XGBClassifier

from scripts._apo_3ds_common import compute_metrics, tune_f1_threshold


def stack_raw_embeddings(ds: Mapping[str, Any]) -> np.ndarray:
    """Concatenate available modality embeddings in deterministic order."""
    mods = ds["modalities"]
    order = [m for m in ("img", "txt", "mm") if m in mods]
    return np.hstack([mods[m].astype(np.float32) for m in order]).astype(np.float32)


def stack_question_matrix(
    pol: Mapping[str, Any], cols: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Build [N, K] matrix of the policy's decision-question & rubric scores."""
    feats = list(pol["decisions"]["features"])
    mat = np.column_stack([cols[f].astype(np.float32) for f in feats]).astype(np.float32)
    return mat, feats


def stack_prompt_only_matrix(
    pol: Mapping[str, Any], cols: Mapping[str, np.ndarray],
    rels: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Build [N, 2*M] matrix of strictly zero-shot prompt (p_j, r_j) outputs."""
    pd_ids = sorted(
        k for k, nd in pol["judgments"].items()
        if nd.get("kind") == "positive_description" and k in cols
    )
    if not pd_ids:
        return np.zeros((len(next(iter(cols.values()))), 0), dtype=np.float32), []
    arrays: list[np.ndarray] = []
    names: list[str] = []
    for k in pd_ids:
        arrays.append(cols[k].astype(np.float32))
        names.append(f"{k}:p")
        if k in rels:
            arrays.append(rels[k].astype(np.float32))
            names.append(f"{k}:r")
    return np.column_stack(arrays).astype(np.float32), names


def _make_xgb(max_depth: int, n_estimators: int, seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
        eval_metric="logloss", early_stopping_rounds=25, random_state=seed, n_jobs=2,
    )


def fit_eval_xgb(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray,
    *, max_depth: int = 6, n_estimators: int = 400, seed: int = 42,
) -> dict[str, Any]:
    """Fit XGBoost on train with val early-stopping & threshold tuning; eval test."""
    t0, clf = time.perf_counter(), _make_xgb(max_depth, n_estimators, seed)
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    fit_sec = round(time.perf_counter() - t0, 3)
    p_va = clf.predict_proba(X[va])[:, 1].astype(np.float32)
    t_inf = time.perf_counter()
    p_te = clf.predict_proba(X[te])[:, 1].astype(np.float32)
    infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
    tau = tune_f1_threshold(y[va], p_va)
    return {
        "val": compute_metrics(y[va], p_va, tau), "test": compute_metrics(y[te], p_te, tau),
        "tau": round(float(tau), 4), "n_features": int(X.shape[1]),
        "best_iteration": int(getattr(clf, "best_iteration", n_estimators) or 0),
        "fit_sec": fit_sec, "infer_ms_test": infer_ms,
    }


def run_dual_xgb_benchmarks(
    pol: Mapping[str, Any], cols: Mapping[str, np.ndarray],
    rels: Mapping[str, np.ndarray], ds: Mapping[str, Any],
) -> dict[str, Any]:
    """Benchmark XGB-Embeddings vs XGB-Questions vs XGB-PromptOnly on same splits."""
    y, tr, va, te = ds["y"], ds["tr"], ds["va"], ds["te"]
    X_emb = stack_raw_embeddings(ds)
    X_q, q_names = stack_question_matrix(pol, cols)
    X_pd, pd_names = stack_prompt_only_matrix(pol, cols, rels)
    out: dict[str, Any] = {
        "xgb_embeddings": {**fit_eval_xgb(X_emb, y, tr, va, te, max_depth=6), "feature_source": "raw_embeddings"},
        "xgb_questions": {**fit_eval_xgb(X_q, y, tr, va, te, max_depth=4), "feature_source": "policy_decision_questions", "feature_names": q_names},
    }
    if X_pd.shape[1] > 0:
        out["xgb_prompt_only"] = {
            **fit_eval_xgb(X_pd, y, tr, va, te, max_depth=4),
            "feature_source": "zero_shot_prompt_questions_evidential", "feature_names": pd_names,
        }
    return out
