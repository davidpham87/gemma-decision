"""Fit val-tuned Logistic Regression and XGBoost baselines on cached embeddings.

Evaluates `img`, `txt`, `mm` (256d), and `concat_768d` across `thruvislies_covid19`,
`crisismmd`, and `shopify_product_catalogue` on the exact same train/val/test
splits as `scripts/run_apo_3ds.py`, writing `results/apo_3ds/baselines_xgb_logreg.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_3ds_common import compute_metrics, load_cached_dataset, tune_f1_threshold

DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
MODS = ("img", "txt", "mm", "concat_768d")
OUT_PATH = _ROOT / "results" / "apo_3ds" / "baselines_xgb_logreg.json"


def _feature_matrix(ds: Mapping[str, Any], mod: str) -> np.ndarray:
    if mod == "concat_768d":
        return np.concatenate([ds["modalities"][m] for m in ("img", "txt", "mm")], axis=1)
    return ds["modalities"][mod]


def _fit_one_logreg(X: np.ndarray, ds: Mapping[str, Any], alpha: float) -> dict[str, Any]:
    tr, va, te, y = ds["tr"], ds["va"], ds["te"], ds["y"]
    t0 = time.perf_counter()
    clf = LogisticRegression(alpha=alpha, max_iter=500, random_state=42)
    clf.fit(X[tr], y[tr])
    p_va = clf.predict_proba(X[va])[:, 1]
    p_te = clf.predict_proba(X[te])[:, 1]
    tau = tune_f1_threshold(y[va], p_va)
    return {
        "alpha": alpha, "tau": tau,
        "val": compute_metrics(y[va], p_va, tau),
        "test": compute_metrics(y[te], p_te, tau),
        "fit_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def eval_logreg(X: np.ndarray, ds: Mapping[str, Any]) -> dict[str, Any]:
    """Select best L2 regularization alpha on val log-loss and score locked test."""
    runs = [_fit_one_logreg(X, ds, a) for a in (0.1, 0.3, 1.0, 3.0, 10.0)]
    return min(runs, key=lambda r: r["val"]["log_loss"])


def _fit_one_xgb(X: np.ndarray, ds: Mapping[str, Any], depth: int) -> dict[str, Any]:
    tr, va, te, y = ds["tr"], ds["va"], ds["te"], ds["y"]
    t0 = time.perf_counter()
    clf = XGBClassifier(
        n_estimators=400, max_depth=depth, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
        eval_metric="logloss", early_stopping_rounds=25,
        tree_method="hist", n_jobs=2, random_state=42,
    )
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    p_va, p_te = clf.predict_proba(X[va])[:, 1], clf.predict_proba(X[te])[:, 1]
    tau = tune_f1_threshold(y[va], p_va)
    return {
        "max_depth": depth, "best_iter": int(clf.best_iteration), "tau": tau,
        "val": compute_metrics(y[va], p_va, tau),
        "test": compute_metrics(y[te], p_te, tau),
        "fit_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def eval_xgb(X: np.ndarray, ds: Mapping[str, Any]) -> dict[str, Any]:
    """Select best XGBoost tree depth on val log-loss and score locked test."""
    runs = [_fit_one_xgb(X, ds, d) for d in (3, 4)]
    return min(runs, key=lambda r: r["val"]["log_loss"])


def _print_mod_row(mod: str, lr: Mapping[str, Any], xg: Mapping[str, Any]) -> None:
    lt, xt = lr["test"], xg["test"]
    print(f"  {mod:11s} | LogReg(a={lr['alpha']:<4}) AUC={lt['roc_auc']:.4f} PR={lt['pr_auc']:.4f} "
          f"LL={lt['log_loss']:.4f} F1={lt['f1']:.4f} (P={lt['precision']:.3f}/R={lt['recall']:.3f}) [{lr['fit_ms']}ms]")
    print(f"  {'':11s} | XGB(d={xg['max_depth']},t={xg['best_iter']:<3}) AUC={xt['roc_auc']:.4f} PR={xt['pr_auc']:.4f} "
          f"LL={xt['log_loss']:.4f} F1={xt['f1']:.4f} (P={xt['precision']:.3f}/R={xt['recall']:.3f}) [{xg['fit_ms']}ms]")


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for ds_id in DATASETS:
        ds = load_cached_dataset(ds_id)
        out[ds_id] = {}
        print(f"\n=== {ds_id} (tr={len(ds['tr'])}, va={len(ds['va'])}, te={len(ds['te'])}) ===")
        for mod in MODS:
            X = _feature_matrix(ds, mod)
            lr, xg = eval_logreg(X, ds), eval_xgb(X, ds)
            out[ds_id][mod] = {"logreg": lr, "xgboost": xg}
            _print_mod_row(mod, lr, xg)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
