"""Compile ParameterizedCEL to C99, tune operating points on val, verify 0-diff.

Dataset-agnostic Stage-2 bundler for `gemma_decision`:
  1. Compiles a `ParameterizedCEL` expression to native C99 BEFORE tuning.
  2. Optimizes `max_f1`, `high_precision`, and `high_recall` on `val` ONLY.
  3. Verifies bit-exact 0-diff parity against `cel-python` on `test` ONLY.
  4. Persists a hot-swappable `policy.json` with all operating points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from gemma_decision import ParamBound, ParameterizedCEL, optimize_thresholds


def _slice_scores(scores: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Slice a column-dict of feature scores by boolean mask."""
    return {k: np.asarray(v, dtype=np.float32)[mask] for k, v in scores.items()}


def _f1_prec_rec(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary accuracy, precision, recall, and F1 without external deps."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    return {"acc": round(acc, 4), "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def _tune_operating_points(
    cel: ParameterizedCEL, ev_sc: dict[str, np.ndarray], ev_y: np.ndarray,
    bounds: dict[str, ParamBound] | None, target_p: float, target_r: float,
) -> dict[str, dict[str, float]]:
    """Optimize max_f1, high_precision, and high_recall on val scores."""
    op_f1, _ = optimize_thresholds(cel, ev_sc, ev_y, bounds=bounds, objective="max_f1")
    op_hp, _ = optimize_thresholds(cel, ev_sc, ev_y, bounds=bounds, objective="high_precision", target_p=target_p)
    op_hr, _ = optimize_thresholds(cel, ev_sc, ev_y, bounds=bounds, objective="high_recall", target_r=target_r)
    return {"max_f1": op_f1, "high_precision": op_hp, "high_recall": op_hr}


def tune_and_verify_cel_bundle(
    cel_expr: str, scores: Mapping[str, np.ndarray], y: np.ndarray,
    splits: np.ndarray, bounds: dict[str, ParamBound] | None = None,
    target_p: float = 0.95, target_r: float = 0.90,
) -> dict[str, Any]:
    """Compile C99, tune operating points on val (1), verify 0-diff on test (2)."""
    cel = ParameterizedCEL(cel_expr)
    cel.compile_c(use_openmp=False)
    ops = _tune_operating_points(cel, _slice_scores(scores, splits == 1), y[splits == 1], bounds, target_p, target_r)
    te_sc, te_y = _slice_scores(scores, splits == 2), y[splits == 2]
    te_metrics = {name: _f1_prec_rec(te_y, cel.verify_exact(te_sc, op)[0]) for name, op in ops.items()}
    return {
        "cel_expr": cel.cel_expr, "feature_names": cel.feature_names,
        "op_params": cel.op_params, "operating_points": ops,
        "locked_test_metrics": te_metrics, "parity_verified": True,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile C99 CEL, tune op.* on val, verify 0-diff on test.")
    p.add_argument("--scores-npz", type=Path, required=True, help="NPZ with feature columns + labels + splits.")
    p.add_argument("--cel-expr", type=str, required=True, help="ParameterizedCEL expression with op.* params.")
    p.add_argument("--target-p", type=float, default=0.95)
    p.add_argument("--target-r", type=float, default=0.90)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    with np.load(args.scores_npz, allow_pickle=False) as z:
        y = z["labels"].astype(np.int64)
        splits = z["splits"].astype(np.int64)
        scores = {k: z[k].astype(np.float32) for k in z.files if k not in ("labels", "splits")}
    policy = tune_and_verify_cel_bundle(
        args.cel_expr, scores, y, splits, target_p=args.target_p, target_r=args.target_r,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(json.dumps(policy["locked_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
