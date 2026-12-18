"""Leak-free K-fold OOF fitted-head generator for Stage-2 APO stacking.

Fits L2 linear heads strictly on `train` (split == 0), producing:
  - K-fold out-of-fold (OOF) probabilities on `train` rows so Stage-2
    combiners (LogReg or XGBoost->CEL) never overfit in-sample head scores.
  - Full-train head probabilities on `val` (split == 1) and `test` (split == 2).
  - Optional pairwise target-vs-sibling contrast heads.

Works on any cached embedding matrix (768d fp32 or dequantized 256d int8).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def oof_binary_head_probs(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    c_val: float = 2.0, n_folds: int = 5,
    subset_mask: np.ndarray | None = None, seed: int = 42,
) -> np.ndarray:
    """Return leak-free K-fold OOF train probs + full-train val/test probs."""
    tr_idx = np.where(splits == 0)[0]
    fit_m = np.ones(len(tr_idx), dtype=bool) if subset_mask is None else subset_mask[splits == 0]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    probs = np.zeros(len(y), dtype=np.float32)
    for fi_tr, fi_va in skf.split(X[tr_idx], y[tr_idx]):
        sub = fi_tr[fit_m[fi_tr]]
        clf = LogisticRegression(C=c_val, max_iter=500).fit(X[tr_idx[sub]], y[tr_idx[sub]])
        probs[tr_idx[fi_va]] = clf.predict_proba(X[tr_idx[fi_va]])[:, 1]
    clf_full = LogisticRegression(C=c_val, max_iter=500).fit(X[tr_idx[fit_m]], y[tr_idx[fit_m]])
    probs[splits != 0] = clf_full.predict_proba(X[splits != 0])[:, 1]
    return probs


def build_oof_head_features(
    X: np.ndarray, y_target: np.ndarray, splits: np.ndarray,
    sub_labels: Mapping[str, np.ndarray] | None = None,
    sibling_labels: Mapping[str, np.ndarray] | None = None,
    c_val: float = 2.0, n_folds: int = 5,
) -> tuple[np.ndarray, list[str]]:
    """Build matrix of OOF direct, atomic sub-label, and sibling-contrast heads."""
    cols = [oof_binary_head_probs(X, y_target, splits, c_val=c_val, n_folds=n_folds)]
    names = ["fit_direct"]
    for name, y_sub in (sub_labels or {}).items():
        cols.append(oof_binary_head_probs(X, y_sub, splits, c_val=c_val, n_folds=n_folds))
        names.append(f"fit_{name}")
    for sib_name, y_sib in (sibling_labels or {}).items():
        mask = (y_target == 1) | ((y_sib == 1) & (y_target == 0))
        p = oof_binary_head_probs(X, y_target, splits, c_val=c_val, n_folds=n_folds, subset_mask=mask)
        cols.append(p)
        names.append(f"fit_vs_{sib_name}")
    return np.column_stack(cols).astype(np.float32), names


def _dequantize_npz(z: Any, key: str) -> np.ndarray:
    """Load float32 matrix or dequantize <key>_i8 + <key>_scale unit vectors."""
    if key in z:
        return z[key].astype(np.float32)
    q = z[f"{key}_i8"].astype(np.float32) * z[f"{key}_scale"].astype(np.float32)[:, None]
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return (q / np.maximum(norms, 1e-12)).astype(np.float32)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate leak-free OOF fitted-head features.")
    p.add_argument("--input-npz", type=Path, required=True)
    p.add_argument("--embed-key", default="X", help="Matrix key or <prefix> for <prefix>_i8.")
    p.add_argument("--label-key", default="labels")
    p.add_argument("--split-key", default="splits")
    p.add_argument("--c-val", type=float, default=2.0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--out-npz", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    with np.load(args.input_npz, allow_pickle=False) as z:
        X = _dequantize_npz(z, args.embed_key)
        y = z[args.label_key].astype(np.int64)
        splits = z[args.split_key].astype(np.int64)
    feats, names = build_oof_head_features(X, y, splits, c_val=args.c_val, n_folds=args.n_folds)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, features=feats, feature_names=np.asarray(names))
    print(json.dumps({"out_npz": str(args.out_npz), "shape": list(feats.shape), "names": names}))


if __name__ == "__main__":
    main()
