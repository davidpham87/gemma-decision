"""Benchmark Stage-2 distillation of XGB-Questions into auditable trees & CEL rules.

Compares on identical train/val/test splits across all 10 20x20 APO policies
using the exact same Stage-1 semantic question matrix `F` (zero test leakage):
1. `apo_20x20`: existing damped Newton residual stack (1-10 trees).
2. `xgb_embeddings`: dense 256d/768d XGBoost reference.
3. `xgb_questions`: full 70-399 tree depth-4 XGB-Questions teacher.
4. `distill_15t_d3`: Born-Again Teacher-Student logit distillation into 15
   shallow depth-3 trees (Hessian-weighted MSE to teacher margins).
5. `distill_20t_d4`: Teacher-Student logit distillation into 20 depth-4 trees.
6. `rulefit_cel`: L1-sparse RuleFit extracting <=15 human-readable `AND` CEL
   rules directly from teacher tree paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, XGBRegressor

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._apo_3ds_common import compute_metrics, tune_f1_threshold
from scripts._apo_all10_data import ALL10_DATASETS, load_any_dataset
from scripts._apo_all10_specs import build_any_v0_bundle, load_any_prompt_lookup
from scripts._apo_evidential import eval_evidential_columns
from scripts._apo_xgb_bench import stack_question_matrix

DEFAULT_IN_DIR = _ROOT / "results" / "apo_all10_vibe_20x20"


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    zc = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-zc))).astype(np.float32)


def fit_xgb_teacher(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
    max_depth: int = 4, n_estimators: int = 400, seed: int = 42,
) -> XGBClassifier:
    """Fit the full XGB-Questions teacher with val early stopping."""
    clf = XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
        eval_metric="logloss", early_stopping_rounds=25, random_state=seed, n_jobs=2,
    )
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return clf


def teacher_margins_and_weights(
    teacher: XGBClassifier, X: np.ndarray, min_w: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute teacher raw log-odds margins and Hessian weights p*(1-p)."""
    z = teacher.predict(X, output_margin=True).astype(np.float32)
    p = sigmoid(z)
    w = np.maximum(p * (1.0 - p), float(min_w)).astype(np.float32)
    return z, w


def fit_distilled_student(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray,
    z_teacher: np.ndarray, w_teacher: np.ndarray,
    n_trees: int = 15, max_depth: int = 3, lr: float = 0.22, seed: int = 42,
) -> dict[str, Any]:
    """Distill teacher log-odds into a compact ensemble of `n_trees` shallow trees."""
    t0 = time.perf_counter()
    reg = XGBRegressor(
        n_estimators=n_trees, max_depth=max_depth, learning_rate=lr, subsample=0.9,
        colsample_bytree=0.9, reg_lambda=2.0, tree_method="hist", random_state=seed, n_jobs=2,
    )
    reg.fit(X[tr], z_teacher[tr], sample_weight=w_teacher[tr], verbose=False)
    z_all = reg.predict(X).astype(np.float32)
    p_all = sigmoid(z_all)
    tau = tune_f1_threshold(y[va], p_all[va])
    r2_va = float(1.0 - np.var(z_teacher[va] - z_all[va]) / max(float(np.var(z_teacher[va])), 1e-9))
    return {"val": compute_metrics(y[va], p_all[va], tau), "test": compute_metrics(y[te], p_all[te], tau),
            "n_trees": int(n_trees), "max_depth": int(max_depth), "tau": round(float(tau), 4),
            "margin_r2_val": round(r2_va, 4), "fit_sec": round(time.perf_counter() - t0, 3)}


def _collect_tree_paths(
    node: Mapping[str, Any], conds: tuple[tuple[int, str, float], ...],
    out: list[tuple[tuple[int, str, float], ...]],
) -> None:
    if "leaf" in node:
        if conds:
            out.append(conds)
        return
    fidx = int(str(node["split"]).lstrip("f"))
    thr = round(float(node["split_condition"]), 4)
    yes_id, no_id = node["yes"], node["no"]
    for ch in node.get("children", ()):
        op = "<" if ch["nodeid"] == yes_id else ">="
        _collect_tree_paths(ch, (*conds, (fidx, op, thr)), out)


def extract_teacher_rules(
    teacher: XGBClassifier, feat_names: Sequence[str], max_trees: int = 80, max_rules: int = 400,
) -> list[dict[str, Any]]:
    """Extract deduplicated root-to-leaf `AND` rules from teacher trees."""
    dumps = teacher.get_booster().get_dump(dump_format="json")[:max_trees]
    raw_paths: list[tuple[tuple[int, str, float], ...]] = []
    for d in dumps:
        _collect_tree_paths(json.loads(d), (), raw_paths)
    seen: set[tuple[tuple[int, str, float], ...]] = set()
    rules: list[dict[str, Any]] = []
    for path in raw_paths:
        key = tuple(sorted(path))
        if key in seen or len(rules) >= max_rules:
            continue
        seen.add(key)
        cel = " && ".join(f"{feat_names[i]} {op} {thr:.4f}" for i, op, thr in path)
        rules.append({"conds": path, "cel": cel})
    return rules


def eval_rules_matrix(X: np.ndarray, rules: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Evaluate boolean rule indicators [N, R] as float32 {0.0, 1.0}."""
    n = X.shape[0]
    if not rules:
        return np.zeros((n, 0), dtype=np.float32)
    cols = []
    for r in rules:
        mask = np.ones(n, dtype=bool)
        for fidx, op, thr in r["conds"]:
            mask &= (X[:, fidx] < thr) if op == "<" else (X[:, fidx] >= thr)
        cols.append(mask.astype(np.float32))
    return np.column_stack(cols).astype(np.float32)


def _standardize_pair(X: np.ndarray, tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X[tr].mean(axis=0, dtype=np.float64)
    sd = np.maximum(X[tr].std(axis=0, dtype=np.float64), 1e-4)
    return ((X - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def _fit_one_rulefit(
    Z_all: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
    n_base: int, alpha_val: float, max_rules: int,
) -> tuple[LogisticRegression, np.ndarray, dict[str, Any], float, int]:
    clf = LogisticRegression(l1_ratio=1.0, alpha=alpha_val, solver="auto", max_iter=300, random_state=42)
    clf.fit(Z_all[tr], y[tr])
    p_all = clf.predict_proba(Z_all)[:, 1].astype(np.float32)
    tau = tune_f1_threshold(y[va], p_all[va])
    n_act = int(np.sum(np.abs(clf.coef_[0, n_base:]) > 1e-5))
    return clf, p_all, compute_metrics(y[va], p_all[va], tau), tau, n_act


def fit_rulefit_cel(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray,
    teacher: XGBClassifier, feat_names: Sequence[str], max_active_rules: int = 15,
) -> dict[str, Any]:
    """Fit L1-sparse RuleFit over [base questions + teacher rules] targeting <=15 CEL rules."""
    t0, rules = time.perf_counter(), extract_teacher_rules(teacher, feat_names)
    X_std, _, _ = _standardize_pair(X, tr)
    Z_all, n_base = np.hstack([X_std, eval_rules_matrix(X, rules)]).astype(np.float32), X.shape[1]
    alphas = (250.0, 100.0, 40.0, 16.0, 6.0, 2.0)
    cands = [_fit_one_rulefit(Z_all, y, tr, va, n_base, a, max_active_rules) for a in alphas]
    sparse = [c for c in cands if c[4] <= max_active_rules] or cands
    clf, p_all, m_va, tau, n_act = min(sparse, key=lambda c: c[2]["log_loss"])
    w_rules = clf.coef_[0, n_base:]
    top_idx = np.argsort(-np.abs(w_rules))[:min(n_act, max_active_rules)]
    sel = [{"cel": rules[int(i)]["cel"], "weight": round(float(w_rules[int(i)]), 4)} for i in top_idx if abs(float(w_rules[int(i)])) > 1e-5]
    return {"val": m_va, "test": compute_metrics(y[te], p_all[te], tau), "tau": round(float(tau), 4),
            "n_active_rules": len(sel), "n_candidate_rules": len(rules),
            "selected_rules": sel, "fit_sec": round(time.perf_counter() - t0, 3)}


def benchmark_dataset(ds_id: str, in_dir: Path) -> dict[str, Any]:
    """Run distillation & RuleFit benchmark on one saved 20x20 dataset bundle."""
    bundle = json.loads((in_dir / f"{ds_id}_audit_bundle.json").read_text())
    ds, prompt_embs = load_any_dataset(ds_id), load_any_prompt_lookup(ds_id, "in_domain")
    _, heads = build_any_v0_bundle(ds, "in_domain")
    cols, _, _, _ = eval_evidential_columns(bundle["final_policy"], ds, heads, {}, prompt_embs)
    X_q, q_names = stack_question_matrix(bundle["final_policy"], cols)
    y, tr, va, te = ds["y"], ds["tr"], ds["va"], ds["te"]
    teacher = fit_xgb_teacher(X_q, y, tr, va)
    z_t, w_t = teacher_margins_and_weights(teacher, X_q)
    return {"dataset_id": ds_id, "n_features": int(X_q.shape[1]),
            "apo_20x20": bundle["iterations"][-1]["metrics"]["test"],
            "xgb_embeddings": bundle["xgb_benchmarks"]["xgb_embeddings"]["test"],
            "xgb_questions": bundle["xgb_benchmarks"]["xgb_questions"]["test"],
            "distill_15t_d3": fit_distilled_student(X_q, y, tr, va, te, z_t, w_t, n_trees=15, max_depth=3, lr=0.22),
            "distill_20t_d4": fit_distilled_student(X_q, y, tr, va, te, z_t, w_t, n_trees=20, max_depth=4, lr=0.18),
            "rulefit_15r": fit_rulefit_cel(X_q, y, tr, va, te, teacher, q_names, max_active_rules=15)}


def _mean_line(label: str, rows: Sequence[Mapping[str, Any]], key: str) -> str:
    m = lambda fn: sum(fn(r) for r in rows) / max(len(rows), 1)
    return (f"{label:18s} {m(lambda r: r['apo_20x20'][key]):.4f} {m(lambda r: r['xgb_embeddings'][key]):.4f} "
            f"{m(lambda r: r['xgb_questions'][key]):.4f} | {m(lambda r: r['distill_15t_d3']['test'][key]):.4f} "
            f"{m(lambda r: r['distill_20t_d4']['test'][key]):.4f} {m(lambda r: r['rulefit_15r']['test'][key]):.4f}")


def _print_table(rows: Sequence[Mapping[str, Any]]) -> None:
    hdr = "-" * 78
    print(f"{hdr}\n{'dataset':18s} {'APO':6s} {'XEmb':6s} {'XQ_Tch':6s} | {'D15_d3':6s} {'D20_d4':6s} {'RF<=15':6s} (R)\n{hdr}")
    for r in rows:
        rf = r["rulefit_15r"]
        print(f"{r['dataset_id'][:18]:18s} {r['apo_20x20']['f1']:.4f} {r['xgb_embeddings']['f1']:.4f} "
              f"{r['xgb_questions']['f1']:.4f} | {r['distill_15t_d3']['test']['f1']:.4f} "
              f"{r['distill_20t_d4']['test']['f1']:.4f} {rf['test']['f1']:.4f} ({rf['n_active_rules']:2d})")
    print(f"{hdr}\n{_mean_line('MEAN F1 (10 ds)', rows, 'f1')}\n{_mean_line('MEAN AUC (10 ds)', rows, 'roc_auc')}\n{hdr}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark XGB-Questions distillation & RuleFit CEL.")
    ap.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_IN_DIR / "distill_benchmark.json")
    ap.add_argument("--datasets", nargs="*", default=list(ALL10_DATASETS))
    args = ap.parse_args()
    rows = [benchmark_dataset(d, args.in_dir) for d in args.datasets]
    _print_table(rows)
    args.out_json.write_text(json.dumps({"datasets": rows}, indent=2))
    print(f"[OK] Saved {args.out_json}")


if __name__ == "__main__":
    main()
