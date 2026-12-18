"""Compare latest GA v62 GoEmotions Anger policy vs fitted-heads baselines.

Strict split hygiene on data/full_256d_int8/goemotions/embeddings_256d_int8.npz:
  - Train (sp == 0): 43,410 docs (all model, head, and OOF fitting)
  - Val   (sp == 1):  5,426 docs (all operating-point threshold tuning)
  - Test  (sp == 2):  5,427 docs (locked final evaluation only)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from cytoolz import valmap
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import (  # noqa: E402
    _sigmoid, apply_policy_diff, evaluate_policy_soa,
)
from scripts._apo_goemotions_helpers import (  # noqa: E402
    ANGER_IDX, compute_split_metrics, dequant_l2,
)
from scripts._orth_residual_apo import fit_stability_residual_step  # noqa: E402
from scripts._policy_apo_pool import HEAD_BOUNDARY_SPECS  # noqa: E402
from scripts.apo_ga_continuation import (  # noqa: E402
    _reconstruct_missing_v50_heads,
)
from scripts.apo_goemotions_audit import load_prompt_lookup  # noqa: E402
from scripts.apo_policy_50iter import fit_train_contrastive_heads  # noqa: E402
from scripts.apo_prosocial_topic_50iter import ALL_PROMPT_PATHS  # noqa: E402

EMB_NPZ = ROOT / "data/full_256d_int8/goemotions/embeddings_256d_int8.npz"
POL_V50 = ROOT / "policies/goemotions_anger_prosocial_v50.json"
POL_V62 = ROOT / "policies/goemotions_anger_ga_final.json"
RES_GA = ROOT / "results/goemotions_ga_continuation.json"
RES_V50 = ROOT / "results/goemotions_prosocial_topic_50iter.json"
RES_FIT_REF = ROOT / "results/benchmark_apo_plus_fitted_heads.json"
RES_POS_REF = ROOT / "results/benchmark_goemotions_positive_apo.json"
OUT_JSON = ROOT / "results/goemotions_latest_vs_fitted_heads.json"

XGB_EXACT_PARAMS: dict[str, Any] = {
    "max_depth": 3, "eta": 0.12, "objective": "binary:logistic",
    "tree_method": "exact", "seed": 42,
}
XGB_NUM_ROUNDS = 24
HP_TARGET_PREC = 0.55
HR_TARGET_REC = 0.70


def load_goemotions_npz() -> dict[str, Any]:
    """Load GoEmotions 256d int8 embeddings and assert exact split counts."""
    with np.load(EMB_NPZ, allow_pickle=False) as z:
        X = dequant_l2(z["txt_i8"], z["txt_scale"])
        sp = z["splits"].astype(np.int64)
        l28 = z["labels_28"].astype(np.int64)
    y = (l28[:, ANGER_IDX] == 1).astype(np.int64)
    counts = (int((sp == 0).sum()), int((sp == 1).sum()), int((sp == 2).sum()))
    assert counts == (43410, 5426, 5427), f"Unexpected split counts: {counts}"
    assert int(np.isin(sp, [0, 1, 2]).sum()) == len(sp), "Invalid split ids"
    return {"X": X, "sp": sp, "l28": l28, "y": y}


def load_policies_and_heads(
    data: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict, dict]:
    """Load prompt embeddings, v50/v62 policies, and train-only heads."""
    tr = data["sp"] == 0
    prompts = load_prompt_lookup(ALL_PROMPT_PATHS)
    heads = fit_train_contrastive_heads(
        data["X"], data["y"], data["l28"], data["sp"],
    )
    pol50 = json.loads(POL_V50.read_text(encoding="utf-8"))
    pol62 = json.loads(POL_V62.read_text(encoding="utf-8"))
    X_tr, y_tr = data["X"][tr], data["y"][tr]
    for pol in (pol50, pol62):
        _reconstruct_missing_v50_heads(pol, heads, X_tr, y_tr, prompts)
    return prompts, heads, pol50, pol62


def eval_soa_matrix(
    pol: Mapping[str, Any], X: np.ndarray, prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]], memo: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Evaluate a policy via SoA cache and stack its decision features."""
    soa = evaluate_policy_soa(
        pol, X, prompts, heads, memo=memo, dataset_tag="goemo_256d",
    )
    feats = list(pol["decisions"]["features"])
    cols = [soa["columns"][f] for f in feats]
    return np.column_stack(cols).astype(np.float32), feats


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15,
) -> float:
    """Compute equal-width 15-bin Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    pr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        hi = pr <= edges[i + 1] if i == n_bins - 1 else pr < edges[i + 1]
        m = (pr >= edges[i]) & hi
        if np.any(m):
            gap = abs(float(yt[m].mean()) - float(pr[m].mean()))
            total += (float(m.sum()) / len(yt)) * gap
    return round(total, 6)


def full_split_metrics(
    y_true: np.ndarray, probs: np.ndarray, tau: float,
) -> dict[str, float]:
    """Compute split metrics plus Brier score and 15-bin ECE."""
    base = compute_split_metrics(y_true, probs, tau)
    pr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = round(float(brier_score_loss(y_true, pr)), 6)
    ece = expected_calibration_error(y_true, pr, n_bins=15)
    return {**base, "brier_score": brier, "ece": ece}


def _grid_stats(
    y_val: np.ndarray, p_val: np.ndarray, grid: np.ndarray,
) -> list[tuple[float, float, float, float, int]]:
    """Compute (tau, precision, recall, f1, pred_pos) across val grid."""
    rows: list[tuple[float, float, float, float, int]] = []
    for tau in grid:
        pred = (p_val >= tau).astype(np.int64)
        tp = int(((y_val == 1) & (pred == 1)).sum())
        fp = int(((y_val == 0) & (pred == 1)).sum())
        fn = int(((y_val == 1) & (pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        rows.append((float(tau), prec, rec, f1, tp + fp))
    return rows


def _pick_hp_tau(rows: Sequence[tuple]) -> float:
    valid = [r for r in rows if r[4] >= 10]
    elig = [r for r in valid if r[1] >= HP_TARGET_PREC]
    pool = elig or valid or list(rows)
    if elig:
        return round(max(pool, key=lambda r: (r[2], r[3], r[1]))[0], 4)
    return round(max(pool, key=lambda r: (r[1], r[3], r[2]))[0], 4)


def _pick_hr_tau(rows: Sequence[tuple]) -> float:
    elig = [r for r in rows if r[2] >= HR_TARGET_REC]
    if elig:
        return round(max(elig, key=lambda r: (r[1], r[3], r[2]))[0], 4)
    return round(max(rows, key=lambda r: (r[2], r[1], r[3]))[0], 4)


def tune_operating_thresholds(
    y_val: np.ndarray, p_val: np.ndarray,
) -> dict[str, float]:
    """Tune balanced, high_precision, and high_recall strictly on val."""
    bal = _grid_stats(y_val, p_val, np.linspace(0.05, 0.95, 91))
    fine = _grid_stats(y_val, p_val, np.linspace(0.01, 0.99, 197))
    return {
        "balanced": round(max(bal, key=lambda r: r[3])[0], 4),
        "high_precision": _pick_hp_tau(fine),
        "high_recall": _pick_hr_tau(fine),
    }


def _eval_one_op(y_te: np.ndarray, p_te: np.ndarray, tau: float) -> dict:
    yp = (p_te >= tau).astype(np.int64)
    tp = int(((y_te == 1) & (yp == 1)).sum())
    fp = int(((y_te == 0) & (yp == 1)).sum())
    tn = int(((y_te == 0) & (yp == 0)).sum())
    fn = int(((y_te == 1) & (yp == 0)).sum())
    m = compute_split_metrics(y_te, p_te, tau)
    return {
        "threshold": tau, "f1": m["f1"], "precision": m["precision"],
        "recall": m["recall"], "tnr": m["tnr"], "tp": tp, "fp": fp,
        "tn": tn, "fn": fn, "pred_pos_rate": round((tp + fp) / len(y_te), 5),
    }


def summarize_model(
    model_id: str, family: str, n_features: int,
    p_all: np.ndarray, data: Mapping[str, Any], notes: str,
) -> dict[str, Any]:
    """Tune thresholds on val and compute locked-test metrics and ops."""
    y, sp = data["y"], data["sp"]
    tr, va, te = sp == 0, sp == 1, sp == 2
    ths = tune_operating_thresholds(y[va], p_all[va])
    tau = ths["balanced"]
    ops = valmap(lambda t: _eval_one_op(y[te], p_all[te], t), ths)
    return {
        "model_id": model_id, "family": family, "n_features": n_features,
        "notes": notes, "val_tuned_thresholds": ths,
        "train": full_split_metrics(y[tr], p_all[tr], tau),
        "val": full_split_metrics(y[va], p_all[va], tau),
        "test": full_split_metrics(y[te], p_all[te], tau),
        "operating_points_test": ops,
    }


def fit_logreg_probs(
    F: np.ndarray, y: np.ndarray, tr: np.ndarray,
    class_weight: str | None = None,
) -> np.ndarray:
    """Fit LogisticRegression(alpha=1.0) strictly on train, return probs."""
    clf = LogisticRegression(
        alpha=1.0, class_weight=class_weight, max_iter=500, random_state=42,
    )
    clf.fit(F[tr], y[tr])
    return clf.predict_proba(F)[:, 1].astype(np.float32)


def fit_xgb_exact_probs(
    F: np.ndarray, y: np.ndarray, tr: np.ndarray,
) -> np.ndarray:
    """Fit un-reweighted shallow XGBoost (tree_method=exact) on train."""
    dtr = xgb.DMatrix(F[tr], label=y[tr])
    dall = xgb.DMatrix(F)
    bst = xgb.train(XGB_EXACT_PARAMS, dtr, num_boost_round=XGB_NUM_ROUNDS)
    return np.asarray(bst.predict(dall), dtype=np.float32)


def _apply_ga_step(
    cur_pol: dict[str, Any], p_cur: np.ndarray, gen: Mapping[str, Any],
    data: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]], memo: dict[str, np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    nxt_pol = apply_policy_diff(cur_pol, gen["diff"])
    Fg, _ = eval_soa_matrix(nxt_pol, data["X"], prompts, heads, memo)
    tr, tg = data["sp"] == 0, gen["tree_genes"]
    step = fit_stability_residual_step(
        Fg[tr], data["y"][tr], p_cur, Fg, tr, max_depth=int(tg["max_depth"]),
        min_leaf=int(tg["min_leaf"]), eta=float(tg["eta"]),
    )
    return nxt_pol, step["p_new"]


def replay_ga_v62_stack(
    pol50: Mapping[str, Any], F50: np.ndarray, data: Mapping[str, Any],
    prompts: Mapping[str, np.ndarray], heads: Mapping[str, Mapping[str, Any]],
    memo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Replay exact v50 LogReg baseline + 11 accepted GA residual trees."""
    ga = json.loads(RES_GA.read_text(encoding="utf-8"))
    tr = data["sp"] == 0
    clf50 = LogisticRegression(alpha=1.0, max_iter=300, random_state=42)
    clf50.fit(F50[tr], data["y"][tr])
    p_v50 = clf50.predict_proba(F50)[:, 1].astype(np.float32)
    cur_pol, p_cur = dict(pol50), p_v50
    for gen in ga["generations"]:
        if gen["accepted"]:
            cur_pol, p_cur = _apply_ga_step(
                cur_pol, p_cur, gen, data, prompts, heads, memo,
            )
    return p_v50, p_cur, ga


def verify_ga_replay_parity(
    m_v50: Mapping[str, Any], m_v62: Mapping[str, Any],
    ga_json: Mapping[str, Any],
) -> dict[str, bool]:
    """Assert exact parity with goemotions_ga_continuation.json metrics."""
    keys = ("roc_auc", "pr_auc", "f1", "precision", "recall", "tnr", "log_loss")
    rep50 = ga_json["baseline_v50_metrics"]["test"]
    rep62 = ga_json["final_ga_metrics"]["test"]
    ok50 = all(m_v50["test"][k] == rep50[k] for k in keys)
    ok62 = all(m_v62["test"][k] == rep62[k] for k in keys)
    assert ok50, f"v50 baseline mismatch: {m_v50['test']} vs {rep50}"
    assert ok62, f"GA v62 replay mismatch: {m_v62['test']} vs {rep62}"
    return {"v50_baseline_exact_match": ok50, "ga_v62_replay_exact_match": ok62}


def build_oof_256d_head(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (full_train_probs, oof_train_plus_full_valtest_probs)."""
    tr_idx = np.flatnonzero(tr)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_oof = np.zeros(len(y), dtype=np.float32)
    for fi_tr, fi_va in skf.split(X[tr_idx], y[tr_idx]):
        clf = LogisticRegression(alpha=1.0, max_iter=500, random_state=42)
        clf.fit(X[tr_idx[fi_tr]], y[tr_idx[fi_tr]])
        p_oof[tr_idx[fi_va]] = clf.predict_proba(X[tr_idx[fi_va]])[:, 1]
    p_full = fit_logreg_probs(X, y, tr, class_weight=None)
    p_oof[~tr] = p_full[~tr]
    return p_full, p_oof


def _score_heads_block(
    X_rows: np.ndarray, head_map: Mapping[str, Mapping[str, Any]],
    head_names: Sequence[str],
) -> np.ndarray:
    """Score X_rows against contrastive heads via sigmoid(X @ w + b)."""
    cols = [
        _sigmoid(X_rows @ head_map[h]["w"] + float(head_map[h]["b"]))
        for h in head_names
    ]
    return np.column_stack(cols).astype(np.float32)


def build_oof_sibling_heads(
    data: Mapping[str, Any], full_heads: Mapping[str, Mapping[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    """Build 5-fold OOF matrix for all 8 sibling-contrast heads on train."""
    X, y, l28, sp = data["X"], data["y"], data["l28"], data["sp"]
    tr = sp == 0
    tr_idx = np.flatnonzero(tr)
    h_names = [spec[0] for spec in HEAD_BOUNDARY_SPECS]
    H = np.zeros((len(y), len(h_names)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fi_tr, fi_va in skf.split(X[tr_idx], y[tr_idx]):
        sp_fold = np.ones(len(y), dtype=np.int64)
        sp_fold[tr_idx[fi_tr]] = 0
        h_fold = fit_train_contrastive_heads(X, y, l28, sp_fold)
        H[tr_idx[fi_va]] = _score_heads_block(X[tr_idx[fi_va]], h_fold, h_names)
    H[~tr] = _score_heads_block(X[~tr], full_heads, h_names)
    return H, h_names


def _rj(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def load_reference_benchmarks() -> dict[str, Any]:
    """Pull GoEmotions Anger reference results from existing JSON files."""
    v50, fit, pos = _rj(RES_V50), _rj(RES_FIT_REF), _rj(RES_POS_REF)
    pt = pos["tasks"]["goemotions_anger"]
    return {
        "prosocial_v50_50iter_reported": {
            "source": _rel(RES_V50), "n_accepted": v50["meta"]["n_accepted"],
            "n_iterations": v50["meta"]["n_iterations"],
            "metrics": v50["iterations"][-1]["metrics"],
        },
        "benchmark_apo_plus_fitted_heads": {
            "source": _rel(RES_FIT_REF),
            "goemotions_anger": fit["goemotions_anger"],
        },
        "benchmark_goemotions_positive_apo": {
            "source": _rel(RES_POS_REF), "logreg_val_c": pt["logreg_val_c"],
            "xgb_c99_cel": pt["xgb_c99_cel"],
            "legacy_baselines": pos["legacy_baselines"]["goemotions_anger"],
        },
    }


def _summarize_specs(
    specs: Sequence[tuple[str, str, int, np.ndarray, str]],
    data: Mapping[str, Any],
) -> list[dict[str, Any]]:
    return [summarize_model(s[0], s[1], s[2], s[3], data, s[4]) for s in specs]


def _eval_policy_models(
    data: Mapping[str, Any], prompts: Mapping[str, np.ndarray],
    heads: Mapping[str, Mapping[str, Any]],
    pol50: Mapping[str, Any], pol62: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, bool]]:
    """Evaluate v62 (GA stack, LR, XGB) and v50 (LR baseline)."""
    memo, tr, y = {}, data["sp"] == 0, data["y"]
    F50, _ = eval_soa_matrix(pol50, data["X"], prompts, heads, memo)
    F62, f62 = eval_soa_matrix(pol62, data["X"], prompts, heads, memo)
    p50, p62, ga = replay_ga_v62_stack(pol50, F50, data, prompts, heads, memo)
    n62 = len(f62)
    p_lr, p_xgb = fit_logreg_probs(F62, y, tr), fit_xgb_exact_probs(F62, y, tr)
    specs = (
        ("ga_v62_residual_stack", "policy_v62", n62, p62, "GA v62 11-step."),
        ("ga_v62_logreg", "policy_v62", n62, p_lr, "v62 26 SoA -> LogReg."),
        ("ga_v62_xgb_exact", "policy_v62", n62, p_xgb, "v62 -> XGB(exact)."),
        ("prosocial_v50_logreg", "policy_v50", F50.shape[1], p50, "v50 LR."),
    )
    out = _summarize_specs(specs, data)
    return out, F62, verify_ga_replay_parity(out[3], out[0], ga)


def _eval_single_256d_models(
    data: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Evaluate full-256d LogReg (alpha=1.0 and balanced) and return OOF."""
    X, y, tr = data["X"], data["y"], data["sp"] == 0
    p256, p256_oof = build_oof_256d_head(X, y, tr)
    p_bal = fit_logreg_probs(X, y, tr, class_weight="balanced")
    specs = (
        ("fitted_256d_logreg_alpha1", "fitted_head", X.shape[1], p256,
         "Full-256d LogReg(alpha=1.0) on train embeddings."),
        ("fitted_256d_logreg_balanced", "fitted_head", X.shape[1], p_bal,
         "Full-256d LogReg(alpha=1.0, class_weight=balanced)."),
    )
    return _summarize_specs(specs, data), p256_oof


def _eval_stacked_fitted_models(
    data: Mapping[str, Any], heads: Mapping[str, Mapping[str, Any]],
    F62: np.ndarray, p256_oof: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate 8-head sibling OOF stacks and v62 + 256d OOF hybrids."""
    y, tr = data["y"], data["sp"] == 0
    H, h_names = build_oof_sibling_heads(data, heads)
    F_hyb = np.column_stack([F62, p256_oof]).astype(np.float32)
    nh, nf = len(h_names), F_hyb.shape[1]
    specs = (
        ("fitted_sibling_8heads_oof_logreg", "fitted_sibling_stack", nh,
         fit_logreg_probs(H, y, tr), "8 sibling heads OOF -> LogReg."),
        ("fitted_sibling_8heads_oof_xgb", "fitted_sibling_stack", nh,
         fit_xgb_exact_probs(H, y, tr), "8 sibling heads OOF -> XGB(exact)."),
        ("hybrid_v62_plus_256d_oof_logreg", "hybrid_policy_plus_fitted", nf,
         fit_logreg_probs(F_hyb, y, tr), "v62 + 256d OOF -> LogReg."),
        ("hybrid_v62_plus_256d_oof_xgb", "hybrid_policy_plus_fitted", nf,
         fit_xgb_exact_probs(F_hyb, y, tr), "v62 + 256d OOF -> XGB(exact)."),
    )
    return _summarize_specs(specs, data)


def build_summary_rows(models: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Create compact flat comparison table rows on locked test."""
    return [
        {"model_id": m["model_id"], "family": m["family"],
         "n_features": m["n_features"],
         "tau_balanced": m["val_tuned_thresholds"]["balanced"], **m["test"]}
        for m in models
    ]


def _build_meta(sp: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    return {
        "dataset": _rel(EMB_NPZ), "target": "goemotions_anger (col 2)",
        "splits": {
            "train_n": int((sp == 0).sum()), "train_pos": int(y[sp == 0].sum()),
            "val_n": int((sp == 1).sum()), "val_pos": int(y[sp == 1].sum()),
            "test_n": int((sp == 2).sum()), "test_pos": int(y[sp == 2].sum()),
        },
        "xgb_params": {**XGB_EXACT_PARAMS, "num_boost_round": XGB_NUM_ROUNDS},
        "operating_point_targets": {
            "balanced": "max val F1 over [0.05..0.95]",
            "high_precision": f"max val recall s.t. prec >= {HP_TARGET_PREC}",
            "high_recall": f"max val prec s.t. rec >= {HR_TARGET_REC}",
        },
    }


def build_comparison_report() -> dict[str, Any]:
    """Run full leak-free comparison and assemble structured report dict."""
    data = load_goemotions_npz()
    prompts, heads, pol50, pol62 = load_policies_and_heads(data)
    pol_m, F62, parity = _eval_policy_models(data, prompts, heads, pol50, pol62)
    s256_m, p_oof = _eval_single_256d_models(data)
    stk_m = _eval_stacked_fitted_models(data, heads, F62, p_oof)
    all_m = pol_m + s256_m + stk_m
    audit = {
        "strict_train_fit_only": True, "strict_val_threshold_tuning_only": True,
        "locked_test_n": int((data["sp"] == 2).sum()), "oof_folds_on_train": 5,
        **parity,
    }
    return {
        "meta": _build_meta(data["sp"], data["y"]), "leakage_audit": audit,
        "summary_table_locked_test": build_summary_rows(all_m),
        "models": {m["model_id"]: m for m in all_m},
        "reference_benchmarks": load_reference_benchmarks(),
    }


def print_comparison_table(report: Mapping[str, Any]) -> None:
    hdr = (
        f"{'Model':32s} {'AUC':>7s} {'PR':>7s} {'F1':>7s} {'Prec':>7s} "
        f"{'Rec':>7s} {'TNR':>7s} {'LL':>8s} {'Brier':>7s} {'ECE':>7s}"
    )
    print(f"{hdr}\n{'-' * len(hdr)}")
    for r in report["summary_table_locked_test"]:
        print(
            f"{r['model_id']:32s} {r['roc_auc']:7.5f} {r['pr_auc']:7.5f} "
            f"{r['f1']:7.5f} {r['precision']:7.5f} {r['recall']:7.5f} "
            f"{r['tnr']:7.5f} {r['log_loss']:8.6f} "
            f"{r['brier_score']:7.5f} {r['ece']:7.5f}",
        )


def main() -> None:
    report = build_comparison_report()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_comparison_table(report)
    print(f"\nExported {OUT_JSON}")


if __name__ == "__main__":
    main()
