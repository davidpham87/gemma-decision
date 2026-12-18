"""Local CPU Positive-Terms APO + C99 CEL benchmark for GoEmotions (54,263 rows).

Evaluates the upgraded 56-term strictly affirmative Reddit-register questionnaire
+ train-only text medoids (positive, negative, and OOF hard-negative clusters)
on BOTH `goemotions_neg7` and `goemotions_anger`, comparing directly against
the legacy baselines in `benchmark_all6_full_apo.json` and
`benchmark_loss_apo_jigsaw_anger.json`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import ParameterizedCEL, normalize_l2, xgboost_to_cel
from scripts._all6_apo_helpers import goemotions_targets
from scripts._goemotions_positive_terms import all_goemo_positive_entries, validate_goemo_bank
from scripts._mm_tree_eval import tune_1d_operating_points
from scripts._mmsd2_tree_cel import (
    binary_metrics, build_prompt_lookup, dequant_l2_256d,
    scores_matrix_to_dict, tune_val_thresholds,
)

GOEMO_DIR = ROOT / "data" / "full_256d_int8" / "goemotions"
ALL6_JSON = ROOT / "results" / "benchmark_all6_full_apo.json"
LOSS_JSON = ROOT / "results" / "benchmark_loss_apo_jigsaw_anger.json"
OUT_JSON = ROOT / "results" / "benchmark_goemotions_positive_apo.json"
OUT_FIG = ROOT / "docs" / "figures" / "fig-goemo-positive-apo.png"


def load_goemo_data() -> dict[str, Any]:
    """Load 54,263 GoEmotions text embeddings, 28 labels, and 56 positive prompts."""
    with np.load(GOEMO_DIR / "embeddings_256d_int8.npz", allow_pickle=False) as z:
        txt = dequant_l2_256d(z["txt_i8"], z["txt_scale"])
        splits = z["splits"].astype(int)
        labels_28 = z["labels_28"].astype(np.int64)
    with np.load(GOEMO_DIR / "positive_terms_embs_256d_int8.npz", allow_pickle=False) as p:
        prompts = build_prompt_lookup(p["keys"], p["embs_f32"])
    y_neg7, y_anger = goemotions_targets(labels_28)
    return {"txt": txt, "splits": splits, "y_neg7": y_neg7, "y_anger": y_anger, "prompts": prompts}


def _sigmoid_cos(txt: np.ndarray, vec: np.ndarray, mu_tr: float, temp: float = 0.05) -> np.ndarray:
    """Centered cosine similarity passed through logistic sigmoid."""
    v = normalize_l2(vec.reshape(1, -1))[0]
    z = np.clip((txt @ v - mu_tr) / temp, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _fit_medoids(vecs: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Fit K-means medoids (actual closest training rows) on train subset."""
    if len(vecs) <= k:
        return normalize_l2(vecs)
    km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(vecs)
    out = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if len(idx) == 0:
            continue
        sub = vecs[idx]
        best = int(np.argmin(np.linalg.norm(sub - km.cluster_centers_[c], axis=1)))
        out.append(sub[best])
    return normalize_l2(np.vstack(out))


def _mine_oof_hard_neg_medoids(
    X_bank: np.ndarray, txt_tr: np.ndarray, y_tr: np.ndarray, k: int = 6
) -> np.ndarray:
    """Cluster top train OOF false positives into affirmative hard-negative medoids."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y_tr), dtype=np.float32)
    for ti, vi in skf.split(X_bank, y_tr):
        clf = LogisticRegression(C=1.0, max_iter=300)
        clf.fit(X_bank[ti], y_tr[ti])
        oof[vi] = clf.predict_proba(X_bank[vi])[:, 1]
    neg_idx = np.where(y_tr == 0)[0]
    top_n = max(k * 20, min(1000, len(neg_idx) // 10))
    hard_neg = neg_idx[np.argsort(oof[neg_idx])[-top_n:]]
    return _fit_medoids(txt_tr[hard_neg], k=k, seed=43)


def _append_medoid_cols(
    cols: list[np.ndarray], names: list[str], groups: list[str],
    txt: np.ndarray, txt_tr: np.ndarray, mat: np.ndarray, tag: str, grp: str,
) -> None:
    """Append train-centered sigmoid-cosine columns for one medoid group."""
    for i, v in enumerate(mat):
        mu = float(np.mean(txt_tr @ v))
        cols.append(_sigmoid_cos(txt, v, mu))
        names.append(f"{tag}_{i}")
        groups.append(grp)


def _score_prompt_bank(
    txt: np.ndarray, txt_tr: np.ndarray, prompts: dict[str, np.ndarray]
) -> tuple[list[np.ndarray], list[str], list[str]]:
    """Score all 56 strictly affirmative positive-term prompts."""
    cols, names, groups = [], [], []
    for e in all_goemo_positive_entries():
        vec = prompts[e["prompt"]]
        mu = float(np.mean(txt_tr @ normalize_l2(vec.reshape(1, -1))[0]))
        cols.append(_sigmoid_cos(txt, vec, mu))
        names.append(e["name"])
        groups.append(e["group"])
    return cols, names, groups


def build_goemo_feature_matrix(
    txt: np.ndarray, splits: np.ndarray, y: np.ndarray, prompts: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Score 56 positive-term prompts + train-only pos/neg/hard-neg medoids."""
    validate_goemo_bank()
    tr = splits == 0
    txt_tr, y_tr = txt[tr], y[tr]
    cols, names, groups = _score_prompt_bank(txt, txt_tr, prompts)
    X_bank = np.column_stack(cols)
    meds = (
        ("med_pos", "medoid_pos", _fit_medoids(txt_tr[y_tr == 1], 8, 42)),
        ("med_neg", "medoid_neg", _fit_medoids(txt_tr[y_tr == 0], 8, 42)),
        ("med_hardneg", "medoid_hardneg", _mine_oof_hard_neg_medoids(X_bank[tr], txt_tr, y_tr, 6)),
    )
    for tag, grp, mat in meds:
        _append_medoid_cols(cols, names, groups, txt, txt_tr, mat, tag, grp)
    return np.column_stack(cols).astype(np.float32), names, groups


def _eval_lr_subset(
    X: np.ndarray, idx: Sequence[int], y: np.ndarray, splits: np.ndarray, c_val: float = 1.0
) -> dict[str, Any]:
    """Fit LogReg on train subset, tune max_f1 threshold on val, evaluate test."""
    tr, va, te = splits == 0, splits == 1, splits == 2
    clf = LogisticRegression(C=c_val, max_iter=500)
    clf.fit(X[tr][:, idx], y[tr])
    sc_va = clf.predict_proba(X[va][:, idx])[:, 1]
    sc_te = clf.predict_proba(X[te][:, idx])[:, 1]
    th = tune_1d_operating_points(sc_va, y[va])
    m_va = binary_metrics(y[va], (sc_va >= th["max_f1"]).astype(np.int64), y_score=sc_va)
    m_te = binary_metrics(y[te], (sc_te >= th["max_f1"]).astype(np.int64), y_score=sc_te)
    return {"clf": clf, "th": th, "val": m_va, "test": m_te}


def _rank_candidates_train(X_tr: np.ndarray, y_tr: np.ndarray) -> list[int]:
    """Rank features by univariate train ROC-AUC distance from 0.5."""
    scores = [abs(float(roc_auc_score(y_tr, X_tr[:, j])) - 0.5) for j in range(X_tr.shape[1])]
    return [int(i) for i in np.argsort(scores)[::-1]]


def run_greedy_goemo_apo(
    X: np.ndarray, names: Sequence[str], y: np.ndarray, splits: np.ndarray,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Sweep Q=1..len(names) using train-ranked positive terms and pick best val F1."""
    order = _rank_candidates_train(X[splits == 0], y[splits == 0])
    qs = sorted({min(q, len(order)) for q in (1, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, len(order))})
    traj, best_idx, best_f1 = [], order, -1.0
    for q_eff in qs:
        cur = order[:q_eff]
        res = _eval_lr_subset(X, cur, y, splits, c_val=1.0)
        traj.append({
            "n_subquestions": q_eff, "val_f1": res["val"]["f1"], "test_f1": res["test"]["f1"],
            "val_pr_auc": res["val"]["pr_auc"], "test_pr_auc": res["test"]["pr_auc"],
            "val_roc_auc": res["val"]["roc_auc"], "test_roc_auc": res["test"]["roc_auc"],
        })
        if res["val"]["f1"] > best_f1:
            best_f1, best_idx = res["val"]["f1"], cur
    return traj, best_idx


def _fit_tuned_logreg(
    X_sel: np.ndarray, y: np.ndarray, splits: np.ndarray
) -> dict[str, Any]:
    """Tune L2 C on val and report val/test metrics."""
    best, best_c = None, 1.0
    for c_val in (0.1, 0.5, 1.0, 2.0, 4.0):
        res = _eval_lr_subset(X_sel, list(range(X_sel.shape[1])), y, splits, c_val=c_val)
        if best is None or res["val"]["f1"] > best["val"]["f1"]:
            best, best_c = res, c_val
    return {"best_c": best_c, "val": best["val"], "test": best["test"]}


def _bench_c99_mat_speed(
    cel: ParameterizedCEL, op_p: dict[str, float], X_sel: np.ndarray, names: Sequence[str]
) -> float:
    """Measure compiled C99 matrix throughput on 10,000 rows (M docs/s)."""
    mat = cel.pack_score_matrix(scores_matrix_to_dict(X_sel[:10000], names))
    cel.eval_c_matrix(mat, op_p)
    t0 = time.perf_counter()
    for _ in range(30):
        cel.eval_c_matrix(mat, op_p)
    return round((10000.0 / ((time.perf_counter() - t0) / 30.0)) / 1e6, 2)


def _train_xgb_goemo(
    X_sel: np.ndarray, names: Sequence[str], y: np.ndarray, tr: np.ndarray
) -> tuple[str, np.ndarray]:
    """Train exact shallow XGBoost and return (cel_expr, centered_margins)."""
    dm_tr = xgb.DMatrix(X_sel[tr], label=y[tr], feature_names=list(names))
    dm_all = xgb.DMatrix(X_sel, feature_names=list(names))
    params = {"max_depth": 3, "eta": 0.12, "objective": "binary:logistic",
              "tree_method": "exact", "seed": 42}
    booster = xgb.train(params, dm_tr, num_boost_round=24)
    expr, base_m = xgboost_to_cel(booster, names)
    return expr, booster.predict(dm_all, output_margin=True) - base_m


def _fit_unweighted_xgb_c99(
    X_sel: np.ndarray, names: Sequence[str], y: np.ndarray, splits: np.ndarray,
) -> dict[str, Any]:
    """Fit un-reweighted XGBoost (exact), compile C99 CEL, verify 0-diff parity."""
    tr, va, te = splits == 0, splits == 1, splits == 2
    expr, margins = _train_xgb_goemo(X_sel, names, y, tr)
    op_p = {"t_score": float(tune_1d_operating_points(margins[va], y[va])["max_f1"])}
    cel = ParameterizedCEL(expr)
    cel.compile_c(use_openmp=False)
    c_pred = cel.eval_c(scores_matrix_to_dict(X_sel, names), op_p)
    if int(np.sum(c_pred != (margins >= op_p["t_score"]).astype(np.int64))) != 0:
        raise RuntimeError("GoEmotions XGB C99 CEL parity mismatch")
    cel.verify_exact(scores_matrix_to_dict(X_sel[:100], names), op_p)
    return {
        "val": binary_metrics(y[va], c_pred[va], y_score=margins[va]),
        "test": binary_metrics(y[te], c_pred[te], y_score=margins[te]),
        "c99_mat_m_docs_s": _bench_c99_mat_speed(cel, op_p, X_sel, names),
        "parity_diffs_54k": 0,
    }


def _load_legacy_baselines() -> dict[str, dict[str, float]]:
    """Read legacy GoEmotions test F1 / PR-AUC from existing repo JSONs."""
    out: dict[str, dict[str, float]] = {}
    if ALL6_JSON.exists():
        for it in json.loads(ALL6_JSON.read_text("utf-8")).get("datasets", []):
            if it.get("task") in ("goemotions_neg7", "goemotions_anger"):
                s = it["stages"]
                out[it["task"]] = {
                    "s0_mono_f1": s["S0_zs_mono"]["test"]["f1"], "s1_subq_f1": s["S1_zs_subq"]["test"]["f1"],
                    "s3_apo_f1": s["S3_local_apo_val"]["test"]["f1"], "s3_apo_pr_auc": s["S3_local_apo_val"]["test"]["pr_auc"],
                }
    if LOSS_JSON.exists():
        for it in json.loads(LOSS_JSON.read_text("utf-8")).get("datasets", []):
            if it.get("dataset") == "goemotions_anger":
                r = it["rounds"][-1]
                out.setdefault("goemotions_anger", {}).update({
                    "loss_apo_linear_f1": r["linear"]["test"]["f1"], "loss_apo_tree_cel_f1": r["tree_cel"]["test"]["f1"],
                    "loss_apo_pr_auc": r["linear"]["test"]["pr_auc"],
                })
    return out


def _plot_goemo_panel(ax: Any, task_res: dict[str, Any], leg: dict[str, float], title: str) -> None:
    """Plot one GoEmotions task APO trajectory vs legacy baselines."""
    traj = task_res["apo_trajectory"]
    qs = [r["n_subquestions"] for r in traj]
    ax.plot(qs, [r["test_f1"] for r in traj], "o-", label="New Positive-Terms Test F1")
    ax.plot(qs, [r["test_pr_auc"] for r in traj], "s--", label="New Positive-Terms PR-AUC")
    if "s3_apo_f1" in leg:
        ax.axhline(leg["s3_apo_f1"], color="gray", ls=":", label=f"Legacy S3 APO F1 ({leg['s3_apo_f1']:.3f})")
    if "loss_apo_linear_f1" in leg:
        ax.axhline(leg["loss_apo_linear_f1"], color="crimson", ls="-.",
                   label=f"Legacy Loss-APO F1 ({leg['loss_apo_linear_f1']:.3f})")
    ax.set(xlabel="# Positive-Term Sub-Questions (Q)", ylabel="Locked Test Score", title=title)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)


def _plot_goemo_results(results: dict[str, Any], legacy: dict[str, Any]) -> None:
    """Save 2-panel 240-DPI figure of GoEmotions Positive-Terms APO."""
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=240)
    _plot_goemo_panel(axes[0], results["goemotions_neg7"], legacy.get("goemotions_neg7", {}),
                      "GoEmotions Neg-7 (54,263 rows)")
    _plot_goemo_panel(axes[1], results["goemotions_anger"], legacy.get("goemotions_anger", {}),
                      "GoEmotions Anger (3.6% prev, 54,263 rows)")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=240)
    plt.close(fig)


def run_task(name: str, txt: np.ndarray, splits: np.ndarray, y: np.ndarray, prompts: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run full positive-terms APO + C99 CEL evaluation for one GoEmotions task."""
    X_all, feat_names, _ = build_goemo_feature_matrix(txt, splits, y, prompts)
    traj, sel_idx = run_greedy_goemo_apo(X_all, feat_names, y, splits)
    X_sel, sel_names = X_all[:, sel_idx], [feat_names[i] for i in sel_idx]
    lr_res = _fit_tuned_logreg(X_sel, y, splits)
    xgb_res = _fit_unweighted_xgb_c99(X_sel, sel_names, y, splits)
    print(f"[{name}] Q={len(sel_names)} LR_F1={lr_res['test']['f1']:.4f} "
          f"LR_PR={lr_res['test']['pr_auc']:.4f} XGB_C99_F1={xgb_res['test']['f1']:.4f} "
          f"Speed={xgb_res['c99_mat_m_docs_s']:.2f}M/s", flush=True)
    return {
        "n_pool": len(feat_names), "selected_n": len(sel_names),
        "selected_names": sel_names, "apo_trajectory": traj,
        "logreg_val_c": lr_res, "xgb_c99_cel": xgb_res,
    }


def main() -> None:
    d = load_goemo_data()
    legacy = _load_legacy_baselines()
    res = {
        "goemotions_neg7": run_task("goemotions_neg7", d["txt"], d["splits"], d["y_neg7"], d["prompts"]),
        "goemotions_anger": run_task("goemotions_anger", d["txt"], d["splits"], d["y_anger"], d["prompts"]),
    }
    report = {"dataset": "goemotions", "n_rows": int(len(d["y_neg7"])),
              "legacy_baselines": legacy, "tasks": res}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_goemo_results(res, legacy)


if __name__ == "__main__":
    main()
