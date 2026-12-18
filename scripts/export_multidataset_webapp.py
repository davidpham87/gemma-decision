"""Export compact 6-dataset best-model evaluation bundles for the webapp."""

from __future__ import annotations

import argparse, json, math, os, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from cytoolz import valmap
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score, roc_curve

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import evaluate_policy_soa  # noqa: E402
from scripts._all6_apo_helpers import banking77_top10_binary, load_dataset_bundle  # noqa: E402
from scripts._apo_goemotions_helpers import GOEMOTIONS_LABELS  # noqa: E402
from scripts._node_diagnostics_and_loo import _node_choice_labels, _node_midpoint_and_conf, _split_high_low_conf  # noqa: E402
from scripts._resilient_checkpoint import dataset_ckpt_dir, load_checkpoint, write_json_atomic  # noqa: E402
from scripts.apo_ga_continuation import _reconstruct_missing_v50_heads  # noqa: E402
from scripts.apo_goemotions_audit import load_prompt_lookup  # noqa: E402
from scripts.apo_multidataset_1k import ALL_DATASETS, _eval_policy_columns, load_canonical_dataset, tune_smooth_f1_wide  # noqa: E402
from scripts.apo_policy_50iter import fit_train_contrastive_heads  # noqa: E402
from scripts.apo_prosocial_topic_50iter import ALL_PROMPT_PATHS  # noqa: E402
from scripts.compare_latest_vs_fitted_heads import fit_xgb_exact_probs  # noqa: E402

SWEEP_GRID = np.linspace(0.02, 0.98, 41, dtype=np.float64)
AG_CLASSES = ("World", "Sports", "Business", "Sci/Tech")
SQA_CLASSES = ("natural_science", "social_science", "language_science")
JIG_SUBS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")
M_KEYS = ("roc_auc", "pr_auc", "log_loss", "f1", "precision", "recall", "tnr", "best_tau")
MODEL_LABELS = {
    "residual_apo_1k": "Residual APO 1k", "xgb_exact_1k": "XGB-Exact 1k",
    "fitted_head_256d": "Fitted Head 256d",
    "fitted_head_768d_mm": "Fitted Head 768d MM",
    "xgb_v3000": "XGB-Exact v3000 (47j)",
}
DATASET_SPECS = {
    "ag_news": ("AG News", "sci_tech", "text", "Sci/Tech news vs World, Sports, Business"),
    "banking77": ("Banking77", "top10_intents", "text", "Top-10 banking intents vs 67 others"),
    "goemotions": ("GoEmotions", "anger", "text", "Anger vs 27 other Reddit emotions"),
    "jigsaw": ("Jigsaw Toxic", "toxic", "text", "Toxic Wikipedia comments vs benign"),
    "scienceqa_mm": ("ScienceQA MM", "natural_science", "multimodal", "Natural Science (text+image) vs others"),
    "sst2": ("SST-2", "positive", "text", "Positive movie review sentiment vs negative"),
}


def _r(val: float, n: int = 4) -> float:
    f = float(val)
    return 0.0 if (math.isnan(f) or math.isinf(f)) else round(f, n)


def confusion_stats(y_true: np.ndarray, y_pred: np.ndarray, n: int = 4) -> dict[str, Any]:
    """Compute confusion counts and derived classification metrics."""
    yt, yp = np.asarray(y_true, np.int64), np.asarray(y_pred, np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": _r(p, n),
        "recall": _r(r, n), "f1": _r(f1, n), "tnr": _r(tnr, n), "accuracy": _r(acc, n),
    }


def build_threshold_sweep(y_te: np.ndarray, p_te: np.ndarray) -> list[dict[str, Any]]:
    """Evaluate 41 operating thresholds on full locked test split."""
    return [{"tau": _r(float(t), 4), **confusion_stats(y_te, p_te >= t, 4)} for t in SWEEP_GRID]


def _val_grid_prf(y_va: np.ndarray, p_va: np.ndarray) -> list[tuple[float, float, float, float, int]]:
    yt = np.asarray(y_va, np.int64)[None, :]
    grid = np.linspace(0.02, 0.98, 97)
    pr = p_va[None, :] >= grid[:, None]
    tp = np.sum((yt == 1) & pr, axis=1)
    fp = np.sum((yt == 0) & pr, axis=1)
    fn = np.sum((yt == 1) & ~pr, axis=1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return [
        (float(grid[i]), float(prec[i]), float(rec[i]), float(f1[i]), int(tp[i] + fp[i]))
        for i in range(len(grid))
    ]


def tune_presets_on_val(y_va: np.ndarray, p_va: np.ndarray, best_tau: float) -> dict[str, float]:
    """Tune max_f1, high_precision, high_recall, default strictly on val."""
    rows = _val_grid_prf(y_va, p_va)
    valid = [r for r in rows if r[4] >= max(10, int(0.02 * np.sum(y_va == 1)))] or rows
    bp = float(confusion_stats(y_va, p_va >= best_tau, 6)["precision"])
    hp_pool = [r for r in valid if r[1] >= min(0.95, max(0.85, bp + 0.05))]
    hp = (
        max(hp_pool, key=lambda r: (r[2], r[3], r[1]))[0]
        if hp_pool else max(valid, key=lambda r: (r[1], r[3], r[0]))[0]
    )
    hr_pool = [r for r in rows if r[2] >= 0.90] or [r for r in rows if r[2] >= 0.75]
    hr = (
        max(hr_pool, key=lambda r: (r[1], r[3], -r[0]))[0]
        if hr_pool else max(rows, key=lambda r: (r[2], r[1]))[0]
    )
    return {
        "max_f1": _r(np.clip(best_tau, 0.02, 0.98)),
        "high_precision": _r(np.clip(hp, 0.02, 0.98)),
        "high_recall": _r(np.clip(hr, 0.02, 0.98)), "default": 0.5,
    }


def downsample_curve(xs: np.ndarray, ys: np.ndarray, n_pts: int = 40) -> list[list[float]]:
    """Resample monotonic curve coordinates to <= n_pts [x, y] pairs."""
    if len(xs) == 0:
        return [[0.0, 0.0], [1.0, 1.0]]
    idx = np.unique(np.linspace(0, len(xs) - 1, min(len(xs), n_pts)).round().astype(int))
    return [[_r(xs[i]), _r(ys[i])] for i in idx]


def build_roc_pr_curves(
    y_te: np.ndarray, p_te: np.ndarray, n_pts: int = 40,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute compact ROC [fpr, tpr] and PR [recall, precision] curves."""
    fpr, tpr, _ = roc_curve(y_te, p_te)
    prec, rec, _ = precision_recall_curve(y_te, p_te)
    ord_r = np.argsort(rec, kind="mergesort")
    return downsample_curve(fpr, tpr, n_pts), downsample_curve(rec[ord_r], prec[ord_r], n_pts)


def build_calibration_bins(y_te: np.ndarray, p_te: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    """Compute equal-width calibration bins over [0, 1] with finite values."""
    pr = np.clip(np.asarray(p_te, np.float64), 0.0, 1.0)
    yt = np.asarray(y_te, np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (pr >= lo) & (pr <= hi if i == n_bins - 1 else pr < hi)
        c = int(np.sum(m))
        bins.append({
            "bin_lo": _r(lo), "bin_hi": _r(hi),
            "mean_pred": _r(float(np.mean(pr[m])) if c else 0.5 * (lo + hi)),
            "frac_pos": _r(float(np.mean(yt[m])) if c else 0.0), "count": c,
        })
    return bins


def build_model_entry(
    mid: str, label: str, y_va: np.ndarray, p_va: np.ndarray,
    y_te: np.ndarray, p_te: np.ndarray, best_tau: float,
) -> dict[str, Any]:
    """Assemble full per-model metrics, presets, sweep, curves, calibration."""
    pc = np.clip(np.asarray(p_te, np.float64), 1e-6, 1.0 - 1e-6)
    st = confusion_stats(y_te, p_te >= best_tau, n=5)
    roc_c, pr_c = build_roc_pr_curves(y_te, p_te)
    metrics = {
        "roc_auc": _r(roc_auc_score(y_te, p_te), 5),
        "pr_auc": _r(average_precision_score(y_te, p_te), 5),
        "log_loss": _r(log_loss(y_te, pc), 5), "best_tau": _r(best_tau),
        **{k: st[k] for k in ("f1", "precision", "recall", "tnr", "accuracy")},
    }
    return {
        "id": mid, "label": label, "metrics": metrics,
        "presets": tune_presets_on_val(y_va, p_va, best_tau),
        "threshold_sweep": build_threshold_sweep(y_te, p_te),
        "roc_curve": roc_c, "pr_curve": pr_c, "calibration": build_calibration_bins(y_te, p_te),
    }


def fit_linear_explainer(F_tr: np.ndarray, y_tr: np.ndarray, feat_ids: Sequence[str]) -> dict[str, Any]:
    """Fit train-only standardized L2 logistic explainer for live What-If."""
    means = np.mean(F_tr, axis=0).astype(np.float64)
    raw_s = np.std(F_tr, axis=0).astype(np.float64)
    stds = np.where(raw_s > 1e-6, raw_s, 1.0)
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42)
    clf.fit((F_tr.astype(np.float64) - means) / stds, y_tr)
    return {
        "intercept": _r(float(clf.intercept_[0])), "feature_ids": list(feat_ids),
        "weights": [_r(w) for w in clf.coef_[0]],
        "means": [_r(m) for m in means], "stds": [_r(s) for s in stds],
    }


def compute_quadrants(s_tr: np.ndarray, s_te: np.ndarray, y_te: np.ndarray) -> dict[str, dict[str, Any]]:
    """Compute zero-leakage 2x2 score quadrants using train midpoint/span."""
    mid, conf = _node_midpoint_and_conf(s_tr, s_te)
    ph, pl = _split_high_low_conf(np.flatnonzero(s_te >= mid), conf)
    nh, nl = _split_high_low_conf(np.flatnonzero(s_te < mid), conf)
    bkt = lambda ix: {"count": int(len(ix)), "pos_rate": _r(float(np.mean(y_te[ix])) if len(ix) else 0.0)}
    return {"high_pos": bkt(ph), "low_pos": bkt(pl), "low_neg": bkt(nl), "high_neg": bkt(nh)}


def build_judgment_entries(
    pol: Mapping[str, Any], expl: Mapping[str, Any],
    F_tr: np.ndarray, F_te: np.ndarray, y_te: np.ndarray, dmod: str,
) -> list[dict[str, Any]]:
    """Build judgment metadata, weights, univariate AUC, and 2x2 quadrants."""
    out: list[dict[str, Any]] = []
    for j, fid in enumerate(expl["feature_ids"]):
        nd = pol["judgments"][fid]
        pos_l, neg_l = _node_choice_labels(nd)
        out.append({
            "id": fid, "kind": str(nd["kind"]), "modality": str(nd.get("modality", dmod)),
            "question": str(nd.get("question", fid)), "pos_label": pos_l, "neg_label": neg_l,
            "linear_weight": expl["weights"][j],
            "univariate_auc": _r(roc_auc_score(y_te, F_te[:, j])),
            "quadrants": compute_quadrants(F_tr[:, j], F_te[:, j], y_te),
        })
    return out


def _pack_milestone(it: int, entry: Mapping[str, Any]) -> dict[str, Any]:
    rt, xt = entry["residual_test"], entry["xgb_exact_test"]
    return {
        "iter": int(it), "n_judgments": int(entry["n_judgments"]),
        "res_roc_auc": _r(rt["roc_auc"], 5), "res_pr_auc": _r(rt["pr_auc"], 5),
        "res_log_loss": _r(rt["log_loss"], 5), "res_f1": _r(rt["f1"], 5),
        "xgb_roc_auc": _r(xt["roc_auc"], 5), "xgb_log_loss": _r(xt["log_loss"], 5),
    }


def extract_milestones(
    report: Mapping[str, Any], v3k: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract sorted 1k milestones plus optional 1500..3000 continuation."""
    ms = report.get("milestones", {})
    rows = [_pack_milestone(int(k[1:]), ms[k]) for k in ("v0", "v250", "v500", "v750", "v1000") if k in ms]
    if v3k is not None:
        m3 = v3k.get("milestone_metrics", {})
        rows.extend(_pack_milestone(int(k[1:]), m3[k]) for k in ("v1500", "v2000", "v2500", "v3000") if k in m3)
    return rows


def fit_train_pca_2d(X_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Fit 2D PCA strictly on train embeddings and map test to [-1, 1]."""
    pca = PCA(n_components=2, random_state=42)
    z_tr, z_te = pca.fit_transform(X_tr), pca.transform(X_te)
    lo, hi = np.percentile(z_tr, 1, axis=0), np.percentile(z_tr, 99, axis=0)
    span = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    return np.clip(2.0 * (z_te - lo) / span - 1.0, -1.0, 1.0).astype(np.float32)


def _take_unique(cands: Sequence[int], seen: set[int], quota: int, tag: str) -> list[tuple[int, str]]:
    picked: list[tuple[int, str]] = []
    for idx in cands:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            picked.append((i, tag))
            if len(picked) >= quota:
                break
    return picked


def select_curated_indices(
    y_te: np.ndarray, p_best: np.ndarray, p_apo: np.ndarray,
    p_fit: np.ndarray, tau: float, n_total: int = 200,
) -> list[tuple[int, str]]:
    """Curate 200 diverse locked-test indices across 5 diagnostic slices."""
    yt, seen = np.asarray(y_te, np.int64), set()
    neg, pos = np.flatnonzero(yt == 0), np.flatnonzero(yt == 1)
    plan = (
        (np.argsort(-np.abs(p_apo - p_fit)), 50, "disagreement"),
        (neg[np.argsort(-p_best[neg])], 40, "hard_fp"),
        (pos[np.argsort(p_best[pos])], 40, "hard_fn"),
        (pos[np.argsort(-p_best[pos])], 35, "tp"),
        (neg[np.argsort(p_best[neg])], 35, "tn"),
    )
    out: list[tuple[int, str]] = []
    for order, q, tag in plan:
        out.extend(_take_unique(order, seen, q, tag))
    if len(out) < min(n_total, len(yt)):
        out.extend(_take_unique(np.argsort(np.abs(p_best - tau)), seen, n_total - len(out), "disagreement"))
    return out[:n_total]


def _format_label_and_text(
    ds: str, bundle: Mapping[str, Any], gidx: int, tidx: int,
    audit_texts: Mapping[int, str], top10: frozenset[int],
) -> tuple[str, str]:
    if ds == "goemotions":
        info = ", ".join(GOEMOTIONS_LABELS[c] for c in np.flatnonzero(bundle["labels_28"][gidx] > 0)) or "neutral"
        return info, (audit_texts.get(tidx) or f"[GoEmotions test #{tidx}] {info}")[:220]
    if ds == "jigsaw":
        info = ", ".join(JIG_SUBS[c] for c in np.flatnonzero(bundle["labels_6"][gidx] > 0)) or "benign"
        return info, f"Jigsaw test #{tidx} - Subtypes: {info}"
    cid = int(bundle["labels"][gidx])
    if ds == "ag_news":
        return AG_CLASSES[cid], f"AG News test #{tidx} - Category: {AG_CLASSES[cid]}"
    if ds == "banking77":
        tag = "top-10 target" if cid in top10 else "other intent"
        return f"intent_{cid} ({tag})", f"Banking77 test #{tidx} - #{cid} ({tag})"
    if ds == "scienceqa_mm":
        return f"{SQA_CLASSES[cid]} [text+image]", f"ScienceQA MM test #{tidx} - {SQA_CLASSES[cid]}"
    lbl = "positive" if cid > 0 else "negative"
    return lbl, f"SST-2 test #{tidx} - Sentiment: {lbl}"


def build_eval_samples(
    ds: str, bundle: Mapping[str, Any], te_global: np.ndarray,
    y_te: np.ndarray, coords: np.ndarray, F_te: np.ndarray,
    probs_te: Mapping[str, np.ndarray], picked: Sequence[tuple[int, str]],
    audit_texts: Mapping[int, str], top10: frozenset[int],
) -> list[dict[str, Any]]:
    """Format 200 curated test samples with 2D coords, probs, and scores."""
    rows: list[dict[str, Any]] = []
    for sid, (tidx, slc) in enumerate(picked):
        info, txt = _format_label_and_text(ds, bundle, int(te_global[tidx]), tidx, audit_texts, top10)
        rows.append({
            "id": sid, "test_idx": int(tidx), "y_true": int(y_te[tidx]),
            "slice": slc, "label_info": info, "text": txt,
            "x2d": _r(float(coords[tidx, 0])), "y2d": _r(float(coords[tidx, 1])),
            "probs": {m: _r(float(p[tidx])) for m, p in probs_te.items()},
            "scores": [_r(float(v)) for v in F_te[tidx]],
        })
    return rows


def _fit_logreg_probs(X: np.ndarray, y: np.ndarray, tr: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(alpha=1.0, max_iter=300, random_state=42).fit(X[tr], y[tr])
    return clf.predict_proba(X)[:, 1].astype(np.float32)


def _eval_goemotions_v3000(ctx: Mapping[str, Any], bundle: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    pol3 = json.loads((_ROOT / "policies/goemotions_anger_3000iter.json").read_text("utf-8"))
    prompts = load_prompt_lookup(ALL_PROMPT_PATHS)
    heads = fit_train_contrastive_heads(ctx["X"], ctx["y"], bundle["labels_28"], ctx["sp"])
    tr, va = ctx["sp"] == 0, ctx["sp"] == 1
    _reconstruct_missing_v50_heads(pol3, heads, ctx["X"][tr], ctx["y"][tr], prompts)
    soa = evaluate_policy_soa(pol3, ctx["X"], prompts, heads, memo={}, dataset_tag="goemo_v3000")
    F = np.column_stack([soa["columns"][f] for f in pol3["decisions"]["features"]]).astype(np.float32)
    p_xgb = fit_xgb_exact_probs(F, ctx["y"], tr)
    return p_xgb, tune_smooth_f1_wide(ctx["y"][va], p_xgb[va])


def _load_audit_texts(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for key in ("audit_points", "continuous_loss_examples"):
        for row in doc.get(key, []):
            if "test_idx" in row and row.get("text"):
                out[int(row["test_idx"])] = str(row["text"])
    return out


def _write_json_compact(path: Path, payload: Mapping[str, Any]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return len(raw.encode("utf-8"))


def _compute_dataset_models(
    ds: str, ctx: Mapping[str, Any], bundle: Mapping[str, Any],
    pol: Mapping[str, Any], p_res: np.ndarray, tau_res: float,
) -> tuple[dict[str, tuple[np.ndarray, float]], np.ndarray, list[str]]:
    tr, va, y = ctx["sp"] == 0, ctx["sp"] == 1, ctx["y"]
    cols, _, _ = _eval_policy_columns(pol, ctx)
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    p_xgb, p_fit = fit_xgb_exact_probs(F, y, tr), _fit_logreg_probs(ctx["X"], y, tr)
    raw = {
        "residual_apo_1k": (p_res, tau_res),
        "xgb_exact_1k": (p_xgb, tune_smooth_f1_wide(y[va], p_xgb[va])),
        "fitted_head_256d": (p_fit, tune_smooth_f1_wide(y[va], p_fit[va])),
    }
    if ds == "scienceqa_mm":
        p768 = _fit_logreg_probs(np.hstack([ctx["modalities"][k] for k in ("txt", "img", "mm")]), y, tr)
        raw["fitted_head_768d_mm"] = (p768, tune_smooth_f1_wide(y[va], p768[va]))
    if ds == "goemotions":
        raw["xgb_v3000"] = _eval_goemotions_v3000(ctx, bundle)
    return raw, F, feats


def build_manifest_row(ds_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact summary row for catalog.json from a dataset bundle."""
    meta, models = ds_doc["meta"], ds_doc["models"]
    bid = meta["best_model_id"]
    proj = lambda m: {"label": m["label"], **{k: m["metrics"][k] for k in M_KEYS}}
    return {
        "id": meta["id"], "name": meta["name"], "target_name": meta["target_name"],
        "modality": meta["modality"], "data_url": f"./data/datasets/{meta['id']}.json",
        "splits": meta["splits"], "best_model_id": bid,
        "best_model_label": models[bid]["label"], "n_judgments": meta["n_judgments"],
        "n_eval_samples": len(ds_doc["eval_samples"]), "models": valmap(proj, models),
    }


def _build_models_and_best(
    raw_models: Mapping[str, tuple[np.ndarray, float]], ctx: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], str]:
    va, te = ctx["sp"] == 1, ctx["sp"] == 2
    y_va, y_te, order = ctx["y"][va], ctx["y"][te], list(raw_models.keys())
    models = {
        m: build_model_entry(m, MODEL_LABELS[m], y_va, p[va], y_te, p[te], tau)
        for m, (p, tau) in raw_models.items()
    }
    best_id = min(order, key=lambda m: (models[m]["metrics"]["log_loss"], -models[m]["metrics"]["roc_auc"]))
    return models, order, best_id


def _curate_dataset_samples(
    ds: str, ctx: Mapping[str, Any], bundle: Mapping[str, Any],
    raw_m: Mapping[str, tuple[np.ndarray, float]], F: np.ndarray,
    best_id: str, best_tau: float, audit_texts: Mapping[int, str],
) -> list[dict[str, Any]]:
    tr, te = ctx["sp"] == 0, ctx["sp"] == 2
    y_te, probs_te = ctx["y"][te], {m: p[te] for m, (p, _) in raw_m.items()}
    picked = select_curated_indices(
        y_te, probs_te[best_id], probs_te["residual_apo_1k"], probs_te["fitted_head_256d"], best_tau,
    )
    top10 = frozenset(banking77_top10_binary(bundle["labels"], ctx["sp"])[1]) if ds == "banking77" else frozenset()
    coords = fit_train_pca_2d(ctx["X"][tr], ctx["X"][te])
    return build_eval_samples(ds, bundle, np.flatnonzero(te), y_te, coords, F[te], probs_te, picked, audit_texts, top10)


def _assemble_dataset_doc(
    ds: str, ctx: Mapping[str, Any], bundle: Mapping[str, Any], pol: Mapping[str, Any],
    report: Mapping[str, Any], raw_m: Mapping[str, tuple[np.ndarray, float]],
    F: np.ndarray, feats: Sequence[str], audit_texts: Mapping[int, str], v3k: Mapping[str, Any] | None,
) -> dict[str, Any]:
    tr, te = ctx["sp"] == 0, ctx["sp"] == 2
    models, order, best_id = _build_models_and_best(raw_m, ctx)
    expl = fit_linear_explainer(F[tr], ctx["y"][tr], feats)
    judgs = build_judgment_entries(pol, expl, F[tr], F[te], ctx["y"][te], ctx["default_mod"])
    btau = models[best_id]["metrics"]["best_tau"]
    samples = _curate_dataset_samples(ds, ctx, bundle, raw_m, F, best_id, btau, audit_texts)
    nm, tn, mod, desc = DATASET_SPECS[ds]
    meta = {
        "id": ds, "name": nm, "target_name": tn, "target_desc": desc, "modality": mod,
        "splits": ctx["splits"], "best_model_id": best_id, "model_order": order, "n_judgments": len(judgs),
    }
    return {
        "meta": meta, "models": models, "milestones": extract_milestones(report, v3k),
        "judgments": judgs, "linear_explainer": expl, "eval_samples": samples,
    }


def export_one_dataset(
    ds: str, data_root: Path, ckpt_root: Path, out_dir: Path, audit_texts: Mapping[int, str],
) -> tuple[dict[str, Any], int]:
    """Load checkpoint, evaluate models on locked test, and write <ds>.json."""
    cdir = dataset_ckpt_dir(ckpt_root, ds)
    loaded = load_checkpoint(cdir)
    assert loaded is not None, f"Missing checkpoint for {ds} at {cdir}"
    ckpt, p_res, heads = loaded
    report = json.loads((cdir / "final_report.json").read_text("utf-8"))
    ctx, bundle = load_canonical_dataset(ds, data_root), load_dataset_bundle(ds, data_root)
    ctx["heads"] = heads
    raw_m, F, feats = _compute_dataset_models(ds, ctx, bundle, ckpt["policy"], p_res, float(ckpt["tau_cur"]))
    v3p = _ROOT / "results/goemotions_3000iter_evolution.json"
    v3k = json.loads(v3p.read_text("utf-8")) if ds == "goemotions" else None
    doc = _assemble_dataset_doc(ds, ctx, bundle, ckpt["policy"], report, raw_m, F, feats, audit_texts, v3k)
    return build_manifest_row(doc), _write_json_compact(out_dir / f"{ds}.json", doc)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export 6-dataset webapp bundles")
    p.add_argument("--data-root", default=str(_ROOT / "data/full_256d_int8"))
    p.add_argument("--ckpt-root", default=str(_ROOT / "results/multidataset_1k"))
    p.add_argument("--out-dir", default=str(_ROOT / "webapp/public/data/datasets"))
    p.add_argument("--audit-json", default=str(_ROOT / "webapp/public/data/goemotions_audit.json"))
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir, audit_texts = Path(args.out_dir), _load_audit_texts(Path(args.audit_json))
    rows: list[dict[str, Any]] = []
    for ds in ALL_DATASETS:
        row, n_b = export_one_dataset(ds, Path(args.data_root), Path(args.ckpt_root), out_dir, audit_texts)
        rows.append(row)
        bm = row["models"][row["best_model_id"]]
        print(f"[{ds}] {n_b / 1024:.1f} KB | best={row['best_model_id']} AUC={bm['roc_auc']:.5f} LL={bm['log_loss']:.5f}", flush=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json_atomic(out_dir / "catalog.json", {"generated_at": ts, "datasets": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
