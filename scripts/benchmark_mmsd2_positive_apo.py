"""Local CPU Positive-Terms APO + C99 ParameterizedCEL + Multi-Token Eval."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json, sys, time
from pathlib import Path
from typing import Any, Callable, Sequence
import matplotlib, numpy as np, xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import (
    CompiledSchema, ParameterizedCEL, normalize_l2, xgboost_to_cel,
)
from scripts._mm_tree_eval import tune_1d_operating_points
from scripts._mmsd2_positive_terms import all_positive_term_entries, lint_positive_term
from scripts._mmsd2_tree_cel import (
    binary_metrics, build_prompt_lookup, compile_sklearn_tree_cel,
    compile_specs_to_schema, dequant_l2_256d, eval_schema_scores,
    scores_matrix_to_dict, tune_val_thresholds,
)

FULL_DIR = ROOT / "data" / "mmsd2_full_256d_int8"
VT_DIR = ROOT / "data" / "mmsd2_vt_2k"
LEGACY_JSON = ROOT / "results" / "benchmark_mmsd2_full_apo.json"
OUT_JSON = ROOT / "results" / "benchmark_mmsd2_positive_apo.json"
OUT_FIG = ROOT / "docs" / "figures" / "fig-vt-3-positive-terms-apo.png"
VT_BUDGETS = (70, 140, 280, 560, 1120)


def positive_term_spec(
    name: str, vec: np.ndarray, mu_tr: float = 0.0,
    temp: float = 0.05, mode: str = "cls",
) -> dict[str, Any]:
    """Build a pure affirmative positive-term binary_sigmoid spec."""
    v = normalize_l2(np.asarray(vec, dtype=np.float32).reshape(1, -1))
    return {
        "name": name, "kind": "binary_sigmoid", "prompt_mode": mode,
        "W": v.astype(np.float32), "b": np.array([-float(mu_tr)], dtype=np.float32),
        "class_names": ("true",), "temperature": float(temp),
        "threshold": 0.5, "is_zeroshot": True,
    }


def load_full_and_prompts(
    full_dir: Path = FULL_DIR, vt_dir: Path = VT_DIR,
    full_npz: Path | None = None,
) -> dict[str, Any]:
    """Load 24,635 full MMSD2.0 embeddings and positive-term vectors."""
    npz_path = full_npz or (full_dir / "embeddings_256d_int8.npz")
    with np.load(npz_path, allow_pickle=False) as z:
        txt = dequant_l2_256d(z["txt_i8"], z["txt_scale"])
        img = dequant_l2_256d(z["img_i8"], z["img_scale"])
        mm = dequant_l2_256d(z["mm_i8"], z["mm_scale"])
        labels, splits = z["labels"].astype(np.int64), z["splits"].astype(int)
    with np.load(vt_dir / "positive_terms_embs_256d_int8.npz", allow_pickle=False) as p:
        prompts = build_prompt_lookup(p["keys"], p["embs_f32"])
    return {"txt": txt, "img": img, "mm": mm, "labels": labels, "splits": splits, "prompts": prompts}


def fit_train_image_medoids(
    img_tr: np.ndarray, y_tr: np.ndarray, k_per_class: int = 8,
) -> list[tuple[str, str, np.ndarray]]:
    """Fit train-only K=8 sarcastic + K=8 literal visual medoids."""
    out: list[tuple[str, str, np.ndarray]] = []
    groups = ((1, "sarcasm", "med_pos"), (0, "literal", "med_lit"))
    for cls_val, pol, prefix in groups:
        sub = img_tr[y_tr == cls_val]
        km = KMeans(n_clusters=k_per_class, n_init=5, random_state=42).fit(sub)
        centers = normalize_l2(km.cluster_centers_.astype(np.float32))
        for i, vec in enumerate(centers):
            out.append((f"{prefix}_{i}", pol, vec))
    return out


def build_positive_feature_specs(
    prompts: dict[str, np.ndarray], img_tr: np.ndarray,
    txt_tr: np.ndarray, mm_tr: np.ndarray,
    medoids: Sequence[tuple[str, str, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Create train-centered CompiledSchema specs for all positive terms."""
    mod_tr = {"text": txt_tr, "image": img_tr, "multimodal": mm_tr}
    specs: list[dict[str, Any]] = []
    meta: dict[str, dict[str, str]] = {}
    for e in all_positive_term_entries():
        assert lint_positive_term(e["prompt"])["ok"]
        vec = prompts[e["prompt"]]
        mu_tr = float(np.mean(mod_tr[e["modality"]] @ vec))
        specs.append(positive_term_spec(e["name"], vec, mu_tr=mu_tr))
        meta[e["name"]] = {"polarity": e["polarity"], "modality": e["modality"]}
    for mname, pol, vec in medoids:
        specs.append(positive_term_spec(mname, vec, mu_tr=float(np.mean(img_tr @ vec))))
        meta[mname] = {"polarity": pol, "modality": "image"}
    return specs, meta


def score_positive_features(
    specs: Sequence[dict[str, Any]], meta: dict[str, dict[str, str]],
    txt: np.ndarray, img: np.ndarray, mm: np.ndarray,
) -> tuple[np.ndarray, list[str], CompiledSchema]:
    """Score all positive-term specs via CompiledSchema + alignment."""
    schema = compile_specs_to_schema(specs, dim=256)
    ms = {
        "text": eval_schema_scores(schema, txt),
        "image": eval_schema_scores(schema, img),
        "multimodal": eval_schema_scores(schema, mm),
    }
    cols = [ms[meta[sp["name"]]["modality"]][sp["name"]] for sp in specs]
    names = [sp["name"] for sp in specs]
    cos_ti = np.sum(txt * img, axis=1).astype(np.float32)
    cols.extend([cos_ti, (1.0 - cos_ti).astype(np.float32)])
    names.extend(["cos_txt_img", "incongruity_gap"])
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32), names, schema


def _oof_error_mask(
    X_tr: np.ndarray, y_tr: np.ndarray, cols: Sequence[int],
) -> np.ndarray:
    """Compute 5-fold OOF error mask on train only (zero val/test leak)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y_tr), dtype=np.float32)
    for tr_i, va_i in skf.split(X_tr, y_tr):
        clf = LogisticRegression(C=0.5, max_iter=300, random_state=42)
        clf.fit(X_tr[tr_i][:, cols], y_tr[tr_i])
        oof[va_i] = clf.predict_proba(X_tr[va_i][:, cols])[:, 1]
    th = tune_val_thresholds(oof, y_tr)["max_f1"]
    errs = (oof >= th).astype(np.int64) != y_tr
    return errs if int(np.sum(errs)) >= 20 else np.ones(len(y_tr), dtype=bool)


def _rank_unused_on_slice(
    X_tr: np.ndarray, y_tr: np.ndarray, err_mask: np.ndarray,
    unused: Sequence[int],
) -> list[int]:
    """Rank unused positive terms by ROC-AUC on train-OOF error slice."""
    ye = y_tr[err_mask]
    if len(np.unique(ye)) < 2:
        return list(unused)
    scored = []
    for j in unused:
        auc = float(roc_auc_score(ye, X_tr[err_mask, j]))
        scored.append((max(auc, 1.0 - auc), j))
    scored.sort(reverse=True)
    return [j for _, j in scored]


def _split_binary_metrics(
    y: np.ndarray, splits: np.ndarray, preds: np.ndarray,
    scores: np.ndarray | None = None, hp_preds: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sn, sid in (("train", 0), ("val", 1), ("test", 2)):
        m = splits == sid
        ys = scores[m] if scores is not None else None
        hp = hp_preds[m] if hp_preds is not None else None
        out[sn] = binary_metrics(y[m], preds[m], y_score=ys, hp_pred=hp)
    return out


def _eval_lr_round(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    cols: Sequence[int], c_val: float = 0.5,
) -> dict[str, dict[str, float]]:
    tr, va = splits == 0, splits == 1
    clf = LogisticRegression(C=c_val, max_iter=400, random_state=42)
    clf.fit(X[tr][:, cols], y[tr])
    sc = clf.predict_proba(X[:, cols])[:, 1].astype(np.float32)
    th = tune_val_thresholds(sc[va], y[va])
    yp = (sc >= th["max_f1"]).astype(np.int64)
    hp = (sc >= th["hp_85"]).astype(np.int64)
    return _split_binary_metrics(y, splits, yp, scores=sc, hp_preds=hp)


def _make_traj_row(
    rnd: int, selected: Sequence[int], added: Sequence[int],
    names: Sequence[str], metrics: dict[str, dict[str, float]], ms: float,
) -> dict[str, Any]:
    return {
        "round": rnd, "n_subquestions": len(selected),
        "added_terms": [names[i] for i in added],
        "train_f1": metrics["train"]["f1"], "val_f1": metrics["val"]["f1"],
        "val_auc": metrics["val"]["roc_auc"],
        "test_f1": metrics["test"]["f1"], "test_acc": metrics["test"]["acc"],
        "test_auc": metrics["test"]["roc_auc"], "elapsed_ms": ms,
    }


def _select_next_batch(
    X_tr: np.ndarray, y_tr: np.ndarray,
    selected: Sequence[int], unused: Sequence[int], size: int,
) -> list[int]:
    err_m = _oof_error_mask(X_tr, y_tr, selected)
    return _rank_unused_on_slice(X_tr, y_tr, err_m, unused)[:size]


def run_iterative_positive_apo(
    X: np.ndarray, names: Sequence[str], y: np.ndarray, splits: np.ndarray,
    batch_size: int = 4,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Greedy forward positive-terms APO until val F1 plateaus."""
    tr, sel, unused = splits == 0, [0], list(range(1, len(names)))
    added, traj, best_vf1, best_sel, stale, rnd = [0], [], -1.0, [0], 0, 0
    while True:
        t0 = time.perf_counter()
        m = _eval_lr_round(X, y, splits, sel)
        vf1 = m["val"]["f1"]
        traj.append(_make_traj_row(rnd, sel, added, names, m, round((time.perf_counter() - t0) * 1e3, 1)))
        stale = 0 if (vf1 - best_vf1) >= 0.0005 else stale + 1
        best_vf1, best_sel = (vf1, list(sel)) if vf1 > best_vf1 else (best_vf1, best_sel)
        if not unused or stale >= 2:
            return traj, best_sel
        added = _select_next_batch(X[tr], y[tr], sel, unused, 3 if rnd == 0 else batch_size)
        sel.extend(added)
        unused, rnd = [j for j in unused if j not in added], rnd + 1


def _eval_zero_shot_pos_minus_lit(
    X_sel: np.ndarray, sel_names: Sequence[str],
    meta: dict[str, dict[str, str]], y: np.ndarray, splits: np.ndarray,
) -> dict[str, dict[str, float]]:
    pol = lambda n: meta.get(n, {}).get("polarity")
    pi = [i for i, n in enumerate(sel_names) if pol(n) == "sarcasm"]
    li = [i for i, n in enumerate(sel_names) if pol(n) == "literal"]
    pm = np.mean(X_sel[:, pi], axis=1) if pi else np.zeros(len(y))
    lm = np.mean(X_sel[:, li], axis=1) if li else np.zeros(len(y))
    sc = (0.5 + 0.5 * (pm - lm)).astype(np.float32)
    th = tune_val_thresholds(sc[splits == 1], y[splits == 1])
    yp = (sc >= th["max_f1"]).astype(np.int64)
    hp = (sc >= th["hp_85"]).astype(np.int64)
    return _split_binary_metrics(y, splits, yp, scores=sc, hp_preds=hp)


def _pick_best_logreg_c(
    X_sel: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
) -> tuple[float, float, LogisticRegression, float]:
    best: tuple[float, float, Any, float] = (-1.0, 1.0, None, 0.5)
    for c_val in (0.05, 0.25, 1.0, 4.0):
        clf = LogisticRegression(C=c_val, max_iter=500, random_state=42)
        clf.fit(X_sel[tr], y[tr])
        sc_va = clf.predict_proba(X_sel[va])[:, 1]
        th = tune_val_thresholds(sc_va, y[va])["max_f1"]
        f1 = binary_metrics(y[va], (sc_va >= th).astype(np.int64))["f1"]
        if f1 > best[0]:
            best = (f1, c_val, clf, th)
    assert best[2] is not None
    return best


def _fit_tuned_logreg(
    X_sel: np.ndarray, y: np.ndarray, splits: np.ndarray,
) -> tuple[LogisticRegression, float, dict[str, dict[str, float]]]:
    tr, va = splits == 0, splits == 1
    _, best_c, clf_b, th_b = _pick_best_logreg_c(X_sel, y, tr, va)
    sc = clf_b.predict_proba(X_sel)[:, 1].astype(np.float32)
    hp_th = tune_val_thresholds(sc[va], y[va])["hp_85"]
    res = _split_binary_metrics(
        y, splits, (sc >= th_b).astype(np.int64),
        scores=sc, hp_preds=(sc >= hp_th).astype(np.int64),
    )
    res["selected_c"] = best_c  # type: ignore[assignment]
    return clf_b, th_b, res


def _train_xgb_margins(
    X_sel: np.ndarray, feat_names: Sequence[str],
    y: np.ndarray, tr: np.ndarray,
) -> tuple[str, np.ndarray]:
    dm_tr = xgb.DMatrix(X_sel[tr], label=y[tr], feature_names=list(feat_names))
    dm_all = xgb.DMatrix(X_sel, feature_names=list(feat_names))
    params = {
        "max_depth": 2, "eta": 0.15, "objective": "binary:logistic",
        "tree_method": "exact", "seed": 42,
    }
    booster = xgb.train(params, dm_tr, num_boost_round=16)
    expr, base_m = xgboost_to_cel(booster, feat_names)
    return expr, booster.predict(dm_all, output_margin=True) - base_m


def fit_and_verify_xgb_cel(
    X_sel: np.ndarray, feat_names: Sequence[str],
    y: np.ndarray, splits: np.ndarray,
) -> dict[str, Any]:
    """Fit shallow XGBoost, transpile to C99 CEL, assert 0-diff parity."""
    tr, va = splits == 0, splits == 1
    expr, margins = _train_xgb_margins(X_sel, feat_names, y, tr)
    op_p = {"t_score": float(tune_1d_operating_points(margins[va], y[va])["max_f1"])}
    cel = ParameterizedCEL(expr)
    cel.compile_c(use_openmp=False)
    c_pred = cel.eval_c(scores_matrix_to_dict(X_sel, feat_names), op_p)
    ref = (margins >= op_p["t_score"]).astype(np.int64)
    if int(np.sum(c_pred != ref)) != 0:
        raise RuntimeError("XGB C99 CEL parity mismatch")
    cel.verify_exact(scores_matrix_to_dict(X_sel[:100], feat_names), op_p)
    return {"cel": cel, "op": op_p, "expr": expr,
            "metrics": _split_binary_metrics(y, splits, c_pred, scores=margins)}


def fit_and_verify_dt_cel(
    X_sel: np.ndarray, feat_names: Sequence[str],
    y: np.ndarray, splits: np.ndarray,
) -> dict[str, Any]:
    """Fit DecisionTree(max_depth=3), compile C99 CEL, verify 0-diff."""
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=42)
    clf.fit(X_sel[splits == 0], y[splits == 0])
    cel, op_p = compile_sklearn_tree_cel(clf, feat_names, use_openmp=False)
    c_pred = cel.eval_c(scores_matrix_to_dict(X_sel, feat_names), op_p)
    ref = clf.predict(X_sel).astype(np.int64)
    if int(np.sum(c_pred != ref)) != 0:
        raise RuntimeError("DT C99 CEL parity mismatch")
    cel.verify_exact(scores_matrix_to_dict(X_sel[:100], feat_names), op_p)
    return {"cel": cel, "op": op_p, "metrics": _split_binary_metrics(y, splits, c_pred)}


def _time_ms(fn: Callable[[], Any], reps: int = 50) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / reps


def benchmark_c99_throughput(
    cel: ParameterizedCEL, op_p: dict[str, float],
    X_sel: np.ndarray, feat_names: Sequence[str], n_docs: int = 10000,
) -> dict[str, float]:
    """Measure C99 ParameterizedCEL throughput on 10,000 documents."""
    idx = np.arange(n_docs) % len(X_sel)
    soa = scores_matrix_to_dict(X_sel[idx], feat_names)
    mat = cel.pack_score_matrix(soa)
    ms_cols = _time_ms(lambda: cel.eval_c(soa, op_p))
    ms_mat = _time_ms(lambda: cel.eval_c_matrix(mat, op_p))
    return {
        "n_docs": n_docs,
        "c99_cols_ms": round(ms_cols, 4),
        "c99_cols_m_docs_s": round((n_docs / (ms_cols / 1000.0)) / 1e6, 2),
        "c99_mat_ms": round(ms_mat, 4),
        "c99_mat_m_docs_s": round((n_docs / (ms_mat / 1000.0)) / 1e6, 2),
    }


def _load_vt_npz_with_mask(
    npz_path: Path, mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        fin = np.isfinite(z["img_scale"]) & np.isfinite(z["mm_scale"])
        fin &= np.abs(z["img_i8"]).sum(axis=1) > 0
        use = fin if mask is None else (fin & mask)
        txt = dequant_l2_256d(z["txt_i8"][use], z["txt_scale"][use])
        img = dequant_l2_256d(z["img_i8"][use], z["img_scale"][use])
        mm = dequant_l2_256d(z["mm_i8"][use], z["mm_scale"][use])
        return txt, img, mm, z["labels"][use].astype(np.int64), fin


def _eval_single_vt(
    npz_path: Path, specs: Sequence[dict[str, Any]],
    meta: dict[str, dict[str, str]], sel_idx: Sequence[int],
    sel_names: Sequence[str], lr_clf: LogisticRegression, lr_th: float,
    xgb_cel: ParameterizedCEL, xgb_op: dict[str, float],
    row_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    txt, img, mm, y, fin = _load_vt_npz_with_mask(npz_path, row_mask)
    X_vt, _, _ = score_positive_features(specs, meta, txt, img, mm)
    X_sub = X_vt[:, sel_idx]
    sc_lr = lr_clf.predict_proba(X_sub)[:, 1]
    p_xgb = xgb_cel.eval_c(scores_matrix_to_dict(X_sub, sel_names), xgb_op)
    out = {
        "n_rows": int(len(y)), "n_nan_overflow": int((~fin).sum()),
        "pos_rate": round(float(np.mean(y)), 4),
        "logreg": binary_metrics(y, (sc_lr >= lr_th).astype(np.int64), y_score=sc_lr),
        "xgb_c99_cel": binary_metrics(y, p_xgb),
    }
    return out, fin


def evaluate_multitoken_vt(
    vt_dir: Path, specs: Sequence[dict[str, Any]],
    meta: dict[str, dict[str, str]], sel_idx: Sequence[int],
    sel_names: Sequence[str], lr_clf: LogisticRegression, lr_th: float,
    xgb_cel: ParameterizedCEL, xgb_op: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate schema across vt=70..1120 (all-finite + matched intersection)."""
    paths = {vt: vt_dir / f"embeddings_vt{vt}_256d_int8.npz" for vt in VT_BUDGETS}
    avail = {vt: p for vt, p in paths.items() if p.exists()}
    args = (specs, meta, sel_idx, sel_names, lr_clf, lr_th, xgb_cel, xgb_op)
    raw = {vt: _eval_single_vt(p, *args) for vt, p in avail.items()}
    per_vt = {f"vt_{vt}": res for vt, (res, _) in raw.items()}
    if not raw:
        return per_vt, {}
    common = np.logical_and.reduce([m for _, m in raw.values()])
    matched = {f"vt_{vt}": _eval_single_vt(p, *args, common)[0] for vt, p in avail.items()}
    return per_vt, matched


def _legacy_test_f1() -> float:
    if not LEGACY_JSON.exists():
        return 0.0
    leg = json.loads(LEGACY_JSON.read_text("utf-8"))
    return float(leg.get("stages", {}).get("S3_local_apo_val", {}).get("test", {}).get("f1", 0.0))


def _write_report(
    y: np.ndarray, names_all: Sequence[str], sel_names: Sequence[str],
    traj: Sequence[dict[str, Any]], combiners: dict[str, Any],
    speed: dict[str, Any], vt_res: dict[str, Any],
    matched: dict[str, Any], leg_f1: float, out_json: Path = OUT_JSON,
) -> None:
    report = {
        "dataset": "MMSD2.0", "n_rows": int(len(y)),
        "n_total_pool": len(names_all), "selected_n": len(sel_names),
        "selected_names": list(sel_names), "apo_trajectory": list(traj),
        "combiners": combiners, "c99_throughput_10k": speed,
        "multitoken_vt": vt_res, "multitoken_vt_matched_finite": matched,
        "legacy_contrast_test_f1": leg_f1,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _parse_args() -> Any:
    import argparse
    p = argparse.ArgumentParser(description="MMSD2.0 Positive-Terms APO.")
    p.add_argument("--full-npz", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=OUT_JSON)
    p.add_argument("--out-fig", type=Path, default=OUT_FIG)
    return p.parse_args()


def main() -> None:
    from scripts.plot_mmsd2_vt_distances import plot_positive_apo_figure
    args = _parse_args()
    b = load_full_and_prompts(full_npz=args.full_npz)
    tr, y, splits = b["splits"] == 0, b["labels"], b["splits"]
    meds = fit_train_image_medoids(b["img"][tr], y[tr], k_per_class=8)
    specs, meta = build_positive_feature_specs(b["prompts"], b["img"][tr], b["txt"][tr], b["mm"][tr], meds)
    X_all, names_all, _ = score_positive_features(specs, meta, b["txt"], b["img"], b["mm"])
    traj, sel_idx = run_iterative_positive_apo(X_all, names_all, y, splits)
    X_sel, sel_names = X_all[:, sel_idx], [names_all[i] for i in sel_idx]
    lr_clf, lr_th, lr_res = _fit_tuned_logreg(X_sel, y, splits)
    xgb_out = fit_and_verify_xgb_cel(X_sel, sel_names, y, splits)
    dt_out = fit_and_verify_dt_cel(X_sel, sel_names, y, splits)
    speed = benchmark_c99_throughput(xgb_out["cel"], xgb_out["op"], X_sel, sel_names)
    vt_res, matched = evaluate_multitoken_vt(VT_DIR, specs, meta, sel_idx, sel_names, lr_clf, lr_th, xgb_out["cel"], xgb_out["op"])
    plot_positive_apo_figure(list(traj), vt_res, matched, _legacy_test_f1(), args.out_fig, VT_BUDGETS)
    combiners = {"zs_pos_minus_lit": _eval_zero_shot_pos_minus_lit(X_sel, sel_names, meta, y, splits),
                 "logreg_val_c": lr_res, "xgb_c99_cel": xgb_out["metrics"], "dt_c99_cel": dt_out["metrics"]}
    _write_report(y, names_all, sel_names, traj, combiners, speed, vt_res, matched, _legacy_test_f1(), args.out_json)
    print(f"Done: Q={len(sel_names)} LR={lr_res['test']['f1']:.4f} XGB={xgb_out['metrics']['test']['f1']:.4f} Speed={speed['c99_mat_m_docs_s']:.2f}M/s")


if __name__ == "__main__":
    main()
