"""Full 6-dataset (433,056 rows) APO, tree-CEL, overfit & speed bench."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import fit_binary_head, fit_multiclass_head
from scripts._all6_apo_helpers import (
    banking77_top10_binary,
    bench_cel_speed,
    bench_ovr_cel_speed,
    bench_stage2a,
    build_policy_schemas,
    build_prompt_score_matrix,
    carve_train_val,
    carve_train_val_test,
    clean_binary_metrics,
    combine_base_subq_scores,
    compile_ovr_trees_cel,
    goemotions_targets,
    load_dataset_bundle,
    multiclass_metrics,
    predict_ovr_trees_cel,
    print_task_table,
    train_centroid_prototypes,
    tune_val_thresholds_clean,
    verify_binary_tree_cel_parity,
    verify_split_disjointness,
)
from scripts._mmsd2_tree_cel import eval_schema_scores

DATA_ROOT = ROOT / "data" / "full_256d_int8"
OUT_JSON = ROOT / "results" / "benchmark_all6_full_apo.json"


def _eval_bin_splits(
    sc: np.ndarray, y: np.ndarray, sp: np.ndarray,
    th: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tr, va, te = sp == 0, sp == 1, sp == 2
    t = th if th is not None else tune_val_thresholds_clean(sc[va], y[va])
    out: dict[str, Any] = {}
    for sn, m in (("train", tr), ("val", va), ("test", te)):
        yp = (sc[m] >= t["max_f1"]).astype(np.int64)
        hp_t = t["hp_85"]
        hp = (sc[m] >= hp_t).astype(np.int64) if hp_t is not None else None
        out[sn] = clean_binary_metrics(y[m], yp, sc[m], hp)
    return out


def _eval_pred_splits(
    yp: np.ndarray, y: np.ndarray, sp: np.ndarray,
    sc: np.ndarray | None = None, multiclass: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sn, sid in (("train", 0), ("val", 1), ("test", 2)):
        m = sp == sid
        if multiclass:
            out[sn] = multiclass_metrics(y[m], yp[m])
        else:
            ys = sc[m] if sc is not None else None
            out[sn] = clean_binary_metrics(y[m], yp[m], ys)
    return out


def _rank_val(X: np.ndarray, y: np.ndarray, va: np.ndarray) -> np.ndarray:
    yv = y[va]
    c = [
        abs(float(np.corrcoef(X[va, j], yv)[0, 1]))
        for j in range(X.shape[1])
    ]
    return np.argsort(-np.nan_to_num(c, nan=0.0))


def _sweep_bin_apo(
    X: np.ndarray, y: np.ndarray, sp: np.ndarray, order: np.ndarray,
) -> tuple[np.ndarray, list[int], float]:
    tr, va = sp == 0, sp == 1
    best = (-1.0, len(order), 1.0, np.zeros(len(y)))
    for k in sorted({min(10, len(order)), min(16, len(order)), len(order)}):
        cols = order[:k]
        for c in (0.1, 1.0, 4.0):
            clf = LogisticRegression(C=c, max_iter=300, random_state=42)
            clf.fit(X[tr][:, cols], y[tr])
            sc = clf.predict_proba(X[:, cols])[:, 1].astype(np.float32)
            th = tune_val_thresholds_clean(sc[va], y[va])
            yp_v = (sc[va] >= th["max_f1"]).astype(np.int64)
            f1_v = clean_binary_metrics(y[va], yp_v)["f1"] or 0.0
            if f1_v > best[0]:
                best = (f1_v, k, c, sc)
    return best[3], order[: best[1]].tolist(), best[2]


def _select_bin_tree(
    X_sel: np.ndarray, y: np.ndarray, sp: np.ndarray,
) -> tuple[int, DecisionTreeClassifier]:
    tr, va = sp == 0, sp == 1
    best_f1, best_d, best_clf = -1.0, 2, None
    for d in (2, 3, 4, 6):
        clf = DecisionTreeClassifier(
            max_depth=d, min_samples_leaf=20, random_state=42,
        ).fit(X_sel[tr], y[tr])
        f1_v = clean_binary_metrics(y[va], clf.predict(X_sel[va]))["f1"] or 0.0
        if f1_v > best_f1:
            best_f1, best_d, best_clf = f1_v, d, clf
    assert best_clf is not None
    return best_d, best_clf


def _bin_overfit_stages(
    emb: np.ndarray, X_all: np.ndarray, names_all: list[str],
    y: np.ndarray, sp: np.ndarray,
) -> dict[str, Any]:
    tr = sp == 0
    clf12 = DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=1, random_state=42,
    ).fit(X_all[tr], y[tr])
    _, _, yc12 = verify_binary_tree_cel_parity(clf12, X_all, names_all)
    X_cat = np.hstack([emb, X_all]).astype(np.float32)
    hd = fit_binary_head(X_cat[tr], y[tr], reg=1e-4, balanced=False)
    z = np.clip(X_cat @ hd.weights[0] + hd.biases[0], -30.0, 30.0)
    sc_lin = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    th_tr = tune_val_thresholds_clean(sc_lin[tr], y[tr])
    return {
        "S5a_overfit_tree_d12": _eval_pred_splits(
            yc12, y, sp, clf12.predict_proba(X_all)[:, 1],
        ),
        "S5b_overfit_linear": _eval_bin_splits(sc_lin, y, sp, th=th_tr),
    }


def _bin_cel_stage(
    X_sel: np.ndarray, sel_n: list[str], y: np.ndarray, sp: np.ndarray,
) -> tuple[Any, dict[str, float], dict[str, Any]]:
    bd, clf = _select_bin_tree(X_sel, y, sp)
    cel, op_p, yc = verify_binary_tree_cel_parity(clf, X_sel, sel_n)
    p4 = clf.predict_proba(X_sel)[:, 1]
    st = {**_eval_pred_splits(yc, y, sp, p4), "best_depth": bd}
    return cel, op_p, st


def _bin_stages_dict(
    sc0: np.ndarray, sc1: np.ndarray, sc3: np.ndarray,
    idx3: list[int], c3: float, s4: dict[str, Any],
    ov: dict[str, Any], y: np.ndarray, sp: np.ndarray,
) -> dict[str, Any]:
    return {
        "S0_zs_mono": _eval_bin_splits(sc0, y, sp),
        "S1_zs_subq": _eval_bin_splits(sc1, y, sp),
        "S3_local_apo_val": {
            **_eval_bin_splits(sc3, y, sp),
            "selected_k": len(idx3), "selected_c": c3,
        },
        "S4_single_tree_cel": s4, **ov,
    }


def _run_binary_pipeline(
    ds_id: str, task_name: str, emb: np.ndarray, y: np.ndarray,
    sp: np.ndarray, prompts: dict[str, np.ndarray], meta: dict[str, Any],
) -> dict[str, Any]:
    mono_s, base_s, apo_s, base_k = build_policy_schemas(ds_id, prompts)
    sc0 = eval_schema_scores(mono_s, emb)["mono_zs"]
    sc1 = combine_base_subq_scores(eval_schema_scores(base_s, emb), base_k)
    X_all, names_all, _, _ = build_prompt_score_matrix(ds_id, emb, prompts)
    sc3, idx3, c3 = _sweep_bin_apo(X_all, y, sp, _rank_val(X_all, y, sp == 1))
    X_sel, sel_n = X_all[:, idx3], [names_all[i] for i in idx3]
    cel, op_p, s4 = _bin_cel_stage(X_sel, sel_n, y, sp)
    ov = _bin_overfit_stages(emb, X_all, names_all, y, sp)
    sp_d = bench_stage2a(base_s, apo_s, emb, meta)
    sp_d.update(bench_cel_speed(cel, op_p, X_sel, sel_n, sp == 2))
    return {
        "task": task_name, "type": "binary",
        "splits": verify_split_disjointness(sp),
        "stages": _bin_stages_dict(sc0, sc1, sc3, idx3, c3, s4, ov, y, sp),
        "speed": sp_d,
    }


def _sweep_mc_apo(
    X: np.ndarray, y: np.ndarray, sp: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    tr, va = sp == 0, sp == 1
    best = (-1.0, X.shape[1], 1.0, np.zeros_like(y))
    for k in sorted({min(12, X.shape[1]), X.shape[1]}):
        for c in (0.1, 1.0, 4.0):
            clf = LogisticRegression(C=c, max_iter=300, random_state=42)
            clf.fit(X[tr, :k], y[tr])
            yp = clf.predict(X[:, :k]).astype(np.int64)
            f1_v = multiclass_metrics(y[va], yp[va])["f1"] or 0.0
            if f1_v > best[0]:
                best = (f1_v, k, c, yp)
    return best[3], best[1], best[2]


def _select_ovr_cel(
    X: np.ndarray, y: np.ndarray, sp: np.ndarray,
    names: list[str], n_cls: int,
) -> tuple[int, list[Any], np.ndarray]:
    tr, va = sp == 0, sp == 1
    best_f1, best_d, best_ovr, best_yp = -1.0, 2, [], np.zeros_like(y)
    for d in (2, 3, 4, 6):
        ovr = compile_ovr_trees_cel(X[tr], y[tr], names, n_cls, max_depth=d)
        yp = predict_ovr_trees_cel(ovr, X, names)
        f1_v = multiclass_metrics(y[va], yp[va])["f1"] or 0.0
        if f1_v > best_f1:
            best_f1, best_d, best_ovr, best_yp = f1_v, d, ovr, yp
    return best_d, best_ovr, best_yp


def _mc_overfit_stages(
    X_cat: np.ndarray, X_all: np.ndarray, names: list[str],
    y: np.ndarray, sp: np.ndarray, n_cls: int,
) -> dict[str, Any]:
    tr = sp == 0
    ovr12 = compile_ovr_trees_cel(X_all[tr], y[tr], names, n_cls, 12, 1)
    yp12 = predict_ovr_trees_cel(ovr12, X_all, names)
    cnames = tuple(str(i) for i in range(n_cls))
    hd = fit_multiclass_head(X_cat[tr], y[tr], cnames, reg=1e-4)
    logits = X_cat @ hd.weights.T + hd.biases
    yp_lin = np.argmax(logits, axis=1).astype(np.int64)
    return {
        "S5a_overfit_ovr_d12": _eval_pred_splits(yp12, y, sp, multiclass=True),
        "S5b_overfit_linear": _eval_pred_splits(yp_lin, y, sp, multiclass=True),
    }


def _mc_apo_and_ovr(
    X_all: np.ndarray, X_cat: np.ndarray, names: list[str],
    y: np.ndarray, sp: np.ndarray, n_cls: int,
) -> tuple[dict[str, Any], list[Any]]:
    yp3, k3, c3 = _sweep_mc_apo(X_all, y, sp)
    bd, ovr, yp4 = _select_ovr_cel(X_all, y, sp, names, n_cls)
    st = {
        "S3_local_apo_val": {
            **_eval_pred_splits(yp3, y, sp, None, True),
            "selected_k": k3, "selected_c": c3,
        },
        "S4_ovr_trees_cel": {
            **_eval_pred_splits(yp4, y, sp, None, True), "best_depth": bd,
        },
        **_mc_overfit_stages(X_cat, X_all, names, y, sp, n_cls),
    }
    return st, ovr


def run_ag_news(b: dict[str, Any]) -> dict[str, Any]:
    """Run 4-way AG News APO, 4x OvR C99 CEL trees, overfit & speed."""
    y, emb, prm = b["labels"], b["txt"], b["prompts"]
    sp = carve_train_val(b["splits"], y, val_frac=0.10, seed=42)
    X_all, names, bs, ap = build_prompt_score_matrix("ag_news", emb, prm)
    f4 = ("facet_world_politics", "facet_sports_match",
          "facet_business_mkt", "facet_sci_tech")
    sc4 = [X_all[:, names.index(k)] for k in f4]
    yp_zs = np.argmax(np.column_stack(sc4), 1)
    mc_st, ovr4 = _mc_apo_and_ovr(
        X_all, np.hstack([emb, X_all]).astype(np.float32), names, y, sp, 4,
    )
    sp_d = {**bench_stage2a(bs, ap, emb, b["meta"]),
            **bench_ovr_cel_speed(ovr4, X_all, names, sp == 2)}
    s1 = _eval_pred_splits(yp_zs, y, sp, None, True)
    return {
        "task": "ag_news_4way", "type": "multiclass",
        "splits": verify_split_disjointness(sp), "speed": sp_d,
        "stages": {"S1_zs_4facet": s1, **mc_st},
    }


def _sqa_extra_cols(b: dict[str, Any], sp: np.ndarray) -> dict[str, np.ndarray]:
    y, tr = b["labels"], sp == 0
    protos = train_centroid_prototypes(b["img"][tr], y[tr], 3)
    img_sim = (b["img"] @ protos.T).astype(np.float32)
    _, base_s, _, _ = build_policy_schemas("scienceqa_mm", b["prompts"])
    sd_t = eval_schema_scores(base_s, b["txt"])
    cols = {f"txt_{k}": v for k, v in sd_t.items()}
    for c in range(3):
        cols[f"tr_img_proto_{c}"] = img_sim[:, c]
    d_img = b["img_subq"]["diff_f32"][0]
    cols["img_nat_vs_soc"] = (b["img"] @ d_img).astype(np.float32)
    cols["cos_txt_img"] = (b["txt"] * b["img"]).sum(1).astype(np.float32)
    return cols


def _sqa_zs_stages(
    b: dict[str, Any], bs: Any, ex: dict[str, np.ndarray],
    y: np.ndarray, sp: np.ndarray,
) -> dict[str, Any]:
    f3 = ("facet_natural_science", "facet_social_science",
          "facet_language_arts")
    st: dict[str, Any] = {}
    for mod in ("txt", "img", "mm"):
        sd_m = eval_schema_scores(bs, b[mod])
        yp_m = np.argmax(np.column_stack([sd_m[k] for k in f3]), axis=1)
        st[f"S0_zs_3facet_{mod}"] = _eval_pred_splits(yp_m, y, sp, None, True)
    yp_p = np.argmax(
        np.column_stack([ex[f"tr_img_proto_{c}"] for c in range(3)]), axis=1,
    )
    st["S2_train_img_proto"] = _eval_pred_splits(yp_p, y, sp, None, True)
    return st


def run_scienceqa(b: dict[str, Any]) -> dict[str, Any]:
    """Run 3-way ScienceQA MM APO, train-only img protos, 3x OvR CEL."""
    y, sp, prm = b["labels"], b["splits"], b["prompts"]
    ex = _sqa_extra_cols(b, sp)
    X_all, names, bs, ap = build_prompt_score_matrix(
        "scienceqa_mm", b["mm"], prm, extra_cols=ex,
    )
    X_cat = np.hstack([b["txt"], b["img"], b["mm"], X_all]).astype(np.float32)
    mc_st, ovr3 = _mc_apo_and_ovr(X_all, X_cat, names, y, sp, 3)
    stages = {**_sqa_zs_stages(b, bs, ex, y, sp), **mc_st}
    sp_d = bench_stage2a(bs, ap, b["mm"], b["meta"])
    sp_d.update(bench_ovr_cel_speed(ovr3, X_all, names, sp == 2))
    return {
        "task": "scienceqa_mm_3way", "type": "multiclass",
        "splits": verify_split_disjointness(sp),
        "stages": stages, "speed": sp_d,
    }


def _tune_256d_head_val(
    emb: np.ndarray, y: np.ndarray, sp: np.ndarray, n_cls: int,
) -> np.ndarray:
    tr, va = sp == 0, sp == 1
    cnames = tuple(str(i) for i in range(n_cls))
    best_f1, yp_best = -1.0, np.zeros_like(y)
    for reg in (1e-2, 1e-1, 1.0):
        hd = fit_multiclass_head(emb[tr], y[tr], cnames, reg=reg)
        yp_h = np.argmax(
            emb @ hd.weights.T + hd.biases, axis=1,
        ).astype(np.int64)
        f1_v = multiclass_metrics(y[va], yp_h[va])["f1"] or 0.0
        if f1_v > best_f1:
            best_f1, yp_best = f1_v, yp_h
    return yp_best


def _fit_overfit_mc(
    X_cat: np.ndarray, y: np.ndarray, tr: np.ndarray, n_cls: int,
) -> np.ndarray:
    cnames = tuple(str(i) for i in range(n_cls))
    hd = fit_multiclass_head(X_cat[tr], y[tr], cnames, reg=1e-4)
    return np.argmax(X_cat @ hd.weights.T + hd.biases, axis=1).astype(np.int64)


def run_banking77_77way(b: dict[str, Any]) -> dict[str, Any]:
    """Run 77-way Banking77 centroid prototype vs APO vs 256d head."""
    y, emb, prm = b["labels"], b["txt"], b["prompts"]
    sp = carve_train_val(b["splits"], y, val_frac=0.15, seed=42)
    X_all, _, bs, ap = build_prompt_score_matrix("banking77", emb, prm)
    protos = train_centroid_prototypes(emb[sp == 0], y[sp == 0], 77)
    yp_c = np.argmax(emb @ protos.T, axis=1).astype(np.int64)
    yp3, k3, c3 = _sweep_mc_apo(X_all, y, sp)
    yp_ov = _fit_overfit_mc(np.hstack([emb, X_all]), y, sp == 0, 77)
    ev = lambda yp: _eval_pred_splits(yp, y, sp, None, True)
    stages = {
        "S2_train_centroid_77": ev(yp_c), "S5b_overfit_linear": ev(yp_ov),
        "S3_local_apo_val": {**ev(yp3), "selected_k": k3, "selected_c": c3},
        "S3b_fitted_256d_val": ev(_tune_256d_head_val(emb, y, sp, 77)),
    }
    return {
        "task": "banking77_77way", "type": "multiclass",
        "splits": verify_split_disjointness(sp), "stages": stages,
        "speed": bench_stage2a(bs, ap, emb, b["meta"]),
    }


def _run_text_binary_tasks() -> list[dict[str, Any]]:
    b_sst = load_dataset_bundle("sst2", DATA_ROOT)
    b_jig = load_dataset_bundle("jigsaw", DATA_ROOT)
    b_go = load_dataset_bundle("goemotions", DATA_ROOT)
    y_n7, y_ang = goemotions_targets(b_go["labels_28"])
    specs = [
        ("sst2", "sst2", b_sst, b_sst["labels"],
         carve_train_val(b_sst["splits"], b_sst["labels"], 0.10, 42, 1)),
        ("jigsaw", "jigsaw", b_jig, b_jig["labels"],
         carve_train_val_test(b_jig["labels"], 0.10, 0.10, 42)),
        ("goemotions", "goemotions_neg7", b_go, y_n7, b_go["splits"]),
        ("goemotions", "goemotions_anger", b_go, y_ang, b_go["splits"]),
    ]
    return [
        _run_binary_pipeline(d, t, b["txt"], y, sp, b["prompts"], b["meta"])
        for d, t, b, y, sp in specs
    ]


def main() -> None:
    """Run all 6 datasets, save JSON, and print <=80-char ASCII tables."""
    b_bk = load_dataset_bundle("banking77", DATA_ROOT)
    sp_bk = carve_train_val(b_bk["splits"], b_bk["labels"], 0.15, 42)
    y_bk_bin, top10 = banking77_top10_binary(b_bk["labels"], sp_bk)
    r_bk = _run_binary_pipeline(
        "banking77", "banking77_binary", b_bk["txt"], y_bk_bin,
        sp_bk, b_bk["prompts"], b_bk["meta"],
    )
    r_bk["top10_train_classes"] = top10
    results = _run_text_binary_tasks() + [
        run_ag_news(load_dataset_bundle("ag_news", DATA_ROOT)),
        run_scienceqa(load_dataset_bundle("scienceqa_mm", DATA_ROOT)),
        run_banking77_77way(b_bk),
        r_bk,
    ]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"datasets": results}, indent=2), "utf-8")
    for r in results:
        print_task_table(r)


if __name__ == "__main__":
    main()
