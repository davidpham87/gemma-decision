"""Pure functional helpers for loss-guided APO & flip accounting."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import re
from typing import Any, Sequence

from cytoolz import pipe
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from gemma_decision import normalize_l2
from scripts._all6_apo_helpers import (
    clean_binary_metrics,
    tune_val_thresholds_clean,
)
from scripts._mmsd2_tree_cel import (
    compile_sklearn_tree_cel,
    scores_matrix_to_dict,
)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_HASH_RE = re.compile(r"(?:^|\s)#\w+")
_MENTION_RE = re.compile(r"(?:^|\s)@\w+")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)


def extract_error_slices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return global indices of FP, FN, TP, TN sorted by loss."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    m = np.ones(len(yt), dtype=bool) if mask is None else np.asarray(mask, bool)
    fp = np.flatnonzero(m & (yt == 0) & (yp == 1))
    fn = np.flatnonzero(m & (yt == 1) & (yp == 0))
    tp = np.flatnonzero(m & (yt == 1) & (yp == 1))
    tn = np.flatnonzero(m & (yt == 0) & (yp == 0))
    if y_score is not None:
        sc = np.asarray(y_score, dtype=np.float64).reshape(-1)
        fp = fp[np.argsort(-sc[fp])]
        fn = fn[np.argsort(sc[fn])]
    return {"fp_idx": fp, "fn_idx": fn, "tp_idx": tp, "tn_idx": tn}


def _cluster_record(
    cid: int, err_idx: np.ndarray, labels: np.ndarray,
    embs_err: np.ndarray, centroid: np.ndarray, top_k: int,
) -> dict[str, Any]:
    loc = np.flatnonzero(labels == cid)
    c_norm = normalize_l2(centroid[None, :].astype(np.float32))[0]
    sims = embs_err[loc] @ c_norm
    order = np.argsort(-sims)[:top_k]
    return {
        "cluster_id": int(cid),
        "size": int(len(loc)),
        "indices": err_idx[loc],
        "rep_indices": err_idx[loc[order]],
        "centroid": c_norm,
    }


def cluster_error_embeddings(
    embs: np.ndarray,
    err_idx: np.ndarray,
    n_clusters: int = 4,
    top_k: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Cluster error embeddings and return size-sorted cluster dicts."""
    idx = np.asarray(err_idx, dtype=np.int64).reshape(-1)
    if len(idx) == 0:
        return []
    k = max(1, min(int(n_clusters), len(idx)))
    sub = normalize_l2(np.asarray(embs[idx], dtype=np.float32))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sub)
    recs = [
        _cluster_record(c, idx, km.labels_, sub, km.cluster_centers_[c], top_k)
        for c in range(k)
    ]
    return sorted(recs, key=lambda r: -r["size"])


def compute_flip_matrix(
    y_true: np.ndarray, pred_before: np.ndarray, pred_after: np.ndarray,
) -> dict[str, int]:
    """Compute exact flip accounting between two binary prediction vectors."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pb = np.asarray(pred_before, dtype=np.int64).reshape(-1)
    pa = np.asarray(pred_after, dtype=np.int64).reshape(-1)
    fp_f = int(np.sum((yt == 0) & (pb == 1) & (pa == 0)))
    fn_f = int(np.sum((yt == 1) & (pb == 0) & (pa == 1)))
    tp_r = int(np.sum((yt == 1) & (pb == 1) & (pa == 0)))
    tn_r = int(np.sum((yt == 0) & (pb == 0) & (pa == 1)))
    reg, cb, ca = tp_r + tn_r, int(np.sum(yt == pb)), int(np.sum(yt == pa))
    return {
        "fp_flips": fp_f, "fn_flips": fn_f, "tp_regressions": tp_r,
        "tn_regressions": tn_r, "regressions": reg,
        "net_flips": fp_f + fn_f - reg, "correct_before": cb,
        "correct_after": ca, "delta_correct": ca - cb,
    }


def error_slice_auc(
    feature_scores: np.ndarray,
    fp_idx: np.ndarray,
    fn_idx: np.ndarray,
) -> float:
    """Measure separation AUC of a feature between current FPs and FNs."""
    if len(fp_idx) == 0 or len(fn_idx) == 0:
        return 0.5
    sc = np.asarray(feature_scores, dtype=np.float64).reshape(-1)
    y_err = np.concatenate([
        np.zeros(len(fp_idx), dtype=np.int64),
        np.ones(len(fn_idx), dtype=np.int64),
    ])
    s_err = np.concatenate([sc[fp_idx], sc[fn_idx]])
    auc = float(roc_auc_score(y_err, s_err))
    return round(max(auc, 1.0 - auc), 4)


def check_abstraction_lint(
    text: str, banned_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify prompt text is abstract (no tags, URLs, years, banned terms)."""
    viols: list[str] = []
    if _HASH_RE.search(text):
        viols.append("hashtag")
    if _MENTION_RE.search(text):
        viols.append("mention")
    if _URL_RE.search(text):
        viols.append("url")
    if _YEAR_RE.search(text):
        viols.append("explicit_year")
    low = text.lower()
    for term in banned_terms:
        if term.lower() in low:
            viols.append(f"banned:{term}")
    return {"ok": len(viols) == 0, "violations": viols}


def _fit_logreg(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, reg_c: float,
) -> np.ndarray:
    clf = LogisticRegression(C=reg_c, max_iter=500, random_state=42)
    clf.fit(X[tr], y[tr])
    return clf.predict_proba(X)[:, 1].astype(np.float32)


def evaluate_candidate_on_loss(
    X_base: np.ndarray, cand_col: np.ndarray, y: np.ndarray,
    tr: np.ndarray, va: np.ndarray, pred_base_va: np.ndarray,
    reg_c: float = 1.0,
) -> dict[str, Any]:
    """Add one candidate feature, refit on train, and measure val flips."""
    X_aug = np.column_stack([X_base, cand_col]).astype(np.float32)
    sc = _fit_logreg(X_aug, y, tr, reg_c)
    th = tune_val_thresholds_clean(sc[va], y[va])
    pred_va = (sc[va] >= th["max_f1"]).astype(np.int64)
    flips = compute_flip_matrix(y[va], pred_base_va, pred_va)
    f1_base = float(clean_binary_metrics(y[va], pred_base_va)["f1"] or 0.0)
    f1_new = float(
        clean_binary_metrics(y[va], pred_va, y_score=sc[va])["f1"] or 0.0
    )
    return {
        "flips": flips, "val_f1": f1_new,
        "delta_f1": round(f1_new - f1_base, 4),
        "sc": sc, "pred_va": pred_va,
    }


def _pick_best_candidate(
    X_cur: np.ndarray, cand_cols: np.ndarray, rem: list[int],
    y: np.ndarray, tr: np.ndarray, va: np.ndarray,
    pred_va: np.ndarray, reg_c: float, min_net_flips: int = 1,
) -> tuple[int | None, dict[str, Any] | None]:
    best_idx, best_ev, best_key = None, None, (0, 0.0)
    for j in rem:
        ev = evaluate_candidate_on_loss(
            X_cur, cand_cols[:, j], y, tr, va, pred_va, reg_c=reg_c,
        )
        ok = ev["flips"]["net_flips"] >= min_net_flips and ev["delta_f1"] > 0.0
        key = (ev["flips"]["net_flips"], ev["delta_f1"])
        if ok and key > best_key:
            best_idx, best_ev, best_key = j, ev, key
    return best_idx, best_ev


def _init_greedy_state(
    X_base: np.ndarray, y: np.ndarray, tr: np.ndarray,
    va: np.ndarray, reg_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    sc0 = _fit_logreg(X_base, y, tr, reg_c)
    th0 = tune_val_thresholds_clean(sc0[va], y[va])
    pred_va = (sc0[va] >= th0["max_f1"]).astype(np.int64)
    return np.asarray(X_base, dtype=np.float32), pred_va


def _record_step(
    name: str, ev: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name, "val_f1": ev["val_f1"],
        "delta_f1": ev["delta_f1"], **ev["flips"],
    }


def greedy_select_candidates(
    X_base: np.ndarray, cand_cols: np.ndarray, cand_names: Sequence[str],
    y: np.ndarray, tr: np.ndarray, va: np.ndarray,
    reg_c: float = 1.0, min_net_flips: int = 1, max_select: int = 6,
) -> dict[str, Any]:
    """Greedily select candidates with positive net flips & F1 gain."""
    X_cur, pred_va = _init_greedy_state(X_base, y, tr, va, reg_c)
    rem, sel_idx, history = list(range(cand_cols.shape[1])), [], []
    for _ in range(min(max_select, len(rem))):
        j, ev = _pick_best_candidate(
            X_cur, cand_cols, rem, y, tr, va, pred_va, reg_c, min_net_flips,
        )
        if j is None or ev is None:
            break
        X_cur = np.column_stack([X_cur, cand_cols[:, j]]).astype(np.float32)
        pred_va, _ = ev["pred_va"], (sel_idx.append(j), rem.remove(j))
        history.append(_record_step(cand_names[j], ev))
    sel_n = [cand_names[i] for i in sel_idx]
    return {"selected_indices": sel_idx, "selected_names": sel_n,
            "history": history, "X_expanded": X_cur, "val_preds": pred_va}


def _split_metrics(
    sc: np.ndarray, y: np.ndarray, splits: np.ndarray,
    th: dict[str, Any], eval_test: bool,
) -> dict[str, dict[str, float | None]]:
    split_ids = (("train", 0), ("val", 1), ("test", 2))
    active = split_ids if eval_test else split_ids[:2]
    out: dict[str, dict[str, float | None]] = {}
    for sname, sid in active:
        m = splits == sid
        yp = (sc[m] >= th["max_f1"]).astype(np.int64)
        hp = ((sc[m] >= th["hp_85"]).astype(np.int64)
              if th["hp_85"] is not None else None)
        out[sname] = clean_binary_metrics(y[m], yp, y_score=sc[m], hp_pred=hp)
    return out


def _sweep_logreg_val(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, reg_cs: Sequence[float],
) -> tuple[float, dict[str, Any], np.ndarray]:
    tr, va = splits == 0, splits == 1
    best_f1, best_c, best_sc, best_th = -1.0, 1.0, np.zeros(len(y)), {}
    for c in reg_cs:
        sc = _fit_logreg(X, y, tr, float(c))
        th = tune_val_thresholds_clean(sc[va], y[va])
        yp = (sc[va] >= th["max_f1"]).astype(int)
        f1_v = float(clean_binary_metrics(y[va], yp)["f1"] or 0.0)
        if f1_v > best_f1:
            best_f1, best_c, best_sc, best_th = f1_v, float(c), sc, th
    return best_c, best_th, best_sc


def fit_eval_linear_apo(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray,
    reg_cs: Sequence[float] = (0.1, 0.25, 1.0, 2.0), eval_test: bool = False,
) -> dict[str, Any]:
    """Fit LogReg on train, select C & thresholds on val, optionally eval."""
    best_c, best_th, best_sc = _sweep_logreg_val(X, y, splits, reg_cs)
    preds = (best_sc >= best_th["max_f1"]).astype(np.int64)
    return {
        "best_c": best_c, "thresholds": best_th,
        "scores": best_sc, "preds": preds,
        "metrics": _split_metrics(best_sc, y, splits, best_th, eval_test),
    }


def verify_tree_5backend_parity(
    clf: DecisionTreeClassifier, X: np.ndarray,
    names: Sequence[str], cache_dir: str | None = None,
) -> tuple[Any, dict[str, float], np.ndarray]:
    """Compile sklearn tree -> CEL -> C99 and assert 0-diff (5 backends)."""
    cel, op_p = compile_sklearn_tree_cel(clf, names, cache_dir=cache_dir)
    sd = scores_matrix_to_dict(X, names)
    y_sk = clf.predict(X).astype(np.int64)
    mat = cel.pack_score_matrix(sd) if cel.feature_names else X[:, :1]
    preds = [
        cel.eval_numpy_compiled(sd, op_p), cel.eval_c(sd, op_p),
        cel.eval_c_matrix(mat, op_p), cel.eval_celpy(sd, op_p)[0],
    ]
    if not pipe(preds, lambda arrs: all(np.array_equal(y_sk, a) for a in arrs)):
        raise AssertionError("5-backend tree -> CEL -> C99 parity mismatch!")
    return cel, op_p, preds[1]


def _tree_split_metrics(
    preds: np.ndarray, probs: np.ndarray, y: np.ndarray,
    splits: np.ndarray, eval_test: bool,
) -> dict[str, dict[str, float | None]]:
    split_ids = (("train", 0), ("val", 1), ("test", 2))
    active = split_ids if eval_test else split_ids[:2]
    return {
        sname: clean_binary_metrics(
            y[splits == sid], preds[splits == sid],
            y_score=probs[splits == sid], hp_pred=None,
        )
        for sname, sid in active
    }


def _select_best_tree_val(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, depths: Sequence[int],
) -> tuple[int, DecisionTreeClassifier]:
    tr, va = splits == 0, splits == 1
    best_f1, best_d, best_clf = -1.0, int(depths[0]), None
    for d in depths:
        clf = DecisionTreeClassifier(
            max_depth=int(d), min_samples_leaf=20, random_state=42,
        ).fit(X[tr], y[tr])
        f1_v = float(clean_binary_metrics(y[va], clf.predict(X[va]))["f1"] or 0)
        if f1_v > best_f1:
            best_f1, best_d, best_clf = f1_v, int(d), clf
    assert best_clf is not None
    return best_d, best_clf


def fit_eval_tree_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    splits: np.ndarray, depths: Sequence[int] = (2, 3, 4, 6),
    eval_test: bool = False,
) -> dict[str, Any]:
    """Select tree depth on val, compile C99 CEL, verify 5-backend parity."""
    best_d, best_clf = _select_best_tree_val(X, y, splits, depths)
    cel, op_p, y_c = verify_tree_5backend_parity(best_clf, X, feature_names)
    probs = best_clf.predict_proba(X)[:, 1].astype(np.float32)
    return {
        "best_depth": best_d, "cel": cel, "op_params": op_p,
        "preds": y_c, "probs": probs,
        "metrics": _tree_split_metrics(y_c, probs, y, splits, eval_test),
    }
