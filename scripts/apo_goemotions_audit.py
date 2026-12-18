"""GoEmotions Anger APO Pipeline & Auditable JSON Exporter."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

from datasets import load_dataset
import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._apo_goemotions_helpers import (
    ANGER_IDX,
    GOEMOTIONS_LABELS,
    binary_log_loss,
    build_feature_pool,
    compute_flips,
    compute_knn_links,
    compute_pca_3d,
    compute_split_metrics,
    dequant_l2,
    eval_tree_metrics,
    extract_continuous_loss,
    fit_logreg_combiner,
    normalize_l2,
    row_log_losses,
    select_audit_indices,
    serialize_tree,
    tree_paths_for_rows,
    tune_val_threshold,
)

PROMPT_FILES: tuple[Path, ...] = (
    ROOT / "data/full_256d_int8/apo_v2_all_prompts_256d_int8.npz",
    ROOT / "data/full_256d_int8/apo_v2_prompts_256d_int8.npz",
    ROOT / "data/full_256d_int8/align_prompts_256d_int8.npz",
    ROOT / "data/full_256d_int8/goemotions/loss_apo_prompts_256d_int8.npz",
    ROOT / "data/full_256d_int8/goemotions/prompt_embs_256d_int8.npz",
)
EMB_NPZ = ROOT / "data/full_256d_int8/goemotions/embeddings_256d_int8.npz"
OUT_JSON = ROOT / "results/apo_goemotions_audit.json"
WEBAPP_JSON = ROOT / "webapp/public/data/goemotions_audit.json"


def load_prompt_lookup(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    """Load and L2-normalize cached prompt embeddings from npz files."""
    lookup: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as z:
            vecs = normalize_l2(z["embs_f32"])
            for k, v in zip(z["keys"], vecs):
                lookup[str(k)] = v
    return lookup


def load_aligned_goemotions() -> dict[str, Any]:
    """Load cached embeddings and HuggingFace texts, verifying exact alignment."""
    with np.load(EMB_NPZ, allow_pickle=False) as z:
        X, splits, labels_28 = dequant_l2(z["txt_i8"], z["txt_scale"]), z["splits"].astype(np.int64), z["labels_28"].astype(np.int64)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    assert (int(np.sum(splits == 0)), int(np.sum(splits == 1)), int(np.sum(splits == 2))) == (43410, 5426, 5427)
    te_ds, l28_te = ds["test"], labels_28[splits == 2]
    assert len(te_ds) == 5427
    assert all(np.array_equal(np.flatnonzero(l28_te[i]), sorted(labs)) for i, labs in enumerate(te_ds["labels"]))
    return {
        "X": X, "splits": splits, "labels_28": labels_28,
        "y": (labels_28[:, ANGER_IDX] == 1).astype(np.int64),
        "texts_test": list(te_ds["text"]),
    }


def _feature_matrix(active: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.ascontiguousarray(np.column_stack([f["scores"] for f in active]), dtype=np.float32)


def greedy_select_feature(
    active: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]],
    y: np.ndarray, splits: np.ndarray,
) -> dict[str, Any]:
    """Select unused candidate minimizing validation binary log-loss."""
    best = (float("inf"), candidates[0])
    for cand in candidates:
        X_mat = _feature_matrix([*active, cand])
        _, probs, _ = fit_logreg_combiner(X_mat, y, splits)
        va_ll = binary_log_loss(y[splits == 1], probs[splits == 1])
        if va_ll < best[0]:
            best = (va_ll, cand)
    return best[1]


def _schema_entry(feat: dict[str, Any], weight: float) -> dict[str, Any]:
    base = {
        "name": feat["name"], "kind": feat["kind"],
        "dimension": feat["dimension"], "policy_question": feat["policy_question"],
        "temperature": float(feat["temperature"]), "linear_weight": round(float(weight), 5),
    }
    if feat["kind"] == "positive_description":
        return {**base, "pos_choices": feat["pos_choices"], "neg_choices": feat["neg_choices"]}
    return {**base, "pos_label": feat["pos_label"], "neg_label": feat["neg_label"]}


def run_apo_iteration(
    iteration: int, active: Sequence[dict[str, Any]], data: dict[str, Any],
    prev_preds: np.ndarray | None,
) -> dict[str, Any]:
    """Fit combiner + decision tree on train, tune on val, evaluate all splits."""
    sp, y = data["splits"], data["y"]
    X_mat = _feature_matrix(active)
    clf, probs, best_c = fit_logreg_combiner(X_mat, y, sp)
    tau = tune_val_threshold(y[sp == 1], probs[sp == 1])
    preds = (probs >= tau).astype(np.int64)
    tree = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=25, class_weight="balanced", random_state=42,
    ).fit(X_mat[sp == 0], y[sp == 0])
    return _pack_iteration(iteration, active, clf, best_c, tau, probs, preds, prev_preds, tree, X_mat, sp, y)


def _pack_iteration(
    iteration: int, active: Sequence[dict[str, Any]], clf: Any, best_c: float,
    tau: float, probs: np.ndarray, preds: np.ndarray, prev_preds: np.ndarray | None,
    tree: DecisionTreeClassifier, X_mat: np.ndarray, sp: np.ndarray, y: np.ndarray,
) -> dict[str, Any]:
    te, va, tr = sp == 2, sp == 1, sp == 0
    metrics = {k: compute_split_metrics(y[sp == sid], probs[sp == sid], tau) for k, sid in (("train", 0), ("val", 1), ("test", 2))}
    fl_te = compute_flips(y[te], None if prev_preds is None else prev_preds[te], preds[te])
    fl_va = compute_flips(y[va], None if prev_preds is None else prev_preds[va], preds[va])
    nodes = serialize_tree(tree, X_mat[tr], y[tr], active)
    tree_obj = {"max_depth": int(tree.get_depth()), "n_nodes": len(nodes), "nodes": nodes, **eval_tree_metrics(tree, X_mat[va], y[va], X_mat[te], y[te], nodes)}
    schema = [_schema_entry(f, clf.coef_[0][i]) for i, f in enumerate(active)]
    return {
        "iteration": iteration, "label": f"R{iteration}", "best_c": best_c, "threshold": tau,
        "added_feature": active[-1]["name"] if iteration > 0 else "seed",
        "metrics": metrics, "flips_from_prev": {**fl_te, "test": fl_te, "val": fl_va},
        "schema": schema, "tree": tree_obj, "_probs_te": probs[te], "_preds": preds,
        "_preds_te": preds[te], "_paths_te": tree_paths_for_rows(tree, X_mat[te]),
    }


def run_apo_pipeline(
    data: dict[str, Any], pool: Sequence[dict[str, Any]], n_iters: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run R0..R8 greedy validation-log-loss APO loop."""
    by_name = {f["name"]: f for f in pool}
    active = [by_name["hostile_personal_attack"], by_name["ch_anger_vs_clean"]]
    used = {f["name"] for f in active}
    iters: list[dict[str, Any]] = [run_apo_iteration(0, active, data, None)]
    for r in range(1, n_iters + 1):
        rem = [f for f in pool if f["name"] not in used]
        if not rem:
            break
        nxt = greedy_select_feature(active, rem, data["y"], data["splits"])
        active.append(nxt)
        used.add(nxt["name"])
        iters.append(run_apo_iteration(r, active, data, iters[-1]["_preds"]))
    return iters, active


def _status_label(y_t: int, y_p: int) -> str:
    if y_t == 1 and y_p == 1:
        return "tp"
    if y_t == 0 and y_p == 0:
        return "tn"
    return "fp" if y_t == 0 else "fn"


def _build_audit_point(pid: int, tidx: int, ctx: dict[str, Any]) -> dict[str, Any]:
    preds_it, probs_it, losses_it = ctx["preds_it"], ctx["probs_it"], ctx["losses_it"]
    flips = int(np.sum(preds_it[1:, tidx] != preds_it[:-1, tidx]))
    xyz, fnames, feat_te = ctx["xyz"], ctx["feat_names"], ctx["feat_te"]
    return {
        "id": pid, "test_idx": int(tidx), "text": ctx["texts_te"][tidx],
        "y_true": int(ctx["y_te"][tidx]),
        "emotions": [GOEMOTIONS_LABELS[j] for j in np.flatnonzero(ctx["l28_te"][tidx])],
        "x": round(float(xyz[pid, 0]), 2), "y": round(float(xyz[pid, 1]), 2), "z": round(float(xyz[pid, 2]), 2),
        "probs_by_iter": [round(float(v), 5) for v in probs_it[:, tidx]],
        "preds_by_iter": [int(v) for v in preds_it[:, tidx]],
        "losses_by_iter": [round(float(v), 5) for v in losses_it[:, tidx]],
        "tree_path_by_iter": [paths[tidx] for paths in ctx["paths_it"]],
        "feature_scores": {n: round(float(feat_te[tidx, j]), 5) for j, n in enumerate(fnames)},
        "status_final": _status_label(int(ctx["y_te"][tidx]), int(preds_it[-1, tidx])),
        "mean_log_loss": round(float(np.mean(losses_it[:, tidx])), 6),
        "ever_flipped": flips > 0, "flip_count": flips, "continuous_loss": int(tidx) in ctx["cl_set"],
    }


def _audit_context(
    data: dict[str, Any], iters: Sequence[dict[str, Any]], active: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    te = data["splits"] == 2
    y_te, l28_te, texts_te = data["y"][te], data["labels_28"][te], data["texts_test"]
    probs_it = np.stack([it["_probs_te"] for it in iters], axis=0)
    preds_it = np.stack([it["_preds_te"] for it in iters], axis=0)
    losses_it = np.stack([row_log_losses(y_te, p) for p in probs_it], axis=0)
    paths_it = [it["_paths_te"] for it in iters]
    feat_te, feat_names = _feature_matrix(active)[te], [f["name"] for f in active]
    cl_rows = extract_continuous_loss(y_te, probs_it, preds_it, paths_it, feat_te, feat_names, texts_te, l28_te, 40)
    cl_set = {r["test_idx"] for r in cl_rows}
    audit_idx = select_audit_indices(y_te, preds_it, sorted(cl_set), target_n=1500)
    X_aud = data["X"][te][audit_idx]
    return {
        "y_te": y_te, "l28_te": l28_te, "texts_te": texts_te, "probs_it": probs_it,
        "preds_it": preds_it, "losses_it": losses_it, "paths_it": paths_it,
        "feat_te": feat_te, "feat_names": feat_names, "cl_rows": cl_rows,
        "cl_set": cl_set, "audit_idx": audit_idx, "X_aud": X_aud, "xyz": compute_pca_3d(X_aud),
    }


def build_audit_payload(
    data: dict[str, Any], iters: Sequence[dict[str, Any]], active: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble full auditable JSON payload for export."""
    ctx = _audit_context(data, iters, active)
    audit_pts = [_build_audit_point(i, int(tidx), ctx) for i, tidx in enumerate(ctx["audit_idx"])]
    clean_iters = [{k: v for k, v in it.items() if not k.startswith("_")} for it in iters]
    meta = {
        "dataset": "goemotions_anger", "model_id": "embeddinggemma-2-256d-int8", "mrl_dim": 256,
        "n_train": 43410, "n_val": 5426, "n_test": 5427, "n_iterations": len(clean_iters),
        "n_audit_points": len(audit_pts), "split_audited": "test", "label_names": list(GOEMOTIONS_LABELS),
    }
    return {
        "meta": meta, "dataset": "goemotions_anger", "n_train": 43410, "n_val": 5426,
        "n_test": 5427, "n_test_pos": int(np.sum(ctx["y_te"])), "iterations": clean_iters,
        "continuous_loss_examples": ctx["cl_rows"], "audit_points": audit_pts,
        "graph_links": compute_knn_links(ctx["X_aud"], k=4),
    }


def main() -> None:
    """Run GoEmotions Anger APO pipeline and export JSON artifacts."""
    data = load_aligned_goemotions()
    lookup = load_prompt_lookup(PROMPT_FILES)
    pool = build_feature_pool(data["X"], data["labels_28"], data["splits"], lookup)
    iters, active = run_apo_pipeline(data, pool, n_iters=8)
    payload = build_audit_payload(data, iters, active)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    WEBAPP_JSON.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_JSON, WEBAPP_JSON)
    last = payload["iterations"][-1]["metrics"]["test"]
    print(f"Exported {OUT_JSON} ({len(payload['audit_points'])} audit_points, test_auc={last['roc_auc']}, test_ll={last['log_loss']}, test_f1={last['f1']})")


if __name__ == "__main__":
    main()
