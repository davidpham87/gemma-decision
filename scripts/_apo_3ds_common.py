"""Shared pure helpers for 3-dataset cached-embedding APO strategy runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeRegressor

from gemma_decision.policy import aggregate_matrix

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "embed_vt140"
PROMPT_NPZ_PATH = DATA_DIR / "apo_3ds_prompts_256d_int8.npz"


def dequantize_l2(arr_i8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize [N, D] int8 vectors with per-row scales and L2-normalize."""
    x = arr_i8.astype(np.float32) * scales.astype(np.float32)[:, None]
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def load_prompt_lookup(npz_path: Path | str = PROMPT_NPZ_PATH) -> dict[str, np.ndarray]:
    """Load prompt embeddings from npz as {prompt_text: L2-normed float32[256]}."""
    raw = np.load(Path(npz_path), allow_pickle=False)
    prompts = [str(p) for p in raw["prompts" if "prompts" in raw.files else "keys"]]
    if "embs_i8" in raw.files and "scales" in raw.files:
        vecs = dequantize_l2(raw["embs_i8"], raw["scales"])
    else:
        arr = np.asarray(raw["embs_f32"], dtype=np.float32)
        vecs = (arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return {p: vecs[i] for i, p in enumerate(prompts)}


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    arr = np.asarray(z, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))).astype(np.float32)


def logit(p: np.ndarray) -> np.ndarray:
    """Numerically stable log-odds transform."""
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _stratified_split_3way(y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, ...]:
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr, tmp = next(s1.split(np.zeros(len(y)), y))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_r, te_r = next(s2.split(np.zeros(len(tmp)), y[tmp]))
    return np.sort(tr), np.sort(tmp[va_r]), np.sort(tmp[te_r])


def _extract_labels_and_aux(ds_id: str, raw_labels: list[Any]) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    if ds_id == "shopify_product_catalogue":
        y = np.array([1 if r["ground_truth_is_secondhand"] else 0 for r in raw_labels], np.int64)
        top_cats = [str(r["ground_truth_category"]).split(" > ")[0] for r in raw_labels]
        return y, {}, top_cats
    if ds_id == "crisismmd":
        return np.array([1 if int(r) == 0 else 0 for r in raw_labels], np.int64), {}, []
    return np.array([1 if int(bool(r)) else 0 for r in raw_labels], np.int64), {}, []


def _make_split_indices(ds_id: str, splits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if ds_id == "crisismmd":
        return np.flatnonzero(splits == "train"), np.flatnonzero(splits == "dev"), np.flatnonzero(splits == "test")
    if ds_id == "shopify_product_catalogue":
        tr_all, te = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "test")
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42)
        tr_r, va_r = next(sss.split(np.zeros(len(tr_all)), y[tr_all]))
        return np.sort(tr_all[tr_r]), np.sort(tr_all[va_r]), np.sort(te)
    return _stratified_split_3way(y, seed=42)


def _split_code_array(n: int, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> np.ndarray:
    sp = np.full(n, -1, dtype=np.int8)
    sp[tr], sp[va], sp[te] = 0, 1, 2
    return sp


def _cos_img_txt(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    return np.clip(np.sum(img * txt, axis=1).astype(np.float32), -1.0, 1.0)


def _load_modalities(raw: Any) -> dict[str, np.ndarray]:
    return {m: dequantize_l2(raw[f"{m}_i8"], raw[f"{m}_scale"]) for m in ("img", "txt", "mm")}


def load_cached_dataset(ds_id: str) -> dict[str, Any]:
    """Load cached 256d int8 multimodal embeddings, verified row_keys, and sidecar."""
    from gemma_decision.row_index import load_embeddings_with_keys
    from scripts._apo_3ds_sidecar import load_sidecar_rows
    emb_path = DATA_DIR / ds_id / "embeddings_vt140_256d_int8.npz"
    raw, row_keys = load_embeddings_with_keys(emb_path)
    labels_raw = json.loads(str(raw["labels_json"].item()))
    y, aux, top_cats = _extract_labels_and_aux(ds_id, labels_raw)
    tr, va, te = _make_split_indices(ds_id, np.array([str(s) for s in raw["splits"]]), y)
    mods = _load_modalities(raw)
    return {
        "dataset_id": ds_id, "modalities": mods, "cos_it": _cos_img_txt(mods["img"], mods["txt"]),
        "seq_lens": np.asarray(raw["seq_lens"], dtype=np.int32),
        "img_widths": np.asarray(raw["img_widths"], dtype=np.int32),
        "img_heights": np.asarray(raw["img_heights"], dtype=np.int32),
        "row_indices": np.asarray(raw["row_indices"], dtype=np.int64),
        "y": y, "aux": aux, "top_cats": top_cats, "labels_raw": labels_raw,
        "tr": tr, "va": va, "te": te, "sp": _split_code_array(len(y), tr, va, te),
        "row_keys": row_keys, "sidecar": load_sidecar_rows(ds_id, len(y)),
    }


def orthonormal_basis(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Build [K, D] orthonormal basis via reduced QR."""
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    mat = np.stack([np.asarray(v, np.float64).reshape(-1) for v in vectors], axis=1)
    q, r = np.linalg.qr(mat, mode="reduced")
    keep = np.abs(np.diag(r)) > 1e-7
    return np.ascontiguousarray(q[:, keep].T, dtype=np.float32)


def gram_schmidt_residualize(
    vec: np.ndarray, basis: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Project `vec` orthogonal to rows of `basis`; return (unit_perp, ratio)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm_v = float(np.linalg.norm(v))
    if norm_v < 1e-12:
        return np.zeros_like(v, dtype=np.float32), 0.0
    if basis.size == 0 or basis.shape[0] == 0:
        return (v / norm_v).astype(np.float32), 1.0
    b64 = np.asarray(basis, dtype=np.float64)
    perp = v - (b64.T @ (b64 @ v))
    norm_p = float(np.linalg.norm(perp))
    if norm_p < 1e-12:
        return np.zeros_like(v, dtype=np.float32), 0.0
    return (perp / norm_p).astype(np.float32), round(float(norm_p / norm_v), 5)


def sample_orth_and_res_corr(
    col_tr: np.ndarray, active_cols_tr: Sequence[np.ndarray], res_tr: np.ndarray,
) -> tuple[float, float]:
    """Return (orthogonality_ratio, |corr(col_perp, res_tr)|) on train."""
    c = np.asarray(col_tr, np.float64) - float(np.mean(col_tr))
    r = np.asarray(res_tr, np.float64) - float(np.mean(res_tr))
    if not active_cols_tr:
        denom = max(float(np.linalg.norm(c) * np.linalg.norm(r)), 1e-12)
        return 1.0, round(abs(float(np.dot(c, r)) / denom), 5)
    centered = [np.asarray(a, np.float64) - float(np.mean(a)) for a in active_cols_tr]
    c_perp, orth = gram_schmidt_residualize(c, orthonormal_basis(centered))
    denom = max(float(np.linalg.norm(c_perp) * np.linalg.norm(r)), 1e-12)
    return orth, round(abs(float(np.dot(c_perp, r)) / denom), 5)


def _pack_head(
    w: np.ndarray, b: float, scale: float, modality: str,
    reg_c: float, orth_r: float, fit_scope: str, raw_norm: float,
) -> dict[str, Any]:
    return {
        "w": w.astype(np.float32), "b": float(b), "modality": modality,
        "scale": round(float(scale), 5), "reg_c": reg_c,
        "orth_emb_ratio": orth_r, "fit_scope": fit_scope,
        "raw_coef_norm": round(float(raw_norm), 4),
    }


def fit_modality_head(
    X_tr: np.ndarray, y_tr: np.ndarray, modality: str, reg_c: float = 1.0,
    sample_weight: np.ndarray | None = None, emb_basis: np.ndarray | None = None,
    fit_scope: str = "train_full",
) -> dict[str, Any]:
    """Fit normalized linear head on `X_tr` with optional embedding orthogonalization."""
    clf = LogisticRegression(alpha=1.0 / max(reg_c, 1e-6), max_iter=400, random_state=42)
    clf.fit(X_tr, y_tr, sample_weight=sample_weight)
    w_raw = np.asarray(clf.coef_[0], dtype=np.float32)
    w_norm = max(float(np.linalg.norm(w_raw)), 1e-8)
    if emb_basis is not None and emb_basis.size > 0:
        w_unit, orth_r = gram_schmidt_residualize(w_raw, emb_basis)
        b_unit = float(-np.median(X_tr @ w_unit))
        return _pack_head(w_unit, b_unit, 1.0, modality, reg_c, orth_r, fit_scope, w_norm)
    return _pack_head(w_raw / w_norm, float(clf.intercept_[0]) / w_norm, w_norm, modality, reg_c, 1.0, fit_scope, w_norm)


def score_head(X: np.ndarray, head: Mapping[str, Any]) -> np.ndarray:
    """Compute calibrated sigmoid score σ(scale * (w·x + b)) for a linear head."""
    sc = float(head.get("scale", 1.0))
    z = sc * (X @ np.asarray(head["w"], np.float32) + float(head.get("b", 0.0)))
    return sigmoid(z)


def fit_error_cluster_heads(
    ds: Mapping[str, Any], p_tr: np.ndarray, tau: float,
    emb_basis_by_mod: Mapping[str, np.ndarray], iter_tag: str, n_clusters: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine train-only Spherical K-Means FP/FN clusters and fit contrastive heads."""
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    pred_tr = (p_tr >= tau).astype(np.int64)
    fp_loc = np.flatnonzero((y_tr == 0) & (pred_tr == 1))
    fn_loc = np.flatnonzero((y_tr == 1) & (pred_tr == 0))
    snap: dict[str, Any] = {"iter": iter_tag, "n_fp_train": int(len(fp_loc)), "n_fn_train": int(len(fn_loc))}
    cands: list[dict[str, Any]] = []
    for kind, locs, target_y in (("fp", fp_loc, 0), ("fn", fn_loc, 1)):
        new_c, info = _cluster_group(ds, ds["modalities"]["mm"][tr], y_tr, locs, kind, target_y, emb_basis_by_mod, iter_tag, n_clusters)
        snap[f"{kind}_clusters"] = info
        cands.extend(new_c)
    return cands, snap


def _cluster_group(
    ds: Mapping[str, Any], X_mm_tr: np.ndarray, y_tr: np.ndarray, locs: np.ndarray,
    kind: str, target_y: int, emb_basis_by_mod: Mapping[str, np.ndarray],
    iter_tag: str, n_clusters: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(locs) < 12:
        return [], []
    k = max(1, min(n_clusters, len(locs) // 6))
    cl = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=5, batch_size=256).fit_predict(X_mm_tr[locs])
    cands, info = [], []
    for cid in range(k):
        mem = locs[cl == cid]
        if len(mem) < 6:
            continue
        cand = _build_cluster_cand(ds, y_tr, mem, kind, target_y, cid, emb_basis_by_mod, iter_tag)
        ev = cand["node"]["training_evidence"]
        info.append({"cluster_id": int(cid), "size": int(len(mem)), "sample_row_indices": ev["row_indices"][:5],
                     "sample_native_ids": ev["native_ids"][:5], "grounded_cues": ev["grounded_cues"]})
        cands.append(cand)
    return cands, info


def _build_cluster_cand(
    ds: Mapping[str, Any], y_tr: np.ndarray, mem: np.ndarray, kind: str,
    target_y: int, cid: int, emb_basis_by_mod: Mapping[str, np.ndarray], iter_tag: str,
) -> dict[str, Any]:
    from scripts._apo_3ds_sidecar import ground_error_cluster_node
    tr, opp = ds["tr"], np.flatnonzero(y_tr == (1 - target_y))
    n_opp = min(len(opp), max(len(mem) * 3, 60))
    opp_sel = np.random.default_rng(42 + cid).choice(opp, size=n_opp, replace=False) if len(opp) > n_opp else opp
    sel = np.concatenate([mem, opp_sel])
    y_sub = np.concatenate([np.ones(len(mem), np.int64), np.zeros(len(opp_sel), np.int64)])
    y_dir = y_sub if target_y == 1 else (1 - y_sub)
    hd = fit_modality_head(
        ds["modalities"]["mm"][tr[sel]], y_dir, "mm", reg_c=1.0,
        emb_basis=emb_basis_by_mod.get("mm"), fit_scope=f"train_{kind}_cluster_{cid}_vs_{n_opp}_opp",
    )
    node = ground_error_cluster_node(ds, kind, cid, tr[mem], tr[opp_sel])
    return {"id": f"ch_{kind}_{iter_tag}_c{cid}", "head": hd, "node": node}


def _newton_deltas(
    leaf_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray,
    n_nodes: int, reg_lambda: float = 15.0, max_step: float = 2.0,
) -> np.ndarray:
    deltas = np.zeros(n_nodes, dtype=np.float32)
    res = y_tr.astype(np.float64) - p_tr.astype(np.float64)
    hess = np.maximum(p_tr.astype(np.float64) * (1.0 - p_tr.astype(np.float64)), 1e-4)
    for lid in np.unique(leaf_tr):
        m = leaf_tr == lid
        deltas[int(lid)] = float(np.clip(np.sum(res[m]) / (np.sum(hess[m]) + reg_lambda), -max_step, max_step))
    return deltas


def fit_newton_residual_step(
    F_all: np.ndarray, y_tr: np.ndarray, p_prev_all: np.ndarray, tr_idx: np.ndarray,
    max_depth: int = 3, min_leaf: int = 30, eta: float = 0.28, reg_lambda: float = 15.0,
) -> dict[str, Any]:
    """Fit shallow Newton-damped log-odds residual tree on train indices."""
    p_tr = p_prev_all[tr_idx]
    res_tr = (y_tr.astype(np.float32) - p_tr).astype(np.float32)
    ml = max(5, min(min_leaf, max(5, len(tr_idx) // 25)))
    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=ml, random_state=42)
    tree.fit(F_all[tr_idx], res_tr)
    deltas = _newton_deltas(tree.apply(F_all[tr_idx]), y_tr, p_tr, tree.tree_.node_count, reg_lambda)
    p_new = sigmoid(logit(p_prev_all) + float(eta) * deltas[tree.apply(F_all)])
    return {"tree": tree, "deltas": deltas, "p_new": p_new, "eta": float(eta),
            "max_depth": int(max_depth), "min_leaf": int(ml), "reg_lambda": float(reg_lambda)}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, tau: float) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, log-loss, F1, precision, recall, and accuracy."""
    yt = np.asarray(y_true, dtype=np.int64)
    pc = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (pc >= tau).astype(np.int64)
    tp = int(np.sum((yt == 1) & (pred == 1)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(yt, pc)), 5),
        "pr_auc": round(float(average_precision_score(yt, pc)), 5),
        "log_loss": round(float(log_loss(yt, pc, labels=[0, 1])), 5),
        "f1": round(float(f1_score(yt, pred, zero_division=0)), 5),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "accuracy": round(float(np.mean(yt == pred)), 4),
    }


def tune_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Grid-search optimal F1 threshold strictly on validation split."""
    p_hi = max(0.75, float(np.quantile(p_val, 0.995)))
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.75, 75), np.linspace(0.02, p_hi, 60)]))
    yt = np.asarray(y_val, dtype=np.int64)
    preds = np.asarray(p_val, dtype=np.float64)[None, :] >= grid[:, None]
    tp = (preds & (yt[None, :] == 1)).sum(axis=1)
    denom = preds.sum(axis=1) + int(yt.sum())
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return round(float(grid[int(np.argmax(f1s))]), 4)


def compute_flips(y: np.ndarray, prev_pred: np.ndarray, new_pred: np.ndarray) -> dict[str, int]:
    """Count exact flip transitions between previous and updated predictions."""
    yt, pa, pb = y.astype(int), prev_pred.astype(int), new_pred.astype(int)
    return {
        "fp_to_tn": int(np.sum((yt == 0) & (pa == 1) & (pb == 0))),
        "fn_to_tp": int(np.sum((yt == 1) & (pa == 0) & (pb == 1))),
        "tp_to_fn": int(np.sum((yt == 1) & (pa == 1) & (pb == 0))),
        "tn_to_fp": int(np.sum((yt == 0) & (pa == 0) & (pb == 1))),
        "total": int(np.sum(pa != pb)),
    }


def compute_stability(
    y: np.ndarray, prev_pred: np.ndarray, new_pred: np.ndarray,
    prev_p: np.ndarray, new_p: np.ndarray,
) -> dict[str, Any]:
    """Measure correct-prediction preservation rate and probability drift."""
    yt, pa, pb = y.astype(int), prev_pred.astype(int), new_pred.astype(int)
    ok = yt == pa
    pres = int(np.sum(ok & (yt == pb)))
    reg = int(np.sum(ok & (yt != pb)))
    gain = int(np.sum((~ok) & (yt == pb)))
    drift = float(np.mean(np.abs(new_p[ok] - prev_p[ok]))) if np.any(ok) else 0.0
    return {
        "prev_correct": int(np.sum(ok)), "preserved": pres, "regressions": reg,
        "gains": gain, "net_gain": gain - reg,
        "correct_preserved_rate": round(pres / max(int(np.sum(ok)), 1), 5),
        "correct_prob_drift": round(drift, 5),
    }


def col_cache_key(node: Mapping[str, Any], ds_id: str, child_keys: Sequence[str] = ()) -> str:
    """Content-addressed SHA-256 memo key for SoA pure-function caching."""
    payload = {"ds": ds_id, "node": node, "children": list(child_keys)}
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def prompt_pair_direction(
    node: Mapping[str, Any], prompt_embs: Mapping[str, np.ndarray] | None,
) -> np.ndarray | None:
    """Return L2-normalized (mean(v_pos) - mean(v_neg)) direction for a prompt node."""
    if not prompt_embs or not node.get("pos") or not node.get("neg"):
        return None
    if any(p not in prompt_embs for p in node["pos"]) or any(n not in prompt_embs for n in node["neg"]):
        return None
    v_pos = np.mean(np.stack([prompt_embs[p] for p in node["pos"]], axis=0), axis=0)
    v_neg = np.mean(np.stack([prompt_embs[n] for n in node["neg"]], axis=0), axis=0)
    diff = (v_pos - v_neg).astype(np.float64)
    nrm = float(np.linalg.norm(diff))
    return (diff / max(nrm, 1e-8)).astype(np.float32) if nrm > 1e-12 else None


def _score_positive_desc(
    X: np.ndarray, node: Mapping[str, Any], prompt_embs: Mapping[str, np.ndarray],
) -> np.ndarray:
    v_pos = np.stack([prompt_embs[p] for p in node["pos"]], axis=0)
    v_neg = np.stack([prompt_embs[n] for n in node["neg"]], axis=0)
    s_pos = np.mean(X @ v_pos.T, axis=1, dtype=np.float64)
    s_neg = np.mean(X @ v_neg.T, axis=1, dtype=np.float64)
    temp = max(float(node.get("temperature", 0.05)), 1e-4)
    return sigmoid((s_pos - s_neg) / temp)


def _residual_dirs_by_mod(
    ds: Mapping[str, Any], p_tr: np.ndarray, emb_basis_by_mod: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    tr = ds["tr"]
    res_tr = ds["y"][tr].astype(np.float64) - p_tr.astype(np.float64)
    empty = np.zeros((0, 0), dtype=np.float32)
    out: dict[str, np.ndarray] = {}
    for mod in ("mm", "img", "txt"):
        grad = ds["modalities"][mod][tr].T @ res_tr
        out[mod], _ = gram_schmidt_residualize(grad, emb_basis_by_mod.get(mod, empty))
    return out


def _make_prompt_cand(spec: Mapping[str, Any], emb_orth: float, step_idx: int) -> dict[str, Any]:
    mod = str(spec.get("modality", "mm"))
    pos, neg = list(spec["pos"]), list(spec["neg"])
    temp = float(spec.get("temperature", 0.05))
    cid = str(spec.get("id") or f"pd_{mod}_{spec.get('dimension', f's{step_idx}')}")
    q = str(spec.get("question") or f'Which description better matches this item: "{pos[0]}" or "{neg[0]}"?')
    node = {
        "kind": "positive_description", "modality": mod,
        "dimension": str(spec.get("dimension", cid)),
        "pos": pos, "neg": neg, "temperature": temp,
        "question": q, "semantic_label": str(spec.get("semantic_label", cid)),
        "formula": f"softmax([mean(x_{mod} · v_pos), mean(x_{mod} · v_neg)] / {temp})[0]",
        "chunk_agg": {"op": "mean", "params": {}},
    }
    return {"id": cid, "head": None, "emb_orth": emb_orth, "node": node}


def mine_domain_prompt_pairs(
    ds: Mapping[str, Any], p_tr: np.ndarray, emb_basis_by_mod: Mapping[str, np.ndarray],
    prompt_embs: Mapping[str, np.ndarray], pool: Sequence[Mapping[str, Any]],
    used_ids: set[str], step_idx: int, top_k: int = 3,
) -> list[dict[str, Any]]:
    """Rank domain-scoped prompt pairs by orthogonal residual alignment."""
    d_perp = _residual_dirs_by_mod(ds, p_tr, emb_basis_by_mod)
    empty = np.zeros((0, 0), dtype=np.float32)
    scored: list[tuple[float, float, Mapping[str, Any]]] = []
    for spec in pool:
        cid = str(spec.get("id") or f"pd_{spec.get('modality', 'mm')}_{spec.get('dimension', '')}")
        u = None if cid in used_ids else prompt_pair_direction(spec, prompt_embs)
        if u is not None:
            mod = str(spec.get("modality", "mm"))
            _, eo = gram_schmidt_residualize(u, emb_basis_by_mod.get(mod, empty))
            scored.append((abs(float(np.dot(u, d_perp[mod]))) * (0.5 + 0.5 * eo), eo, spec))
    scored.sort(key=lambda t: -t[0])
    return [_make_prompt_cand(spec, eo, step_idx) for _, eo, spec in scored[:top_k]]


def eval_policy_columns(
    policy: Mapping[str, Any], ds: Mapping[str, Any],
    heads: Mapping[str, Mapping[str, Any]], memo: dict[str, np.ndarray],
    prompt_embs: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Evaluate policy DAG in SoA order with pure-function column memoization."""
    judgments = policy["judgments"]
    keys, cols, stats = {}, {}, {"hits": 0, "misses": 0}
    for nid in _topo_order(judgments):
        node = judgments[nid]
        k = col_cache_key(node, ds["dataset_id"], [keys[c] for c in node.get("children", ())])
        keys[nid] = k
        if k in memo:
            cols[nid], stats["hits"] = memo[k], stats["hits"] + 1
        else:
            cols[nid] = _compute_node_col(nid, node, ds, heads, cols, prompt_embs)
            memo[k], stats["misses"] = cols[nid], stats["misses"] + 1
    return cols, stats


def _topo_order(judgments: Mapping[str, Mapping[str, Any]]) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []

    def visit(nid: str) -> None:
        if nid in seen:
            return
        seen.add(nid)
        for cid in judgments[nid].get("children", ()):
            visit(cid)
        order.append(nid)

    for nid in sorted(judgments.keys()):
        visit(nid)
    return order


def _compute_node_col(
    nid: str, node: Mapping[str, Any], ds: Mapping[str, Any],
    heads: Mapping[str, Mapping[str, Any]], cols: Mapping[str, np.ndarray],
    prompt_embs: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    kind = node["kind"]
    if kind == "rubric":
        mat = np.column_stack([cols[c] for c in node["children"]]).astype(np.float32)
        return aggregate_matrix(mat, node.get("child_agg"))
    if kind == "positive_description":
        mod = str(node.get("modality", "mm"))
        return _score_positive_desc(ds["modalities"][mod], node, prompt_embs or {})
    if node.get("source") == "cross_modal_cos":
        return np.clip((ds["cos_it"] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    mod = str(node.get("modality", "mm"))
    if mod == "img_minus_txt":
        vec = ds["modalities"]["img"] - ds["modalities"]["txt"]
        nrm = np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
        return score_head((vec / nrm).astype(np.float32), heads[nid])
    return score_head(ds["modalities"][mod], heads[nid])
