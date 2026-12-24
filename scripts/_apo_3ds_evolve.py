"""Fast 500-iteration APO evolution helpers (incremental Newton, pruning, subsampling).

Keeps `run_apo_3ds.py` lean and AST-compliant (`<=20L/fn`, `<=500L/file`) while
enabling 500-iteration policy search across large datasets in ~30-90s each.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from scripts._apo_3ds_audit import serialize_tree_dict
from scripts._apo_3ds_common import (
    compute_metrics,
    compute_stability,
    eval_policy_columns,
    fit_modality_head,
    fit_newton_residual_step,
    tune_f1_threshold,
)
from scripts._apo_3ds_specs import _leaf_node

TEMP_GRID_500 = (0.02, 0.03, 0.05, 0.08, 0.12, 0.20)
MAX_ACTIVE_FEATURES = 32
MAX_RESIDUAL_TREES = 10
SUBSAMPLE_HEAD_CAP = 4000


def val_ll_auc(y_va: np.ndarray, p_va: np.ndarray) -> tuple[float, float]:
    """Fast validation log-loss and ROC-AUC without threshold grid search."""
    pc = np.clip(np.asarray(p_va, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return round(float(log_loss(y_va, pc, labels=[0, 1])), 5), round(float(roc_auc_score(y_va, pc)), 5)


def is_better_ll_auc(ll_new: float, auc_new: float, prev_va: Mapping[str, float]) -> bool:
    """Strict val log-loss improvement gate (or tie with ROC-AUC gain)."""
    if ll_new < prev_va["log_loss"] - 1e-5:
        return True
    return abs(ll_new - prev_va["log_loss"]) <= 5e-5 and auc_new > prev_va["roc_auc"] + 2e-4


def _stratified_head_subset(tr: np.ndarray, y_tr: np.ndarray, seed: int) -> np.ndarray:
    if len(tr) <= SUBSAMPLE_HEAD_CAP:
        return np.arange(len(tr), dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    prop_p = int(round(SUBSAMPLE_HEAD_CAP * len(pos) / max(len(tr), 1)))
    n_pos = min(len(pos), max(prop_p, min(len(pos), 500)))
    n_neg = min(len(neg), max(SUBSAMPLE_HEAD_CAP - n_pos, min(len(neg), 500)))
    sel_p = pos if len(pos) <= n_pos else rng.choice(pos, size=n_pos, replace=False)
    sel_n = neg if len(neg) <= n_neg else rng.choice(neg, size=n_neg, replace=False)
    return np.sort(np.concatenate([sel_p, sel_n]))


def _orth_head_node(mod: str, step_idx: int, reg_c: float) -> dict[str, Any]:
    return _leaf_node(
        f"orth_res_{mod}_s{step_idx}", mod,
        f"Does the {mod} orthogonal residual direction {step_idx} separate remaining errors from clear cases?",
        f"Residual-weighted Gram-Schmidt orthogonal {mod} head (step {step_idx}, C={reg_c})",
        "Positive residual error pattern", "Contrasting baseline pattern",
        formula=f"sigmoid(w_orth_{mod} · x_{mod} + b)", source="orth_residual_head",
    )


def propose_fast_orth_heads(
    ds: Mapping[str, Any], p_tr: np.ndarray, emb_basis: Mapping[str, np.ndarray], step_idx: int,
) -> list[dict[str, Any]]:
    """Propose one orthogonal residual-weighted head using bounded train subset."""
    tr, y_tr = ds["tr"], ds["y"][ds["tr"]]
    loc = _stratified_head_subset(tr, y_tr, 100 + step_idx)
    res_abs = np.abs(y_tr[loc].astype(np.float64) - p_tr[loc].astype(np.float64))
    sw = (1.0 + 4.0 * res_abs).astype(np.float32)
    reg_c = (0.3, 1.0, 2.5, 6.0)[step_idx % 4]
    mod = ("mm", "img", "txt")[step_idx % 3]
    hd = fit_modality_head(
        ds["modalities"][mod][tr[loc]], y_tr[loc], mod, reg_c=reg_c, sample_weight=sw,
        emb_basis=emb_basis.get(mod), fit_scope=f"train_res_weighted_s{step_idx}_c{reg_c}",
    )
    return [{"id": f"ch_orth_{mod}_s{step_idx}", "head": hd, "node": _orth_head_node(mod, step_idx, reg_c)}]


def propose_prunable_leaves(pol: Mapping[str, Any]) -> list[str]:
    """Return non-rubric leaf IDs not referenced by any rubric (safe to drop)."""
    referenced = {c for nd in pol["judgments"].values() for c in nd.get("children", ())}
    feats = list(pol["decisions"]["features"])
    if len(feats) <= 6:
        return []
    return [nid for nid in feats if pol["judgments"][nid]["kind"] != "rubric" and nid not in referenced]


def drop_node_from_policy(pol: Mapping[str, Any], nid: str) -> dict[str, Any]:
    """Return new policy version with unreferenced leaf `nid` removed."""
    nxt = copy.deepcopy(dict(pol))
    nxt["version"], nxt["parent_version"] = int(pol["version"]) + 1, int(pol["version"])
    nxt["judgments"].pop(nid, None)
    nxt["decisions"]["features"] = [f for f in nxt["decisions"]["features"] if f != nid]
    return nxt


def eval_incremental_newton_step(
    pol: Mapping[str, Any], ev_cur: Mapping[str, Any], ds: Mapping[str, Any], cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate ONE incremental Newton residual tree on top of `ev_cur['p']`."""
    t0 = time.perf_counter()
    feats = list(pol["decisions"]["features"])
    F = np.column_stack([ev_cur["cols"][f] for f in feats]).astype(np.float32)
    res = fit_newton_residual_step(
        F, ds["y"][ds["tr"]], ev_cur["p"], ds["tr"],
        max_depth=cfg["max_depth"], min_leaf=cfg["min_leaf"], eta=cfg["eta"], reg_lambda=cfg["reg_lambda"],
    )
    va, te, p_new = ds["va"], ds["te"], res["p_new"]
    ll_va, auc_va = val_ll_auc(ds["y"][va], p_new[va])
    tau = tune_f1_threshold(ds["y"][va], p_new[va]) if is_better_ll_auc(ll_va, auc_va, ev_cur["m_va"]) else ev_cur["tau"]
    stab = compute_stability(ds["y"][te], (ev_cur["p"][te] >= ev_cur["tau"]), (p_new[te] >= tau), ev_cur["p"][te], p_new[te])
    return {"cols": ev_cur["cols"], "stats": {"hits": len(feats), "misses": 0}, "base": ev_cur["base"],
            "trees": [*ev_cur["trees"], serialize_tree_dict(res, feats)], "p": p_new, "tau": tau,
            "m_va": compute_metrics(ds["y"][va], p_new[va], tau), "m_te": compute_metrics(ds["y"][te], p_new[te], tau),
            "stab": stab, "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def newton_step_cfg(it: int, n_train: int) -> dict[str, Any]:
    """Rotate shallow Newton tree hyperparameters across 500 iterations."""
    idx = (it // 4) % 4
    return {
        "max_depth": (2, 3, 2, 3)[idx],
        "min_leaf": 40 if n_train > 5000 else 18,
        "eta": (0.20, 0.12, 0.08, 0.05)[idx],
        "reg_lambda": (15.0, 25.0, 40.0, 60.0)[idx],
    }


def _prior_preserving_subset(tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if len(tr) <= 10000:
        return tr, None
    rng = np.random.default_rng(42)
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    n_neg = min(len(neg), 7500)
    sel_n = rng.choice(neg, size=n_neg, replace=False)
    loc = np.sort(np.concatenate([pos, sel_n]))
    w_neg = float(len(neg)) / float(n_neg)
    sw = np.where(y_tr[loc] == 1, 1.0, w_neg).astype(np.float32)
    return tr[loc], sw


def fast_candidate_val_score(
    cand_pol: Mapping[str, Any], cand_heads: Mapping[str, Mapping[str, Any]],
    step_cfgs: Sequence[Mapping[str, Any]], ds: Mapping[str, Any],
    memo: dict[str, np.ndarray], prompt_embs: Mapping[str, np.ndarray],
) -> tuple[float, float, dict[str, np.ndarray], dict[str, int]]:
    """Cheap val-only (log_loss, roc_auc) screen avoiding threshold grid & test eval."""
    cols, stats = eval_policy_columns(cand_pol, ds, cand_heads, memo, prompt_embs)
    feats = list(cand_pol["decisions"]["features"])
    F = np.column_stack([cols[f] for f in feats]).astype(np.float32)
    tr_s, sw = _prior_preserving_subset(ds["tr"], ds["y"][ds["tr"]])
    clf = LogisticRegression(alpha=1.0, max_iter=100, random_state=42)
    clf.fit(F[tr_s], ds["y"][tr_s], sample_weight=sw)
    p_cur = clf.predict_proba(F)[:, 1].astype(np.float32)
    for sc in step_cfgs:
        p_cur = fit_newton_residual_step(
            F, ds["y"][tr_s], p_cur, tr_s, max_depth=sc["max_depth"],
            min_leaf=sc["min_leaf"], eta=sc["eta"], reg_lambda=sc.get("reg_lambda", 15.0),
        )["p_new"]
    ll, auc = val_ll_auc(ds["y"][ds["va"]], p_cur[ds["va"]])
    return ll, auc, cols, stats


def compact_iter_record(rec: Mapping[str, Any], keep_full_diff: bool) -> dict[str, Any]:
    """Strip bulky rejected diffs on long (500-iter) runs while keeping all metrics."""
    out = dict(rec)
    if not keep_full_diff and not rec.get("accepted"):
        out["attempted_diff"] = None
    return out
