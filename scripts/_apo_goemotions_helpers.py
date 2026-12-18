"""Pure functional helpers for GoEmotions Anger APO Audit Pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from cytoolz import pipe
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

GOEMOTIONS_LABELS: tuple[str, ...] = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
)
ANGER_IDX: int = 2
SIBLING_INDICES: tuple[int, ...] = (3, 9, 10, 11, 14, 16, 25)

_NEG_WORD_RE = re.compile(
    r"\b(no|not|never|without|non|none|neither|nor|lack|lacking|lacks|"
    r"absent|absence|devoid|avoid|avoiding|cannot|can't|isn't|aren't|"
    r"doesn't|don't|didn't|won't|wouldn't|shouldn't|couldn't|free of)\b",
    re.IGNORECASE,
)
_NON_PFX_RE = re.compile(r"\bnon-[a-z0-9]+", re.IGNORECASE)
_TAG_RE = re.compile(r"(?:^|\s)[@#]\w+|(?:https?://|www\.)", re.IGNORECASE)


def normalize_l2(arr: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 rows."""
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def dequant_l2(arr_i8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize int8 embeddings and L2-normalize each row."""
    raw = arr_i8.astype(np.float32) * scales.astype(np.float32)[:, None]
    return normalize_l2(raw)


def check_positive_choice_lint(text: str) -> dict[str, Any]:
    """Verify zero negation tokens, non- prefixes, or URLs/tags."""
    negs = [m.group(0).lower() for m in _NEG_WORD_RE.finditer(text)]
    pfxs = [m.group(0).lower() for m in _NON_PFX_RE.finditer(text)]
    tags = [m.group(0).strip() for m in _TAG_RE.finditer(text)]
    viols = sorted(set(negs + pfxs + tags))
    return {"ok": len(viols) == 0, "violations": viols}


def load_prompt_lookup(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    """Load and L2-normalize cached prompt embeddings from npz files."""
    lookup: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as z:
            vecs = normalize_l2(z["embs_f32"])
            for k, v in zip(z["keys"], vecs):
                lookup[str(k)] = v
    return lookup


POSITIVE_DESC_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "hostile_personal_attack", "dimension": "hostile_personal_attack",
        "policy_question": "Does this express furious personal anger or hostile resentment?",
        "temperature": 0.05,
        "pos_choices": ["Furious angry outburst expressing rage, hatred, or hostile resentment toward someone."],
        "neg_choices": [
            "Warm supportive encouragement, friendly praise, or joyful shared excitement.",
            "Calm analytical observation, neutral factual comment, or polite everyday reply.",
        ],
    },
    {
        "name": "profanity_intensity", "dimension": "profanity_intensity",
        "policy_question": "Does this use aggressive swearing or enraged profane cursing?",
        "temperature": 0.05,
        "pos_choices": ["Aggressive swearing, profane cursing, or enraged verbal escalation in a heated dispute."],
        "neg_choices": [
            "Playful amused laughter, lighthearted joking, or dry friendly sarcasm.",
            "Sad empathetic sorrow, gentle disappointment, or quiet sympathy for someone.",
        ],
    },
    {
        "name": "explosive_fury_vs_mild_annoyance", "dimension": "explosive_fury_vs_mild_annoyance",
        "policy_question": "Is this intense outrage rather than mild passing annoyance?",
        "temperature": 0.05,
        "pos_choices": ["Intense outrage, furious condemnation, or bitter hostility demanding retaliation."],
        "neg_choices": [
            "Mild passing annoyance, brief eye-roll, or calm everyday frustration about minor inconvenience.",
            "Curious question, thoughtful reflection, or balanced political opinion.",
        ],
    },
    {
        "name": "bitter_personal_blame", "dimension": "bitter_personal_blame",
        "policy_question": "Does this express bitter personal blame, scolding, or yelling insults?",
        "temperature": 0.05,
        "pos_choices": ["Bitter personal blame, furious scolding, or yelling insults at another person."],
        "neg_choices": [
            "Polite disagreement sharing an alternative perspective respectfully.",
            "Self-deprecating humor or casual storytelling about daily life.",
        ],
    },
    {
        "name": "aggressive_confrontation_vs_disgust", "dimension": "aggressive_confrontation_vs_disgust",
        "policy_question": "Is this hot-tempered fury rather than revulsion or worry?",
        "temperature": 0.05,
        "pos_choices": ["Hot-tempered fury, aggressive confrontation, or explosive wrath."],
        "neg_choices": [
            "Physical revulsion, mild distaste, or quiet disapproval expressed calmly.",
            "Fearful worry, anxious concern, or nervous uncertainty about an outcome.",
        ],
    },
    {
        "name": "warm_encouragement_signal", "dimension": "warm_encouragement_signal",
        "policy_question": "Does this express warm gratitude, joy, or admiration?",
        "temperature": 0.05,
        "pos_choices": ["Warm gratitude, love, joy, or admiration."],
        "neg_choices": ["Furious rage, outrage, or hostile attack."],
    },
    {
        "name": "playful_humor_banter_signal", "dimension": "playful_humor_banter_signal",
        "policy_question": "Is this playful humor or casual profanity used for joy?",
        "temperature": 0.05,
        "pos_choices": [
            "Casual profanity used for excitement, praise, or humor.",
            "Passionate praise using profanity for joy.",
        ],
        "neg_choices": ["Profanity aimed in genuine anger, hatred, or personal attack."],
    },
    {
        "name": "sympathy_sadness_signal", "dimension": "sympathy_sadness_signal",
        "policy_question": "Does this express deep sadness, grief, or disappointment?",
        "temperature": 0.05,
        "pos_choices": ["Deep sadness, grief, or disappointment."],
        "neg_choices": ["Genuine anger, hatred, or hostile insult."],
    },
    {
        "name": "calm_analytical_tone", "dimension": "calm_analytical_tone",
        "policy_question": "Is this a calm, objective observation or polite question?",
        "temperature": 0.05,
        "pos_choices": [
            "Objective observation or polite question.",
            "Simple neutral fact check or calm objective statement.",
        ],
        "neg_choices": ["Angry condemnation or sharp confrontational tone."],
    },
    {
        "name": "profane_angry_confrontation", "dimension": "profane_angry_confrontation",
        "policy_question": "Is this an aggressive profane confrontation demanding outrage?",
        "temperature": 0.05,
        "pos_choices": ["Aggressive profane confrontation demanding why someone said something outrageous."],
        "neg_choices": [
            "Polite curiosity, calm disagreement, or lighthearted banter.",
            "Casual swear word expressing mild annoyance, surprise, or humor at a situation.",
        ],
    },
    {
        "name": "hatred_resentment_declaration", "dimension": "hatred_resentment_declaration",
        "policy_question": "Does this declare bitter hatred, loathing, or deep resentment?",
        "temperature": 0.05,
        "pos_choices": ["Bitter declaration of hatred, loathing, or deep resentment toward someone or everything."],
        "neg_choices": [
            "Mild preference, playful complaint, or warm appreciation.",
            "Neutral news summary, calm analysis, or friendly joking.",
        ],
    },
    {
        "name": "mild_irritation_vs_rage", "dimension": "mild_irritation_vs_rage",
        "policy_question": "Is this genuine furious outrage rather than mild irritation?",
        "temperature": 0.05,
        "pos_choices": ["Furious outrage, rage, or aggressive hostility."],
        "neg_choices": [
            "Mild irritation, minor hassle, or eye-roll.",
            "Mildly critical or neutral disagreement.",
        ],
    },
)


CONTRASTIVE_HEAD_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "ch_anger_vs_clean", "dimension": "anger_vs_clean_non_sibling", "pos_label": "anger", "neg_label": "clean_non_sibling", "neg_idx": None, "mode": "clean", "policy_question": "Anger vs clean non-sibling emotions (train fit)?"},
    {"name": "ch_anger_vs_annoyance", "dimension": "anger_vs_annoyance", "pos_label": "anger", "neg_label": "annoyance", "neg_idx": 3, "mode": "pair", "policy_question": "Anger vs annoyance boundary (train fit)?"},
    {"name": "ch_anger_vs_disgust", "dimension": "anger_vs_disgust", "pos_label": "anger", "neg_label": "disgust", "neg_idx": 11, "mode": "pair", "policy_question": "Anger vs disgust boundary (train fit)?"},
    {"name": "ch_anger_vs_disapproval", "dimension": "anger_vs_disapproval", "pos_label": "anger", "neg_label": "disapproval", "neg_idx": 10, "mode": "pair", "policy_question": "Anger vs disapproval boundary (train fit)?"},
    {"name": "ch_anger_vs_sadness", "dimension": "anger_vs_sadness", "pos_label": "anger", "neg_label": "sadness", "neg_idx": 25, "mode": "pair", "policy_question": "Anger vs sadness boundary (train fit)?"},
    {"name": "ch_anger_vs_neutral", "dimension": "anger_vs_neutral", "pos_label": "anger", "neg_label": "neutral", "neg_idx": 27, "mode": "pair", "policy_question": "Anger vs neutral boundary (train fit)?"},
    {"name": "ch_anger_full_fit", "dimension": "anger_vs_all_other", "pos_label": "anger", "neg_label": "non_anger", "neg_idx": None, "mode": "full", "policy_question": "Full anger vs all non-anger boundary (w_fit)?"},
)


def score_multichoice(
    X: np.ndarray, W_pos: np.ndarray, W_neg: np.ndarray, temp: float = 0.05,
) -> np.ndarray:
    """Compute softmax positive-choice probability in [0, 1]."""
    W = np.vstack([normalize_l2(W_pos), normalize_l2(W_neg)])
    logits = (X.astype(np.float32) @ W.T) / float(temp)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return np.sum(probs[:, : len(W_pos)], axis=1).astype(np.float32)


def _contrastive_mask(
    labels_28: np.ndarray, train_mask: np.ndarray, spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    y_ang = labels_28[:, ANGER_IDX] == 1
    mode = spec["mode"]
    if mode == "full":
        return train_mask, y_ang[train_mask].astype(np.int64)
    if mode == "clean":
        sib = np.any(labels_28[:, SIBLING_INDICES] == 1, axis=1)
        m = train_mask & (y_ang | (~sib))
        return m, y_ang[m].astype(np.int64)
    neg = (labels_28[:, int(spec["neg_idx"])] == 1) & (~y_ang)
    m = train_mask & (y_ang | neg)
    return m, y_ang[m].astype(np.int64)


def fit_contrastive_head(
    X: np.ndarray, labels_28: np.ndarray, splits: np.ndarray, spec: dict[str, Any],
) -> np.ndarray:
    """Fit L2-normalized logistic regression direction strictly on train."""
    mask, y_sub = _contrastive_mask(labels_28, splits == 0, spec)
    clf = LogisticRegression(alpha=1.0, max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(X[mask], y_sub)
    return normalize_l2(clf.coef_[0][None, :])[0]


def score_contrastive_head(X: np.ndarray, w: np.ndarray, temp: float = 0.15) -> np.ndarray:
    """Score X against unit direction w via scaled sigmoid in (0, 1)."""
    z = np.clip((X.astype(np.float32) @ w.astype(np.float32)) / float(temp), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _lint_spec_choices(spec: dict[str, Any], lookup: dict[str, np.ndarray]) -> None:
    for txt in list(spec["pos_choices"]) + list(spec["neg_choices"]):
        lint = check_positive_choice_lint(txt)
        if not lint["ok"]:
            raise ValueError(f"Lint failed for {spec['name']}: {lint['violations']}")
        if txt not in lookup:
            raise KeyError(f"Prompt missing from cache: {txt}")


def build_feature_pool(
    X: np.ndarray, labels_28: np.ndarray, splits: np.ndarray, lookup: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Build full pool of positive_description and contrastive_head features."""
    pool: list[dict[str, Any]] = []
    for sp in POSITIVE_DESC_SPECS:
        _lint_spec_choices(sp, lookup)
        wp = np.stack([lookup[s] for s in sp["pos_choices"]], axis=0)
        wn = np.stack([lookup[s] for s in sp["neg_choices"]], axis=0)
        sc = score_multichoice(X, wp, wn, float(sp["temperature"]))
        pool.append({**sp, "kind": "positive_description", "scores": sc})
    for ch in CONTRASTIVE_HEAD_SPECS:
        w = fit_contrastive_head(X, labels_28, splits, ch)
        sc = score_contrastive_head(X, w, temp=0.15)
        pool.append({**ch, "kind": "contrastive_head", "temperature": 0.15, "scores": sc})
    return pool


def binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute clipped binary cross-entropy log-loss."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return float(log_loss(np.asarray(y_true, dtype=np.int64), p, labels=[0, 1]))


def row_log_losses(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute per-example binary cross-entropy loss."""
    yt = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return -(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))


def compute_split_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float,
) -> dict[str, float]:
    """Compute roc_auc, pr_auc, f1, precision, recall, tnr, log_loss."""
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    yp = (pr >= float(threshold)).astype(np.int64)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    return {
        "roc_auc": round(float(roc_auc_score(yt, pr)), 5),
        "pr_auc": round(float(average_precision_score(yt, pr)), 5),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 5),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 5),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 5),
        "tnr": round(float(tn / max(tn + fp, 1)), 5),
        "log_loss": round(binary_log_loss(yt, pr), 6),
    }


def tune_val_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Tune classification threshold on val to maximize F1."""
    qs = np.linspace(0.05, 0.95, 181)
    cands = np.unique(np.concatenate([qs, np.quantile(probs_val, qs)]))
    best_th, best_f1 = 0.5, -1.0
    for th in cands:
        f1 = float(f1_score(y_val, (probs_val >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return round(best_th, 6)


def compute_flips(
    y_true: np.ndarray, prev_pred: np.ndarray | None, curr_pred: np.ndarray,
) -> dict[str, int]:
    """Compute flip-matrix counts between prev_pred and curr_pred."""
    if prev_pred is None:
        return {"fp_to_tn": 0, "fn_to_tp": 0, "tp_to_fn": 0, "tn_to_fp": 0, "net_gain": 0, "total_flips": 0}
    yt, pb, pa = y_true.astype(int), prev_pred.astype(int), curr_pred.astype(int)
    fp_tn = int(np.sum((yt == 0) & (pb == 1) & (pa == 0)))
    fn_tp = int(np.sum((yt == 1) & (pb == 0) & (pa == 1)))
    tp_fn = int(np.sum((yt == 1) & (pb == 1) & (pa == 0)))
    tn_fp = int(np.sum((yt == 0) & (pb == 0) & (pa == 1)))
    return {
        "fp_to_tn": fp_tn, "fn_to_tp": fn_tp, "tp_to_fn": tp_fn, "tn_to_fp": tn_fp,
        "net_gain": (fp_tn + fn_tp) - (tp_fn + tn_fp),
        "total_flips": fp_tn + fn_tp + tp_fn + tn_fp,
    }


def fit_logreg_combiner(
    X_feat: np.ndarray, y: np.ndarray, splits: np.ndarray,
) -> tuple[LogisticRegression, np.ndarray, float]:
    """Fit regularized LogReg on train, pick C by val log-loss, return (clf, probs, c)."""
    tr, va = splits == 0, splits == 1
    best = (float("inf"), 1.0, None, None)
    for c in (0.25, 1.0, 2.0):
        clf = LogisticRegression(alpha=1.0 / c, max_iter=500, random_state=42).fit(X_feat[tr], y[tr])
        pr = clf.predict_proba(X_feat)[:, 1]
        ll = binary_log_loss(y[va], pr[va])
        if ll < best[0]:
            best = (ll, float(c), clf, pr)
    assert best[2] is not None and best[3] is not None
    return best[2], best[3].astype(np.float64), best[1]


def _node_stats(y_sub: np.ndarray) -> tuple[int, int, float, float]:
    n = int(len(y_sub))
    n_pos = int(np.sum(y_sub == 1))
    p = float(n_pos / max(n, 1))
    p_c = min(max(p, 1e-7), 1.0 - 1e-7)
    ll = -(p * np.log(p_c) + (1.0 - p) * np.log(1.0 - p_c)) if n > 0 else 0.0
    return n, n_pos, round(p, 5), round(float(ll), 6)


def _node_dict(
    nid: int, parent: int | None, depth: int, clf: DecisionTreeClassifier,
    active: Sequence[dict[str, Any]], y_node: np.ndarray,
) -> dict[str, Any]:
    tr = clf.tree_
    left, right = int(tr.children_left[nid]), int(tr.children_right[nid])
    is_leaf = left == right
    f_idx = int(tr.feature[nid])
    feat = None if is_leaf else active[f_idx]
    n, n_pos, p_ang, ll = _node_stats(y_node)
    return {
        "id": nid, "parent_id": parent, "depth": depth, "is_leaf": is_leaf,
        "feature": None if feat is None else feat["name"],
        "dimension": None if feat is None else feat["dimension"],
        "kind": None if feat is None else feat["kind"],
        "threshold": None if is_leaf else round(float(tr.threshold[nid]), 6),
        "left_id": None if is_leaf else left, "right_id": None if is_leaf else right,
        "n_samples": n, "n_pos": n_pos, "p_anger": p_ang, "log_loss": ll,
    }


def serialize_tree(
    clf: DecisionTreeClassifier, X_tr: np.ndarray, y_tr: np.ndarray,
    active: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Serialize sklearn DecisionTreeClassifier into flat list of node dicts."""
    tr = clf.tree_
    nodes: list[dict[str, Any]] = []

    def walk(nid: int, parent: int | None, depth: int, mask: np.ndarray) -> None:
        nodes.append(_node_dict(nid, parent, depth, clf, active, y_tr[mask]))
        left, right = int(tr.children_left[nid]), int(tr.children_right[nid])
        if left != right:
            f_idx, th = int(tr.feature[nid]), float(tr.threshold[nid])
            go_l = X_tr[:, f_idx] <= th
            walk(left, nid, depth + 1, mask & go_l)
            walk(right, nid, depth + 1, mask & (~go_l))

    walk(0, None, 0, np.ones(len(y_tr), dtype=bool))
    return sorted(nodes, key=lambda d: d["id"])


def tree_paths_for_rows(clf: DecisionTreeClassifier, X_rows: np.ndarray) -> list[list[int]]:
    """Return root-to-leaf node ID path for each row in X_rows."""
    tr = clf.tree_
    paths: list[list[int]] = []
    for row in X_rows:
        nid, p = 0, [0]
        while tr.children_left[nid] != tr.children_right[nid]:
            nid = int(tr.children_left[nid] if row[tr.feature[nid]] <= tr.threshold[nid] else tr.children_right[nid])
            p.append(nid)
        paths.append(p)
    return paths


def eval_tree_metrics(
    clf: DecisionTreeClassifier, X_te: np.ndarray, y_te: np.ndarray,
) -> dict[str, float]:
    """Compute tree test ROC-AUC, log-loss, and F1."""
    pr = clf.predict_proba(X_te)[:, 1]
    yp = clf.predict(X_te)
    return {
        "tree_test_roc_auc": round(float(roc_auc_score(y_te, pr)), 5),
        "tree_test_log_loss": round(binary_log_loss(y_te, pr), 6),
        "tree_test_f1": round(float(f1_score(y_te, yp, zero_division=0)), 5),
    }


def extract_continuous_loss(
    y_test: np.ndarray, probs_iters: np.ndarray, preds_iters: np.ndarray,
    paths_iters: list[list[list[int]]], feat_mat_te: np.ndarray,
    feat_names: Sequence[str], texts_te: Sequence[str], labels_28_te: np.ndarray,
    top_k: int = 40,
) -> list[dict[str, Any]]:
    """Extract top-k persistent FPs and top-k persistent FNs with flip_count == 0."""
    never = np.sum(preds_iters[1:] != preds_iters[:-1], axis=0) == 0
    losses = np.stack([row_log_losses(y_test, p) for p in probs_iters], axis=0)
    mean_ll = np.mean(losses, axis=0)
    pfp = np.flatnonzero(never & (y_test == 0) & (preds_iters[0] == 1))
    pfn = np.flatnonzero(never & (y_test == 1) & (preds_iters[0] == 0))
    sel = np.concatenate([pfp[np.argsort(-mean_ll[pfp])[:top_k]], pfn[np.argsort(-mean_ll[pfn])[:top_k]]])
    return [_build_cl_row(int(i), y_test, probs_iters, losses, paths_iters, feat_mat_te, feat_names, texts_te, labels_28_te) for i in sel]


def _build_cl_row(
    idx: int, y_test: np.ndarray, probs_iters: np.ndarray, losses: np.ndarray,
    paths_iters: list[list[list[int]]], feat_mat_te: np.ndarray,
    feat_names: Sequence[str], texts_te: Sequence[str], labels_28_te: np.ndarray,
) -> dict[str, Any]:
    emos = [GOEMOTIONS_LABELS[j] for j in np.flatnonzero(labels_28_te[idx])]
    fscores = {n: round(float(feat_mat_te[idx, j]), 5) for j, n in enumerate(feat_names)}
    yt = int(y_test[idx])
    return {
        "idx": idx, "test_idx": idx, "kind": "fn" if yt == 1 else "fp",
        "text": texts_te[idx], "y_true": yt, "emotions": emos,
        "mean_log_loss": round(float(np.mean(losses[:, idx])), 6),
        "min_log_loss": round(float(np.min(losses[:, idx])), 6),
        "final_prob": round(float(probs_iters[-1, idx]), 6), "flip_count": 0,
        "prob_trajectory": [round(float(v), 5) for v in probs_iters[:, idx]],
        "loss_trajectory": [round(float(v), 5) for v in losses[:, idx]],
        "leaf_node_ids": [p[-1] for p in [paths[idx] for paths in paths_iters]],
        "feature_scores": fscores,
    }


def select_audit_indices(
    y_test: np.ndarray, preds_iters: np.ndarray, cl_indices: Sequence[int],
    target_n: int = 1500, seed: int = 42,
) -> np.ndarray:
    """Select all positives, continuous-loss, flipped rows, plus TN sample."""
    flips = np.sum(preds_iters[1:] != preds_iters[:-1], axis=0)
    must = set(np.flatnonzero(y_test == 1).tolist())
    must.update(int(i) for i in cl_indices)
    must.update(np.flatnonzero(flips > 0).tolist())
    rem = np.array(sorted(set(range(len(y_test))) - must), dtype=np.int64)
    need = max(0, target_n - len(must))
    rng = np.random.default_rng(seed)
    extra = rng.choice(rem, size=min(need, len(rem)), replace=False) if need > 0 else np.array([], dtype=np.int64)
    return np.array(sorted(must | set(extra.tolist())), dtype=np.int64)


def compute_pca_3d(X_sub: np.ndarray, scale: float = 1200.0) -> np.ndarray:
    """Project embeddings to 3D PCA coordinates scaled to [-scale, scale]."""
    coords = PCA(n_components=3, random_state=42).fit_transform(X_sub)
    max_abs = float(np.max(np.abs(coords)))
    return ((coords / max(max_abs, 1e-9)) * scale).astype(np.float32)


def compute_knn_links(X_sub: np.ndarray, k: int = 4) -> list[list[Any]]:
    """Compute top-k cosine k-NN edges [u, v, cos] among audit points."""
    normed = normalize_l2(X_sub)
    sim = normed @ normed.T
    np.fill_diagonal(sim, -2.0)
    links: list[list[Any]] = []
    for u in range(len(normed)):
        nbrs = np.argsort(-sim[u])[:k]
        for v in nbrs:
            links.append([int(u), int(v), round(float(sim[u, v]), 4)])
    return links
