"""Pure evidential Subjective Logic (p, r, u) <-> (b, d, u) math primitives.

Zero-I/O functional module implementing:
- Subjective Logic simplex <-> evidential coordinate bijections
- MediaPipe ChoiceResult (3-way or 2-way + confidence) projection
- 3-way evidential positive_description scoring with 0-diff 2-way collapse
- Relevance-weighted rubric/chunk aggregators (`rel_mean`, `rel_noisy_or`)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ._math import normalize_l2


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float32 softmax along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def simplex_to_evidential(
    b: np.ndarray | float,
    d: np.ndarray | float,
    u: np.ndarray | float,
    eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Map Subjective Logic (b, d, u) to evidential {p, r, u, p_hat}."""
    b_a = np.asarray(b, dtype=np.float32)
    d_a = np.asarray(d, dtype=np.float32)
    u_a = np.clip(np.asarray(u, dtype=np.float32), 0.0, 1.0).astype(np.float32)
    r = np.clip(b_a + d_a, 0.0, 1.0).astype(np.float32)
    safe_r = np.where(r > eps, r, np.float32(1.0))
    p = np.where(r > eps, np.clip(b_a / safe_r, 0.0, 1.0), np.float32(0.5))
    p_hat = np.clip(b_a + np.float32(0.5) * u_a, 0.0, 1.0).astype(np.float32)
    return {"p": p.astype(np.float32), "r": r, "u": u_a, "p_hat": p_hat}


def evidential_to_simplex(
    p: np.ndarray | float,
    r: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """Map evidential (p, r) to Subjective Logic {b, d, u} in [0, 1]."""
    p_arr = np.clip(np.asarray(p, dtype=np.float32), 0.0, 1.0)
    r_arr = np.clip(np.asarray(r, dtype=np.float32), 0.0, 1.0)
    b = np.clip(r_arr * p_arr, 0.0, 1.0).astype(np.float32)
    d = np.clip(
        r_arr * (np.float32(1.0) - p_arr), 0.0, 1.0,
    ).astype(np.float32)
    u = np.clip(np.float32(1.0) - r_arr, 0.0, 1.0).astype(np.float32)
    return {"b": b, "d": d, "u": u}


def _sum_prob_keys(probs: Mapping[str, float], keys: Sequence[str]) -> float:
    return max(0.0, sum(float(probs.get(k, 0.0)) for k in keys))


def _extract_choice_simplex(
    probs: Mapping[str, float],
    pos_keys: Sequence[str],
    neg_keys: Sequence[str],
    irrel_keys: Sequence[str],
    confidence: float | None,
) -> tuple[float, float, float]:
    b_raw = _sum_prob_keys(probs, pos_keys)
    d_raw = _sum_prob_keys(probs, neg_keys)
    if any(k in probs for k in irrel_keys):
        u_raw = _sum_prob_keys(probs, irrel_keys)
        tot = b_raw + d_raw + u_raw
        return (b_raw / tot, d_raw / tot, u_raw / tot) if tot > 0 else (0.0, 0.0, 1.0)
    tot = b_raw + d_raw
    if confidence is None:
        return (b_raw / tot, d_raw / tot, 0.0) if tot > 0 else (0.0, 0.0, 1.0)
    r_val = float(np.clip(confidence, 0.0, 1.0))
    p_cond = (b_raw / tot) if tot > 0 else 0.5
    return r_val * p_cond, r_val * (1.0 - p_cond), 1.0 - r_val


def from_mediapipe_choice(
    probs: Mapping[str, float],
    pos_keys: Sequence[str] = ("supported",),
    neg_keys: Sequence[str] = ("contradicted",),
    irrel_keys: Sequence[str] = ("insufficient",),
    confidence: float | None = None,
) -> dict[str, float]:
    """Map MediaPipe ChoiceResult probabilities to {p, r, u, b, d, p_hat}."""
    b, d, u = _extract_choice_simplex(
        probs, pos_keys, neg_keys, irrel_keys, confidence,
    )
    ev = simplex_to_evidential(b, d, u)
    return {
        "p": float(ev["p"]),
        "r": float(ev["r"]),
        "u": float(ev["u"]),
        "b": float(np.clip(b, 0.0, 1.0)),
        "d": float(np.clip(d, 0.0, 1.0)),
        "p_hat": float(ev["p_hat"]),
    }


def _stack_prompts(
    keys: Sequence[str],
    prompt_lookup: Mapping[str, np.ndarray],
) -> np.ndarray:
    return normalize_l2(np.stack([prompt_lookup[s] for s in keys], axis=0))


def _score_3way_2d(
    X2d: np.ndarray,
    wp: np.ndarray,
    wn: np.ndarray,
    wi: np.ndarray,
    temp: float,
) -> tuple[np.ndarray, np.ndarray]:
    W = np.vstack([wp, wn, wi]).astype(np.float32)
    probs = _stable_softmax((X2d @ W.T) / temp)
    n_p, n_n = len(wp), len(wn)
    b = np.sum(probs[:, :n_p], axis=1).astype(np.float32)
    d = np.sum(probs[:, n_p : n_p + n_n], axis=1).astype(np.float32)
    u = np.sum(probs[:, n_p + n_n :], axis=1).astype(np.float32)
    ev = simplex_to_evidential(b, d, u)
    return ev["p"], ev["r"]


def score_evidential_pos_desc_2d(
    X2d: np.ndarray,
    node: Mapping[str, Any],
    prompt_lookup: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Score 2D embeddings for 3-way (pos/neg/irrel) or legacy 2-way nodes."""
    wp = _stack_prompts(node["pos"], prompt_lookup)
    wn = _stack_prompts(node["neg"], prompt_lookup)
    temp = max(1e-4, float(node.get("temperature", 0.05)))
    irrel = node.get("irrel")
    if irrel:
        wi = _stack_prompts(irrel, prompt_lookup)
        return _score_3way_2d(X2d, wp, wn, wi, temp)
    W = np.vstack([wp, wn]).astype(np.float32)
    probs = _stable_softmax((X2d @ W.T) / temp)
    p = np.sum(probs[:, : len(wp)], axis=1).astype(np.float32)
    return p, np.ones_like(p, dtype=np.float32)


def agg_rel_mean(
    vals: np.ndarray,
    rels: np.ndarray,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Relevance-weighted mean returning (p_agg, r_agg) float32."""
    p = np.clip(np.asarray(vals, dtype=np.float32), 0.0, 1.0)
    r = np.clip(np.asarray(rels, dtype=np.float32), 0.0, 1.0)
    prior = float(params.get("prior", 0.5))
    eps = float(params.get("eps", 1e-6))
    num = np.sum(r * p, axis=1) + eps * prior
    den = np.sum(r, axis=1) + eps
    p_agg = np.clip(num / den, 0.0, 1.0).astype(np.float32)
    r_agg = np.mean(r, axis=1).astype(np.float32)
    return p_agg, r_agg


def agg_rel_noisy_or(
    vals: np.ndarray,
    rels: np.ndarray,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Relevance-weighted noisy-OR returning (p_agg, r_agg) float32."""
    p = np.clip(np.asarray(vals, dtype=np.float32), 0.0, 1.0)
    r = np.clip(np.asarray(rels, dtype=np.float32), 0.0, 1.0)
    alpha = float(params.get("alpha", 1.0))
    b = np.clip(alpha * r * p, 0.0, 1.0)
    p_agg = (1.0 - np.prod(1.0 - b, axis=1)).astype(np.float32)
    r_agg = (1.0 - np.prod(1.0 - r, axis=1)).astype(np.float32)
    return p_agg, r_agg
