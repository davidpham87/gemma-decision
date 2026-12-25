"""First-principles Policy Schema, SoA Memoized Evaluator, Aggregators & Diff.

Pure functional module (zero disk/network I/O) implementing:
- Minimal extensible policy data contract (`judgments` DAG + `decisions` modes)
- Chunk & child aggregators (`max`, `min`, `mean`, `noisy_or`, `top_k_mean`,
  `logsumexp`, `linear`) via data-driven dispatch table
- Struct-of-Arrays (SoA) batch evaluation with content-addressed memoization
- Bridge compiler to `gemma_decision` `CompiledSchema` specs
- Structural policy diff/patch for exact version replay
- Confidence-gated decision modes & bounded hard-to-flip sample overweighting
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from cytoolz import valmap

from ._math import normalize_l2
from .evidential import (
    agg_rel_mean,
    agg_rel_noisy_or,
    score_evidential_pos_desc_2d,
)

VALID_KINDS = frozenset({"positive_description", "contrastive_head", "rubric"})


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def _agg_noisy_or(vals: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    alpha = float(params.get("alpha", 1.0))
    clipped = np.clip(vals * alpha, 0.0, 1.0)
    return (1.0 - np.prod(1.0 - clipped, axis=1)).astype(np.float32)


def _agg_top_k(vals: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    k = max(1, min(int(params.get("k", 2)), vals.shape[1]))
    part = np.partition(vals, vals.shape[1] - k, axis=1)[:, -k:]
    return np.mean(part, axis=1).astype(np.float32)


def _agg_logsumexp(vals: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    tau = max(1e-3, float(params.get("tau", 0.25)))
    scaled = vals / tau
    m = np.max(scaled, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.mean(np.exp(scaled - m), axis=1))
    return np.clip(tau * lse, 0.0, 1.0).astype(np.float32)


def _agg_linear(vals: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    c = vals.shape[1]
    raw_w = params.get("weights")
    w = (
        np.asarray(raw_w, dtype=np.float32)
        if raw_w is not None
        else np.full(c, 1.0 / max(c, 1), dtype=np.float32)
    )
    z = vals @ w + float(params.get("bias", 0.0))
    return _sigmoid(z) if params.get("sigmoid", False) else np.clip(z, 0.0, 1.0)


_AGG_DISPATCH: dict[str, Callable[[np.ndarray, Mapping[str, Any]], np.ndarray]] = {
    "max": lambda v, _: np.max(v, axis=1).astype(np.float32),
    "min": lambda v, _: np.min(v, axis=1).astype(np.float32),
    "mean": lambda v, _: np.mean(v, axis=1).astype(np.float32),
    "noisy_or": _agg_noisy_or,
    "top_k_mean": _agg_top_k,
    "logsumexp": _agg_logsumexp,
    "linear": _agg_linear,
    "rel_mean": lambda v, p: agg_rel_mean(v, np.ones_like(v), p)[0],
    "rel_noisy_or": lambda v, p: agg_rel_noisy_or(v, np.ones_like(v), p)[0],
}
_EVIDENTIAL_AGG = {"rel_mean": agg_rel_mean, "rel_noisy_or": agg_rel_noisy_or}
VALID_AGG_OPS = frozenset(_AGG_DISPATCH.keys())


def aggregate_matrix(
    scores_2d: np.ndarray,
    agg_spec: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Aggregate [N, C] chunk or child scores into [N] float32 via `agg_spec`."""
    vals = np.asarray(scores_2d, dtype=np.float32)
    if vals.ndim == 1:
        return vals
    spec = agg_spec or {"op": "mean", "params": {}}
    op = str(spec.get("op", "mean"))
    fn = _AGG_DISPATCH.get(op)
    if fn is None:
        raise ValueError(f"Unsupported aggregator op: {op}")
    return fn(vals, spec.get("params") or {}).astype(np.float32)


def aggregate_evidential(
    scores_2d: np.ndarray,
    rels_2d: np.ndarray,
    agg_spec: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate [N, C] scores & relevances into (p_agg, r_agg) float32."""
    vals = np.asarray(scores_2d, dtype=np.float32)
    rels = np.asarray(rels_2d, dtype=np.float32)
    if vals.ndim == 1:
        return vals, rels
    spec = agg_spec or {"op": "mean", "params": {}}
    op = str(spec.get("op", "mean"))
    if op in _EVIDENTIAL_AGG:
        return _EVIDENTIAL_AGG[op](vals, rels, spec.get("params") or {})
    p_agg = aggregate_matrix(vals, spec)
    r_agg = np.mean(np.clip(rels, 0.0, 1.0), axis=1).astype(np.float32)
    return p_agg, r_agg


def _node_deps(node: Mapping[str, Any]) -> list[str]:
    deps = list(node.get("children", ()))
    rel_nid = node.get("relevance_node")
    if rel_nid:
        deps.append(rel_nid)
    return deps


def _topo_visit(
    nid: str,
    judgments: Mapping[str, Mapping[str, Any]],
    state: dict[str, int],
    order: list[str],
    errors: list[str],
) -> None:
    if state.get(nid) == 2:
        return
    if state.get(nid) == 1:
        errors.append(f"Cycle detected at judgment '{nid}'")
        return
    state[nid] = 1
    for cid in _node_deps(judgments[nid]):
        if cid not in judgments:
            errors.append(f"Judgment '{nid}' references missing child '{cid}'")
        else:
            _topo_visit(cid, judgments, state, order, errors)
    state[nid] = 2
    order.append(nid)


def _check_judgment_node(nid: str, node: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    kind = node.get("kind")
    if kind not in VALID_KINDS:
        errs.append(f"Invalid kind '{kind}' on '{nid}'")
    for agg_k in ("chunk_agg", "child_agg"):
        if agg_k in node and node[agg_k]:
            op = node[agg_k].get("op")
            if op not in VALID_AGG_OPS:
                errs.append(f"Invalid {agg_k} op '{op}' on '{nid}'")
    if kind == "positive_description" and (not node.get("pos") or not node.get("neg")):
        errs.append(f"positive_description '{nid}' needs non-empty pos/neg")
    if kind == "rubric" and not node.get("children"):
        errs.append(f"rubric '{nid}' needs non-empty children")
    return errs


def _check_modes(modes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    errs: list[str] = []
    for name, spec in modes.items():
        tau = float(spec.get("threshold", 0.5))
        conf = float(spec.get("confidence_threshold", 0.0))
        if not (0.0 <= tau <= 1.0):
            errs.append(f"Mode '{name}' threshold out of [0,1]: {tau}")
        if not (0.0 <= conf <= 1.0):
            errs.append(f"Mode '{name}' confidence_threshold out of [0,1]: {conf}")
    return errs


def validate_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate minimal policy schema and return topological eval order."""
    errors: list[str] = []
    judgments = policy.get("judgments") or {}
    if not policy.get("policy_id"):
        errors.append("Missing required 'policy_id'")
    if not isinstance(judgments, Mapping) or not judgments:
        errors.append("Missing non-empty 'judgments' map")
    for nid, node in judgments.items():
        errors.extend(_check_judgment_node(nid, node))
    state: dict[str, int] = {}
    order: list[str] = []
    for nid in sorted(judgments.keys()):
        _topo_visit(nid, judgments, state, order, errors)
    modes = (policy.get("decisions") or {}).get("modes") or {}
    errors.extend(_check_modes(modes))
    return {"ok": len(errors) == 0, "errors": errors, "order": order}


def _optional_evidential_fields(node: Mapping[str, Any]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if node.get("irrel"):
        extra["irrel"] = list(node["irrel"])
    if node.get("relevance_node"):
        extra["relevance_node"] = node["relevance_node"]
    return extra


def canonical_judgment_key(
    node_id: str, node: Mapping[str, Any],
    child_keys: Sequence[str], dataset_tag: str = "default",
) -> str:
    """Content-addressed SHA-256 key for SoA column memoization."""
    kind = node.get("kind")
    payload: dict[str, Any] = {
        "dataset": dataset_tag, "kind": kind,
        "id": node_id if kind == "contrastive_head" else None,
        "pos": list(node.get("pos", ())), "neg": list(node.get("neg", ())),
        "temperature": float(node.get("temperature", 0.05)),
        "pos_label": node.get("pos_label"), "neg_label": node.get("neg_label"),
        "chunk_agg": node.get("chunk_agg"), "child_agg": node.get("child_agg"),
        "child_keys": list(child_keys), **_optional_evidential_fields(node),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _score_head_2d(
    X2d: np.ndarray,
    nid: str,
    head_lookup: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    hd = head_lookup[nid]
    w = np.asarray(hd["w"], dtype=np.float32)
    return _sigmoid(X2d @ w + float(hd.get("b", 0.0)))


def _eval_leaf_soa(
    nid: str, node: Mapping[str, Any], X: np.ndarray,
    prompt_lookup: Mapping[str, np.ndarray],
    head_lookup: Mapping[str, Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    is_chunked = X.ndim == 3
    X2d = X.reshape(-1, X.shape[-1]) if is_chunked else X
    if node["kind"] == "positive_description":
        p_flat, r_flat = score_evidential_pos_desc_2d(X2d, node, prompt_lookup)
    else:
        p_flat = _score_head_2d(X2d, nid, head_lookup)
        r_flat = np.ones_like(p_flat, dtype=np.float32)
    if not is_chunked:
        return p_flat.astype(np.float32), r_flat.astype(np.float32)
    shape = (X.shape[0], X.shape[1])
    return aggregate_evidential(
        p_flat.reshape(shape), r_flat.reshape(shape), node.get("chunk_agg"),
    )


def _eval_one_node(
    nid: str, node: Mapping[str, Any], ctx: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if node["kind"] == "rubric":
        c_p = np.column_stack([ctx["cols"][c] for c in node["children"]])
        c_r = np.column_stack([ctx["rels"][c] for c in node["children"]])
        p, r = aggregate_evidential(c_p, c_r, node.get("child_agg"))
    else:
        p, r = _eval_leaf_soa(
            nid, node, ctx["X"], ctx["prompts"], ctx["heads"],
        )
    rel_nid = node.get("relevance_node")
    if rel_nid:
        r = np.clip(r * ctx["cols"][rel_nid], 0.0, 1.0).astype(np.float32)
    return p, r


def _resolve_node_col(
    nid: str, node: Mapping[str, Any], ctx: dict[str, Any],
) -> bool:
    cols, rels, keys, cache = ctx["cols"], ctx["rels"], ctx["keys"], ctx["cache"]
    ckeys = [keys[c] for c in _node_deps(node)]
    key = canonical_judgment_key(nid, node, ckeys, ctx["tag"])
    keys[nid] = key
    if key in cache:
        cols[nid] = cache[key]
        rels[nid] = cache.get(f"{key}:r", np.ones_like(cols[nid], dtype=np.float32))
        return True
    col, rel = _eval_one_node(nid, node, ctx)
    cache[key] = col
    cache[f"{key}:r"] = rel
    cols[nid], rels[nid] = col, rel
    return False


def evaluate_policy_soa(
    policy: Mapping[str, Any], X: np.ndarray,
    prompt_lookup: Mapping[str, np.ndarray], head_lookup: Mapping[str, Mapping[str, Any]],
    memo: dict[str, np.ndarray] | None = None, dataset_tag: str = "default",
) -> dict[str, Any]:
    """Evaluate all policy judgments in SoA batch order with memoization."""
    t0 = time.perf_counter()
    val = validate_policy(policy)
    if not val["ok"]:
        raise ValueError(f"Invalid policy: {val['errors']}")
    ctx = {
        "X": np.ascontiguousarray(X, dtype=np.float32), "prompts": prompt_lookup,
        "heads": head_lookup, "cols": {}, "rels": {}, "keys": {},
        "cache": memo if memo is not None else {}, "tag": dataset_tag,
    }
    hits = sum(int(_resolve_node_col(nid, policy["judgments"][nid], ctx)) for nid in val["order"])
    unc = valmap(lambda r: np.clip(1.0 - r, 0.0, 1.0).astype(np.float32), ctx["rels"])
    return {"columns": ctx["cols"], "relevance": ctx["rels"], "uncertainty": unc,
            "keys": ctx["keys"], "hits": hits, "misses": len(val["order"]) - hits,
            "eval_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def _compile_pos_spec(
    nid: str, node: Mapping[str, Any], prompt_lookup: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    wp = normalize_l2(np.stack([prompt_lookup[s] for s in node["pos"]]))
    wn = normalize_l2(np.stack([prompt_lookup[s] for s in node["neg"]]))
    mats = [wp, wn]
    cnames = [f"pos_{i}" for i in range(len(wp))] + [f"neg_{j}" for j in range(len(wn))]
    if node.get("irrel"):
        wi = normalize_l2(np.stack([prompt_lookup[s] for s in node["irrel"]]))
        mats.append(wi)
        cnames.extend(f"irrel_{k}" for k in range(len(wi)))
    W = np.vstack(mats).astype(np.float32)
    return {
        "name": nid, "kind": "choice", "prompt_mode": "cls",
        "W": W, "b": np.zeros(len(W), np.float32), "class_names": tuple(cnames),
        "temperature": float(node.get("temperature", 0.05)),
        "threshold": 0.5, "is_zeroshot": True,
    }


def _compile_head_spec(
    nid: str, head_lookup: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    hd = head_lookup[nid]
    w = np.asarray(hd["w"], dtype=np.float32).reshape(1, -1)
    b = np.asarray([float(hd.get("b", 0.0))], dtype=np.float32)
    return {
        "name": nid, "kind": "binary_sigmoid", "prompt_mode": "cls",
        "W": w, "b": b, "class_names": ("pos",),
        "temperature": 1.0, "threshold": 0.5, "is_zeroshot": False,
    }


def compile_policy_to_schema_specs(
    policy: Mapping[str, Any],
    prompt_lookup: Mapping[str, np.ndarray],
    head_lookup: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compile policy leaf judgments into `gemma_decision` CompiledSchema specs."""
    val = validate_policy(policy)
    if not val["ok"]:
        raise ValueError(f"Invalid policy: {val['errors']}")
    judgments = policy["judgments"]
    return [
        _compile_pos_spec(nid, judgments[nid], prompt_lookup)
        if judgments[nid]["kind"] == "positive_description"
        else _compile_head_spec(nid, head_lookup)
        for nid in val["order"]
        if judgments[nid]["kind"] != "rubric"
    ]


def _accepted_slice_metrics(
    y_true: np.ndarray, decisions: np.ndarray, accepted: np.ndarray,
) -> dict[str, Any]:
    if not np.any(accepted):
        return {"accepted_precision": None, "accepted_recall": None,
                "accepted_f1": None, "accepted_accuracy": None}
    yt = np.asarray(y_true, dtype=np.int64)[accepted]
    yp = decisions[accepted].astype(np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "accepted_precision": round(float(prec), 4),
        "accepted_recall": round(float(rec), 4),
        "accepted_f1": round(float(f1), 4),
        "accepted_accuracy": round(float(np.mean(yt == yp)), 4),
    }


def apply_decision_mode(
    probs: np.ndarray, mode_spec: Mapping[str, Any], y_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply threshold + confidence gate: 1=accept_pos, 0=accept_neg, -1=abstain."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    tau = float(mode_spec.get("threshold", 0.5))
    c_min = float(mode_spec.get("confidence_threshold", 0.0))
    conf = np.clip(np.abs(p - tau) / max(tau, 1.0 - tau, 1e-6), 0.0, 1.0)
    accepted = conf >= c_min
    decisions = np.where(accepted, (p >= tau).astype(np.int8), np.int8(-1))
    out: dict[str, Any] = {
        "decisions": decisions, "confidence": conf.astype(np.float32),
        "accepted_mask": accepted, "coverage": round(float(np.mean(accepted)), 4),
        "abstain_rate": round(float(np.mean(~accepted)), 4),
    }
    if y_true is not None:
        out.update(_accepted_slice_metrics(y_true, decisions, accepted))
    return out


def _diff_node_fields(
    before: Mapping[str, Any], after: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    all_keys = sorted(set(before.keys()) | set(after.keys()))
    return {
        k: {"before": before.get(k), "after": after.get(k)}
        for k in all_keys
        if before.get(k) != after.get(k)
    }


def diff_policies(
    prev_policy: Mapping[str, Any], next_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact structural diff between two policy versions."""
    pj, nj = prev_policy.get("judgments") or {}, next_policy.get("judgments") or {}
    added = {k: copy.deepcopy(nj[k]) for k in sorted(nj) if k not in pj}
    removed = sorted(k for k in pj if k not in nj)
    modified = {
        k: _diff_node_fields(pj[k], nj[k])
        for k in sorted(set(pj) & set(nj)) if pj[k] != nj[k]
    }
    dec_diff = _diff_node_fields(
        prev_policy.get("decisions") or {}, next_policy.get("decisions") or {},
    )
    return {
        "from_version": prev_policy.get("version"), "to_version": next_policy.get("version"),
        "judgments": {"added": added, "removed": removed, "modified": modified},
        "decisions": dec_diff,
    }


def _apply_field_patch(
    target: dict[str, Any], fchanges: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    patched = dict(target)
    for fk, ch in fchanges.items():
        if ch["after"] is None:
            patched.pop(fk, None)
        else:
            patched[fk] = copy.deepcopy(ch["after"])
    return patched


def apply_policy_diff(
    base_policy: Mapping[str, Any], diff: Mapping[str, Any],
) -> dict[str, Any]:
    """Purely apply a structural policy diff to reconstruct the next version."""
    nxt = copy.deepcopy(dict(base_policy))
    nxt["parent_version"] = diff.get("from_version")
    nxt["version"] = diff.get("to_version")
    jdiff = diff.get("judgments") or {}
    for k in jdiff.get("removed", ()):
        nxt["judgments"].pop(k, None)
    for k, node in (jdiff.get("added") or {}).items():
        nxt["judgments"][k] = copy.deepcopy(node)
    for k, fchanges in (jdiff.get("modified") or {}).items():
        nxt["judgments"][k] = _apply_field_patch(nxt["judgments"][k], fchanges)
    nxt["decisions"] = _apply_field_patch(nxt["decisions"], diff.get("decisions") or {})
    return nxt


def update_hard_sample_weights(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    prev_streaks: np.ndarray,
    alpha: float = 0.6,
    max_streak: int = 5,
    max_loss: float = 3.0,
    max_weight: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Overweight hard-to-flip training samples with bounded persistence."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    wrong = (yt != np.asarray(preds, dtype=np.int64).reshape(-1)).astype(np.int32)
    streaks = np.where(wrong == 1, prev_streaks + 1, 0).astype(np.int32)
    losses = -(yt * np.log(p) + (1 - yt) * np.log(1.0 - p))
    raw_w = 1.0 + alpha * np.minimum(streaks, max_streak) * np.minimum(losses, max_loss)
    clipped = np.clip(raw_w, 1.0, max_weight)
    return streaks, (clipped / max(float(np.mean(clipped)), 1e-9)).astype(np.float32)


def policy_summary_map(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact dimension/kind summary via cytoolz.valmap."""
    judgments = policy.get("judgments") or {}
    return valmap(
        lambda n: {"kind": n.get("kind"), "dimension": n.get("dimension")},
        judgments,
    )
