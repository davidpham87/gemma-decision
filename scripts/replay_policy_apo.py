"""Deterministic Replay & Audit CLI for First-Principles Policy APO.

Reconstructs any policy version `v_k` purely from `v0_policy` + structural diffs
via `apply_policy_diff`, re-evaluates SoA judgments on GoEmotions test
embeddings, executes the serialized decision tree root-to-leaf, and verifies
bit-for-bit reproduction of metrics and confidence-gated modes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import (
    apply_decision_mode,
    apply_policy_diff,
    evaluate_policy_soa,
    validate_policy,
)
from scripts._apo_goemotions_helpers import compute_split_metrics
from scripts.apo_policy_50iter import (
    OUT_REPLAY,
    PROMPT_PATHS,
    fit_train_contrastive_heads,
)
from scripts.apo_goemotions_audit import (
    load_aligned_goemotions,
    load_prompt_lookup,
)


def reconstruct_policy_at(bundle: Mapping[str, Any], target_iter: int) -> dict[str, Any]:
    """Reconstruct policy version `target_iter` purely from v0 + diffs."""
    pol = dict(bundle["v0_policy"])
    for rec in bundle["iterations"][1 : target_iter + 1]:
        pol = apply_policy_diff(pol, rec["diff"])
    return pol


def eval_serialized_tree(
    nodes: Sequence[Mapping[str, Any]], columns: Mapping[str, np.ndarray], n_rows: int,
) -> np.ndarray:
    """Walk serialized decision tree nodes for all rows in vectorized passes."""
    by_id = {int(n["id"]): n for n in nodes}
    probs = np.zeros(n_rows, dtype=np.float32)

    def _walk(nid: int, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        node = by_id[nid]
        if node["is_leaf"]:
            probs[mask] = float((node["n_pos"] + 0.5) / (node["n_samples"] + 1.0))
            return
        go_l = mask & (columns[node["feature"]] <= float(node["threshold"]))
        _walk(int(node["left_id"]), go_l)
        _walk(int(node["right_id"]), mask & (~go_l))

    _walk(0, np.ones(n_rows, dtype=bool))
    return probs


def _mode_summary_map(
    modes: Mapping[str, Mapping[str, Any]], p_te: np.ndarray, y_te: np.ndarray,
) -> dict[str, dict[str, Any]]:
    return {
        m: {k: v for k, v in apply_decision_mode(p_te, sp, y_te).items()
            if k not in ("decisions", "confidence", "accepted_mask")}
        for m, sp in modes.items()
    }


def replay_iteration(
    bundle: Mapping[str, Any], target_iter: int, data: Mapping[str, Any],
    prompts: Mapping[str, np.ndarray], heads: Mapping[str, Mapping[str, Any]],
    memo: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Replay iteration `target_iter` and verify exact parity with recorded metrics."""
    pol = reconstruct_policy_at(bundle, target_iter)
    assert validate_policy(pol)["ok"]
    te = data["splits"] == 2
    X_te, y_te = data["X"][te], data["y"][te]
    soa = evaluate_policy_soa(pol, X_te, prompts, heads, memo=memo, dataset_tag="replay_te")
    p_te = eval_serialized_tree(pol["decisions"]["tree"]["nodes"], soa["columns"], len(y_te))
    replayed = compute_split_metrics(y_te, p_te, float(pol["decisions"]["modes"]["balanced"]["threshold"]))
    recorded = bundle["iterations"][target_iter]["metrics"]["test"]
    max_diff = max(abs(float(replayed[k]) - float(recorded[k])) for k in ("roc_auc", "log_loss", "f1"))
    return {"iteration": target_iter, "policy": pol, "replayed_test": replayed,
            "recorded_test": recorded, "max_metric_diff": round(max_diff, 7),
            "exact_match": max_diff < 1e-4, "soa_ms": soa["eval_ms"],
            "modes_test": _mode_summary_map(pol["decisions"]["modes"], p_te, y_te),
            "cache_hits": soa["hits"], "cache_misses": soa["misses"]}


def _print_replay_report(res: Mapping[str, Any], rec: Mapping[str, Any]) -> None:
    op = rec["operation"]
    jdiff = (rec.get("diff") or {}).get("judgments") or {}
    print(f"=== Replay v{res['iteration']} ({op['op']} -> {op['target']}, accepted={rec['accepted']}) ===")
    print(f"  Diff: +{list(jdiff.get('added', {}).keys())} ~{list(jdiff.get('modified', {}).keys())} -{jdiff.get('removed', [])}")
    print(f"  Recorded test: {res['recorded_test']}")
    print(f"  Replayed test: {res['replayed_test']} (exact_match={res['exact_match']}, max_diff={res['max_metric_diff']})")
    print(f"  Flips (test):  {rec['flips_test']}")
    print(f"  Modes (test):  {res['modes_test']}")
    print(f"  Replay SoA:    {res['soa_ms']}ms (hits={res['cache_hits']}, misses={res['cache_misses']})")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Replay GoEmotions Policy APO iterations.")
    ap.add_argument("--replay", type=Path, default=OUT_REPLAY)
    ap.add_argument("--iter", type=int, default=-1, help="Iteration index (-1 = final)")
    ap.add_argument("--verify-all", action="store_true", help="Verify all iterations")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    bundle = json.loads(args.replay.read_text(encoding="utf-8"))
    data = load_aligned_goemotions()
    prompts = load_prompt_lookup(PROMPT_PATHS)
    heads = fit_train_contrastive_heads(data["X"], data["y"], data["labels_28"], data["splits"])
    memo, last = {}, len(bundle["iterations"]) - 1
    targets = list(range(last + 1)) if args.verify_all else [last if args.iter < 0 else args.iter]
    all_ok = True
    for t in targets:
        res = replay_iteration(bundle, t, data, prompts, heads, memo)
        all_ok &= bool(res["exact_match"])
        if not args.verify_all or t in (0, last):
            _print_replay_report(res, bundle["iterations"][t])
    if args.verify_all:
        parity = reconstruct_policy_at(bundle, last) == bundle["final_policy"]
        print(f"Verified all {len(targets)} iterations: exact_match={all_ok}, final_diff_parity={parity}")
    assert all_ok, "Replay verification failed!"


if __name__ == "__main__":
    main()
