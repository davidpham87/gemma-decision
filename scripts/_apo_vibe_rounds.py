"""20-round x 20-parallel-review Vibe APO orchestration with Layer-1 KV prefix caching.

All 20 parallel reviews in a round share the exact invariant `--system-prompt-file`,
canonical sorted policy prefix, and 40 SHA-256-verified train FP/FN records, differing
only in a short volatile tail focus lens (`slot 1..20`). Slot 0 warms the provider
KV prefix cache so slots 1..19 run concurrently with high KV cache hit rates; all 20
proposed edits are deduplicated and screened via vectorized SoA evaluation on `val`,
and the single best improving edit is applied before the next round.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from scripts._apo_human_review import (
    collect_human_fp_fn_packet, finalize_human_review_result, prepare_human_review_job,
)
from scripts._apo_vibe_cache import (
    empty_usage_telemetry, read_local_cache, write_local_cache,
)
from scripts._reviewer_backend import reviewer_available, run_reviewer_cmd

SLOT_LENSES: tuple[str, ...] = (
    "Diagnose top FP #1-4; prefer adding a high-precision affirmative prompt or tightening criteria.",
    "Diagnose FP #5-8; isolate recurring false-trigger patterns via prompt addition or rubric rewiring.",
    "Diagnose FP #9-12; target misleading lexical or visual cues causing false positives.",
    "Diagnose FP #13-16; distinguish near-miss negative observations from genuine positive cases.",
    "Diagnose FP #17-20; identify subtle baseline overlap and propose a precision-focused refinement.",
    "Diagnose top FN #1-4; prefer adding a recall-recovering affirmative prompt for missed positives.",
    "Diagnose FN #5-8; capture implicit or secondary positive evidence missed by current nodes.",
    "Diagnose FN #9-12; examine diluted rubric signals causing high-confidence false negatives.",
    "Diagnose FN #13-16; propose a complementary positive criterion or recall-friendly aggregator.",
    "Diagnose FN #17-20; uncover borderline positive cues absent from active prompt questions.",
    "Calibrate temperature on the most over-confident prompt node (test sharper T=0.02 or 0.03).",
    "Calibrate temperature on the noisiest prompt node (test smoother T=0.08, 0.12, or 0.20).",
    "Audit mid-rank prompt nodes and tune temperature to sharpen separation between FP and FN.",
    "Inspect recently added prompt questions and tune temperature for better probability calibration.",
    "Optimize primary policy rubric aggregation (evaluate rel_mean, rel_noisy_or, mean, logsumexp).",
    "Optimize prompt-signals rubric aggregation (evaluate rel_noisy_or, top_k_mean, max, rel_mean).",
    "Optimize modality-evidence rubric aggregation (evaluate rel_mean, rel_noisy_or, noisy_or, mean).",
    "Rewire rubric children to move a misfiring or noisy child out of the dominant rubric.",
    "Rewire rubric children to group strongly complementary criteria under the primary rubric.",
    "Prune a consistently misfiring node or synthesize the single highest-impact FP+FN policy edit.",
)


def slot_focus_note(round_idx: int, slot_idx: int, n_slots: int) -> str:
    """Build deterministic volatile-tail focus note for `(round_idx, slot_idx)`."""
    lens = SLOT_LENSES[slot_idx % len(SLOT_LENSES)]
    return f"Round {round_idx} Slot {slot_idx + 1}/{n_slots} — {lens}"


def build_round_jobs(
    ds_id: str, round_idx: int, pol: Mapping[str, Any], packet: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], prompt_pool: Sequence[Mapping[str, Any]],
    reviewer_spec: Mapping[str, Any], rejected_notes: Sequence[str],
    reviews_per_round: int = 20,
) -> list[dict[str, Any]]:
    """Build `reviews_per_round` KV-aligned Vibe review jobs sharing `prefix_hash`."""
    jobs: list[dict[str, Any]] = []
    for s in range(reviews_per_round):
        note = slot_focus_note(round_idx, s, reviews_per_round)
        job = prepare_human_review_job(
            ds_id, round_idx, pol, packet, unused, prompt_pool,
            reviewer_spec=reviewer_spec, rejected_notes=rejected_notes, slot_note=note,
        )
        job["slot_idx"] = s
        jobs.append(job)
    return jobs


def _is_valid_raw(raw: Any) -> bool:
    return isinstance(raw, Mapping) and isinstance(raw.get("proposed_refinement"), Mapping)


def _run_slot_with_retry(
    job: Mapping[str, Any], ctx: Mapping[str, Any], retry_failed: int,
) -> dict[str, Any]:
    cache_dir, key, spec = Path(ctx["cache_dir"]), str(job["cache_key"]), ctx["reviewer_spec"]
    cached = read_local_cache(cache_dir, key)
    if cached is not None:
        return finalize_human_review_result(job, cached.get("raw"), "local_cache_hit", empty_usage_telemetry(), "local_exact", True, False, 0.0)
    ok, reason = reviewer_available(spec) if ctx["use_vibe"] else (False, "reviewer_disabled")
    if not ok:
        return finalize_human_review_result(job, None, reason, empty_usage_telemetry(), "disabled", False, False, 0.0)
    t0, raw, usage, rsn = time.perf_counter(), None, empty_usage_telemetry(), "retry_exhausted"
    for attempt in range(max(1, retry_failed + 1)):
        raw, rsn, usage = run_reviewer_cmd(spec, job["sys_prompt"], job["user_prompt"], ctx["vibe_timeout"], cache_dir)
        if _is_valid_raw(raw):
            write_local_cache(cache_dir, key, {"raw": dict(raw), "usage": usage, "meta": {"slot_idx": job["slot_idx"], "round": job["it"]}})
            return finalize_human_review_result(job, raw, "ok", usage, "live_vibe", False, False, time.perf_counter() - t0)
        if attempt < retry_failed:
            time.sleep(1.5 * (attempt + 1))
    return finalize_human_review_result(job, raw, rsn, usage, "fallback", False, False, time.perf_counter() - t0)


def execute_review_round(
    jobs: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
    round_workers: int = 10, retry_failed: int = 1, warmup_first: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Run all `len(jobs)` reviews in parallel (warming KV cache on slot 0 first)."""
    t0, cache_dir = time.perf_counter(), Path(ctx["cache_dir"])
    out: list[dict[str, Any] | None] = [None] * len(jobs)
    rem_idxs = list(range(len(jobs)))
    if warmup_first and len(jobs) > 1 and ctx["use_vibe"] and read_local_cache(cache_dir, str(jobs[0]["cache_key"])) is None:
        out[0] = _run_slot_with_retry(jobs[0], ctx, retry_failed)
        rem_idxs = rem_idxs[1:]
    if rem_idxs:
        with ThreadPoolExecutor(max_workers=max(1, min(round_workers, len(rem_idxs)))) as pool:
            futs = {i: pool.submit(_run_slot_with_retry, jobs[i], ctx, retry_failed) for i in rem_idxs}
            for i, fut in futs.items():
                out[i] = fut.result()
    return [dict(a, slot_idx=i) for i, a in enumerate(out) if a is not None], round((time.perf_counter() - t0) * 1000.0, 2)


def collect_round_proposals(
    round_idx: int, analyses: Sequence[Mapping[str, Any]], pol: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], ds_id: str, irrel_mode: str,
    build_props_fn: Callable[..., list[tuple[str, str, dict[str, Any]]]],
) -> list[tuple[str, str, dict[str, Any], int]]:
    """Convert all 20 slot diagnoses into deduplicated `(op, tgt, pol, slot_idx)` candidates."""
    seen: set[tuple[str, str]] = set()
    cands: list[tuple[str, str, dict[str, Any], int]] = []
    for slot_idx, an in enumerate(analyses):
        ref = (an.get("vibe_diagnosis") or {}).get("proposed_refinement")
        for op, tgt, cp in build_props_fn(round_idx * 100 + slot_idx, ref, pol, unused, ds_id, irrel_mode):
            if (op, tgt) not in seen:
                seen.add((op, tgt))
                cands.append((op, tgt, cp, slot_idx))
    if not cands:
        for op, tgt, cp in build_props_fn(round_idx, None, pol, unused, ds_id, irrel_mode):
            cands.append((op, tgt, cp, 0))
    return cands


def _slot_telemetry_row(an: Mapping[str, Any], slot_idx: int) -> dict[str, Any]:
    tel = an.get("vibe_telemetry") or {}
    diag = an.get("vibe_diagnosis") or {}
    ref = diag.get("proposed_refinement") or {}
    return {
        "slot_idx": int(slot_idx), "cache_key": tel.get("cache_key", ""),
        "prefix_hash": tel.get("prefix_hash", ""), "cache_source": tel.get("cache_source", "fallback"),
        "local_cache_hit": bool(tel.get("local_cache_hit")), "dedup_hit": bool(tel.get("dedup_hit")),
        "input_tokens": int(tel.get("input_tokens") or 0),
        "cached_input_tokens": int(tel.get("cached_input_tokens") or 0),
        "cost_usd": float(tel.get("cost_usd") or 0.0),
        "elapsed_sec": float(an.get("vibe_elapsed_sec") or 0.0),
        "action": ref.get("action", ""), "target_node": ref.get("target_node", ""),
        "target_rubric": ref.get("target_rubric", ""), "prompt_pair_id": ref.get("prompt_pair_id", ""),
        "agg_op": ref.get("agg_op", ""), "temperature": ref.get("temperature"),
        "cited_native_ids": list((diag.get("cited_native_ids") or ())[:6]),
        "rationale": str(diag.get("refinement_rationale") or "")[:140],
    }


def pack_round_analysis(
    analyses: Sequence[Mapping[str, Any]], winner_slot: int,
    round_idx: int, n_unique_props: int,
) -> dict[str, Any]:
    """Pack winning slot diagnosis plus all 20 slot telemetry rows into `fp_fn_analysis`."""
    rows = [_slot_telemetry_row(a, int(a.get("slot_idx", i))) for i, a in enumerate(analyses)]
    win = dict(analyses[winner_slot]) if 0 <= winner_slot < len(analyses) else dict(analyses[0])
    inp = sum(r["input_tokens"] for r in rows)
    cached = sum(r["cached_input_tokens"] for r in rows)
    live_ok = sum(1 for r in rows if r["cache_source"] in ("live_vibe", "local_exact"))
    win["round_reviews"] = rows
    win["round_summary"] = {
        "round_idx": int(round_idx), "n_reviews": len(rows), "n_live_or_cached": live_ok,
        "n_unique_proposals": int(n_unique_props), "winner_slot": int(winner_slot),
        "kv_hit_pct": round(100.0 * cached / inp, 2) if inp > 0 else 0.0,
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
    }
    return win


def _log_round(
    ds_id: str, r_idx: int, op: str, tgt: str, acc: bool,
    rs: Mapping[str, Any], ev: Mapping[str, Any], tm: Mapping[str, float], n_trees: int,
) -> None:
    print(
        f"  [{ds_id}] rnd={r_idx:02d} rev={rs['n_live_or_cached']}/{rs['n_reviews']} "
        f"uniq={rs['n_unique_proposals']:02d} win=s{rs['winner_slot']:02d} op={op} tgt={tgt} acc={acc} "
        f"kv={rs['kv_hit_pct']:5.1f}% ${rs['cost_usd']:.4f} | ll={ev['m_va']['log_loss']:.5f} "
        f"auc={ev['m_te']['roc_auc']:.5f} f1={ev['m_te']['f1']:.5f} t={n_trees} | "
        f"ms(pkt={tm['packet_ms']:.0f} vibe={tm['vibe_ms']:.0f} scr={tm['screen_ms']:.0f} tot={tm['total_ms']:.0f})",
        flush=True,
    )


def _record_round_rejections(
    ctx: dict[str, Any], cands: Sequence[tuple[str, str, dict[str, Any], int]],
    accepted: bool, win_op: str, win_tgt: str,
) -> None:
    if accepted:
        return
    notes = list(ctx.get("rejected_notes") or [])
    picked = [(win_op, win_tgt), *((o, t) for o, t, _, _ in cands[:3] if (o, t) != (win_op, win_tgt))]
    for op, tgt in picked[:4]:
        ctx["n_rejected"] = int(ctx.get("n_rejected", 0)) + 1
        notes.append(f"#{ctx['n_rejected']} {op}:{tgt}")
    ctx["rejected_notes"] = notes[-16:]


def _collect_and_review_round(
    r_idx: int, pol: Mapping[str, Any], ev_cur: Mapping[str, Any],
    unused: Sequence[Mapping[str, Any]], ctx: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float, float]:
    t_pkt, ds = time.perf_counter(), ctx["ds"]
    pkt = collect_human_fp_fn_packet(ds, pol, ev_cur["cols"], ev_cur["p"], ev_cur["tau"], ctx["k_each"])
    pkt_ms = round((time.perf_counter() - t_pkt) * 1000.0, 2)
    jobs = build_round_jobs(ds["dataset_id"], r_idx, pol, pkt, unused, ctx["prompt_pool"], ctx["reviewer_spec"], ctx["rejected_notes"], ctx["reviews_per_round"])
    analyses, vibe_ms = execute_review_round(jobs, ctx, ctx["round_workers"], ctx["retry_failed"])
    return analyses, pkt_ms, vibe_ms


def step_vibe_round(
    r_idx: int, pol: dict[str, Any], heads: dict[str, Any], step_cfgs: list[dict[str, Any]],
    ev_cur: dict[str, Any], ctx: dict[str, Any], hooks: Mapping[str, Callable[..., Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Execute 1 full round of `reviews_per_round` parallel Vibe reviews and apply best edit."""
    t_all, ds, pol_prev, prev_p, prev_tau = time.perf_counter(), ctx["ds"], pol, ev_cur["p"], ev_cur["tau"]
    unused = [p for p in ctx["prompt_pool"] if p["id"] not in pol["judgments"]]
    analyses, pkt_ms, vibe_ms = _collect_and_review_round(r_idx, pol, ev_cur, unused, ctx)
    cands = collect_round_proposals(r_idx, analyses, pol, unused, ds["dataset_id"], ctx["irrel_mode"], hooks["build_props"])
    pol, step_cfgs, ev_cur, op, tgt, acc, tree_acc, cp, scr_ms, eval_ms, tree_ms = hooks["apply_screen"](r_idx, pol, heads, step_cfgs, ev_cur, [(o, t, c) for o, t, c, _ in cands], ctx)
    win_slot = next((s for o, t, _, s in cands if (o, t) == (op, tgt)), 0)
    _record_round_rejections(ctx, cands, acc or tree_acc, op, tgt)
    analysis = pack_round_analysis(analyses, win_slot, r_idx, len(cands))
    tm = {"packet_ms": pkt_ms, "vibe_ms": vibe_ms, "screen_ms": scr_ms, "eval_ms": eval_ms, "tree_ms": tree_ms, "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2)}
    rec = {**hooks["pack_rec"](r_idx, op, tgt, acc or tree_acc, pol_prev, cp, ev_cur, prev_p, prev_tau, ds, analysis, tree_acc), "iter_timing_ms": tm}
    _log_round(ds["dataset_id"], r_idx, op, tgt, acc or tree_acc, analysis["round_summary"], ev_cur, tm, len(step_cfgs))
    return pol, step_cfgs, ev_cur, rec
