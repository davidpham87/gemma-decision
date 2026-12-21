"""Atomic, crash-resilient checkpoint & JSONL persistence for APO runs.

Pure data packing/unpacking helpers separated from thin atomic I/O primitives
(temp file -> flush -> os.fsync -> os.replace) and async-signal-safe SIGINT /
SIGTERM graceful shutdown guards. All functions <= 20 lines.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from scripts._apo_reviewer import build_reviewer_bundle, make_stack_payload

CKPT_JSON_NAME = "checkpoint.json"
ARRAYS_NPZ_NAME = "state_arrays.npz"
ITER_JSONL_NAME = "iterations.jsonl"


class ReviewerArtifactError(RuntimeError):
    pass


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} not serializable")


def dataset_ckpt_dir(out_dir: Path, dataset: str) -> Path:
    """Return canonical per-dataset checkpoint directory."""
    return Path(out_dir) / str(dataset)


def _fsync_dir_best_effort(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_json_atomic(path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically write JSON via <path>.tmp.<pid> + flush + fsync + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    raw = json.dumps(payload, indent=indent, default=_json_default)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    _fsync_dir_best_effort(target.parent)


def save_npz_atomic(
    path: Path, arrays: Mapping[str, np.ndarray],
) -> None:
    """Atomically write .npz via <stem>.tmp.<pid>.npz + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.stem}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **dict(arrays))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    _fsync_dir_best_effort(target.parent)


def append_jsonl_record(
    path: Path, record: Mapping[str, Any], fsync: bool = False,
) -> None:
    """Append one compact JSON record to an append-only JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=_json_default, separators=(",", ":"))
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        if fsync:
            os.fsync(fh.fileno())


def fsync_file(path: Path) -> None:
    """Force fsync on an existing file (e.g. JSONL at checkpoint boundary)."""
    target = Path(path)
    if not target.exists():
        return
    with open(target, "rb") as fh:
        os.fsync(fh.fileno())


def parse_jsonl_dedup_lines(
    lines: Sequence[str], key: str = "iteration", max_iter: int | None = None,
) -> list[dict[str, Any]]:
    """Purely parse JSONL lines, skipping corrupt tails and deduping by key."""
    by_iter: dict[int, dict[str, Any]] = {}
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and key in row:
            it = int(row[key])
            if max_iter is None or it <= max_iter:
                by_iter[it] = row
    return [by_iter[k] for k in sorted(by_iter.keys())]


def load_jsonl_dedup(
    path: Path, key: str = "iteration", max_iter: int | None = None,
) -> list[dict[str, Any]]:
    """Load and deduplicate a JSONL log by iteration number."""
    target = Path(path)
    if not target.exists():
        return []
    text = target.read_text(encoding="utf-8", errors="replace")
    return parse_jsonl_dedup_lines(
        text.splitlines(), key=key, max_iter=max_iter,
    )


def rewrite_jsonl_atomic(
    path: Path, records: Sequence[Mapping[str, Any]],
) -> None:
    """Atomically compact/rewrite JSONL records via tmp + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in records:
            line = json.dumps(
                row, default=_json_default, separators=(",", ":"),
            )
            fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    _fsync_dir_best_effort(target.parent)


def pack_heads_arrays(
    heads: Mapping[str, Mapping[str, Any]], dim: int = 256,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Purely pack contrastive heads dict into metadata + (W, b) arrays."""
    ids = sorted(heads.keys())
    if not ids:
        empty_w = np.zeros((0, dim), dtype=np.float32)
        return [], empty_w, np.zeros((0,), dtype=np.float32)
    meta: list[dict[str, Any]] = []
    w_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    for idx, hid in enumerate(ids):
        hd = heads[hid]
        w_rows.append(np.asarray(hd["w"], dtype=np.float32).reshape(-1))
        b_v = float(hd.get("b", 0.0))
        b_vals.append(b_v)
        mod = str(hd.get("modality", "txt"))
        meta.append({"id": str(hid), "b": b_v, "modality": mod, "row_idx": idx})
    w_mat = np.stack(w_rows, axis=0).astype(np.float32)
    return meta, w_mat, np.asarray(b_vals, dtype=np.float32)


def unpack_heads_arrays(
    heads_meta: Sequence[Mapping[str, Any]],
    head_w: np.ndarray,
    head_b: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Purely reconstruct contrastive heads dict from metadata + (W, b)."""
    out: dict[str, dict[str, Any]] = {}
    for entry in heads_meta:
        idx = int(entry["row_idx"])
        out[str(entry["id"])] = {
            "w": np.asarray(head_w[idx], dtype=np.float32).copy(),
            "b": float(head_b[idx]),
            "modality": str(entry.get("modality", "txt")),
        }
    return out


def save_checkpoint(
    ckpt_dir: Path,
    payload: Mapping[str, Any],
    p_cur: np.ndarray,
    heads: Mapping[str, Mapping[str, Any]],
) -> None:
    """Atomically persist state_arrays.npz then checkpoint.json."""
    cdir = Path(ckpt_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    heads_meta, head_w, head_b = pack_heads_arrays(heads)
    arrays = {
        "p_cur": np.asarray(p_cur, dtype=np.float32),
        "head_W": head_w,
        "head_b": head_b,
        "ckpt_iter": np.asarray([int(payload["iteration"])], dtype=np.int64),
    }
    save_npz_atomic(cdir / ARRAYS_NPZ_NAME, arrays)
    doc = {**dict(payload), "heads_meta": heads_meta}
    write_json_atomic(cdir / CKPT_JSON_NAME, doc)
    fsync_file(cdir / ITER_JSONL_NAME)


def load_checkpoint(
    ckpt_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, dict[str, dict[str, Any]]] | None:
    """Reload atomic checkpoint + arrays; return None if absent."""
    cdir = Path(ckpt_dir)
    j_path, a_path = cdir / CKPT_JSON_NAME, cdir / ARRAYS_NPZ_NAME
    if not j_path.exists() or not a_path.exists():
        return None
    doc = json.loads(j_path.read_text(encoding="utf-8"))
    with np.load(a_path, allow_pickle=False) as z:
        ckpt_iter = int(z["ckpt_iter"][0])
        if ckpt_iter != int(doc["iteration"]):
            raise ValueError(
                f"Iter mismatch: json={doc['iteration']} npz={ckpt_iter}",
            )
        p_cur = np.asarray(z["p_cur"], dtype=np.float32).copy()
        meta = doc.get("heads_meta", [])
        heads = unpack_heads_arrays(meta, z["head_W"], z["head_b"])
    return doc, p_cur, heads


def should_skip_completed(
    ckpt: Mapping[str, Any] | None, target_iters: int,
) -> bool:
    """Pure predicate: True iff checkpoint already completed >= target_iters."""
    if ckpt is None:
        return False
    return (
        str(ckpt.get("status", "")) == "completed"
        and int(ckpt.get("iteration", -1)) >= int(target_iters)
    )


def restore_rng_from_state(
    seed: int, bg_state: Mapping[str, Any] | None,
) -> np.random.Generator:
    """Construct a NumPy Generator and restore exact bit_generator state."""
    rng = np.random.default_rng(int(seed))
    if bg_state is not None:
        rng.bit_generator.state = dict(bg_state)
    return rng


def _summarize_report(rep: Mapping[str, Any]) -> dict[str, Any]:
    res_te = rep["final_residual_metrics"]["test"]
    xgb_te = rep["final_xgb_exact_metrics"]["test"]
    fit_te = rep["fitted_head_single_256d"]["test"]
    return {
        "dataset": rep["dataset"],
        "target_name": rep["target_name"],
        "splits": rep["splits"],
        "iters_completed": rep["meta"]["final_iteration"],
        "n_accepted": rep["meta"]["n_accepted_generations"],
        "n_judgments": rep["meta"]["n_final_judgments"],
        "cum_flips": rep["meta"]["cumulative_test_flips"],
        "elapsed_s": rep["meta"]["total_wall_seconds"],
        "reviewer_ready": bool(rep.get("reviewer_ready", False)),
        "fitted_256d_test": fit_te,
        "residual_test": res_te,
        "xgb_exact_test": xgb_te,
    }


def update_summary_atomic(out_dir: Path) -> dict[str, Any]:
    """Scan */final_report.json under flock; write summary.json atomically."""
    import fcntl

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".summary.lock"
    with open(lock_path, "w", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        rows: dict[str, Any] = {}
        for rpath in sorted(root.glob("*/final_report.json")):
            rep = json.loads(rpath.read_text(encoding="utf-8"))
            rows[str(rep["dataset"])] = _summarize_report(rep)
        summary = {"datasets": rows, "n_completed": len(rows)}
        write_json_atomic(root / "summary.json", summary)
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    return summary


def build_ckpt_payload(
    it: int, status: str, run: Mapping[str, Any], rng: np.random.Generator,
    seed: int, pop_size: int, elapsed_s: float,
) -> dict[str, Any]:
    """Purely assemble JSON-serializable checkpoint payload dict."""
    st, ctx = run["state"], run["ctx"]
    payload = {
        "dataset": ctx["dataset"], "target_name": ctx["target_name"],
        "iteration": int(it), "status": status, "seed": int(seed),
        "pop_size": int(pop_size), "tau_cur": float(st["tau"]),
        "rng_bit_generator_state": rng.bit_generator.state,
        "active_features": list(st["pol"]["decisions"]["features"]),
        "policy": st["pol"], "catalog": run["cat"],
        "elites": [{**g, "edits": list(g["edits"])} for g in st["elites"]],
        "used_pairs": sorted([a, b] for a, b in run["used_pairs"]),
        "steps": st["steps"], "cum_flips": int(st["flips"]),
        "pruned_total": int(st["pruned_total"]), "soa_hits": int(st["soa_hits"]),
        "soa_misses": int(st["soa_misses"]), "elapsed_s": round(elapsed_s, 2),
        "milestones": run["milestones"], "baselines": run["baselines"],
    }
    stack = make_stack_payload(st, ctx)
    if stack is not None:
        payload["decision_stack"] = stack
    return payload


def save_run_ckpt(
    ckpt_dir: Path, it: int, status: str, run: Mapping[str, Any],
    rng: np.random.Generator, seed: int, pop_size: int, elapsed_s: float,
) -> float:
    """Build payload and atomically save checkpoint + state arrays."""
    pl = build_ckpt_payload(it, status, run, rng, seed, pop_size, elapsed_s)
    save_checkpoint(ckpt_dir, pl, run["state"]["p"], run["ctx"]["heads"])
    return elapsed_s


def pack_iter_record(
    it: int, eta_b: float, acc: bool, par_ms: float,
    winner: Mapping[str, Any], rev: Mapping[str, Any] | None,
    pruned: Sequence[str], nfl: int, pres: float, st: Mapping[str, Any],
) -> dict[str, Any]:
    """Purely format one compact JSONL iteration telemetry record."""
    tm, vm = st["m"]["test"], st["m"]["val"]
    min_eds = list(rev["genome"]["edits"]) if (acc and rev) else []
    return {
        "iteration": int(it), "eta": eta_b, "accepted": acc, "par_ms": par_ms,
        "raw_k": len(winner["genome"]["edits"]), "min_edits": min_eds,
        "pruned": list(pruned), "n_flips": nfl, "cum_flips": st["flips"],
        "n_nodes": len(st["pol"]["judgments"]), "pres_test": round(pres, 5),
        "val_ll": vm["log_loss"], "val_auc": vm["roc_auc"],
        "test_ll": tm["log_loss"], "test_auc": tm["roc_auc"],
        "test_pr": tm["pr_auc"], "test_f1": tm["f1"],
    }


def _build_report_meta(
    recs: Sequence[Mapping[str, Any]], st: Mapping[str, Any],
    target_iters: int, pop_size: int, elapsed_s: float,
) -> dict[str, Any]:
    return {
        "final_iteration": target_iters, "n_generations": len(recs),
        "n_accepted_generations": sum(1 for r in recs if r["accepted"]),
        "pop_size": pop_size, "total_genomes_evaluated": len(recs) * pop_size,
        "cumulative_test_flips": st["flips"],
        "hitchhikers_pruned": st["pruned_total"],
        "n_final_judgments": len(st["pol"]["judgments"]),
        "total_wall_seconds": round(float(elapsed_s), 2),
    }


def _write_reviewer_artifacts(ckpt_dir: Path, st: Mapping[str, Any], ctx: Mapping[str, Any], samples_per_category: int) -> dict[str, Any]:
    stack = make_stack_payload(st, ctx)
    stack_path = ckpt_dir / "decision_stack.json"
    if stack is not None:
        write_json_atomic(stack_path, stack)
    try:
        bundle = build_reviewer_bundle(stack, ctx, st["p"], samples_per_category)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        bundle = {"format_version": 1, "reviewer_ready": False, "errors": [f"reviewer replay failed: {exc}"], "explanations": []}
    if stack is not None:
        bundle["decision_stack_file"] = stack_path.name
        bundle["decision_stack_sha256"] = hashlib.sha256(stack_path.read_bytes()).hexdigest()
    write_json_atomic(ckpt_dir / "reviewer_bundle.json", bundle)
    return bundle


def finalize_dataset_report(
    ckpt_dir: Path, out_dir: Path, run: Mapping[str, Any],
    target_iters: int, pop_size: int, elapsed_s: float,
    require_reviewer_ready: bool = False, reviewer_samples_per_category: int = 1,
) -> dict[str, Any]:
    """Write final metrics and fail closed on incomplete reviewer artifacts."""
    st, ctx = run["state"], run["ctx"]
    recs = load_jsonl_dedup(ckpt_dir / ITER_JSONL_NAME, max_iter=target_iters)
    last_ms = run["milestones"][f"v{target_iters}"]
    meta = _build_report_meta(recs, st, target_iters, pop_size, elapsed_s)
    xgb = {"val": last_ms["xgb_exact_val"], "test": last_ms["xgb_exact_test"]}
    reviewer = _write_reviewer_artifacts(ckpt_dir, st, ctx, reviewer_samples_per_category)
    report = {
        "dataset": ctx["dataset"], "target_name": ctx["target_name"],
        "splits": ctx["splits"], **run["baselines"], "meta": meta,
        "milestones": run["milestones"], "final_residual_metrics": st["m"],
        "final_xgb_exact_metrics": xgb, "final_policy": st["pol"],
        "reviewer_ready": bool(reviewer["reviewer_ready"]),
        "reviewer_errors": list(reviewer["errors"]),
        "reviewer_artifact": "reviewer_bundle.json",
    }
    write_json_atomic(ckpt_dir / "final_report.json", report)
    update_summary_atomic(out_dir)
    if require_reviewer_ready and not reviewer["reviewer_ready"]:
        raise ReviewerArtifactError(f"Reviewer artifacts are incomplete: {reviewer['errors']}")
    return report


def compact_jsonl_to_iter(ckpt_dir: Path, max_iter: int) -> list[dict[str, Any]]:
    """Deduplicate iterations.jsonl up to max_iter and rewrite atomically."""
    jpath = Path(ckpt_dir) / ITER_JSONL_NAME
    recs = load_jsonl_dedup(jpath, max_iter=max_iter)
    rewrite_jsonl_atomic(jpath, recs)
    return recs


def make_run_state(
    pol: dict[str, Any], p: np.ndarray, tau: float, metrics: dict[str, Any],
    elites: list[dict[str, Any]], steps: list[dict[str, Any]], flips: int,
    hits: int, misses: int, pruned: int, decision_stack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Purely assemble mutable per-dataset run state dict."""
    uch = frozenset(
        c for n in pol["judgments"].values()
        if n["kind"] == "rubric" for c in n["children"]
    )
    return {
        "pol": pol, "p": p, "tau": float(tau), "m": metrics, "elites": elites,
        "steps": steps, "flips": int(flips), "used_ch": uch,
        "col_map": {f: f for f in pol["decisions"]["features"]},
        "soa_hits": int(hits), "soa_misses": int(misses),
        "pruned_total": int(pruned), "decision_stack": decision_stack,
    }


def make_run_envelope(
    t0: float, elapsed_base: float, ctx: dict[str, Any], cat: dict[str, Any],
    store: dict[str, Any], st: dict[str, Any], rot_masks: list[np.ndarray],
    used_pairs: set[tuple[str, str]], milestones: dict[str, Any],
    baselines: dict[str, Any],
) -> dict[str, Any]:
    """Purely assemble top-level mutable run envelope dict."""
    return {
        "t0": t0, "elapsed_base": float(elapsed_base), "ctx": ctx, "cat": cat,
        "store": store, "state": st, "rot_masks": rot_masks,
        "used_pairs": used_pairs, "milestones": milestones,
        "baselines": baselines,
    }


def restore_run_from_ckpt(
    ckpt: Mapping[str, Any], p_cur: np.ndarray, heads: dict[str, Any],
    ctx: dict[str, Any], ckpt_dir: Path, seed: int,
    prewarm_fn: Any, metrics_fn: Any, rot_masks: list[np.ndarray], t0: float,
) -> tuple[dict[str, Any], np.random.Generator, int]:
    """Rehydrate full run envelope and exact RNG state from atomic ckpt."""
    ctx["heads"] = heads
    if not ckpt.get("decision_stack"):
        ctx["allow_legacy_reviewer"] = True
    pol, cat, it = ckpt["policy"], ckpt["catalog"], int(ckpt["iteration"])
    store, _, _ = prewarm_fn(pol, cat, ctx)
    elites = [{**g, "edits": tuple(g["edits"])} for g in ckpt.get("elites", [])]
    tau = float(ckpt["tau_cur"])
    st = make_run_state(
        pol, p_cur, tau, metrics_fn(p_cur, tau, ctx), elites, list(ckpt["steps"]),
        int(ckpt["cum_flips"]), int(ckpt.get("soa_hits", 0)),
        int(ckpt.get("soa_misses", 0)), int(ckpt.get("pruned_total", 0)),
    )
    stack = ckpt.get("decision_stack")
    if stack:
        st["decision_stack"] = {
            key: value for key, value in stack.items()
            if key not in {"steps", "final_policy", "threshold", "heads", "prompts"}
        }
    compact_jsonl_to_iter(ckpt_dir, it)
    run = make_run_envelope(t0, ckpt.get("elapsed_s", 0.0), ctx, cat, store, st, rot_masks, {(a, b) for a, b in ckpt["used_pairs"]}, dict(ckpt["milestones"]), dict(ckpt["baselines"]))
    return run, restore_rng_from_state(seed, ckpt["rng_bit_generator_state"]), it


@contextmanager
def graceful_shutdown_guard() -> Iterator[dict[str, Any]]:
    """Install async-signal-safe SIGINT/SIGTERM stop flag guard."""
    state: dict[str, Any] = {"stop": False, "signal": None}

    def _on_signal(signum: int, _frame: Any) -> None:
        state["stop"] = True
        state["signal"] = int(signum)

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        yield state
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
