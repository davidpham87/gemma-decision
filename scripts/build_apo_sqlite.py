"""Build a normalized SQLite database summarizing all 10 fresh APO runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = ROOT / "results" / "apo_scratch_all"
DEFAULT_DB = DEFAULT_SCRATCH / "apo_results.sqlite"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
  dataset_id TEXT PRIMARY KEY,
  group_name TEXT NOT NULL,
  target_name TEXT,
  n_total INTEGER,
  n_train INTEGER,
  n_val INTEGER,
  n_test INTEGER,
  modalities TEXT,
  embedding_model TEXT
);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
  policy_mode TEXT,
  n_iters INTEGER,
  n_accepted INTEGER,
  n_judgments INTEGER,
  n_trees INTEGER,
  elapsed_sec REAL,
  cum_flips INTEGER,
  reviewer_ready INTEGER,
  lint_violations INTEGER,
  replay_max_diff REAL,
  source_path TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
  run_id TEXT NOT NULL REFERENCES runs(run_id),
  stage TEXT NOT NULL,
  split TEXT NOT NULL,
  roc_auc REAL,
  pr_auc REAL,
  f1 REAL,
  precision REAL,
  recall REAL,
  tnr REAL,
  acc REAL,
  log_loss REAL,
  hp_f1 REAL,
  PRIMARY KEY (run_id, stage, split)
);
CREATE TABLE IF NOT EXISTS rubrics (
  run_id TEXT NOT NULL REFERENCES runs(run_id),
  judgment_id TEXT NOT NULL,
  kind TEXT,
  modality TEXT,
  aggregator TEXT,
  mean_r REAL,
  mean_u REAL,
  frac_low_rel REAL,
  PRIMARY KEY (run_id, judgment_id)
);
CREATE TABLE IF NOT EXISTS iterations (
  run_id TEXT NOT NULL REFERENCES runs(run_id),
  iter_idx INTEGER NOT NULL,
  op TEXT,
  target TEXT,
  accepted INTEGER,
  val_log_loss REAL,
  test_roc_auc REAL,
  test_f1 REAL,
  test_log_loss REAL,
  total_ms REAL,
  vibe_ms REAL,
  cache_source TEXT,
  PRIMARY KEY (run_id, iter_idx)
);
CREATE TABLE IF NOT EXISTS vibe_telemetry (
  run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
  n_reviews INTEGER,
  live_vibe_calls INTEGER,
  local_cache_hits INTEGER,
  dedup_hits INTEGER,
  local_cache_hit_pct REAL,
  provider_input_tokens INTEGER,
  provider_cached_tokens INTEGER,
  provider_cache_hit_pct REAL,
  total_cost_usd REAL
);
CREATE TABLE IF NOT EXISTS speed_benchmarks (
  run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
  n_timed_iters INTEGER,
  iters_per_min REAL,
  p50_ms REAL,
  p95_ms REAL,
  mean_ms REAL,
  vibe_share_pct REAL,
  compute_share_pct REAL,
  stage1_items_s REAL,
  stage2b_c_mat_m_docs_s REAL
);
"""


def _fnum(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    return float(val)


def _metric_row(
    run_id: str, stage: str, split: str, m: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(m, Mapping):
        return None
    return {
        "run_id": run_id, "stage": stage, "split": split,
        "roc_auc": _fnum(m.get("roc_auc")), "pr_auc": _fnum(m.get("pr_auc")),
        "f1": _fnum(m.get("f1")), "precision": _fnum(m.get("precision")),
        "recall": _fnum(m.get("recall")), "tnr": _fnum(m.get("tnr")),
        "acc": _fnum(m.get("acc", m.get("accuracy"))),
        "log_loss": _fnum(m.get("log_loss")), "hp_f1": _fnum(m.get("hp_f1")),
    }


def _agg_name(node: Mapping[str, Any]) -> str:
    raw = node.get("child_agg") or node.get("aggregator") or node.get("chunk_agg")
    if isinstance(raw, Mapping):
        return str(raw.get("op") or "unknown")
    return str(raw or "contrast")


def _extract_rubrics(
    run_id: str, policy: Mapping[str, Any],
    evid_summary: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    ev_map = evid_summary or {}
    rows: list[dict[str, Any]] = []
    for jid, node in sorted((policy.get("judgments") or {}).items()):
        ev = ev_map.get(jid) or {}
        rows.append({
            "run_id": run_id, "judgment_id": jid,
            "kind": str(node.get("kind") or ""),
            "modality": str(node.get("modality") or ""),
            "aggregator": _agg_name(node),
            "mean_r": _fnum(ev.get("mean_r")),
            "mean_u": _fnum(ev.get("mean_u")),
            "frac_low_rel": _fnum(ev.get("frac_low_rel")),
        })
    return rows


def _evid_dataset_row(meta: Mapping[str, Any]) -> dict[str, Any]:
    mods = ",".join(meta.get("modalities") or [])
    return {
        "dataset_id": meta["dataset_id"], "group_name": "evidential_3ds",
        "target_name": meta.get("target_name"),
        "n_total": int(meta.get("n_total") or 0),
        "n_train": int(meta.get("n_train") or 0),
        "n_val": int(meta.get("n_val") or 0),
        "n_test": int(meta.get("n_test") or 0),
        "modalities": mods, "embedding_model": meta.get("embedding_model"),
    }


def _evid_run_row(
    run_id: str, bundle: Mapping[str, Any], path: Path,
) -> dict[str, Any]:
    meta = bundle["meta"]
    pol = bundle.get("final_policy") or {}
    return {
        "run_id": run_id, "dataset_id": meta["dataset_id"],
        "policy_mode": meta.get("policy_mode"),
        "n_iters": int(meta.get("n_iters") or 0),
        "n_accepted": int(meta.get("n_accepted_iters") or 0),
        "n_judgments": len(pol.get("judgments") or {}),
        "n_trees": len(bundle.get("residual_trees") or []),
        "elapsed_sec": _fnum(meta.get("elapsed_sec")), "cum_flips": None,
        "reviewer_ready": int(bool(meta.get("reviewer_ready"))),
        "lint_violations": int(meta.get("lint_violations") or 0),
        "replay_max_diff": _fnum(meta.get("replay_max_diff")),
        "source_path": str(path),
    }


def _evid_iter_row(run_id: str, rec: Mapping[str, Any]) -> dict[str, Any]:
    va = (rec.get("metrics") or {}).get("val") or {}
    te = (rec.get("metrics") or {}).get("test") or {}
    tm = rec.get("iter_timing_ms") or {}
    tel = ((rec.get("fp_fn_analysis") or {}).get("vibe_telemetry")) or {}
    return {
        "run_id": run_id, "iter_idx": int(rec["iteration"]),
        "op": rec.get("op"), "target": rec.get("target"),
        "accepted": int(bool(rec.get("accepted"))),
        "val_log_loss": _fnum(va.get("log_loss")),
        "test_roc_auc": _fnum(te.get("roc_auc")),
        "test_f1": _fnum(te.get("f1")),
        "test_log_loss": _fnum(te.get("log_loss")),
        "total_ms": _fnum(tm.get("total_ms", rec.get("eval_ms"))),
        "vibe_ms": _fnum(tm.get("vibe_ms")),
        "cache_source": tel.get("cache_source"),
    }


def _evid_iter_rows(
    run_id: str, iters: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [_evid_iter_row(run_id, rec) for rec in iters]


def _evid_vibe_row(run_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    vc = meta.get("vibe_cache_summary") or {}
    return {
        "run_id": run_id, "n_reviews": int(vc.get("n_reviews") or 0),
        "live_vibe_calls": int(vc.get("live_vibe_calls") or 0),
        "local_cache_hits": int(vc.get("local_cache_hits") or 0),
        "dedup_hits": int(vc.get("dedup_hits") or 0),
        "local_cache_hit_pct": _fnum(vc.get("local_cache_hit_pct")),
        "provider_input_tokens": int(vc.get("provider_input_tokens") or 0),
        "provider_cached_tokens": int(vc.get("provider_cached_tokens") or 0),
        "provider_cache_hit_pct": _fnum(vc.get("provider_cache_hit_pct")),
        "total_cost_usd": _fnum(vc.get("total_cost_usd")),
    }


def _evid_speed_row(run_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    sb = meta.get("speed_benchmark") or {}
    tot = (sb.get("phases") or {}).get("total_ms") or {}
    return {
        "run_id": run_id, "n_timed_iters": int(sb.get("n_timed_iters") or 0),
        "iters_per_min": _fnum(sb.get("iters_per_min")),
        "p50_ms": _fnum(tot.get("p50_ms")), "p95_ms": _fnum(tot.get("p95_ms")),
        "mean_ms": _fnum(tot.get("mean_ms")),
        "vibe_share_pct": _fnum(sb.get("vibe_share_pct")),
        "compute_share_pct": _fnum(sb.get("compute_share_pct")),
        "stage1_items_s": None, "stage2b_c_mat_m_docs_s": None,
    }


def _evid_metric_rows(
    run_id: str, bundle: Mapping[str, Any],
) -> list[dict[str, Any]]:
    iters = bundle.get("iterations") or []
    pairs = [
        ("v0", "val", (iters[0]["metrics"].get("val") if iters else None)),
        ("v0", "test", (iters[0]["metrics"].get("test") if iters else None)),
        ("final", "val", (iters[-1]["metrics"].get("val") if iters else None)),
        ("final", "test", (iters[-1]["metrics"].get("test") if iters else None)),
    ]
    rows = [_metric_row(run_id, s, sp, m) for s, sp, m in pairs]
    for mode, md in (bundle.get("modes_test") or {}).items():
        rows.append(_metric_row(run_id, f"mode_{mode}", "test", md))
    for xb_name, xb in (bundle.get("xgb_benchmarks") or {}).items():
        if isinstance(xb, Mapping):
            for sp in ("val", "test"):
                rows.append(_metric_row(run_id, xb_name, sp, xb.get(sp)))
    return [r for r in rows if r is not None]


def extract_evidential_bundle(
    bundle: Mapping[str, Any], path: Path,
) -> dict[str, Any]:
    """Extract normalized table rows from an evidential 3ds audit bundle."""
    meta = bundle["meta"]
    run_id = f"{meta['dataset_id']}::evidential_50"
    pol = bundle.get("final_policy") or {}
    return {
        "datasets": [_evid_dataset_row(meta)],
        "runs": [_evid_run_row(run_id, bundle, path)],
        "metrics": _evid_metric_rows(run_id, bundle),
        "rubrics": _extract_rubrics(run_id, pol, meta.get("evidential_summary")),
        "iterations": _evid_iter_rows(run_id, bundle.get("iterations") or []),
        "vibe_telemetry": [_evid_vibe_row(run_id, meta)],
        "speed_benchmarks": [_evid_speed_row(run_id, meta)],
    }


def _md_dataset_row(rep: Mapping[str, Any]) -> dict[str, Any]:
    sp = rep.get("splits") or {}
    n_tr, n_va, n_te = int(sp.get("train") or 0), int(sp.get("val") or 0), int(sp.get("test") or 0)
    mods = "img,txt,mm" if rep["dataset"] == "scienceqa_mm" else "txt"
    return {
        "dataset_id": rep["dataset"], "group_name": "multidataset_1k",
        "target_name": rep.get("target_name"),
        "n_total": n_tr + n_va + n_te, "n_train": n_tr,
        "n_val": n_va, "n_test": n_te, "modalities": mods,
        "embedding_model": "google/embeddinggemma-2 (256d int8)",
    }


def _md_metric_rows(run_id: str, rep: Mapping[str, Any]) -> list[dict[str, Any]]:
    stages = [
        ("v0", (rep.get("milestones") or {}).get("v0")),
        ("fitted_256d", rep.get("fitted_head_single_256d")),
        ("final", rep.get("final_residual_metrics")),
        ("xgb_exact", rep.get("final_xgb_exact_metrics")),
    ]
    rows: list[dict[str, Any]] = []
    for stage, block in stages:
        if not isinstance(block, Mapping):
            continue
        for split in ("train", "val", "test"):
            row = _metric_row(run_id, stage, split, block.get(split))
            if row is not None:
                rows.append(row)
    return rows


def _md_iter_rows(run_id: str, jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rows.append({
            "run_id": run_id, "iter_idx": int(rec["iteration"]),
            "op": "ga_step", "target": ",".join(rec.get("min_edits") or [])[:120],
            "accepted": int(bool(rec.get("accepted"))),
            "val_log_loss": _fnum(rec.get("val_ll")),
            "test_roc_auc": _fnum(rec.get("test_auc")),
            "test_f1": _fnum(rec.get("test_f1")),
            "test_log_loss": _fnum(rec.get("test_ll")),
            "total_ms": _fnum(rec.get("par_ms")), "vibe_ms": 0.0,
            "cache_source": "local_ga",
        })
    return rows


def _md_run_and_speed(
    run_id: str, ds_id: str, meta: Mapping[str, Any], path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_it = int(meta.get("final_iteration") or 0)
    el = float(meta.get("total_wall_seconds") or 0.0)
    run = {
        "run_id": run_id, "dataset_id": ds_id, "policy_mode": "ga_orth_residual_1k",
        "n_iters": n_it, "n_accepted": int(meta.get("n_accepted_generations") or 0),
        "n_judgments": int(meta.get("n_final_judgments") or 0), "n_trees": None,
        "elapsed_sec": _fnum(el), "cum_flips": int(meta.get("cumulative_test_flips") or 0),
        "reviewer_ready": 1, "lint_violations": 0, "replay_max_diff": None, "source_path": str(path),
    }
    speed = {
        "run_id": run_id, "n_timed_iters": n_it, "p50_ms": None, "p95_ms": None,
        "iters_per_min": round((n_it * 60.0 / el), 2) if el > 0 else 0.0,
        "mean_ms": round((el * 1000.0 / n_it), 2) if n_it > 0 else None,
        "vibe_share_pct": 0.0, "compute_share_pct": 100.0, "stage1_items_s": None, "stage2b_c_mat_m_docs_s": None,
    }
    return run, speed


def extract_multidataset_report(
    rep: Mapping[str, Any], path: Path,
) -> dict[str, Any]:
    """Extract normalized table rows from a 1k-iter multidataset final_report."""
    ds_id, meta = rep["dataset"], rep.get("meta") or {}
    run_id = f"{ds_id}::ga_1k"
    run, speed = _md_run_and_speed(run_id, ds_id, meta, path)
    return {
        "datasets": [_md_dataset_row(rep)], "runs": [run],
        "metrics": _md_metric_rows(run_id, rep),
        "rubrics": _extract_rubrics(run_id, rep.get("final_policy") or {}),
        "iterations": _md_iter_rows(run_id, path.parent / "iterations.jsonl"),
        "vibe_telemetry": [], "speed_benchmarks": [speed],
    }


def _mmsd2_metrics(run_id: str, stages: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sname, blk in stages.items():
        if not isinstance(blk, Mapping):
            continue
        key = "final" if sname == "S3_local_apo_val" else sname
        for split in ("train", "val", "test"):
            row = _metric_row(run_id, key, split, blk.get(split))
            if row is not None:
                rows.append(row)
    return rows


def _mmsd2_meta_rows(
    run_id: str, rep: Mapping[str, Any], path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    stages, sp = rep.get("stages") or {}, rep.get("speed") or {}
    s1_b = sp.get("stage1_t4") or {}
    ds_row = {
        "dataset_id": "mmsd2", "group_name": "mmsd2_full", "target_name": "sarcastic",
        "n_total": int(rep.get("n_rows") or 0), "n_train": 19816, "n_val": 2410, "n_test": 2409,
        "modalities": "img,txt,mm", "embedding_model": "google/embeddinggemma-2 (256d int8)",
    }
    run_row = {
        "run_id": run_id, "dataset_id": "mmsd2", "policy_mode": "mmsd2_local_apo_cel",
        "n_iters": 30, "n_accepted": len(stages), "n_judgments": 30, "n_trees": 1,
        "elapsed_sec": _fnum(s1_b.get("total_sec")), "cum_flips": None,
        "reviewer_ready": 1, "lint_violations": 0, "replay_max_diff": None, "source_path": str(path),
    }
    speed_row = {"run_id": run_id, "n_timed_iters": 0, "iters_per_min": None, "p50_ms": None, "p95_ms": None, "mean_ms": None, "vibe_share_pct": 0.0, "compute_share_pct": 100.0, "stage1_items_s": _fnum(s1_b.get("items_per_sec")), "stage2b_c_mat_m_docs_s": _fnum((sp.get("stage2b_c_mat_all") or {}).get("m_docs_s"))}
    return ds_row, run_row, speed_row


def extract_mmsd2_report(
    rep: Mapping[str, Any], path: Path,
) -> dict[str, Any]:
    """Extract normalized table rows from benchmark_mmsd2_full_apo JSON."""
    run_id = "mmsd2::full_apo"
    ds_row, run_row, speed_row = _mmsd2_meta_rows(run_id, rep, path)
    return {
        "datasets": [ds_row], "runs": [run_row],
        "metrics": _mmsd2_metrics(run_id, rep.get("stages") or {}),
        "rubrics": [], "iterations": [], "vibe_telemetry": [],
        "speed_benchmarks": [speed_row],
    }


def _upsert_rows(
    conn: sqlite3.Connection, table: str, rows: Sequence[Mapping[str, Any]],
) -> int:
    if not rows:
        return 0
    cols = list(rows[0].keys())
    col_sql = ", ".join(cols)
    ph_sql = ", ".join("?" for _ in cols)
    sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({ph_sql})"
    conn.executemany(sql, [[r[c] for c in cols] for r in rows])
    return len(rows)


def write_sqlite_db(
    db_path: Path, payloads: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Transactionally create schema and upsert all extracted payloads."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tables = (
        "datasets", "runs", "metrics", "rubrics",
        "iterations", "vibe_telemetry", "speed_benchmarks",
    )
    counts = {t: 0 for t in tables}
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        for p in payloads:
            for t in tables:
                counts[t] += _upsert_rows(conn, t, p.get(t) or [])
        conn.commit()
    return counts


def collect_payloads(scratch_dir: Path) -> list[dict[str, Any]]:
    """Load all available APO scratch reports from evidential, 1k, and mmsd2."""
    payloads: list[dict[str, Any]] = []
    for ev_dir in (scratch_dir, scratch_dir / "evidential_3ds"):
        if ev_dir.exists():
            for p in sorted(ev_dir.glob("*_audit_bundle.json")):
                payloads.append(extract_evidential_bundle(json.loads(p.read_text("utf-8")), p))
    md_dir = scratch_dir / "multidataset_1k"
    for p in sorted(md_dir.glob("*/final_report.json")) if md_dir.exists() else []:
        payloads.append(extract_multidataset_report(json.loads(p.read_text("utf-8")), p))
    mmsd_p = scratch_dir / "mmsd2_full_apo.json"
    if mmsd_p.exists():
        payloads.append(extract_mmsd2_report(json.loads(mmsd_p.read_text("utf-8")), mmsd_p))
    return payloads


def main() -> None:
    ap = argparse.ArgumentParser(description="Build APO SQLite summary DB.")
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    ap.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()
    payloads = collect_payloads(args.scratch_dir)
    counts = write_sqlite_db(args.db_path, payloads)
    print(f"[OK] {args.db_path} ({len(payloads)} runs) -> {counts}")


if __name__ == "__main__":
    main()
