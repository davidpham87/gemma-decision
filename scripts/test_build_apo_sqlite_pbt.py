"""Hypothesis PBT for scripts/build_apo_sqlite.py extraction & upsert."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile

from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_apo_sqlite import (
    _metric_row,
    extract_evidential_bundle,
    extract_multidataset_report,
    write_sqlite_db,
)


def _fake_evid_bundle(ds_id: str, auc: float, ll: float) -> dict:
    meta = {
        "dataset_id": ds_id, "target_name": "tgt", "n_total": 100,
        "n_train": 60, "n_val": 20, "n_test": 20, "modalities": ["img", "txt"],
        "embedding_model": "eg2", "policy_mode": "evidential_pru_in_domain",
        "n_iters": 5, "n_accepted_iters": 2, "elapsed_sec": 3.5,
        "reviewer_ready": True, "lint_violations": 0, "replay_max_diff": 0.0,
        "evidential_summary": {"r1": {"mean_r": 0.8, "mean_u": 0.2, "frac_low_rel": 0.1}},
        "vibe_cache_summary": {"n_reviews": 1, "live_vibe_calls": 1, "provider_cache_hit_pct": 50.0},
        "speed_benchmark": {"n_timed_iters": 5, "iters_per_min": 60.0, "phases": {"total_ms": {"p50_ms": 100.0}}},
    }
    it0 = {
        "iteration": 0, "op": "init", "target": "p0", "accepted": True,
        "metrics": {"val": {"log_loss": ll, "roc_auc": auc}, "test": {"log_loss": ll, "roc_auc": auc, "f1": 0.5}},
        "iter_timing_ms": {"total_ms": 100.0, "vibe_ms": 0.0},
    }
    return {
        "meta": meta, "residual_trees": [], "modes_test": {}, "iterations": [it0],
        "final_policy": {"judgments": {"r1": {"kind": "rubric", "modality": "mm", "aggregator": "rel_mean"}}},
    }


def _fake_md_report(ds_id: str, auc: float, ll: float) -> dict:
    m = {"roc_auc": auc, "pr_auc": 0.7, "f1": 0.6, "precision": 0.6, "recall": 0.6, "tnr": 0.8, "log_loss": ll}
    return {
        "dataset": ds_id, "target_name": "bin",
        "splits": {"train": 70, "val": 15, "test": 15},
        "meta": {"final_iteration": 10, "n_accepted_generations": 3, "n_final_judgments": 2, "total_wall_seconds": 5.0, "cumulative_test_flips": 4},
        "milestones": {"v0": {"test": m}},
        "fitted_head_single_256d": {"test": m},
        "final_residual_metrics": {"test": m},
        "final_xgb_exact_metrics": {"test": m},
        "final_policy": {"judgments": {"j1": {"kind": "positive_description", "modality": "txt", "chunk_agg": {"op": "max"}}}},
    }


@settings(max_examples=25, deadline=None)
@given(
    auc=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ll=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_metric_row_preserves_bounds(auc: float, ll: float) -> None:
    row = _metric_row("r", "final", "test", {"roc_auc": auc, "log_loss": ll})
    assert row is not None
    assert row["roc_auc"] == auc
    assert row["log_loss"] == ll


@settings(max_examples=15, deadline=None)
@given(
    auc=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ll=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_sqlite_upsert_idempotent(auc: float, ll: float) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "t.sqlite"
        p1 = extract_evidential_bundle(_fake_evid_bundle("ds_ev", auc, ll), Path("ev.json"))
        p2 = extract_multidataset_report(_fake_md_report("ds_md", auc, ll), Path(tmp) / "final_report.json")
        write_sqlite_db(db, [p1, p2])
        write_sqlite_db(db, [p1, p2])
        with sqlite3.connect(db) as conn:
            n_ds = conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            n_rub = conn.execute("SELECT COUNT(*) FROM rubrics").fetchone()[0]
        assert (n_ds, n_runs, n_rub) == (2, 2, 2)
