"""Property-based and contract tests for 6-dataset webapp export pipeline."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from scripts.apo_multidataset_1k import ALL_DATASETS
from scripts.export_multidataset_webapp import (
    build_calibration_bins,
    build_threshold_sweep,
    compute_quadrants,
    confusion_stats,
    fit_linear_explainer,
    fit_train_pca_2d,
    select_curated_indices,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "webapp/public/data/datasets"
SUMMARY_PATH = ROOT / "results/multidataset_1k/summary.json"
V3000_PATH = ROOT / "results/goemotions_3000iter_evolution.json"
SQA_REPORT = ROOT / "results/multidataset_1k/scienceqa_mm/final_report.json"
EXPORTER_PATH = ROOT / "scripts/export_multidataset_webapp.py"
VALID_SLICES = frozenset({"disagreement", "hard_fp", "hard_fn", "tp", "tn"})


def _is_finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_is_finite_tree(x) for x in obj)
    if isinstance(obj, dict):
        return all(_is_finite_tree(v) for v in obj.values())
    return False


@given(
    st.lists(st.integers(0, 1), min_size=4, max_size=80),
    st.lists(st.integers(0, 1), min_size=4, max_size=80),
)
@settings(max_examples=40, deadline=None)
def test_pbt_confusion_stats_invariants(y_list: list[int], p_list: list[int]) -> None:
    """Confusion counts partition N and all derived rates stay in [0, 1]."""
    n = min(len(y_list), len(p_list))
    yt, yp = np.asarray(y_list[:n], np.int64), np.asarray(p_list[:n], np.int64)
    st_m = confusion_stats(yt, yp, n=6)
    assert st_m["tp"] + st_m["fp"] + st_m["fn"] + st_m["tn"] == n
    for k in ("precision", "recall", "f1", "tnr", "accuracy"):
        assert 0.0 <= st_m[k] <= 1.0
    assert abs(st_m["accuracy"] - (st_m["tp"] + st_m["tn"]) / n) <= 1e-5


@given(
    st.lists(st.integers(0, 1), min_size=10, max_size=80),
    st.lists(st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=80),
)
@settings(max_examples=35, deadline=None)
def test_pbt_threshold_sweep_monotonicity(y_list: list[int], p_list: list[float]) -> None:
    """41-point sweep partitions N at every tau with non-increasing pred_pos & recall."""
    n = min(len(y_list), len(p_list))
    yt, pt = np.asarray(y_list[:n], np.int64), np.asarray(p_list[:n], np.float64)
    sweep = build_threshold_sweep(yt, pt)
    assert len(sweep) == 41
    assert sweep[0]["tau"] == pytest.approx(0.02, abs=1e-4)
    assert sweep[-1]["tau"] == pytest.approx(0.98, abs=1e-4)
    pred_pos = [r["tp"] + r["fp"] for r in sweep]
    recalls = [r["recall"] for r in sweep]
    assert all(r["tp"] + r["fp"] + r["fn"] + r["tn"] == n for r in sweep)
    assert all(pred_pos[i] >= pred_pos[i + 1] for i in range(40))
    assert all(recalls[i] >= recalls[i + 1] - 1e-4 for i in range(40))


@given(
    st.lists(st.integers(0, 1), min_size=10, max_size=80),
    st.lists(st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=80),
)
@settings(max_examples=35, deadline=None)
def test_pbt_calibration_bins_partition(y_list: list[int], p_list: list[float]) -> None:
    """Calibration bins partition N with finite mean_pred and frac_pos in [0, 1]."""
    n = min(len(y_list), len(p_list))
    bins = build_calibration_bins(np.asarray(y_list[:n]), np.asarray(p_list[:n]))
    assert len(bins) == 10
    assert sum(b["count"] for b in bins) == n
    for b in bins:
        assert 0.0 <= b["mean_pred"] <= 1.0
        assert 0.0 <= b["frac_pos"] <= 1.0


@given(st.integers(1, 200))
@settings(max_examples=25, deadline=None)
def test_pbt_quadrants_and_pca_zero_leakage(seed: int) -> None:
    """Quadrants partition test N; train-only PCA is invariant to other test rows."""
    rng = np.random.default_rng(seed)
    X_tr = rng.normal(size=(40, 8)).astype(np.float32)
    X_te = rng.normal(size=(25, 8)).astype(np.float32)
    c1 = fit_train_pca_2d(X_tr, X_te)
    X_te_mod = X_te.copy()
    X_te_mod[-1] += 100.0
    c2 = fit_train_pca_2d(X_tr, X_te_mod)
    assert c1.shape == (25, 2)
    assert np.all((c1 >= -1.0) & (c1 <= 1.0))
    assert np.allclose(c1[:-1], c2[:-1], atol=1e-6)
    s_tr, s_te = rng.random(40).astype(np.float32), rng.random(25).astype(np.float32)
    y_te = rng.integers(0, 2, size=25)
    q = compute_quadrants(s_tr, s_te, y_te)
    assert sum(q[k]["count"] for k in ("high_pos", "low_pos", "low_neg", "high_neg")) == 25


@given(st.integers(1, 100))
@settings(max_examples=20, deadline=None)
def test_pbt_curation_and_linear_explainer(seed: int) -> None:
    """Curated indices are unique/valid and linear explainer yields finite sigmoid."""
    rng = np.random.default_rng(seed)
    y_te = np.concatenate([np.zeros(140, np.int64), np.ones(110, np.int64)])
    p_b, p_a, p_f = rng.random(250), rng.random(250), rng.random(250)
    picked = select_curated_indices(y_te, p_b, p_a, p_f, tau=0.5, n_total=200)
    assert len(picked) == 200
    assert len({i for i, _ in picked}) == 200
    assert all(0 <= i < 250 and sl in VALID_SLICES for i, sl in picked)
    F_tr = rng.random((60, 5)).astype(np.float32)
    y_tr = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    ex = fit_linear_explainer(F_tr, y_tr, [f"f{i}" for i in range(5)])
    assert len(ex["weights"]) == len(ex["means"]) == len(ex["stds"]) == 5
    assert all(s > 0.0 for s in ex["stds"])
    z = ex["intercept"] + sum(w * (0.5 - m) / s for w, m, s in zip(ex["weights"], ex["means"], ex["stds"]))
    assert 0.0 <= 1.0 / (1.0 + math.exp(-z)) <= 1.0


def test_manifest_contract_and_file_sizes() -> None:
    """Manifest contains all 6 datasets and every bundle is <= 450 KB."""
    manifest = json.loads((DATA_DIR / "catalog.json").read_text("utf-8"))
    assert _is_finite_tree(manifest)
    assert "generated_at" in manifest and manifest["generated_at"].endswith("Z")
    ds_rows = manifest["datasets"]
    assert [r["id"] for r in ds_rows] == list(ALL_DATASETS)
    for row in ds_rows:
        for k in ("id", "name", "target_name", "modality", "data_url", "splits",
                  "best_model_id", "best_model_label", "n_judgments", "n_eval_samples", "models"):
            assert k in row
        assert row["n_eval_samples"] == 200
        assert row["best_model_id"] in row["models"]
        p = DATA_DIR / f"{row['id']}.json"
        assert p.exists() and p.stat().st_size <= 450 * 1024, f"{p} too large"


@pytest.mark.parametrize("ds", ALL_DATASETS)
def test_locked_test_summary_parity(ds: str) -> None:
    """Exported locked-test ROC-AUC and Log-Loss match summary.json within 1e-4."""
    summary = json.loads(SUMMARY_PATH.read_text("utf-8"))["datasets"][ds]
    doc = json.loads((DATA_DIR / f"{ds}.json").read_text("utf-8"))
    pairs = (
        ("residual_apo_1k", "residual_test"),
        ("xgb_exact_1k", "xgb_exact_test"),
        ("fitted_head_256d", "fitted_256d_test"),
    )
    for mid, skey in pairs:
        got = doc["models"][mid]["metrics"]
        ref = summary[skey]
        assert abs(got["roc_auc"] - ref["roc_auc"]) <= 1e-4, f"{ds}:{mid} AUC"
        assert abs(got["log_loss"] - ref["log_loss"]) <= 1e-4, f"{ds}:{mid} LL"


def test_champion_extras_scienceqa_and_goemotions() -> None:
    """ScienceQA includes 768d MM head; GoEmotions includes v3000 model + milestones."""
    sqa = json.loads((DATA_DIR / "scienceqa_mm.json").read_text("utf-8"))
    sqa_ref = json.loads(SQA_REPORT.read_text("utf-8"))["fitted_head_multimodal_768d"]["test"]
    m768 = sqa["models"]["fitted_head_768d_mm"]["metrics"]
    assert abs(m768["roc_auc"] - sqa_ref["roc_auc"]) <= 1e-4
    assert abs(m768["log_loss"] - sqa_ref["log_loss"]) <= 1e-4
    geo = json.loads((DATA_DIR / "goemotions.json").read_text("utf-8"))
    assert "xgb_v3000" in geo["models"]
    ms_iters = [m["iter"] for m in geo["milestones"]]
    assert ms_iters == [0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000]
    v3_ref = json.loads(V3000_PATH.read_text("utf-8"))["final_v3000_residual_metrics"]["test"]
    v3_ms = geo["milestones"][-1]
    assert abs(v3_ms["res_roc_auc"] - v3_ref["roc_auc"]) <= 1e-4
    assert abs(v3_ms["res_log_loss"] - v3_ref["log_loss"]) <= 1e-4


def _assert_model_contract(model: dict[str, Any], n_test: int) -> None:
    assert len(model["threshold_sweep"]) == 41
    assert all(r["tp"] + r["fp"] + r["fn"] + r["tn"] == n_test for r in model["threshold_sweep"])
    assert set(model["presets"].keys()) == {"max_f1", "high_precision", "high_recall", "default"}
    assert len(model["roc_curve"]) >= 2 and len(model["pr_curve"]) >= 2
    assert len(model["calibration"]) == 10
    assert sum(b["count"] for b in model["calibration"]) == n_test


@pytest.mark.parametrize("ds", ALL_DATASETS)
def test_dataset_bundle_deep_contract(ds: str) -> None:
    """Every exported dataset bundle satisfies webapp schema and finite invariants."""
    doc = json.loads((DATA_DIR / f"{ds}.json").read_text("utf-8"))
    assert _is_finite_tree(doc)
    meta = doc["meta"]
    n_test = int(meta["splits"]["test"])
    assert meta["best_model_id"] in doc["models"]
    assert list(doc["models"].keys()) == meta["model_order"]
    for m in doc["models"].values():
        _assert_model_contract(m, n_test)
    fids = doc["linear_explainer"]["feature_ids"]
    assert [j["id"] for j in doc["judgments"]] == fids
    assert len(doc["eval_samples"]) == 200
    assert len({s["test_idx"] for s in doc["eval_samples"]}) == 200
    for s in doc["eval_samples"]:
        assert -1.0 <= s["x2d"] <= 1.0 and -1.0 <= s["y2d"] <= 1.0
        assert len(s["scores"]) == len(fids)
        assert set(s["probs"].keys()) == set(meta["model_order"])
        assert s["slice"] in VALID_SLICES


def test_goemotions_real_audit_texts_attached() -> None:
    """GoEmotions eval_samples attach real Reddit text snippets from goemotions_audit.json."""
    geo = json.loads((DATA_DIR / "goemotions.json").read_text("utf-8"))
    real = [s for s in geo["eval_samples"] if not s["text"].startswith("[GoEmotions test #")]
    assert len(real) >= 50, f"Expected >=50 real GoEmotions snippets, got {len(real)}"


def test_exporter_ast_code_limits() -> None:
    """Exporter script strictly complies with <=500L file and <=20L/fn limits."""
    src = EXPORTER_PATH.read_text("utf-8")
    assert len(src.splitlines()) <= 500
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            length = (node.end_lineno or node.lineno) - node.lineno + 1
            assert length <= 20, f"{node.name} is {length} lines (max 20)"
