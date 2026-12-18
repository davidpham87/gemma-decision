"""Hypothesis PBT & contract tests for the 200-iteration hybrid GA evolution (`v50 -> v200`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.policy import validate_policy
from scripts.apo_ga_200iter import (
    ETA_END,
    ETA_START,
    TREE_DEPTHS,
    TREE_LEAVES,
    eta_for_iteration,
    genome_feature_keys,
    propose_decay_population,
    tune_smooth_f1_threshold,
)

EXPECTED_SNAPSHOTS = [50, 75, 100, 125, 150, 175, 200]
QUAD_KEYS = {"pos_high_conf", "pos_low_conf", "neg_high_conf", "neg_low_conf"}


@settings(max_examples=40, deadline=None)
@given(
    it1=st.integers(min_value=51, max_value=200),
    it2=st.integers(min_value=51, max_value=200),
)
def test_pbt_eta_decay_monotonic_and_bounded(it1: int, it2: int) -> None:
    e1, e2 = eta_for_iteration(it1), eta_for_iteration(it2)
    assert ETA_END <= e1 <= ETA_START
    assert ETA_END <= e2 <= ETA_START
    if it1 <= it2:
        assert e2 <= e1 + 1e-9
    assert math.isclose(eta_for_iteration(51), ETA_START, rel_tol=1e-4)
    assert math.isclose(eta_for_iteration(200), ETA_END, rel_tol=1e-4)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000), n=st.integers(min_value=20, max_value=200))
def test_pbt_smooth_f1_threshold_bounded(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n, dtype=np.int64)
    p = rng.uniform(0.01, 0.99, size=n).astype(np.float32)
    tau = tune_smooth_f1_threshold(y, p)
    assert math.isfinite(tau)
    assert 0.10 <= tau <= 0.58


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000), eta_base=st.floats(min_value=0.06, max_value=0.25))
def test_pbt_decay_population_invariants(seed: int, eta_base: float) -> None:
    rng = np.random.default_rng(seed)
    cids = [f"add:node_{i}" for i in range(14)]
    pop = propose_decay_population([], cids, 8, eta_base, rng)
    assert len(pop) == 8
    for g in pop:
        assert len(g["edits"]) >= 1
        assert len(g["edits"]) == len(set(g["edits"]))
        assert set(g["edits"]).issubset(set(cids))
        assert g["max_depth"] in TREE_DEPTHS
        assert g["min_leaf"] in TREE_LEAVES
        assert ETA_END <= g["eta"] <= ETA_START


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_pbt_genome_feature_keys_preserves_invariants(seed: int) -> None:
    rng = np.random.default_rng(seed)
    base_feats = ["f0", "f1", "f2", "f3", "f4"]
    base_cmap = {f: f for f in base_feats}
    uch = frozenset({"f0", "f1"})
    cat = {
        "add:f5": {"kind": "add_node", "target": "f5"},
        "temp:f2:0.03": {"kind": "tune_temp", "target": "f2", "col_key": "f2__t0.03"},
        "drop:f0": {"kind": "drop_node", "target": "f0"},
        "drop:f4": {"kind": "drop_node", "target": "f4"},
    }
    chosen = tuple(str(x) for x in rng.choice(sorted(cat.keys()), size=3, replace=False))
    feats, cmap = genome_feature_keys(base_feats, base_cmap, uch, {"edits": chosen}, cat)
    assert "f0" in feats and "f1" in feats
    assert len(feats) >= 4
    assert len(feats) == len(set(feats))
    assert set(feats) == set(cmap.keys())


def _load_v200_bundle() -> dict:
    path = _ROOT / "results/goemotions_200iter_evolution.json"
    assert path.exists(), f"Missing exported v200 bundle: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_v200_policy_and_mirror_contract() -> None:
    pol_path = _ROOT / "policies/goemotions_anger_200iter.json"
    res_path = _ROOT / "results/goemotions_200iter_evolution.json"
    web_path = _ROOT / "webapp/public/data/goemotions_200iter_evolution.json"
    assert pol_path.exists() and res_path.exists() and web_path.exists()
    pol = json.loads(pol_path.read_text(encoding="utf-8"))
    assert pol["version"] == 200
    assert validate_policy(pol)["ok"]
    assert res_path.read_text(encoding="utf-8") == web_path.read_text(encoding="utf-8")


def test_v200_meta_generations_and_milestones_contract() -> None:
    b = _load_v200_bundle()
    meta = b["meta"]
    assert meta["start_version"] == 50
    assert meta["final_version"] == 200
    assert meta["n_generations"] == 150
    assert meta["total_genomes_evaluated"] >= 1000
    assert meta["snapshot_iterations"] == EXPECTED_SNAPSHOTS
    assert validate_policy(b["final_policy"])["ok"]
    assert len(b["generations"]) == 150
    assert b["generations"][0]["version"] == 51
    assert b["generations"][-1]["version"] == 200
    for it in EXPECTED_SNAPSHOTS:
        m_te = b["milestone_metrics"][f"v{it}"]["metrics"]["test"]
        assert 0.5 < m_te["roc_auc"] < 1.0
        assert 0.0 < m_te["log_loss"] < 1.0


def test_v200_cluster_snapshots_contract() -> None:
    b = _load_v200_bundle()
    snaps = b["error_cluster_snapshots"]
    assert len(snaps) == 7
    assert [s["iteration"] for s in snaps] == EXPECTED_SNAPSHOTS
    for snap in snaps:
        for split in ("train", "test"):
            assert split in snap
            for key in ("fp_clusters", "fn_clusters"):
                for cl in snap[split][key]:
                    assert "_centroid" not in cl
                    assert cl["size"] >= 1


def test_v200_loo_and_2x2_node_diagnostics_contract() -> None:
    b = _load_v200_bundle()
    loo25, loof = b["loo_audit_at_25_flips"], b["loo_audit_final"]
    assert loo25["cumulative_flips_at_trigger"] >= 25
    assert len(loo25["nodes"]) >= 10
    assert len(loof["nodes"]) == len(b["final_policy"]["decisions"]["features"])
    for node_row in loof["nodes"]:
        assert "delta_test_log_loss" in node_row
        assert "rescued_by_node" in node_row and "hurt_by_node" in node_row
        assert isinstance(node_row["counterfactual_examples"], list)
    diags = b["node_diagnostics"]
    assert len(diags) == len(b["final_policy"]["decisions"]["features"])
    for nd in diags:
        assert set(nd["quadrants"].keys()) == QUAD_KEYS
        assert sum(q["count"] for q in nd["quadrants"].values()) == 5427
