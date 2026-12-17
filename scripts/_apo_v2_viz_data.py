#!/usr/bin/env python3
"""Pure data loaders for APO v2 + Wave 4 visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

TASK_ORDER = [
    ("jigsaw", "Jigsaw Toxic", "159.6k | Binary", "Jigsaw"),
    ("goemotions_anger", "GoEmo Anger", "54.3k | Binary", "GoEmo-Ang"),
    ("mmsd2", "MMSD2 Sarcasm", "24.6k | Binary", "MMSD2"),
    ("goemotions_neg7", "GoEmo Neg7", "54.3k | Binary", "GoEmo-Neg7"),
    ("sst2", "SST-2 Sent.", "68.2k | Binary", "SST-2"),
    ("ag_news_4way", "AG News 4-Way", "127.6k | 4-Class", "AG News"),
    ("scienceqa_mm_3way", "ScienceQA 3-Way", "10.3k | 3-Class MM", "ScienceQA"),
    ("banking77_binary", "Banking77 Top10", "13.1k | Binary", "Banking77"),
]

BINARY_TASKS = [
    ("jigsaw", "Jigsaw"),
    ("goemotions_anger", "GoEmo Anger"),
    ("mmsd2", "MMSD2"),
    ("goemotions_neg7", "GoEmo Neg7"),
    ("sst2", "SST-2"),
    ("banking77_binary", "Banking77"),
]


def load_json(rel_path: str) -> dict[str, Any]:
    """Load a JSON file relative to repo root."""
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def _extract_traj(rounds: list[dict], ft: dict, task: str) -> list[float]:
    """Build R0..R10 val F1 trajectory for one task."""
    k0 = "r0_tree" if "r0_tree" in ft else "r0_ovr"
    cur = float(ft[k0]["val"]["f1"])
    vals = [cur]
    for rnd in rounds:
        acc = rnd["track_a_accepted"].get(task, [])
        if acc:
            cur = float(acc[-1]["val_f1"])
        vals.append(cur)
    return vals


def load_trajectories() -> list[dict[str, Any]]:
    """Load R0..R10 val F1 and locked test F1 for all 8 tasks."""
    b1 = load_json("results/benchmark_apo_v2_10rounds.json")
    b2 = load_json("results/benchmark_apo_v2_all5_10rounds.json")
    merged = {**b1["final_test"], **b2["final_test"]}
    return [
        _traj_item(key, label, meta, merged[key],
                   b1["rounds"] if key in b1["final_test"] else b2["rounds"])
        for key, label, meta, _ in TASK_ORDER
    ]


def _traj_item(
    key: str, label: str, meta: str, ft: dict, rounds: list[dict],
) -> dict[str, Any]:
    """Build one trajectory item dict."""
    k0 = "r0_tree" if "r0_tree" in ft else "r0_ovr"
    k10 = "r10_tree" if "r10_tree" in ft else "r10_ovr"
    return {
        "key": key, "label": label, "meta": meta,
        "traj": _extract_traj(rounds, ft, key),
        "r0_test": float(ft[k0]["test"]["f1"]),
        "r10_test": float(ft[k10]["test"]["f1"]),
    }


def load_trackb_cosines() -> list[dict[str, Any]]:
    """Load R1..R10 cos_fit trajectories for all 17 Track B heads."""
    b1 = load_json("results/benchmark_apo_v2_10rounds.json")
    b2 = load_json("results/benchmark_apo_v2_all5_10rounds.json")
    out = []
    for batch in (b1, b2):
        for h in batch["rounds"][0]["track_b"]:
            vals = [float(r["track_b"][h]["cos_fit"]) for r in batch["rounds"]]
            out.append({"head": h, "vals": vals})
    return out


def load_wave4_rows() -> list[dict[str, Any]]:
    """Load Wave 4 test F1 and 4C C99 speed for all 8 tasks."""
    w4 = load_json("results/benchmark_wave4_atomic_fact_tree.json")
    return [_wave4_row(w4[key], short) for key, _, _, short in TASK_ORDER]


def _wave4_row(d: dict[str, Any], short: str) -> dict[str, Any]:
    """Build one Wave 4 comparison row."""
    ref = d["r10_monolithic_ref"]
    k0 = "r0_tree" if "r0_tree" in ref else "r0_ovr"
    k10 = "r10_tree" if "r10_tree" in ref else "r10_ovr"
    m4a = d.get("model_4a_logreg") or d.get("model_4a_ridge")
    c_sp = d["speed"]["4c_linleaf"]["stage2b_c_mat_all"]["m_docs_s"]
    return {
        "label": short, "r0": float(ref[k0]["test"]["f1"]),
        "r10": float(ref[k10]["test"]["f1"]),
        "m4a": float(m4a["metrics"]["test"]["f1"]),
        "m4b": float(d["model_4b_xgb1"]["metrics"]["test"]["f1"]),
        "m4c": float(d["model_4c_linleaf"]["metrics"]["test"]["f1"]),
        "c99_m": float(c_sp),
    }


def load_binary_pr_tnr() -> list[dict[str, Any]]:
    """Load R0 vs R10 test precision and neg_recall for 6 binary tasks."""
    w4 = load_json("results/benchmark_wave4_atomic_fact_tree.json")
    rows = []
    for key, label in BINARY_TASKS:
        ref = w4[key]["r10_monolithic_ref"]
        r0, r10 = ref["r0_tree"]["test"], ref["r10_tree"]["test"]
        rows.append({
            "label": label,
            "p0": float(r0["precision"]), "p10": float(r10["precision"]),
            "t0": float(r0["neg_recall"]), "t10": float(r10["neg_recall"]),
        })
    return rows
