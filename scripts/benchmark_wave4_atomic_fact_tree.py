"""Wave 4 benchmark: pure atomic-fact linear & 100%-coverage 1-tree CEL."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import (
    banking77_top10_binary, bench_cel_speed, bench_ovr_cel_speed, bench_stage2a,
    carve_train_val, carve_train_val_test, goemotions_targets,
    load_dataset_bundle, verify_split_disjointness,
)
from scripts._apo_v2_engine import multichoice_spec, score_specs_matrix
from scripts._mmsd2_tree_cel import build_prompt_lookup, compile_specs_to_schema
from scripts._wave4_atomic_cel import (
    filter_pure_atomic_facts, fit_linear_combination_cel,
    fit_linear_leaf_tree_cel, fit_ovr_wave4_cel, fit_single_xgb_tree_cel,
    select_active_atomic_facts,
)

DATA_ROOT = ROOT / "data" / "full_256d_int8"
MMSD2_ROOT = ROOT / "data" / "mmsd2_full_256d_int8"
OUT_JSON = ROOT / "results" / "benchmark_wave4_atomic_fact_tree.json"
B1_JSON = ROOT / "results" / "benchmark_apo_v2_10rounds.json"
B2_JSON = ROOT / "results" / "benchmark_apo_v2_all5_10rounds.json"
B2_TASKS = (
    "mmsd2", "goemotions_neg7", "sst2",
    "ag_news_4way", "scienceqa_mm_3way", "banking77_binary",
)


def _load_lookup(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        return build_prompt_lookup(z["keys"], z["embs_f32"])


def _load_txt_task(task: str) -> dict[str, Any]:
    if task == "jigsaw":
        b = load_dataset_bundle("jigsaw", DATA_ROOT)
        y = b["labels"]
        sp = carve_train_val_test(y, 0.10, 0.10, 42)
        return {"emb": b["txt"], "y": y, "sp": sp, "meta": b["meta"], "nc": 2}
    if task in ("goemotions_anger", "goemotions_neg7"):
        b = load_dataset_bundle("goemotions", DATA_ROOT)
        neg7, anger = goemotions_targets(b["labels_28"])
        y = anger if task == "goemotions_anger" else neg7
        bt, bs = b["txt"], b["splits"]
        return {"emb": bt, "y": y, "sp": bs, "meta": b["meta"], "nc": 2}
    b = load_dataset_bundle("sst2" if task == "sst2" else "ag_news", DATA_ROOT)
    rm = 1 if task == "sst2" else None
    sp = carve_train_val(b["splits"], b["labels"], 0.10, 42, rm)
    nc = 2 if task == "sst2" else 4
    return {
        "emb": b["txt"], "y": b["labels"], "sp": sp, "meta": b["meta"],
        "nc": nc,
    }


def _load_task_data(task: str) -> dict[str, Any]:
    if task == "mmsd2":
        b = load_dataset_bundle("", MMSD2_ROOT)
        return {
            "emb": b["mm"], "y": b["labels"], "sp": b["splits"],
            "meta": b["meta"], "nc": 2,
        }
    if task == "scienceqa_mm_3way":
        b = load_dataset_bundle("scienceqa_mm", DATA_ROOT)
        return {
            "emb": b["mm"], "y": b["labels"], "sp": b["splits"],
            "meta": b["meta"], "nc": 3,
        }
    if task == "banking77_binary":
        b = load_dataset_bundle("banking77", DATA_ROOT)
        sp = carve_train_val(b["splits"], b["labels"], 0.15, 42)
        y, _ = banking77_top10_binary(b["labels"], sp)
        return {"emb": b["txt"], "y": y, "sp": sp, "meta": b["meta"], "nc": 2}
    return _load_txt_task(task)


def _load_batch1_specs() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if B1_JSON.exists():
        b1 = json.loads(B1_JSON.read_text("utf-8"))
        if "frozen_r10_specs" in b1:
            ta = b1["frozen_r10_specs"]["track_a"]
            return ta, _load_lookup(DATA_ROOT / "apo_v2_prompts_256d_int8.npz")
    from scripts._apo_v2_specs import ACCEPTED_ROUNDS
    st_p = Path("/tmp/apo_v2_state.json")
    ta = (
        ACCEPTED_ROUNDS[10]["track_a"]
        if 10 in ACCEPTED_ROUNDS
        else json.loads(st_p.read_text("utf-8"))["track_a"]
    )
    return ta, _load_lookup(DATA_ROOT / "apo_v2_prompts_256d_int8.npz")


def _load_batch2_specs() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    npz = DATA_ROOT / "apo_v2_all_prompts_256d_int8.npz"
    if B2_JSON.exists():
        b2 = json.loads(B2_JSON.read_text("utf-8"))
        if "frozen_r10_specs" in b2:
            return b2["frozen_r10_specs"]["track_a"], _load_lookup(npz)
    from scripts._apo_v2_all5_specs import ACCEPTED_ROUNDS_ALL5
    st_p = Path("/tmp/apo_v2_all5_state.json")
    ta = (
        ACCEPTED_ROUNDS_ALL5[10]["track_a"]
        if 10 in ACCEPTED_ROUNDS_ALL5
        else json.loads(st_p.read_text("utf-8"))["track_a"]
    )
    return ta, _load_lookup(npz)


def _build_schema(
    specs: Sequence[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> Any:
    sp_list = [
        multichoice_spec(
            s["name"], [lookup[p] for p in s["pos_choices"]],
            [lookup[n] for n in s["neg_choices"]],
            temp=float(s.get("temperature", 0.05)),
        )
        for s in specs
    ]
    return compile_specs_to_schema(sp_list, dim=256)


def _bin_speed(
    r4a: dict[str, Any], r4b: dict[str, Any], r4c: dict[str, Any],
    X: np.ndarray, names: list[str], te: np.ndarray, sp2a: dict[str, Any],
) -> dict[str, Any]:
    s4a = bench_cel_speed(r4a["cel"], r4a["op_params"], X, names, te)
    s4b = bench_cel_speed(r4b["cel"], r4b["op_params"], X, names, te)
    s4c = bench_cel_speed(r4c["cel"], r4c["op_params"], X, names, te)
    return {"4a_ridge": {**sp2a, **s4a}, "4b_xgb1": s4b, "4c_linleaf": s4c}


def _pack_bin(
    names: list[str], r4a: dict[str, Any], r4l: dict[str, Any],
    r4b: dict[str, Any], r4c: dict[str, Any], speed: dict[str, Any],
) -> dict[str, Any]:
    u4a, u4l = r4a["used_features"], r4l["used_features"]
    u4b, u4c = r4b["used_count"], r4c["used_count"]
    return {
        "m_facts": len(names), "fact_names": names,
        "model_4a_ridge": {"metrics": r4a["metrics"], "used": u4a},
        "model_4a_logreg": {"metrics": r4l["metrics"], "used": u4l},
        "model_4b_xgb1": {"metrics": r4b["metrics"], "used": u4b},
        "model_4c_linleaf": {"metrics": r4c["metrics"], "used": u4c},
        "speed": speed,
    }


def _eval_binary_task(
    X: np.ndarray, names: list[str], d: dict[str, Any],
    specs: list[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    y, sp, te = d["y"], d["sp"], d["sp"] == 2
    r4a = fit_linear_combination_cel(X, names, y, sp, "ridge", eval_test=True)
    r4l = fit_linear_combination_cel(X, names, y, sp, "logreg", eval_test=True)
    r4b = fit_single_xgb_tree_cel(
        X, names, y, sp, (5, 6, 7, 8), (1.0, 0.1), (1.0, 0.5), True, True,
    )
    r4c = fit_linear_leaf_tree_cel(X, names, y, sp, (2, 3), eval_test=True)
    sch = _build_schema([s for s in specs if s["name"] in set(names)], lookup)
    sp2a = bench_stage2a(sch, sch, d["emb"], d["meta"])
    spd = _bin_speed(r4a, r4b, r4c, X, names, te, sp2a)
    return _pack_bin(names, r4a, r4l, r4b, r4c, spd)


def _eval_multiclass_task(
    X: np.ndarray, names: list[str], d: dict[str, Any],
    specs: list[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    y, sp, nc, te = d["y"], d["sp"], d["nc"], d["sp"] == 2
    r4a, r4b, r4c = (
        fit_ovr_wave4_cel(X, names, y, sp, nc, mode=m)
        for m in ("4a", "4b", "4c")
    )
    sch = _build_schema([s for s in specs if s["name"] in set(names)], lookup)
    sp2a = bench_stage2a(sch, sch, d["emb"], d["meta"])
    s4a, s4b, s4c = (
        bench_ovr_cel_speed(r["ovr_cel"], X, names, te) for r in (r4a, r4b, r4c)
    )
    spd = {"4a_ridge": {**sp2a, **s4a}, "4b_xgb1": s4b, "4c_linleaf": s4c}
    out = {
        f"model_{k}": {"metrics": r["metrics"], "used": r["used_min"]}
        for k, r in (("4a_ridge", r4a), ("4b_xgb1", r4b), ("4c_linleaf", r4c))
    }
    return {"m_facts": len(names), "fact_names": names, **out, "speed": spd}


def _r10_baseline(task: str) -> dict[str, Any] | None:
    if task in ("jigsaw", "goemotions_anger") and B1_JSON.exists():
        d = json.loads(B1_JSON.read_text("utf-8")).get("final_test", {})
        return d.get(task)
    if B2_JSON.exists():
        d = json.loads(B2_JSON.read_text("utf-8")).get("final_test", {})
        return d.get(task)
    return None


def _run_one_task(
    task: str, raw_specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    d = _load_task_data(task)
    sp_counts = verify_split_disjointness(d["sp"])
    kept, rej = filter_pure_atomic_facts(raw_specs)
    X_all, names_all = score_specs_matrix(kept, d["emb"], lookup)
    y_sel = d["y"] if d["nc"] == 2 else (d["y"] == 0).astype(np.int64)
    X_act, act_names, _ = select_active_atomic_facts(
        X_all, names_all, y_sel, d["sp"], max_facts=10,
    )
    fn = _eval_binary_task if d["nc"] == 2 else _eval_multiclass_task
    res = fn(X_act, act_names, d, kept, lookup)
    return {
        "task": task, "n_rows": len(d["y"]), "splits": sp_counts,
        "n_classes": d["nc"], "rejected_monolithic": rej,
        "r10_monolithic_ref": _r10_baseline(task), **res,
    }


def _print_summary(results: dict[str, Any]) -> None:
    print("=" * 78)
    hdr = (
        f"{'Task':<18} {'M':>3} {'Model':<11} "
        f"{'TrF1':>6} {'VaF1':>6} {'TeF1':>6} {'C99M/s':>7}"
    )
    print(hdr + "\n" + "-" * 78)
    rows = (("model_4a_ridge", "4A-Ridge", "4a_ridge"),
            ("model_4b_xgb1", "4B-XGB1", "4b_xgb1"),
            ("model_4c_linleaf", "4C-LinLf", "4c_linleaf"))
    for t, r in results.items():
        m = r["m_facts"]
        for mk, lbl, sk in rows:
            mt = r[mk]["metrics"]
            cm = r["speed"][sk]["stage2b_c_mat_all"]["m_docs_s"]
            print(
                f"{t:<18} {m:>3} {lbl:<11} {mt['train']['f1']:.4f} "
                f"{mt['val']['f1']:.4f} {mt['test']['f1']:.4f} {cm:>7.2f}",
            )


def main() -> None:
    """Run Wave 4 pure atomic-fact benchmark across Batch 1 and/or Batch 2."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="all", choices=("1", "2", "all"))
    args = ap.parse_args()
    out: dict[str, Any] = (
        json.loads(OUT_JSON.read_text("utf-8")) if OUT_JSON.exists() else {}
    )
    if args.batch in ("1", "all"):
        ta1, lk1 = _load_batch1_specs()
        for t in ("jigsaw", "goemotions_anger"):
            out[t] = _run_one_task(t, ta1[t], lk1)
    if args.batch in ("2", "all"):
        ta2, lk2 = _load_batch2_specs()
        for t in B2_TASKS:
            out[t] = _run_one_task(t, ta2[t], lk2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), "utf-8")
    _print_summary(out)


if __name__ == "__main__":
    main()
