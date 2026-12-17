"""10-Round Positive-Choice APO v2 across 5 remaining datasets (6 tasks)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import (
    banking77_top10_binary, bench_cel_speed, bench_ovr_cel_speed,
    bench_stage2a, carve_train_val, compile_ovr_trees_cel,
    goemotions_targets, load_dataset_bundle, multiclass_metrics,
    predict_ovr_trees_cel, verify_split_disjointness,
)
from scripts._apo_v2_all5_specs import (
    R0_TRACK_A, R0_TRACK_B, TASKS, TRACK_B_TARGETS,
)
from scripts._apo_v2_engine import (
    binary_metrics_tnr, check_choice_spec_lint, compute_flip_matrix,
    extract_tree_error_paths, fit_eval_linear_apo_tnr, fit_eval_tree_cel_tnr,
    fit_unit_head, multichoice_spec, score_multichoice, track_b_step_eval,
    word_5grams,
)
from scripts._head_align_helpers import extract_contrastive_val_examples
from scripts._loss_apo_engine import extract_error_slices
from scripts._mmsd2_tree_cel import build_prompt_lookup, compile_specs_to_schema

DATA_ROOT = ROOT / "data" / "full_256d_int8"
MMSD2_DIR = ROOT / "data" / "mmsd2_full_256d_int8"
V2_ALL_NPZ = DATA_ROOT / "apo_v2_all_prompts_256d_int8.npz"
V2_NPZ = DATA_ROOT / "apo_v2_prompts_256d_int8.npz"
STATE_JSON = Path("/tmp/apo_v2_all5_state.json")
OUT_JSON = ROOT / "results" / "benchmark_apo_v2_all5_10rounds.json"

def _load_v2_prompts() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    embs = sorted(Path("/tmp").glob("apo_v2_all5_embs_r*.npz"))
    for p in [V2_NPZ, V2_ALL_NPZ] + embs:
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                out.update(build_prompt_lookup(z["keys"], z["embs_f32"]))
    return out

def _read_val_texts(path: Path) -> tuple[list[str], set[tuple[str, ...]]]:
    if not path.exists():
        return [], set()
    raw = json.loads(path.read_text("utf-8"))
    texts = list(raw.get("texts", raw.get("val_texts", [])))
    v5g: set[tuple[str, ...]] = set()
    for t in texts:
        v5g.update(word_5grams(str(t)))
    return texts, v5g

def _resolve_y_sp(
    task_id: str, b: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if task_id == "goemotions_neg7":
        return goemotions_targets(b["labels_28"])[0], b["splits"]
    if task_id == "sst2":
        return b["labels"], carve_train_val(b["splits"], b["labels"], 0.1, 42, 1)
    if task_id == "ag_news_4way":
        return b["labels"], carve_train_val(b["splits"], b["labels"], 0.1, 42)
    if task_id == "scienceqa_mm_3way":
        return b["labels"], b["splits"]
    sp = carve_train_val(b["splits"], b["labels"], 0.15, 42)
    return banking77_top10_binary(b["labels"], sp)[0], sp

def _load_one_task(task_id: str) -> dict[str, Any]:
    if task_id == "mmsd2":
        b = load_dataset_bundle("mmsd2_full_256d_int8", ROOT / "data")
        vt, v5 = _read_val_texts(MMSD2_DIR / "val_texts.json")
        return {"b": b, "y": b["labels"], "sp": b["splits"], "vt": vt, "v5": v5}
    ds = {
        "goemotions_neg7": "goemotions", "sst2": "sst2",
        "ag_news_4way": "ag_news", "scienceqa_mm_3way": "scienceqa_mm",
        "banking77_binary": "banking77",
    }[task_id]
    b = load_dataset_bundle(ds, DATA_ROOT)
    y, sp = _resolve_y_sp(task_id, b)
    verify_split_disjointness(sp)
    vt, v5 = _read_val_texts(DATA_ROOT / ds / "val_texts.json")
    return {"b": b, "y": y, "sp": sp, "vt": vt, "v5": v5}

def _score_specs_mm(
    specs: Sequence[dict[str, Any]], b: dict[str, Any],
    default_mod: str, lookup: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for sp in specs:
        mod = str(sp.get("mod", default_mod))
        X = b[mod] if mod in b else b[default_mod]
        wp = np.stack([lookup[s] for s in sp["pos_choices"]], axis=0)
        wn = np.stack([lookup[s] for s in sp["neg_choices"]], axis=0)
        t = float(sp.get("temperature", 0.05))
        cols.append(score_multichoice(X, wp, wn, t))
        names.append(str(sp["name"]))
    return np.ascontiguousarray(np.column_stack(cols), np.float32), names

def _eval_mc_linear(
    X: np.ndarray, y: np.ndarray, sp: np.ndarray, eval_test: bool,
) -> dict[str, Any]:
    tr, va = sp == 0, sp == 1
    best = (-1.0, 1.0, np.zeros_like(y))
    for c in (0.1, 0.25, 1.0, 2.0):
        yp = LogisticRegression(C=c, max_iter=300, random_state=42).fit(
            X[tr], y[tr],
        ).predict(X).astype(np.int64)
        f1_v = float(multiclass_metrics(y[va], yp[va])["f1"] or 0.0)
        if f1_v > best[0]:
            best = (f1_v, float(c), yp)
    act = (("train", 0), ("val", 1), ("test", 2))[: 3 if eval_test else 2]
    m = {sn: multiclass_metrics(y[sp == s], best[2][sp == s]) for sn, s in act}
    return {"best_c": best[1], "preds": best[2], "metrics": m}

def _eval_mc_ovr(
    X: np.ndarray, names: Sequence[str], y: np.ndarray, sp: np.ndarray,
    n_cls: int, eval_test: bool,
) -> dict[str, Any]:
    tr, va = sp == 0, sp == 1
    best = (-1.0, 3, [], np.zeros_like(y))
    for d in (3, 4, 5, 6):
        ovr = compile_ovr_trees_cel(X[tr], y[tr], names, n_cls, max_depth=d)
        yp = predict_ovr_trees_cel(ovr, X, names)
        f1_v = float(multiclass_metrics(y[va], yp[va])["f1"] or 0.0)
        if f1_v > best[0]:
            best = (f1_v, d, ovr, yp)
    act = (("train", 0), ("val", 1), ("test", 2))[: 3 if eval_test else 2]
    m = {sn: multiclass_metrics(y[sp == s], best[3][sp == s]) for sn, s in act}
    return {"best_depth": best[1], "ovr": best[2], "preds": best[3], "metrics": m}

def _eval_track_a(
    task: dict[str, Any], d: dict[str, Any], specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray], eval_test: bool = False,
) -> dict[str, Any]:
    X, names = _score_specs_mm(specs, d["b"], task["mod"], lookup)
    if task["n_cls"] == 2:
        lin = fit_eval_linear_apo_tnr(X, d["y"], d["sp"], eval_test=eval_test)
        tree = fit_eval_tree_cel_tnr(
            X, names, d["y"], d["sp"], depths=(3, 4, 5, 6), eval_test=eval_test,
        )
        return {"X": X, "names": names, "lin": lin, "tree": tree}
    lin = _eval_mc_linear(X, d["y"], d["sp"], eval_test)
    ovr = _eval_mc_ovr(X, names, d["y"], d["sp"], task["n_cls"], eval_test)
    return {"X": X, "names": names, "lin": lin, "ovr": ovr}

def _clip_err_rows(
    va_map: dict[int, int], texts: Sequence[str], paths: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in paths:
        vi = va_map[int(rec["idx"])]
        txt = " ".join(str(texts[vi]).split())[:160] if vi < len(texts) else ""
        out.append({"val_pos": vi, "path": rec["path"], "text": txt})
    return out

def _diag_binary_ta(
    task: dict[str, Any], d: dict[str, Any], specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    ev, va_m = _eval_track_a(task, d, specs, lookup), d["sp"] == 1
    va_map = {int(g): i for i, g in enumerate(np.flatnonzero(va_m))}
    tr = ev["tree"]
    sl = extract_error_slices(d["y"], tr["preds"], tr["probs"], va_m)
    fp_p = extract_tree_error_paths(tr["clf"], ev["X"], ev["names"], sl["fp_idx"], 5)
    fn_p = extract_tree_error_paths(tr["clf"], ev["X"], ev["names"], sl["fn_idx"], 5)
    vm = tr["metrics"]["val"]
    low_p = bool(float(vm["precision"] or 0.0) < 0.75 or len(sl["fp_idx"]) > len(sl["fn_idx"]))
    return {
        "linear_val": ev["lin"]["metrics"]["val"], "tree_val": vm,
        "tree_depth": tr["best_depth"], "val_fp": int(len(sl["fp_idx"])),
        "val_fn": int(len(sl["fn_idx"])), "rule2_low_precision_triggered": low_p,
        "fp_paths": _clip_err_rows(va_map, d["vt"], fp_p),
        "fn_paths": _clip_err_rows(va_map, d["vt"], fn_p), "active_specs": specs,
    }

def _mc_class_diag(
    c: int, y: np.ndarray, yp: np.ndarray, va_m: np.ndarray, clf: Any,
    X: np.ndarray, names: Sequence[str], va_map: dict[int, int],
    texts: Sequence[str],
) -> dict[str, Any]:
    yc, pc = (y == c).astype(np.int64), (yp == c).astype(np.int64)
    m = binary_metrics_tnr(yc[va_m], pc[va_m])
    fp_i = np.flatnonzero(va_m & (yc == 0) & (pc == 1))
    fn_i = np.flatnonzero(va_m & (yc == 1) & (pc == 0))
    low_p = bool(float(m["precision"] or 0.0) < 0.75 or len(fp_i) > len(fn_i))
    return {
        "cls": c, "metrics": m, "fp": int(len(fp_i)), "fn": int(len(fn_i)),
        "rule2": low_p,
        "fp_paths": _clip_err_rows(va_map, texts, extract_tree_error_paths(clf, X, names, fp_i, 3)),
        "fn_paths": _clip_err_rows(va_map, texts, extract_tree_error_paths(clf, X, names, fn_i, 3)),
    }

def _diag_mc_ta(
    task: dict[str, Any], d: dict[str, Any], specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    ev, va_m = _eval_track_a(task, d, specs, lookup), d["sp"] == 1
    va_map = {int(g): i for i, g in enumerate(np.flatnonzero(va_m))}
    yp, ovr = ev["ovr"]["preds"], ev["ovr"]["ovr"]
    per_c = [_mc_class_diag(c, d["y"], yp, va_m, ovr[c][0], ev["X"], ev["names"],
                            va_map, d["vt"]) for c in range(task["n_cls"])]
    return {
        "linear_val": ev["lin"]["metrics"]["val"],
        "ovr_val": ev["ovr"]["metrics"]["val"],
        "tree_depth": ev["ovr"]["best_depth"],
        "rule2_low_precision_triggered": any(x["rule2"] for x in per_c),
        "per_class": per_c, "active_specs": specs,
    }

def _diag_one_tb(
    tgt: dict[str, Any], d: dict[str, Any], spec: dict[str, Any],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    y = d["y"] if tgt["cls"] is None else (d["y"] == tgt["cls"]).astype(int)
    sp, X_emb = d["sp"], d["b"][tgt["mod"]]
    wf = fit_unit_head(X_emb[sp == 0], y[sp == 0])
    wp = np.stack([lookup[s] for s in spec["pos_choices"]], axis=0)
    wn = np.stack([lookup[s] for s in spec["neg_choices"]], axis=0)
    ev = track_b_step_eval(X_emb, y, sp, wf, wp, wn)
    ex = extract_contrastive_val_examples(
        X_emb[sp == 1], y[sp == 1], d["vt"], wf, ev["w_margin"],
        ev["residual_r"], top_k=2, r_k=2,
    )
    return {
        "cos_fit": ev["cos_fit"], "val_metrics": ev["metrics"]["val"],
        "pos_choices": spec["pos_choices"], "neg_choices": spec["neg_choices"],
        "plus_r": ex["plus_r"], "minus_r": ex["minus_r"],
    }

def _load_state() -> dict[str, Any]:
    if STATE_JSON.exists():
        return json.loads(STATE_JSON.read_text("utf-8"))
    return {
        "round": 0, "track_a": copy.deepcopy(R0_TRACK_A),
        "track_b": copy.deepcopy(R0_TRACK_B), "history": [],
    }

def cmd_diagnose(r_num: int) -> None:
    """Write /tmp/apo_v2_all5_diag_r<r>.json for all 6 tasks on val."""
    st, lookup = _load_state(), _load_v2_prompts()
    data = {t["id"]: _load_one_task(t["id"]) for t in TASKS}
    ta = {
        t["id"]: (_diag_binary_ta if t["n_cls"] == 2 else _diag_mc_ta)(
            t, data[t["id"]], st["track_a"][t["id"]], lookup,
        )
        for t in TASKS
    }
    tb = {
        tgt["id"]: _diag_one_tb(
            tgt, data[tgt["task"]], st["track_b"][tgt["id"]], lookup,
        )
        for tgt in TRACK_B_TARGETS
    }
    p = Path(f"/tmp/apo_v2_all5_diag_r{r_num}.json")
    p.write_text(json.dumps({"round": r_num, "track_a": ta, "track_b": tb},
                            indent=2), "utf-8")
    print(f"Wrote {p}")

def _filter_valid_specs(
    cands: Sequence[dict[str, Any]], v5g: set[tuple[str, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok, rej = [], []
    for sp in cands:
        chk = check_choice_spec_lint(sp, v5g)
        if chk["ok"]:
            ok.append(sp)
        else:
            rej.append({"name": sp.get("name"), "reason": chk})
    return ok, rej

def _collect_uncached(
    cands: Sequence[dict[str, Any]], v5g: set[tuple[str, ...]],
    seen: set[str], prompts: list[str],
) -> None:
    ok, _ = _filter_valid_specs(cands, v5g)
    for sp in ok:
        for s in list(sp["pos_choices"]) + list(sp["neg_choices"]):
            if s not in seen:
                seen.add(s)
                prompts.append(s)

def cmd_prep_embed(r_next: int, prop_path: Path) -> None:
    """Validate proposals, reject lint/5g violations, emit uncached prompts."""
    props = json.loads(prop_path.read_text("utf-8"))
    lookup = _load_v2_prompts()
    data = {t["id"]: _load_one_task(t["id"]) for t in TASKS}
    prompts, seen = [], set(lookup.keys())
    for t in TASKS:
        _collect_uncached(props.get("track_a", {}).get(t["id"], []),
                          data[t["id"]]["v5"], seen, prompts)
    for tgt in TRACK_B_TARGETS:
        _collect_uncached(props.get("track_b", {}).get(tgt["id"], []),
                          data[tgt["task"]]["v5"], seen, prompts)
    out_p = Path(f"/tmp/apo_v2_all5_prompts_r{r_next}.json")
    out_p.write_text(json.dumps({"prompts": prompts}, indent=2), "utf-8")
    print(f"Prepared {len(prompts)} uncached prompts in {out_p}")

def _ta_val_score(
    ev: dict[str, Any], task: dict[str, Any],
) -> tuple[Any, float, float]:
    if task["n_cls"] == 2:
        vm = ev["tree"]["metrics"]["val"]
        return ev["tree"]["preds"], float(vm["f1"] or 0.0), float(
            vm["precision"] or 0.0,
        )
    vm = ev["ovr"]["metrics"]["val"]
    return ev["ovr"]["preds"], float(vm["f1"] or 0.0), float(vm["acc"] or 0.0)

def _trial_specs(
    cur: list[dict[str, Any]], sp: dict[str, Any],
) -> list[dict[str, Any]]:
    idx_map = {s["name"]: i for i, s in enumerate(cur)}
    trial = list(cur)
    if sp["name"] in idx_map:
        trial[idx_map[sp["name"]]] = sp
    else:
        trial.append(sp)
    return trial

def _ta_flips(
    n_cls: int, y_va: np.ndarray, bp: np.ndarray, vp: np.ndarray,
) -> dict[str, Any]:
    if n_cls == 2:
        return compute_flip_matrix(y_va, bp, vp)
    return compute_flip_matrix(
        np.ones(len(vp), np.int64),
        (bp == y_va).astype(np.int64),
        (vp == y_va).astype(np.int64),
    )

def _select_ta_round(
    task: dict[str, Any], d: dict[str, Any], cur_specs: list[dict[str, Any]],
    cands: list[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok_cands, rej = _filter_valid_specs(cands, d["v5"])
    cur, va = list(cur_specs), d["sp"] == 1
    bp_all, bf1, bpr = _ta_val_score(_eval_track_a(task, d, cur, lookup), task)
    bp, acc = bp_all[va], []
    for sp in ok_cands:
        trial = _trial_specs(cur, sp)
        ev = _eval_track_a(task, d, trial, lookup)
        vp_all, f1_n, pr_n = _ta_val_score(ev, task)
        vp = vp_all[va]
        fl = _ta_flips(task["n_cls"], d["y"][va], bp, vp)
        pr_ok = task["n_cls"] == 2 and pr_n > bpr + 0.005 and f1_n >= bf1 - 0.002
        if fl["net_flips"] >= 1 and (f1_n > bf1 or pr_ok):
            cur, bp, bf1, bpr = trial, vp, f1_n, pr_n
            acc.append({"name": sp["name"], "flips": fl, "val_f1": f1_n})
    return cur, acc + [{"rejected": rej}] if rej else acc

def _select_one_tb(
    tgt: dict[str, Any], d: dict[str, Any], cur_spec: dict[str, Any],
    cands: Sequence[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> tuple[dict[str, Any], float]:
    y = d["y"] if tgt["cls"] is None else (d["y"] == tgt["cls"]).astype(int)
    sp, X_emb = d["sp"], d["b"][tgt["mod"]]
    wf = fit_unit_head(X_emb[sp == 0], y[sp == 0])
    best_spec = cur_spec
    wp = np.stack([lookup[s] for s in best_spec["pos_choices"]])
    wn = np.stack([lookup[s] for s in best_spec["neg_choices"]])
    best_cos = track_b_step_eval(X_emb, y, sp, wf, wp, wn)["cos_fit"]
    for cand in _filter_valid_specs(cands, d["v5"])[0]:
        cwp = np.stack([lookup[s] for s in cand["pos_choices"]])
        cwn = np.stack([lookup[s] for s in cand["neg_choices"]])
        c_cos = track_b_step_eval(X_emb, y, sp, wf, cwp, cwn)["cos_fit"]
        if c_cos > best_cos:
            best_cos, best_spec = c_cos, cand
    return best_spec, best_cos

def cmd_select(r_next: int, prop_path: Path) -> None:
    """Apply dual-gate Track A + monotonic Track B selection for r_next."""
    st, props = _load_state(), json.loads(prop_path.read_text("utf-8"))
    lookup, data = _load_v2_prompts(), {t["id"]: _load_one_task(t["id"]) for t in TASKS}
    ta_log, tb_log = {}, {}
    for t in TASKS:
        tid = t["id"]
        cands = props.get("track_a", {}).get(tid, [])
        st["track_a"][tid], ta_log[tid] = _select_ta_round(
            t, data[tid], st["track_a"][tid], cands, lookup,
        )
    for tgt in TRACK_B_TARGETS:
        tid = tgt["id"]
        bs, bc = _select_one_tb(tgt, data[tgt["task"]], st["track_b"][tid],
                                props.get("track_b", {}).get(tid, []), lookup)
        tb_log[tid] = {"cos_fit": bc, "accepted": bs != st["track_b"][tid]}
        st["track_b"][tid] = bs
    st["round"] = r_next
    st["history"].append({"round": r_next, "track_a_accepted": ta_log, "track_b": tb_log})
    STATE_JSON.write_text(json.dumps(st, indent=2), "utf-8")

def _build_schema(specs: Sequence[dict[str, Any]], lookup: dict[str, np.ndarray]):
    return compile_specs_to_schema([
        multichoice_spec(s["name"], [lookup[p] for p in s["pos_choices"]],
                         [lookup[n] for n in s["neg_choices"]],
                         float(s.get("temperature", 0.05)))
        for s in specs
    ], dim=256)

def _fin_bin(
    d: dict[str, Any], ev0: dict[str, Any], ev10: dict[str, Any],
    sp2a: dict[str, Any],
) -> dict[str, Any]:
    sp2b = bench_cel_speed(ev10["tree"]["cel"], ev10["tree"]["op_params"],
                           ev10["X"], ev10["names"], d["sp"] == 2)
    return {
        "type": "binary", "splits": verify_split_disjointness(d["sp"]),
        "r0_linear": ev0["lin"]["metrics"], "r0_tree": ev0["tree"]["metrics"],
        "r10_linear": ev10["lin"]["metrics"], "r10_tree": ev10["tree"]["metrics"],
        "speed": {**sp2a, **sp2b}, "cel_expr": ev10["tree"]["cel"].cel_expr,
    }

def _fin_mc(
    d: dict[str, Any], ev0: dict[str, Any], ev10: dict[str, Any],
    sp2a: dict[str, Any],
) -> dict[str, Any]:
    sp2b = bench_ovr_cel_speed(ev10["ovr"]["ovr"], ev10["X"], ev10["names"], d["sp"] == 2)
    return {
        "type": "multiclass", "splits": verify_split_disjointness(d["sp"]),
        "r0_linear": ev0["lin"]["metrics"], "r0_ovr": ev0["ovr"]["metrics"],
        "r10_linear": ev10["lin"]["metrics"], "r10_ovr": ev10["ovr"]["metrics"],
        "speed": {**sp2a, **sp2b},
        "cel_exprs": [c.cel_expr for _, c, _ in ev10["ovr"]["ovr"]],
    }

def _finalize_one_task(
    t: dict[str, Any], d: dict[str, Any], st: dict[str, Any],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    tid = t["id"]
    ev0 = _eval_track_a(t, d, R0_TRACK_A[tid], lookup, eval_test=True)
    ev10 = _eval_track_a(t, d, st["track_a"][tid], lookup, eval_test=True)
    sp2a = bench_stage2a(_build_schema(R0_TRACK_A[tid], lookup),
                         _build_schema(st["track_a"][tid], lookup),
                         d["b"][t["mod"]], d["b"]["meta"])
    return (_fin_bin if t["n_cls"] == 2 else _fin_mc)(d, ev0, ev10, sp2a)

def _finalize_one_tb(
    tgt: dict[str, Any], d: dict[str, Any], spec: dict[str, Any],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    y = d["y"] if tgt["cls"] is None else (d["y"] == tgt["cls"]).astype(int)
    sp, X_emb = d["sp"], d["b"][tgt["mod"]]
    wf = fit_unit_head(X_emb[sp == 0], y[sp == 0])
    wp = np.stack([lookup[s] for s in spec["pos_choices"]])
    wn = np.stack([lookup[s] for s in spec["neg_choices"]])
    ev = track_b_step_eval(X_emb, y, sp, wf, wp, wn, eval_test=True)
    return {"cos_fit": ev["cos_fit"], "metrics": ev["metrics"]}

def cmd_finalize() -> None:
    """Evaluate R0..R10 on locked Test splits, benchmark C99 CEL, save JSON."""
    st, lookup = _load_state(), _load_v2_prompts()
    data = {t["id"]: _load_one_task(t["id"]) for t in TASKS}
    final_test = {t["id"]: _finalize_one_task(t, data[t["id"]], st, lookup)
                  for t in TASKS}
    tb_final = {
        tgt["id"]: _finalize_one_tb(
            tgt, data[tgt["task"]], st["track_b"][tgt["id"]], lookup,
        )
        for tgt in TRACK_B_TARGETS
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "rounds": st["history"], "final_test": final_test,
        "track_b_final": tb_final,
        "frozen_r10_specs": {"track_a": st["track_a"], "track_b": st["track_b"]},
    }, indent=2), "utf-8")

def main() -> None:
    """CLI entry point for diagnose / prep_embed / select / finalize."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="finalize")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--proposals", type=Path, default=None)
    a = ap.parse_args()
    {"diagnose": lambda: cmd_diagnose(a.round),
     "prep_embed": lambda: cmd_prep_embed(a.round, a.proposals),
     "select": lambda: cmd_select(a.round, a.proposals),
     "finalize": cmd_finalize}[a.mode]()

if __name__ == "__main__":
    main()
