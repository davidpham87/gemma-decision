"""10-Round Positive-Choice-Only APO v2 (Track A + Track B) benchmark."""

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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import (
    bench_cel_speed,
    bench_stage2a,
    carve_train_val_test,
    goemotions_targets,
    load_dataset_bundle,
    verify_split_disjointness,
)
from scripts._apo_v2_engine import (
    check_choice_spec_lint,
    compute_flip_matrix,
    extract_tree_error_paths,
    fit_eval_linear_apo_tnr,
    fit_eval_tree_cel_tnr,
    fit_unit_head,
    multichoice_spec,
    score_specs_matrix,
    track_b_step_eval,
    word_5grams,
)
from scripts._apo_v2_specs import R0_TRACK_A, R0_TRACK_B
from scripts._head_align_helpers import extract_contrastive_val_examples
from scripts._loss_apo_engine import extract_error_slices
from scripts._mmsd2_tree_cel import build_prompt_lookup, compile_specs_to_schema

DATA_ROOT = ROOT / "data" / "full_256d_int8"
V2_NPZ = DATA_ROOT / "apo_v2_prompts_256d_int8.npz"
STATE_JSON = Path("/tmp/apo_v2_state.json")
OUT_JSON = ROOT / "results" / "benchmark_apo_v2_10rounds.json"

TRACK_B_TARGETS: tuple[dict[str, Any], ...] = (
    {"id": "jigsaw:toxic", "ds": "jigsaw", "col": None},
    {"id": "jigsaw:obscene", "ds": "jigsaw", "col": 2},
    {"id": "jigsaw:threat", "ds": "jigsaw", "col": 3},
    {"id": "jigsaw:insult", "ds": "jigsaw", "col": 4},
    {"id": "jigsaw:identity_hate", "ds": "jigsaw", "col": 5},
    {"id": "goemotions:anger", "ds": "goemotions", "col": 2},
)


def _load_v2_prompts() -> dict[str, np.ndarray]:
    if not V2_NPZ.exists():
        return {}
    with np.load(V2_NPZ, allow_pickle=False) as z:
        return build_prompt_lookup(z["keys"], z["embs_f32"])


def _load_ds(ds: str) -> dict[str, Any]:
    b = load_dataset_bundle(ds, DATA_ROOT)
    if ds == "jigsaw":
        y, sp = b["labels"], carve_train_val_test(b["labels"], 0.10, 0.10, 42)
    else:
        _, y = goemotions_targets(b["labels_28"])
        sp = b["splits"]
    verify_split_disjointness(sp)
    vt = json.loads((DATA_ROOT / ds / "val_texts.json").read_text("utf-8"))
    v5g: set[tuple[str, ...]] = set()
    for t in vt["texts"]:
        v5g.update(word_5grams(t))
    return {"b": b, "y": y, "sp": sp, "val_texts": vt["texts"], "v5g": v5g}


def _target_y(data: dict[str, Any], tgt: dict[str, Any]) -> np.ndarray:
    b = data[tgt["ds"]]["b"]
    if tgt["col"] is None:
        return data[tgt["ds"]]["y"]
    key = "labels_6" if tgt["ds"] == "jigsaw" else "labels_28"
    return (b[key][:, int(tgt["col"])] > 0).astype(np.int64)


def _clip_err_rows(
    va_map: dict[int, int], texts: Sequence[str],
    paths: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in paths:
        vi = va_map[int(rec["idx"])]
        txt = " ".join(str(texts[vi]).split())[:180]
        out.append({"val_pos": vi, "path": rec["path"], "text": txt})
    return out


def _eval_track_a(
    d: dict[str, Any], specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray], eval_test: bool = False,
) -> dict[str, Any]:
    X, names = score_specs_matrix(specs, d["b"]["txt"], lookup)
    lin = fit_eval_linear_apo_tnr(X, d["y"], d["sp"], eval_test=eval_test)
    tree = fit_eval_tree_cel_tnr(
        X, names, d["y"], d["sp"], depths=(3, 4, 5, 6), eval_test=eval_test,
    )
    return {"X": X, "names": names, "lin": lin, "tree": tree}


def _err_paths_pair(
    ev: dict[str, Any], sl: dict[str, np.ndarray],
    va_map: dict[int, int], texts: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fp_p = extract_tree_error_paths(
        ev["tree"]["clf"], ev["X"], ev["names"], sl["fp_idx"], max_n=6,
    )
    fn_p = extract_tree_error_paths(
        ev["tree"]["clf"], ev["X"], ev["names"], sl["fn_idx"], max_n=6,
    )
    return (
        _clip_err_rows(va_map, texts, fp_p),
        _clip_err_rows(va_map, texts, fn_p),
    )


def _diag_track_a(
    d: dict[str, Any], specs: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    ev = _eval_track_a(d, specs, lookup, eval_test=False)
    va_m = d["sp"] == 1
    va_map = {int(g): i for i, g in enumerate(np.flatnonzero(va_m))}
    sl = extract_error_slices(
        d["y"], ev["tree"]["preds"], ev["tree"]["probs"], mask=va_m,
    )
    fp_r, fn_r = _err_paths_pair(ev, sl, va_map, d["val_texts"])
    vm = ev["tree"]["metrics"]["val"]
    n_fp, n_fn = len(sl["fp_idx"]), len(sl["fn_idx"])
    low_p = (vm["precision"] or 0.0) < 0.75 or n_fp > n_fn
    return {
        "linear_val": ev["lin"]["metrics"]["val"], "tree_val": vm,
        "tree_depth": ev["tree"]["best_depth"], "val_fp": n_fp,
        "val_fn": n_fn, "rule2_low_precision_triggered": low_p,
        "fp_paths": fp_r, "fn_paths": fn_r, "active_specs": specs,
    }


def _eval_tb_target(
    data: dict[str, Any], tgt: dict[str, Any],
    spec: dict[str, Any], lookup: dict[str, np.ndarray],
    eval_test: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    d, y = data[tgt["ds"]], _target_y(data, tgt)
    sp, X_emb = d["sp"], d["b"]["txt"]
    wf = fit_unit_head(X_emb[sp == 0], y[sp == 0])
    wp = np.stack([lookup[s] for s in spec["pos_choices"]], axis=0)
    wn = np.stack([lookup[s] for s in spec["neg_choices"]], axis=0)
    ev = track_b_step_eval(X_emb, y, sp, wf, wp, wn, eval_test=eval_test)
    return ev, wf, y, X_emb


def _diag_track_b(
    data: dict[str, Any], tb_specs: dict[str, dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tgt in TRACK_B_TARGETS:
        tid, spec = tgt["id"], tb_specs[tgt["id"]]
        d = data[tgt["ds"]]
        ev, wf, y, X_emb = _eval_tb_target(data, tgt, spec, lookup)
        sp = d["sp"]
        ex = extract_contrastive_val_examples(
            X_emb[sp == 1], y[sp == 1], d["val_texts"],
            wf, ev["w_margin"], ev["residual_r"], top_k=3, r_k=3,
        )
        out[tid] = {
            "cos_fit": ev["cos_fit"], "val_metrics": ev["metrics"]["val"],
            "pos_choices": spec["pos_choices"], "plus_r": ex["plus_r"],
            "neg_choices": spec["neg_choices"], "minus_r": ex["minus_r"],
        }
    return out


def _load_state() -> dict[str, Any]:
    if STATE_JSON.exists():
        return json.loads(STATE_JSON.read_text("utf-8"))
    return {
        "round": 0, "track_a": copy.deepcopy(R0_TRACK_A),
        "track_b": copy.deepcopy(R0_TRACK_B), "history": [],
    }


def _save_state(st: dict[str, Any]) -> None:
    STATE_JSON.write_text(json.dumps(st, indent=2), "utf-8")


def cmd_diagnose(r_num: int) -> None:
    """Write /tmp/apo_v2_diag_r<r>.json for Track A + Track B on val."""
    st, lookup = _load_state(), _load_v2_prompts()
    data = {"jigsaw": _load_ds("jigsaw"), "goemotions": _load_ds("goemotions")}
    diag = {
        "round": r_num,
        "track_a": {
            "jigsaw": _diag_track_a(
                data["jigsaw"], st["track_a"]["jigsaw"], lookup,
            ),
            "goemotions_anger": _diag_track_a(
                data["goemotions"], st["track_a"]["goemotions_anger"], lookup,
            ),
        },
        "track_b": _diag_track_b(data, st["track_b"], lookup),
    }
    p = Path(f"/tmp/apo_v2_diag_r{r_num}.json")
    p.write_text(json.dumps(diag, indent=2), "utf-8")
    print(f"Wrote {p}")


def _filter_valid_specs(
    cands: Sequence[dict[str, Any]], v5g: set[tuple[str, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok, rej = [], []
    for sp in cands:
        chk = check_choice_spec_lint(sp, v5g)
        (ok if chk["ok"] else rej).append(
            sp if chk["ok"] else {"name": sp.get("name"), "reason": chk}
        )
    return ok, rej


def _collect_uncached(
    cands: Sequence[dict[str, Any]], v5g: set[tuple[str, ...]],
    seen: set[str], out: list[str],
) -> None:
    ok, _ = _filter_valid_specs(cands, v5g)
    for sp in ok:
        for s in list(sp["pos_choices"]) + list(sp["neg_choices"]):
            if s not in seen:
                seen.add(s)
                out.append(s)


def cmd_prep_embed(r_next: int, prop_path: Path) -> None:
    """Validate proposals, reject lint/5g violations, emit uncached."""
    props = json.loads(prop_path.read_text("utf-8"))
    data = {"jigsaw": _load_ds("jigsaw"), "goemotions": _load_ds("goemotions")}
    prompts: list[str] = []
    seen = set(_load_v2_prompts().keys())
    for ds_k in ("jigsaw", "goemotions_anger"):
        v5 = data["jigsaw" if ds_k == "jigsaw" else "goemotions"]["v5g"]
        cands = props.get("track_a", {}).get(ds_k, [])
        _collect_uncached(cands, v5, seen, prompts)
    for tid, cands in props.get("track_b", {}).items():
        v5 = data["jigsaw" if tid.startswith("jigsaw") else "goemotions"]["v5g"]
        _collect_uncached(cands, v5, seen, prompts)
    out_p = Path(f"/tmp/apo_v2_prompts_r{r_next}.json")
    out_p.write_text(json.dumps({"prompts": prompts}, indent=2), "utf-8")
    print(f"Prepared {len(prompts)} uncached prompts in {out_p}")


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


def _try_accept_spec(
    d: dict[str, Any], cur: list[dict[str, Any]], sp: dict[str, Any],
    base_state: tuple[np.ndarray, float, float],
    lookup: dict[str, np.ndarray],
) -> tuple[bool, tuple[np.ndarray, float, float], dict[str, Any] | None]:
    bp, bf1, bpr = base_state
    trial = _trial_specs(cur, sp)
    ev = _eval_track_a(d, trial, lookup, eval_test=False)
    vp = ev["tree"]["preds"][d["sp"] == 1]
    flips = compute_flip_matrix(d["y"][d["sp"] == 1], bp, vp)
    vm = ev["tree"]["metrics"]["val"]
    f1_n, pr_n = float(vm["f1"] or 0.0), float(vm["precision"] or 0.0)
    gain = f1_n > bf1 or (pr_n > bpr + 0.005 and f1_n >= bf1 - 0.002)
    if flips["net_flips"] >= 1 and gain:
        rec = {
            "name": sp["name"], "flips": flips, "val_f1": f1_n,
            "val_precision": pr_n, "val_neg_recall": vm["neg_recall"],
        }
        return True, (vp, f1_n, pr_n), rec
    return False, base_state, None


def _select_track_a_round(
    d: dict[str, Any], cur_specs: list[dict[str, Any]],
    cands: list[dict[str, Any]], lookup: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok_cands, rej = _filter_valid_specs(cands, d["v5g"])
    cur = list(cur_specs)
    b_ev = _eval_track_a(d, cur, lookup, eval_test=False)
    b_vm = b_ev["tree"]["metrics"]["val"]
    b_st = (
        b_ev["tree"]["preds"][d["sp"] == 1],
        float(b_vm["f1"] or 0.0), float(b_vm["precision"] or 0.0),
    )
    acc: list[dict[str, Any]] = []
    for sp in ok_cands:
        hit, b_st, rec = _try_accept_spec(d, cur, sp, b_st, lookup)
        if hit and rec is not None:
            cur = _trial_specs(cur, sp)
            acc.append(rec)
    return cur, acc + ([{"rejected": rej}] if rej else [])


def _select_track_b_round(
    data: dict[str, Any], cur_tb: dict[str, dict[str, Any]],
    props_tb: dict[str, list[dict[str, Any]]], lookup: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    new_tb, log = copy.deepcopy(cur_tb), {}
    for tgt in TRACK_B_TARGETS:
        tid, d = tgt["id"], data[tgt["ds"]]
        best_sp = new_tb[tid]
        b_ev, wf, y, X_emb = _eval_tb_target(data, tgt, best_sp, lookup)
        best_cos = b_ev["cos_fit"]
        ok_c, _ = _filter_valid_specs(props_tb.get(tid, []), d["v5g"])
        for cand in ok_c:
            c_ev, _, _, _ = _eval_tb_target(data, tgt, cand, lookup)
            if c_ev["cos_fit"] > best_cos:
                best_cos, best_sp = c_ev["cos_fit"], cand
        new_tb[tid] = best_sp
        log[tid] = {"cos_fit": best_cos, "accepted": best_sp != cur_tb[tid]}
    return new_tb, log


def cmd_select(r_next: int, prop_path: Path) -> None:
    """Apply dual-gate Track A + monotonic Track B selection."""
    st, lookup = _load_state(), _load_v2_prompts()
    props = json.loads(prop_path.read_text("utf-8"))
    data = {"jigsaw": _load_ds("jigsaw"), "goemotions": _load_ds("goemotions")}
    ta_log: dict[str, Any] = {}
    for ds_k in ("jigsaw", "goemotions_anger"):
        d = data["jigsaw" if ds_k == "jigsaw" else "goemotions"]
        cands = props.get("track_a", {}).get(ds_k, [])
        st["track_a"][ds_k], ta_log[ds_k] = _select_track_a_round(
            d, st["track_a"][ds_k], cands, lookup,
        )
    st["track_b"], tb_log = _select_track_b_round(
        data, st["track_b"], props.get("track_b", {}), lookup,
    )
    st["round"] = r_next
    st["history"].append({"round": r_next, "track_a_accepted": ta_log,
                          "track_b": tb_log})
    _save_state(st)
    print(f"Round {r_next} selected & saved to {STATE_JSON}")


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


def _eval_final_ds(
    ds_k: str, d: dict[str, Any], specs10: Sequence[dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    ev0 = _eval_track_a(d, R0_TRACK_A[ds_k], lookup, eval_test=True)
    ev10 = _eval_track_a(d, specs10, lookup, eval_test=True)
    s0 = _build_schema(R0_TRACK_A[ds_k], lookup)
    s10 = _build_schema(specs10, lookup)
    sp2a = bench_stage2a(s0, s10, d["b"]["txt"], d["b"]["meta"])
    sp2b = bench_cel_speed(
        ev10["tree"]["cel"], ev10["tree"]["op_params"],
        ev10["X"], ev10["names"], d["sp"] == 2,
    )
    return {
        "r0_linear": ev0["lin"]["metrics"], "r0_tree": ev0["tree"]["metrics"],
        "r10_linear": ev10["lin"]["metrics"],
        "r10_tree": ev10["tree"]["metrics"],
        "speed": {**sp2a, **sp2b},
        "cel_expr": ev10["tree"]["cel"].cel_expr,
    }


def _print_summary(res: dict[str, Any]) -> None:
    print("=" * 78)
    print("APO v2 10-Round Positive-Choice Summary (Locked Test Split)")
    print("-" * 78)
    hdr = (
        f"{'Dataset/Stage':<20} {'F1':>6} {'Prec':>6} {'Rec':>6} "
        f"{'TNR':>6} {'HP-F1':>6} {'ROC':>6}"
    )
    print(hdr)
    for ds, v in res["final_test"].items():
        for stg in ("r0_linear", "r10_linear", "r0_tree", "r10_tree"):
            te = v[stg]["test"]
            hpv = te.get("hp_f1")
            hp = f"{hpv:.4f}" if hpv is not None else "   N/A"
            print(
                f"{ds[:10]}/{stg:<9} {te['f1']:.4f} {te['precision']:.4f} "
                f"{te['recall']:.4f} {te['neg_recall']:.4f} {hp:>6} "
                f"{te['roc_auc']:.4f}"
            )
    print("-" * 78)


def _eval_tb_final(
    data: dict[str, Any], tb_specs: dict[str, dict[str, Any]],
    lookup: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tgt in TRACK_B_TARGETS:
        ev, _, _, _ = _eval_tb_target(
            data, tgt, tb_specs[tgt["id"]], lookup, eval_test=True,
        )
        out[tgt["id"]] = {"cos_fit": ev["cos_fit"], "metrics": ev["metrics"]}
    return out


def cmd_finalize() -> None:
    """Evaluate R0..R10 on locked Test split, benchmark C99 CEL, save."""
    st, lookup = _load_state(), _load_v2_prompts()
    data = {"jigsaw": _load_ds("jigsaw"), "goemotions": _load_ds("goemotions")}
    ft = {
        k: _eval_final_ds(
            k, data["jigsaw" if k == "jigsaw" else "goemotions"],
            st["track_a"][k], lookup,
        )
        for k in ("jigsaw", "goemotions_anger")
    }
    res = {
        "rounds": st["history"], "final_test": ft,
        "track_b_final": _eval_tb_final(data, st["track_b"], lookup),
        "frozen_r10_specs": {
            "track_a": st["track_a"], "track_b": st["track_b"],
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), "utf-8")
    _print_summary(res)


def main() -> None:
    """CLI entry point for diagnose / prep_embed / select / finalize."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="finalize")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--proposals", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "diagnose":
        cmd_diagnose(args.round)
    elif args.mode == "prep_embed":
        cmd_prep_embed(args.round, args.proposals)
    elif args.mode == "select":
        cmd_select(args.round, args.proposals)
    else:
        cmd_finalize()


if __name__ == "__main__":
    main()
