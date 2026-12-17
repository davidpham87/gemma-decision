"""Iterative Loss-Guided APO (R0->R5) on full Jigsaw & GoEmotions Anger."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import (
    _entry_to_spec,
    bench_cel_speed,
    build_prompt_score_matrix,
    carve_train_val_test,
    clean_binary_metrics,
    goemotions_targets,
    load_dataset_bundle,
    verify_binary_tree_cel_parity,
    verify_split_disjointness,
)
from scripts._loss_apo_engine import (
    check_abstraction_lint,
    compute_flip_matrix,
    error_slice_auc,
    evaluate_candidate_on_loss,
    extract_error_slices,
    fit_eval_linear_apo,
    greedy_select_candidates,
)
from scripts._loss_apo_ja_specs import (
    DATASET_ROUNDS_RAW,
    get_round_specs,
    round_prompt_list,
)
from scripts._mmsd2_tree_cel import (
    build_prompt_lookup,
    compile_specs_to_schema,
    eval_schema_scores,
)

DATA_ROOT = ROOT / "data" / "full_256d_int8"
OUT_JSON = ROOT / "results" / "benchmark_loss_apo_jigsaw_anger.json"


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 5]) for i in range(max(0, len(words) - 4))}


def _verify_round_abstraction(ds: str, val_5g: set[tuple[str, ...]]) -> None:
    for r_num in sorted(DATASET_ROUNDS_RAW[ds]):
        for p in round_prompt_list(ds, r_num):
            chk = check_abstraction_lint(p)
            if not chk["ok"]:
                raise ValueError(f"{ds} R{r_num} lint failed: {chk}")
            if val_5g and (_word_5grams(p) & val_5g):
                raise ValueError(f"{ds} R{r_num} 5-gram overlap: {p}")


def _load_val_5grams(ds: str) -> set[tuple[str, ...]]:
    vp = DATA_ROOT / ds / "val_texts.json"
    if not vp.exists():
        return set()
    texts = json.loads(vp.read_text("utf-8"))["texts"]
    out: set[tuple[str, ...]] = set()
    for t in texts:
        out.update(_word_5grams(t))
    return out


def _load_ds_bundle(ds: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    b = load_dataset_bundle(ds, DATA_ROOT)
    lp = DATA_ROOT / ds / "loss_apo_prompts_256d_int8.npz"
    with np.load(lp, allow_pickle=False) as z:
        b["prompts"] = {
            **b["prompts"],
            **build_prompt_lookup(z["keys"], z["embs_f32"]),
        }
    if ds == "jigsaw":
        y = b["labels"]
        sp = carve_train_val_test(y, 0.10, 0.10, 42)
    else:
        _, y = goemotions_targets(b["labels_28"])
        sp = b["splits"]
    return b, y, sp


def _select_balanced_tree(
    X: np.ndarray, y: np.ndarray, sp: np.ndarray,
) -> tuple[int, str | None, DecisionTreeClassifier]:
    tr, va = sp == 0, sp == 1
    best: tuple[float, int, str | None, Any] = (-1.0, 3, None, None)
    for d in (3, 4, 5, 6):
        for cw in (None, "balanced"):
            clf = DecisionTreeClassifier(
                max_depth=d, min_samples_leaf=20,
                class_weight=cw, random_state=42,
            ).fit(X[tr], y[tr])
            f1_v = float(
                clean_binary_metrics(y[va], clf.predict(X[va]))["f1"] or 0
            )
            if f1_v > best[0]:
                best = (f1_v, d, cw, clf)
    assert best[3] is not None
    return best[1], best[2], best[3]


def fit_eval_balanced_tree_cel(
    X: np.ndarray, feature_names: Sequence[str], y: np.ndarray,
    sp: np.ndarray, eval_test: bool = False,
) -> dict[str, Any]:
    """Tune (depth, class_weight) on val, compile C99 CEL, verify 5-backend."""
    best_d, best_cw, clf = _select_balanced_tree(X, y, sp)
    cel, op_p, y_c = verify_binary_tree_cel_parity(clf, X, feature_names)
    probs = clf.predict_proba(X)[:, 1].astype(np.float32)
    act = (("train", 0), ("val", 1), ("test", 2))[: 3 if eval_test else 2]
    metrics = {
        sn: clean_binary_metrics(
            y[sp == i], y_c[sp == i], y_score=probs[sp == i], hp_pred=None,
        )
        for sn, i in act
    }
    return {
        "best_depth": best_d, "class_weight": best_cw, "cel": cel,
        "op_params": op_p, "preds": y_c, "probs": probs, "metrics": metrics,
    }


def _round_cand_matrix(
    ds: str, r_num: int, b: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    spec_map = get_round_specs(ds, r_num)
    specs = [_entry_to_spec(k, v, b["prompts"]) for k, v in spec_map.items()]
    sd = eval_schema_scores(compile_specs_to_schema(specs, dim=256), b["txt"])
    cnames = list(sd.keys())
    mat = np.ascontiguousarray(
        np.column_stack([sd[k] for k in cnames]), dtype=np.float32,
    )
    return mat, cnames


def _score_cands(
    X_cur: np.ndarray, C: np.ndarray, cnames: Sequence[str],
    y: np.ndarray, sp: np.ndarray, lin_prev: dict[str, Any],
) -> list[dict[str, Any]]:
    tr, va = sp == 0, sp == 1
    sl = extract_error_slices(
        y, lin_prev["preds"], y_score=lin_prev["scores"], mask=va,
    )
    rows: list[dict[str, Any]] = []
    for j, cname in enumerate(cnames):
        auc = error_slice_auc(C[:, j], sl["fp_idx"], sl["fn_idx"])
        ev = evaluate_candidate_on_loss(
            X_cur, C[:, j], y, tr, va,
            lin_prev["preds"][va], reg_c=lin_prev["best_c"],
        )
        rows.append({
            "name": cname, "error_slice_auc": auc,
            "delta_f1": ev["delta_f1"], **ev["flips"],
        })
    return rows


def _step_round(
    ds: str, r_num: int, b: dict[str, Any], y: np.ndarray, sp: np.ndarray,
    X_prev: np.ndarray, names_prev: list[str], lin_prev: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, Any], dict[str, Any]]:
    tr, va = sp == 0, sp == 1
    C, cnames = _round_cand_matrix(ds, r_num, b)
    ceval = _score_cands(X_prev, C, cnames, y, sp, lin_prev)
    gs = greedy_select_candidates(
        X_prev, C, cnames, y, tr, va,
        reg_c=lin_prev["best_c"], min_net_flips=1, max_select=8,
    )
    X_new = gs["X_expanded"]
    lin_new = fit_eval_linear_apo(X_new, y, sp, eval_test=False)
    inf = {
        "round": r_num, "selected": gs["selected_names"],
        "greedy_history": gs["history"], "cand_eval": ceval,
    }
    return X_new, names_prev + gs["selected_names"], lin_new, inf


def _run_discovery(
    ds: str, b: dict[str, Any], y: np.ndarray, sp: np.ndarray,
) -> tuple[list[np.ndarray], list[list[str]], list[dict[str, Any]]]:
    X0, names0, _, _ = build_prompt_score_matrix(ds, b["txt"], b["prompts"])
    lin = fit_eval_linear_apo(X0, y, sp, eval_test=False)
    Xs, nms = [X0], [names0]
    info: list[dict[str, Any]] = [{"round": 0, "selected": [], "cand_eval": []}]
    for r_num in sorted(DATASET_ROUNDS_RAW[ds]):
        Xn, nn, lin, inf = _step_round(
            ds, r_num, b, y, sp, Xs[-1], nms[-1], lin,
        )
        Xs.append(Xn)
        nms.append(nn)
        info.append(inf)
    return Xs, nms, info


def _eval_one_locked(
    r: int, X: np.ndarray, names: list[str], inf: dict[str, Any],
    y: np.ndarray, sp: np.ndarray,
    prev_va: np.ndarray | None, prev_te: np.ndarray | None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    va, te = sp == 1, sp == 2
    lin = fit_eval_linear_apo(X, y, sp, eval_test=True)
    tree = fit_eval_balanced_tree_cel(X, names, y, sp, eval_test=True)
    p_va, p_te = lin["preds"][va], lin["preds"][te]
    fl_va = compute_flip_matrix(y[va], prev_va, p_va) if r > 0 else None
    fl_te = compute_flip_matrix(y[te], prev_te, p_te) if r > 0 else None
    row = {
        "round": r, "n_features": len(names), "selected": inf["selected"],
        "linear": lin["metrics"], "best_c": lin["best_c"],
        "tree_cel": tree["metrics"], "tree_depth": tree["best_depth"],
        "tree_class_weight": tree["class_weight"],
        "val_flips_vs_prev": fl_va, "test_flips_vs_prev": fl_te,
    }
    return row, p_va, p_te, {"tree": tree, "X": X, "names": names}


def _eval_locked_all(
    y: np.ndarray, sp: np.ndarray, Xs: list[np.ndarray],
    nms: list[list[str]], info: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    va, te = sp == 1, sp == 2
    rows, p_vas, p_tes, last = [], [], [], {}
    for r, (X, names, inf) in enumerate(zip(Xs, nms, info)):
        pv = p_vas[-1] if r > 0 else None
        pt = p_tes[-1] if r > 0 else None
        row, p_va, p_te, last = _eval_one_locked(
            r, X, names, inf, y, sp, pv, pt,
        )
        rows.append(row)
        p_vas.append(p_va)
        p_tes.append(p_te)
    return rows, {
        "cum_val": compute_flip_matrix(y[va], p_vas[0], p_vas[-1]),
        "cum_test": compute_flip_matrix(y[te], p_tes[0], p_tes[-1]),
        **last,
    }


def _load_pro_diagnoses(ds: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for src_r in (1, 3, 4, 5):
        p = Path(f"/tmp/pro_proposals_{ds}_r{src_r}.json")
        if p.exists():
            d = json.loads(p.read_text("utf-8"))
            out.append({
                "target_round": d.get("target_round"),
                "fp_diagnoses": d.get("fp_diagnoses", []),
                "fn_diagnoses": d.get("fn_diagnoses", []),
                "refined_subquestions": d.get("refined_subquestions", []),
            })
    return out


def _run_dataset(ds: str) -> dict[str, Any]:
    _verify_round_abstraction(ds, _load_val_5grams(ds))
    b, y, sp = _load_ds_bundle(ds)
    sp_info = verify_split_disjointness(sp)
    Xs, nms, info = _run_discovery(ds, b, y, sp)
    rows, tail = _eval_locked_all(y, sp, Xs, nms, info)
    t_cel, t_op = tail["tree"]["cel"], tail["tree"]["op_params"]
    speed = bench_cel_speed(t_cel, t_op, tail["X"], tail["names"], sp == 2)
    return {
        "dataset": "jigsaw" if ds == "jigsaw" else "goemotions_anger",
        "splits": sp_info,
        "rounds": rows,
        "discovery_details": info,
        "pro_diagnoses": _load_pro_diagnoses(ds),
        "cumulative_flips": {"val": tail["cum_val"], "test": tail["cum_test"]},
        "speed_stage2b": speed,
    }


def _fmt_hp(m: dict[str, float | None]) -> str:
    return f"{m['hp_f1']:.4f}" if m["hp_f1"] is not None else "   N/A"


def _fmt_flip(tag: str, fl: dict[str, int]) -> str:
    return (
        f"  {tag:<12} FP->TN={fl['fp_flips']:>3} FN->TP={fl['fn_flips']:>3} "
        f"Reg={fl['regressions']:>3} Net={fl['net_flips']:>+4}"
    )


def _print_ds_hdr(rep: dict[str, Any]) -> None:
    sp, ds = rep["splits"], rep["dataset"]
    hdr = f"{ds} (Tr={sp['train']:,} | Va={sp['val']:,} | Te={sp['test']:,})"
    print(f"\n{'='*78}\n{hdr}")
    print(
        f"{'-'*78}\n{'Rnd':<3} {'Split':<5} {'LinF1':>6} {'Acc':>6} "
        f"{'Prec':>6} {'Rec':>6} {'ROC':>6} {'HP-F1':>6} "
        f"{'TreeF1':>6} {'Gap':>6}"
    )


def _print_ds_table(rep: dict[str, Any]) -> None:
    _print_ds_hdr(rep)
    for r in rep["rounds"]:
        for sn in ("val", "test"):
            m, tm = r["linear"][sn], r["tree_cel"][sn]
            gap = r["linear"]["val"]["f1"] - r["linear"]["test"]["f1"]
            g_s = f"{gap:>+6.3f}" if sn == "test" else "      "
            print(
                f"R{r['round']:<2} {sn:<5} {m['f1']:.4f} {m['acc']:.4f} "
                f"{m['precision']:.4f} {m['recall']:.4f} {m['roc_auc']:.4f} "
                f"{_fmt_hp(m)} {tm['f1']:.4f} {g_s}"
            )


def _print_ds_flips(rep: dict[str, Any]) -> None:
    print("-" * 78 + f"\nFLIP ACCOUNTING ({rep['dataset']}):")
    for r in rep["rounds"][1:]:
        rn = r["round"]
        print(_fmt_flip(f"R{rn-1}->R{rn} Val :", r["val_flips_vs_prev"]))
        print(_fmt_flip(f"R{rn-1}->R{rn} Test:", r["test_flips_vs_prev"]))
    print(_fmt_flip("R0->R5 Val :", rep["cumulative_flips"]["val"]))
    print(_fmt_flip("R0->R5 Test:", rep["cumulative_flips"]["test"]))
    sp = rep["speed_stage2b"]
    cp = sp["stage2b_celpy_200"]
    np_s, cm = sp["stage2b_numpy_all"], sp["stage2b_c_mat_all"]
    print(
        f"Stage-2b celpy: {cp['docs_s']:.1f}/s | NumPy: {np_s['m_docs_s']:.2f}"
        f"M/s | C99Mat: {cm['m_docs_s']:.2f}M/s\n" + "=" * 78
    )


def main() -> None:
    """Run full R0->R5 loss-guided APO on jigsaw & goemotions_anger."""
    reports = [_run_dataset("jigsaw"), _run_dataset("goemotions")]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"datasets": reports}, indent=2), "utf-8")
    for rep in reports:
        _print_ds_table(rep)
        _print_ds_flips(rep)


if __name__ == "__main__":
    main()
