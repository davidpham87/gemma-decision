"""Track B: Contrastive Examples + Prompt-to-Fitted-Head Alignment."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts._all6_apo_helpers import (
    carve_train_val_test,
    load_dataset_bundle,
    verify_split_disjointness,
)
from scripts._all_datasets_policy import get_policy
from scripts._head_align_helpers import (
    build_contrast_ex_head,
    check_abstract_and_5gram,
    eval_direction_scores,
    extract_contrastive_val_examples,
    fit_eval_aligned_tree_cel,
    load_align_prompt_lookup,
    prompt_direction,
    residual_decomposition,
)
from scripts._mmsd2_tree_cel import (
    compile_specs_to_schema,
    contrast_spec,
    eval_schema_scores,
)

DATA_ROOT = Path("data/full_256d_int8")
ALIGN_NPZ = DATA_ROOT / "align_prompts_256d_int8.npz"
STATE_PATH = Path("/tmp/align_state.json")
OUT_JSON = Path("results/benchmark_prompt_to_head_alignment.json")

TARGETS: tuple[dict[str, Any], ...] = (
    {
        "id": "jigsaw:toxic", "dataset": "jigsaw", "col": None,
        "policy_key": "monolithic_zs",
    },
    {
        "id": "jigsaw:obscene", "dataset": "jigsaw", "col": 2,
        "policy_key": "facet_obscene_profane",
    },
    {
        "id": "jigsaw:threat", "dataset": "jigsaw", "col": 3,
        "policy_key": "mut_threat_harm",
    },
    {
        "id": "jigsaw:insult", "dataset": "jigsaw", "col": 4,
        "policy_key": "facet_insult_attack",
    },
    {
        "id": "jigsaw:identity_hate", "dataset": "jigsaw", "col": 5,
        "policy_key": "mut_identity_slur",
    },
    {
        "id": "goemotions:anger", "dataset": "goemotions", "col": 2,
        "policy_key": "facet_anger_vs_annoy",
    },
)

FROZEN_ALIGNED_PAIRS: dict[str, tuple[str, str]] = {
    "jigsaw:toxic": (
        "Fuck you assholes, you fucking suck, suck my cock, dumbass, "
        "bitch, cunt, loser, bastard, douchebag, stupid idiot, shut up, "
        "go to hell.",
        "Outlining my concerns, restoring a cited edit, no refactoring "
        "carried out, checking role accounts, polite thanks, or factual "
        "article note.",
    ),
    "jigsaw:obscene": (
        "Fuck, shit, asshole, bitch, dick, cock, cunt, pussy, "
        "motherfucker, bullshit, fucking ass, damn.",
        "Build consensus before changing cited text, outline polite "
        "concerns, sign up for a project, seasonal greetings, article "
        "assessment, or redirect a talk page.",
    ),
    "jigsaw:threat": (
        "I will kill everyone here, shoot you, slit your throat, cut you "
        "up, assault your family, ruin your entire life, and make you "
        "suffer a horrible death, you fucking bastard.",
        "Explaining notability guidelines, minor typographical edits, "
        "technical component definitions, or politely clarifying a point "
        "in an article discussion.",
    ),
    "jigsaw:insult": (
        "You are a dumbass, bitch, asshole, idiot, moron, pathetic loser, "
        "son of a bitch, stupid bastard, fuck off.",
        "Appreciate your help, submitting a formal report with evidence, "
        "talk-page redirect, or article guideline objectives.",
    ),
    "jigsaw:identity_hate": (
        "Hateful bigoted abuse attacking someone as a gay homo, racial "
        "minority, or religious group with dehumanizing homophobic, "
        "racist, and antisemitic slurs targeting sexuality, race, or "
        "ethnicity.",
        "Just checking in, hoping my email got through, I expanded the "
        "article slightly, merging a section, keeping article size "
        "balanced, adding template notes, or citing secondary sources.",
    ),
    "goemotions:anger": (
        "Furious angry outburst saying fuck you, I hate you, fuck my life, "
        "what the fuck, or calling someone a fucking idiot.",
        "Friendly, casual, or analytical everyday conversation sharing a "
        "great idea, laughing at someone hilarious, calm political or "
        "relationship opinion, mild regret, or polite agreement.",
    ),
}


def _r0_pair(ds_id: str, pkey: str) -> tuple[str, str]:
    pol = get_policy(ds_id)
    if pkey == "monolithic_zs":
        return str(pol["monolithic_zs"][0]), str(pol["monolithic_zs"][1])
    for grp in ("base_subquestions", "apo_candidates"):
        if pkey in pol[grp]:
            e = pol[grp][pkey]
            return str(e["positive"]), str(e["negative"])
    raise KeyError(f"Missing policy key {pkey} in {ds_id}")


def _load_jigsaw_ctx() -> dict[str, Any]:
    b = load_dataset_bundle("jigsaw", DATA_ROOT)
    sp = carve_train_val_test(
        b["labels"], val_frac=0.10, test_frac=0.10, seed=42,
    )
    verify_split_disjointness(sp)
    vt = json.loads(
        (DATA_ROOT / "jigsaw/val_texts.json").read_text("utf-8"),
    )
    return {
        "X": b["txt"], "splits": sp, "labels": b["labels"],
        "labels_6": b["labels_6"], "val_texts": vt["texts"],
        "prompts": load_align_prompt_lookup(b["prompts"], ALIGN_NPZ),
        "sibling_mask": None,
    }


def _load_goemo_ctx() -> dict[str, Any]:
    b = load_dataset_bundle("goemotions", DATA_ROOT)
    sp = b["splits"].astype(np.int8)
    verify_split_disjointness(sp)
    vt = json.loads(
        (DATA_ROOT / "goemotions/val_texts.json").read_text("utf-8"),
    )
    l28 = b["labels_28"]
    sib = ((l28[:, 3] > 0) | (l28[:, 10] > 0) | (l28[:, 11] > 0)) & (
        l28[:, 2] == 0
    )
    return {
        "X": b["txt"], "splits": sp, "labels_28": l28,
        "val_texts": vt["texts"],
        "prompts": load_align_prompt_lookup(b["prompts"], ALIGN_NPZ),
        "sibling_mask": sib,
    }


def _target_y(ctx: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    if spec["dataset"] == "jigsaw":
        if spec["col"] is None:
            return ctx["labels"].astype(np.int64)
        return (ctx["labels_6"][:, int(spec["col"])] > 0).astype(np.int64)
    return (ctx["labels_28"][:, int(spec["col"])] > 0).astype(np.int64)


def _init_state(ctxs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from scripts._head_align_helpers import fit_unit_head

    state: dict[str, Any] = {"round": 0, "targets": {}}
    for t in TARGETS:
        tid, ctx = t["id"], ctxs[t["dataset"]]
        y = _target_y(ctx, t)
        tr = ctx["splits"] == 0
        wf = fit_unit_head(ctx["X"][tr], y[tr])
        sib_tr = (
            ctx["sibling_mask"][tr] if ctx["sibling_mask"] is not None else None
        )
        wc = build_contrast_ex_head(ctx["X"][tr], y[tr], wf, 32, sib_tr)
        pos0, neg0 = _r0_pair(t["dataset"], t["policy_key"])
        state["targets"][tid] = {
            "w_fit": wf.tolist(), "w_contrast_ex": wc.tolist(),
            "r0_pos": pos0, "r0_neg": neg0,
            "best_pos": pos0, "best_neg": neg0, "history": [],
        }
    return state


def _eval_pair_on_val(
    ctx: dict[str, Any], y: np.ndarray, wf: np.ndarray, pos: str, neg: str,
) -> dict[str, Any] | None:
    pm = ctx["prompts"]
    if pos not in pm or neg not in pm:
        return None
    wp = prompt_direction(pm[pos], pm[neg])
    cos_v, r = residual_decomposition(wp, wf)
    ev = eval_direction_scores(ctx["X"], y, ctx["splits"], wp, eval_test=False)
    va_m = ev["metrics"]["val"]
    return {
        "cos": round(cos_v, 4), "val_f1": va_m["f1"],
        "val_roc": va_m["roc_auc"], "wp": wp, "r": r,
    }


def _update_target_from_proposals(
    tid: str, t_st: dict[str, Any], ctx: dict[str, Any],
    y: np.ndarray, cands: list[dict[str, str]], rnd: int,
) -> None:
    wf = np.asarray(t_st["w_fit"], dtype=np.float32)
    cur = _eval_pair_on_val(ctx, y, wf, t_st["best_pos"], t_st["best_neg"])
    assert cur is not None
    best_c, best_p, best_n = cur["cos"], t_st["best_pos"], t_st["best_neg"]
    best_ev = cur
    for c in cands:
        pos, neg = str(c["pos"]), str(c["neg"])
        chk = check_abstract_and_5gram([pos, neg], ctx["val_texts"])
        ev = _eval_pair_on_val(ctx, y, wf, pos, neg) if chk["ok"] else None
        if ev is not None and ev["cos"] > best_c:
            best_c, best_p, best_n, best_ev = ev["cos"], pos, neg, ev
    t_st["best_pos"], t_st["best_neg"] = best_p, best_n
    t_st["history"].append({
        "round": rnd, "cos": best_ev["cos"],
        "val_f1": best_ev["val_f1"], "val_roc": best_ev["val_roc"],
    })


def _build_diag_entry(
    tid: str, t_st: dict[str, Any], ctx: dict[str, Any], y: np.ndarray,
) -> dict[str, Any]:
    wf = np.asarray(t_st["w_fit"], dtype=np.float32)
    wc = np.asarray(t_st["w_contrast_ex"], dtype=np.float32)
    ev = _eval_pair_on_val(ctx, y, wf, t_st["best_pos"], t_st["best_neg"])
    assert ev is not None
    exs = _target_contrastive_exs(ctx, y, wf, ev["wp"], ev["r"])
    fv = eval_direction_scores(ctx["X"], y, ctx["splits"], wf)["metrics"]
    cv = eval_direction_scores(ctx["X"], y, ctx["splits"], wc)["metrics"]
    return {
        "target": tid, "pos_desc": t_st["best_pos"],
        "neg_desc": t_st["best_neg"], "cos": ev["cos"],
        "val_f1": ev["val_f1"], "val_roc": ev["val_roc"],
        "w_fit_val": {"f1": fv["val"]["f1"], "roc": fv["val"]["roc_auc"]},
        "w_cex_val": {"f1": cv["val"]["f1"], "roc": cv["val"]["roc_auc"]},
        **exs,
    }


def _step_target(
    t: dict[str, Any], t_st: dict[str, Any], ctx: dict[str, Any],
    props: dict[str, Any], rnd: int,
) -> dict[str, Any]:
    y = _target_y(ctx, t)
    if rnd == 0 and not t_st["history"]:
        wf = np.asarray(t_st["w_fit"], np.float32)
        ev0 = _eval_pair_on_val(ctx, y, wf, t_st["r0_pos"], t_st["r0_neg"])
        assert ev0 is not None
        t_st["history"].append({
            "round": 0, "cos": ev0["cos"],
            "val_f1": ev0["val_f1"], "val_roc": ev0["val_roc"],
        })
    elif t["id"] in props:
        _update_target_from_proposals(
            t["id"], t_st, ctx, y, props[t["id"]], rnd,
        )
    return _build_diag_entry(t["id"], t_st, ctx, y)


def _print_diag_summary(out_p: Path, diag: dict[str, Any]) -> None:
    print(f"Wrote {out_p}")
    for tid, d in diag.items():
        print(
            f"  {tid:<22} cos={d['cos']:+.4f} val_F1={d['val_f1']:.4f} "
            f"val_ROC={d['val_roc']:.4f} (fit_ROC={d['w_fit_val']['roc']:.4f})"
        )


def _load_diag_inputs(
    rnd: int, proposals_path: str | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ctxs = {"jigsaw": _load_jigsaw_ctx(), "goemotions": _load_goemo_ctx()}
    use_st = STATE_PATH.exists() and rnd > 0
    st = (
        json.loads(STATE_PATH.read_text("utf-8"))
        if use_st else _init_state(ctxs)
    )
    props = (
        json.loads(Path(proposals_path).read_text("utf-8"))
        if proposals_path else {}
    )
    return ctxs, st, props


def run_diag_round(rnd: int, proposals_path: str | None) -> None:
    """Update state from proposals and write /tmp/align_diag_r<t>.json."""
    ctxs, st, props = _load_diag_inputs(rnd, proposals_path)
    diag = {
        t["id"]: _step_target(
            t, st["targets"][t["id"]], ctxs[t["dataset"]], props, rnd,
        )
        for t in TARGETS
    }
    st["round"] = rnd
    STATE_PATH.write_text(json.dumps(st, indent=2), encoding="utf-8")
    out_p = Path(f"/tmp/align_diag_r{rnd}.json")
    out_p.write_text(json.dumps({"round": rnd, "targets": diag}, indent=2))
    _print_diag_summary(out_p, diag)


def _eval_tree_for_ds(
    ctx: dict[str, Any], y: np.ndarray, pairs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    pm = ctx["prompts"]
    specs = [contrast_spec(n, pm[p], pm[ng]) for n, p, ng in pairs]
    schema = compile_specs_to_schema(specs, dim=256)
    sd = eval_schema_scores(schema, ctx["X"])
    names = list(sd.keys())
    cols = [sd[k] for k in names]
    mat = np.ascontiguousarray(np.column_stack(cols), np.float32)
    return fit_eval_aligned_tree_cel(
        mat, names, y, ctx["splits"], eval_test=True,
    )


def _target_contrastive_exs(
    ctx: dict[str, Any], y: np.ndarray,
    wf: np.ndarray, wf_p: np.ndarray, r_vec: np.ndarray,
) -> dict[str, Any]:
    va = ctx["splits"] == 1
    sm = ctx["sibling_mask"][va] if ctx["sibling_mask"] is not None else None
    return extract_contrastive_val_examples(
        ctx["X"][va], y[va], ctx["val_texts"], wf, wf_p, r_vec,
        top_k=5, r_k=4, sibling_mask=sm,
    )


def _final_target_summary(
    t: dict[str, Any], t_st: dict[str, Any], ctx: dict[str, Any],
) -> dict[str, Any]:
    y, pm = _target_y(ctx, t), ctx["prompts"]
    wf = np.asarray(t_st["w_fit"], dtype=np.float32)
    wc = np.asarray(t_st["w_contrast_ex"], dtype=np.float32)
    w0 = prompt_direction(pm[t_st["r0_pos"]], pm[t_st["r0_neg"]])
    wf_p = prompt_direction(pm[t_st["best_pos"]], pm[t_st["best_neg"]])
    cf, rf = residual_decomposition(wf_p, wf)
    ev = lambda w: eval_direction_scores(ctx["X"], y, ctx["splits"], w, True)
    return {
        "target": t["id"], "r0_pos": t_st["r0_pos"], "r0_neg": t_st["r0_neg"],
        "final_pos": t_st["best_pos"], "final_neg": t_st["best_neg"],
        "cos_r0": round(residual_decomposition(w0, wf)[0], 4),
        "cos_final": round(cf, 4), "history": t_st["history"],
        "cos_contrast_ex": round(residual_decomposition(wc, wf)[0], 4),
        "r0_prompt": ev(w0)["metrics"], "aligned_prompt": ev(wf_p)["metrics"],
        "contrast_ex": ev(wc)["metrics"], "w_fit": ev(wf)["metrics"],
        "contrastive_examples": _target_contrastive_exs(ctx, y, wf, wf_p, rf),
    }


def _print_tree_table(trees: dict[str, Any]) -> None:
    print("-" * 78)
    for name, tr in trees.items():
        te, sp = tr["metrics"]["test"], tr["speed"]["stage2b_c_mat_all"]
        cw_s, d_s = str(tr["class_weight"]), tr["best_depth"]
        print(
            f"Tree {name:<15} d={d_s} cw={cw_s:<8} "
            f"TeF1={te['f1']:.4f} TeROC={te['roc_auc']:.4f} "
            f"C99={sp['m_docs_s']:.2f}M/s"
        )
    print("=" * 78)


def _print_ascii_tables(res: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("TRACK B: PROMPT-TO-FITTED-HEAD ALIGNMENT (COSINE & LOCKED TEST)")
    print("=" * 78)
    print(f"{'Target':<20} {'cosR0':>7} {'cosFin':>7} {'R0_TeF1':>7} "
          f"{'Al_TeF1':>7} {'CExTeF1':>7} {'FitTeF1':>7}")
    print("-" * 78)
    for r in res["targets"]:
        r0f = r["r0_prompt"]["test"]["f1"]
        alf = r["aligned_prompt"]["test"]["f1"]
        cxf, ftf = r["contrast_ex"]["test"]["f1"], r["w_fit"]["test"]["f1"]
        print(f"{r['target']:<20} {r['cos_r0']:>+7.4f} {r['cos_final']:>+7.4f} "
              f"{r0f:>7.4f} {alf:>7.4f} {cxf:>7.4f} {ftf:>7.4f}")
    _print_tree_table(res["trees"])


def _ds_pairs(
    st: dict[str, Any], kp: str, kn: str,
) -> list[tuple[str, str, str]]:
    return [
        (
            t["id"].split(":")[1],
            st["targets"][t["id"]][kp],
            st["targets"][t["id"]][kn],
        )
        for t in TARGETS[:5]
    ]


def _load_or_build_state(ctxs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text("utf-8"))
    st = _init_state(ctxs)
    for tid, (pos, neg) in FROZEN_ALIGNED_PAIRS.items():
        st["targets"][tid]["best_pos"] = pos
        st["targets"][tid]["best_neg"] = neg
    return st


def _eval_all_trees(
    ctxs: dict[str, dict[str, Any]], st: dict[str, Any],
) -> dict[str, Any]:
    jig, go = ctxs["jigsaw"], ctxs["goemotions"]
    go_y = (go["labels_28"][:, 2] > 0).astype(np.int64)
    gst = st["targets"]["goemotions:anger"]
    return {
        "jigsaw_r0": _eval_tree_for_ds(
            jig, jig["labels"], _ds_pairs(st, "r0_pos", "r0_neg"),
        ),
        "jigsaw_aligned": _eval_tree_for_ds(
            jig, jig["labels"], _ds_pairs(st, "best_pos", "best_neg"),
        ),
        "goemo_r0": _eval_tree_for_ds(
            go, go_y, [("anger", gst["r0_pos"], gst["r0_neg"])],
        ),
        "goemo_aligned": _eval_tree_for_ds(
            go, go_y, [("anger", gst["best_pos"], gst["best_neg"])],
        ),
    }


def run_final_eval() -> None:
    """Evaluate R0 -> Aligned -> w_contrast_ex -> w_fit & Tree-CEL on Test."""
    ctxs = {"jigsaw": _load_jigsaw_ctx(), "goemotions": _load_goemo_ctx()}
    st = _load_or_build_state(ctxs)
    t_res = [
        _final_target_summary(t, st["targets"][t["id"]], ctxs[t["dataset"]])
        for t in TARGETS
    ]
    out = {"targets": t_res, "trees": _eval_all_trees(ctxs, st)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _print_ascii_tables(out)


def main() -> None:
    """CLI entrypoint for Track B alignment rounds and final evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("diag", "final"), required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--proposals", type=str, default=None)
    args = ap.parse_args()
    if args.mode == "diag":
        run_diag_round(args.round, args.proposals)
    else:
        run_final_eval()


if __name__ == "__main__":
    main()
