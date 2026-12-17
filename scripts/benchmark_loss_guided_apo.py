"""Iterative loss-guided APO benchmark on full MMSD2.0 (24,635 rows)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts._loss_apo_engine import (
    check_abstraction_lint,
    cluster_error_embeddings,
    compute_flip_matrix,
    error_slice_auc,
    evaluate_candidate_on_loss,
    extract_error_slices,
    fit_eval_linear_apo,
    fit_eval_tree_cel,
    greedy_select_candidates,
)
from scripts._mmsd2_policy import BASE_SUBQUESTIONS
from scripts._mmsd2_tree_cel import (
    build_prompt_lookup,
    compile_specs_to_schema,
    eval_schema_scores,
)
from scripts.benchmark_mmsd2_full_apo import (
    _append_dict_cols,
    _build_img_proto_schema,
    _entry_to_spec,
    load_mmsd2_bundle,
)

DATA_DIR = ROOT / "data" / "mmsd2_full_256d_int8"
OUT_JSON = ROOT / "results" / "benchmark_loss_guided_apo.json"

def _c(pos: str, neg: str) -> dict[str, Any]:
    return {"kind": "contrast", "temperature": 0.05,
            "positive": pos, "negative": neg}


def _r(*levels: str) -> dict[str, Any]:
    return {"kind": "rubric", "temperature": 0.05, "rubric": levels}


ROUND_SPECS: dict[int, dict[str, dict[str, Any]]] = {
    1: {
        "veto_sincere_excitement": _c(
            "Genuine personal excitement, happy countdown, or heartfelt "
            "appreciation of a pleasant photo or milestone without irony.",
            "Fake enthusiasm, mock celebration, or ironic reaction to an "
            "awkward, broken, or underwhelming scene.",
        ),
        "veto_earnest_amplification": _c(
            "Earnest recommendation urging readers to pay attention to an "
            "important quote, insight, or serious screenshot.",
            "Snarky or sarcastic caption mocking an absurd quote, bad "
            "advice, or ridiculous screenshot.",
        ),
        "veto_direct_commentary": _c(
            "Direct, literal political, sports, or social opinion stated "
            "plainly without reverse-meaning irony.",
            "Ironic political or cultural mockery using fake praise, "
            "deadpan absurdity, or satirical exaggeration.",
        ),
        "has_reaction_setup": _c(
            "First-person reaction meme framing like watching someone do "
            "something or reacting to a specific group with an expressive "
            "image.",
            "Standalone descriptive caption or factual statement without "
            "a reaction-meme setup.",
        ),
        "has_understated_punchline": _c(
            "Brief deadpan remark or understatement whose ironic punchline "
            "relies on a contrasting or absurd visual scene.",
            "Literal short caption that simply matches or labels the "
            "accompanying photograph.",
        ),
        "has_mock_eulogy_or_roast": _c(
            "Playful roast, mock-dramatic farewell, or teasing exaggeration "
            "about someone appearance, performance, or blunder.",
            "Respectful tribute, neutral sports update, or sincere "
            "personal message.",
        ),
        "rubric_sincere_vs_mocking_emotion": _r(
            "Deeply sincere joy, gratitude, or earnest concern matching "
            "the visual context.",
            "Casual, genuine personal update or enthusiastic fandom "
            "reaction.",
            "Ambiguous emotional remark that could be playful or mildly wry.",
            "Dryly ironic or backhanded reaction contrasting with the image.",
            "Unmistakable mocking sarcasm disguising ridicule as fake "
            "delight or faux awe.",
        ),
        "rubric_quote_or_meme_irony": _r(
            "Earnest quote, inspirational message, or informative graphic "
            "shared sincerely.",
            "Literal commentary summarizing or agreeing with a screenshot "
            "or quote.",
            "Playful pop-culture reference or lighthearted joke without "
            "sharp irony.",
            "Ironic juxtaposition twisting a platitude, quote, or label "
            "against an absurd image.",
            "Biting satirical meme using scare quotes or mock-grandiose "
            "framing to ridicule.",
        ),
    },
    2: {
        "has_expectation_vs_reality": _c(
            "Expectation versus reality contrast, before-and-after "
            "comparison, or captioning a photo with what it supposedly "
            "looks like versus what actually happened.",
            "Single straightforward photo description without any "
            "expectation-versus-reality contrast.",
        ),
        "has_absurd_comparison_roast": _c(
            "Sarcastic comparison mocking poor quality, decline, or "
            "failure by comparing it to an absurdly outdated or inferior "
            "alternative.",
            "Genuine product review, factual historical comparison, or "
            "neutral sports statistic.",
        ),
        "has_trailing_ellipsis_irony": _c(
            "Deadpan remark trailing off with ellipsis or dryly stating "
            "that something seems appropriate or apparently happened to "
            "highlight absurdity.",
            "Complete literal sentence or straightforward announcement "
            "without dry understatement.",
        ),
        "has_flat_fake_enthusiasm": _c(
            "Flat or half-hearted fake excitement like yay or cannot wait "
            "paired with an uninspiring, disappointing, or awkward image.",
            "High-energy genuine celebration or heartfelt anticipation "
            "matching a happy scene.",
        ),
        "veto_vague_aesthetic_caption": _c(
            "Short, vague personal mood caption, countdown, or aesthetic "
            "remark sharing a pleasant memory or relatable feeling "
            "without mockery.",
            "Sharp satirical caption ridiculing a specific blunder, "
            "hypocrisy, or visual disaster.",
        ),
        "veto_fandom_cheering": _c(
            "Genuine fan excitement, team cheering, or playful "
            "camaraderie celebrating an achievement or favorite group.",
            "Bitter or sarcastic mockery of a team collapse, embarrassing "
            "loss, or fandom drama.",
        ),
        "rubric_visual_pleasantness_vs_disaster": _r(
            "Warm, happy, aesthetic, or celebratory scene with smiling "
            "people, nice scenery, or cute subjects.",
            "Neutral everyday photograph, clean graphic, or ordinary "
            "portrait.",
            "Slightly messy, chaotic, or ambiguous image with unclear "
            "emotional tone.",
            "Awkward, disappointing, broken, or visibly unflattering scene.",
            "Absurd disaster, obvious failure, cringe-worthy blunder, or "
            "grim visual irony.",
        ),
        "rubric_earnest_stance_vs_satire": _r(
            "Sincere agreement, heartfelt endorsement, or earnest political "
            "or moral statement.",
            "Factual commentary or straightforward opinion without hidden "
            "irony.",
            "Playful or ambiguous social commentary that might be teasing.",
            "Satirical jab mocking hypocrisy, incompetence, or double "
            "standards.",
            "Full reverse-meaning satire ridiculing a public figure, "
            "policy, or crowd.",
        ),
    },
    3: {
        "has_they_say_irony": _c(
            "Ironic use of phrases like they say it will be fun or what "
            "a lovely day to mock an empty room, bad weather, or tedious "
            "chore.",
            "Sincere enthusiasm about an enjoyable event, pleasant "
            "weather, or fun activity.",
        ),
        "has_rhetorical_wish_or_snark": _c(
            "Sarcastic rhetorical question, wry disbelief, or mocking "
            "aside like we all wish right or seems appropriate.",
            "Genuine question seeking information or sincere expression "
            "of hope.",
        ),
        "has_unflattering_expression_reaction": _c(
            "Caption teasing an awkward, annoyed, or unimpressed facial "
            "expression or body language in a photo.",
            "Warm portrait caption praising a smiling, happy, or proud "
            "person.",
        ),
        "veto_genuine_milestone_or_joy": _c(
            "Sincere personal excitement about an upcoming trip, "
            "countdown, happy memory, or something that genuinely makes "
            "the poster happy.",
            "Ironic complaint disguised as excitement about an unwanted "
            "chore or disaster.",
        ),
        "veto_earnest_personal_reflection": _c(
            "Earnest personal reflection, relatable life thought, or "
            "sincere admiration for an insightful post without sarcasm.",
            "Mocking or cynical commentary ridiculing a naive statement "
            "or bad take.",
        ),
        "rubric_chore_or_weather_irony": _r(
            "Genuine joy about a vacation, celebration, sunny day, or "
            "favorite hobby.",
            "Neutral update about daily life, travel, sports, or weather.",
            "Mildly dramatic remark about work, moving, or waiting.",
            "Deadpan ironic praise calling a miserable chore, delay, or "
            "bad weather lovely or fun.",
            "Blatant sarcasm mocking a ruined outing, empty venue, or "
            "dreadful weather.",
        ),
    },
}


def _verify_all_prompts_abstract() -> None:
    for r, spec_map in ROUND_SPECS.items():
        for k, entry in spec_map.items():
            txts = (entry["rubric"] if entry["kind"] == "rubric"
                    else (entry["positive"], entry["negative"]))
            for t in txts:
                chk = check_abstraction_lint(t)
                if not chk["ok"]:
                    raise ValueError(f"R{r} {k} lint failed: {chk}")


def _load_bundle_with_extra() -> dict[str, Any]:
    b = load_mmsd2_bundle(DATA_DIR)
    lp = DATA_DIR / "loss_apo_prompts_256d_int8.npz"
    with np.load(lp, allow_pickle=False) as z:
        extra = build_prompt_lookup(z["keys"], z["embs_f32"])
    b["prompts"] = {**b["prompts"], **extra}
    return b


def _build_round0_features(b: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    base_specs = [
        _entry_to_spec(k, v, b["prompts"]) for k, v in BASE_SUBQUESTIONS.items()
    ]
    base_sc = compile_specs_to_schema(base_specs, dim=256)
    sd_mm = eval_schema_scores(base_sc, b["mm"])
    sd_txt = eval_schema_scores(base_sc, b["txt"])
    img_sc = _build_img_proto_schema(b["img_subq"])
    sd_img = eval_schema_scores(img_sc, b["img"])
    cols, names = [], []
    _append_dict_cols(cols, names, sd_mm, prefix="mm_")
    _append_dict_cols(cols, names, sd_txt, prefix="txt_", keys=sd_mm.keys())
    _append_dict_cols(cols, names, sd_img)
    cols.append(np.sum(b["txt"] * b["img"], axis=1).astype(np.float32))
    names.append("cos_txt_img")
    return np.ascontiguousarray(np.column_stack(cols), np.float32), names


def _build_round_candidates(
    b: dict[str, Any], r_num: int,
) -> tuple[np.ndarray, list[str]]:
    spec_map = ROUND_SPECS[r_num]
    specs = [_entry_to_spec(k, v, b["prompts"]) for k, v in spec_map.items()]
    schema = compile_specs_to_schema(specs, dim=256)
    sd_mm = eval_schema_scores(schema, b["mm"])
    sd_txt = eval_schema_scores(schema, b["txt"])
    cols, names = [], []
    for k in spec_map:
        cols.extend([sd_mm[k], sd_txt[k]])
        names.extend([f"mm_{k}", f"txt_{k}"])
    if "rubric_visual_pleasantness_vs_disaster" in spec_map:
        sd_img = eval_schema_scores(schema, b["img"])
        cols.append(sd_img["rubric_visual_pleasantness_vs_disaster"])
        names.append("img_rubric_visual_pleasantness_vs_disaster")
    return np.ascontiguousarray(np.column_stack(cols), np.float32), names


def _score_round_candidates(
    X_cur: np.ndarray, C: np.ndarray, cnames: Sequence[str],
    b: dict[str, Any], lin_prev: dict[str, Any],
) -> list[dict[str, Any]]:
    tr, va = b["splits"] == 0, b["splits"] == 1
    sl = extract_error_slices(
        b["labels"], lin_prev["preds"], y_score=lin_prev["scores"], mask=va,
    )
    rows: list[dict[str, Any]] = []
    for j, cname in enumerate(cnames):
        auc = error_slice_auc(C[:, j], sl["fp_idx"], sl["fn_idx"])
        ev = evaluate_candidate_on_loss(
            X_cur, C[:, j], b["labels"], tr, va,
            lin_prev["preds"][va], reg_c=lin_prev["best_c"],
        )
        rows.append({
            "name": cname, "error_slice_auc": auc,
            "delta_f1": ev["delta_f1"], **ev["flips"],
        })
    return rows


def _step_discovery_round(
    b: dict[str, Any], r: int, X_prev: np.ndarray,
    names_prev: list[str], lin_prev: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, Any], dict[str, Any]]:
    tr, va = b["splits"] == 0, b["splits"] == 1
    C, cnames = _build_round_candidates(b, r)
    cand_eval = _score_round_candidates(X_prev, C, cnames, b, lin_prev)
    gs = greedy_select_candidates(
        X_prev, C, cnames, b["labels"], tr, va,
        reg_c=lin_prev["best_c"], min_net_flips=2, max_select=6,
    )
    X_new = gs["X_expanded"]
    lin_new = fit_eval_linear_apo(X_new, b["labels"], b["splits"], eval_test=0)
    inf = {"round": r, "selected": gs["selected_names"],
           "greedy_history": gs["history"], "cand_eval": cand_eval}
    return X_new, names_prev + gs["selected_names"], lin_new, inf


def _run_discovery_rounds(
    b: dict[str, Any],
) -> tuple[list[np.ndarray], list[list[str]], list[dict[str, Any]]]:
    X0, names0 = _build_round0_features(b)
    lin_prev = fit_eval_linear_apo(
        X0, b["labels"], b["splits"], eval_test=False,
    )
    Xs = [X0]
    nms = [names0]
    info = [{"round": 0, "selected": [], "cand_eval": []}]
    for r in (1, 2, 3):
        Xn, nn, lin_prev, inf = _step_discovery_round(
            b, r, Xs[-1], nms[-1], lin_prev,
        )
        Xs.append(Xn)
        nms.append(nn)
        info.append(inf)
    return Xs, nms, info


def _eval_one_locked_round(
    r: int, X: np.ndarray, names: list[str], inf: dict[str, Any],
    b: dict[str, Any], prev_va: np.ndarray | None, prev_te: np.ndarray | None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    va, te, y = b["splits"] == 1, b["splits"] == 2, b["labels"]
    lin = fit_eval_linear_apo(X, y, b["splits"], eval_test=True)
    tree = fit_eval_tree_cel(X, names, y, b["splits"], eval_test=True)
    p_va, p_te = lin["preds"][va], lin["preds"][te]
    fl_va = compute_flip_matrix(y[va], prev_va, p_va) if r > 0 else None
    fl_te = compute_flip_matrix(y[te], prev_te, p_te) if r > 0 else None
    row = {
        "round": r, "n_features": len(names), "selected": inf["selected"],
        "linear": lin["metrics"], "best_c": lin["best_c"],
        "tree_cel": tree["metrics"], "tree_depth": tree["best_depth"],
        "val_flips_vs_prev": fl_va, "test_flips_vs_prev": fl_te,
    }
    return row, p_va, p_te, {"tree": tree, "X": X, "names": names}


def _eval_locked_rounds(
    b: dict[str, Any], Xs: list[np.ndarray], nms: list[list[str]],
    info: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    va, te, y = b["splits"] == 1, b["splits"] == 2, b["labels"]
    rows, p_vas, p_tes, last_tree = [], [], [], {}
    for r, (X, names, inf) in enumerate(zip(Xs, nms, info)):
        pv = p_vas[-1] if r > 0 else None
        pt = p_tes[-1] if r > 0 else None
        row, p_va, p_te, last_tree = _eval_one_locked_round(
            r, X, names, inf, b, pv, pt,
        )
        rows.append(row)
        p_vas.append(p_va)
        p_tes.append(p_te)
    cum_va = compute_flip_matrix(y[va], p_vas[0], p_vas[-1])
    cum_te = compute_flip_matrix(y[te], p_tes[0], p_tes[-1])
    return rows, {"cum_val": cum_va, "cum_test": cum_te, **last_tree}


def _bench_ms(fn: Any, reps: int) -> float:
    gc.collect()
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def _speed_item(ms: float, n: int) -> dict[str, float]:
    return {"ms": round(ms, 3), "m_docs_s": round(n / max(ms * 1e3, 1e-9), 2)}


def _bench_speed(
    cel: Any, op_p: dict[str, float], X: np.ndarray, names: Sequence[str],
) -> dict[str, Any]:
    from scripts._mmsd2_tree_cel import scores_matrix_to_dict
    sd_all = scores_matrix_to_dict(X, names)
    n, n_s = len(X), min(len(X), 200)
    sd_200 = scores_matrix_to_dict(np.ascontiguousarray(X[:n_s]), names)
    mat_all = cel.pack_score_matrix(sd_all) if cel.feature_names else X[:, :1]
    out_all = np.empty(n, dtype=np.int64)
    _, ms_doc = cel.eval_celpy(sd_200, op_p)
    ms_np = _bench_ms(lambda: cel.eval_numpy_compiled(sd_all, op_p), 25)
    ms_cc = _bench_ms(lambda: cel.eval_c(sd_all, op_p, out=out_all), 50)
    ms_cm = _bench_ms(lambda: cel.eval_c_matrix(mat_all, op_p, out=out_all), 50)
    return {
        "celpy_200": {"ms": round(ms_doc * n_s, 2),
                      "docs_s": round(1000.0 / max(ms_doc, 1e-9), 1)},
        "numpy_all": _speed_item(ms_np, n),
        "c_cols_all": _speed_item(ms_cc, n),
        "c_mat_all": _speed_item(ms_cm, n),
    }


def _fmt_hp(m: dict[str, float | None]) -> str:
    return f"{m['hp_f1']:.4f}" if m["hp_f1"] is not None else "   N/A"


def _fmt_flip_line(tag: str, fl: dict[str, int]) -> str:
    return (
        f"  {tag:<12} FP->TN={fl['fp_flips']:>2} FN->TP={fl['fn_flips']:>2} "
        f"Reg={fl['regressions']:>2} Net={fl['net_flips']:>+3}"
    )


def _print_tables(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78 + "\nLOSS-GUIDED APO (Val=2,410 | Test=2,409)")
    hdr = (f"{'Rnd':<4} {'Split':<5} {'Acc':>6} {'F1':>6} {'Prec':>6} "
           f"{'Rec':>6} {'PR-AUC':>6} {'ROC':>6} {'HP-F1':>6}")
    print("=" * 78 + "\n" + hdr + "\n" + "-" * 78)
    for r in report["rounds"]:
        for sp in ("val", "test"):
            m = r["linear"][sp]
            print(f"R{r['round']:<3} {sp:<5} {m['acc']:.4f} {m['f1']:.4f} "
                  f"{m['precision']:.4f} {m['recall']:.4f} {m['pr_auc']:.4f} "
                  f"{m['roc_auc']:.4f} {_fmt_hp(m)}")
    print("-" * 78 + "\nFLIP ACCOUNTING (Linear APO):")
    for r in report["rounds"][1:]:
        rn = r["round"]
        print(_fmt_flip_line(f"R{rn-1}->R{rn} Val :", r["val_flips_vs_prev"]))
        print(_fmt_flip_line(f"R{rn-1}->R{rn} Test:", r["test_flips_vs_prev"]))
    print(_fmt_flip_line("R0->R3 Val :", report["cumulative_flips"]["val"]))
    print(_fmt_flip_line("R0->R3 Test:", report["cumulative_flips"]["test"]))
    print("=" * 78)


def main() -> None:
    _verify_all_prompts_abstract()
    b = _load_bundle_with_extra()
    Xs, nms, info = _run_discovery_rounds(b)
    rows, tail = _eval_locked_rounds(b, Xs, nms, info)
    t_cel, t_op = tail["tree"]["cel"], tail["tree"]["op_params"]
    sp = _bench_speed(t_cel, t_op, tail["X"], tail["names"])
    report = {
        "dataset": "MMSD2.0", "n_rows": len(b["labels"]),
        "rounds": rows, "discovery_details": info,
        "cumulative_flips": {"val": tail["cum_val"], "test": tail["cum_test"]},
        "speed_stage2b": sp,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_tables(report)


if __name__ == "__main__":
    main()
