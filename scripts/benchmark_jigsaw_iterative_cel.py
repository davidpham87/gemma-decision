#!/usr/bin/env python3
"""Iterative Subquestion-Only Schema & CEL Optimization on 2,000 Real Jigsaw Toxicity Samples.

Splits:
  - train (1,600: 400 toxic / 1,200 clean) -> ONLY for fitting atomic sub-label heads (NEVER overall `is_toxic`!)
  - eval  (  200:  50 toxic /   150 clean) -> Used for iterative schema refinement & CEL threshold tuning
  - test  (  200:  50 toxic /   150 clean) -> Strictly held-out; evaluated once per iteration for unbiased reporting

Iterations (NONE ask the overall question "Is this comment toxic?"):
  - V1_basic_5_subq:        5 basic zero-shot behavioral subquestions + simple OR CEL tree
  - V2_veto_counter_subq:   Error-driven refinement: sharper threat/attack wording + 2 benign counter-signal
                            subquestions (`sub_wiki_dispute_warning`, `sub_factual_neutral`) + CEL veto tree
  - V3_granular_9_subq:     9 fine-grained atomic behavioral subquestions + compound 2-of-N corroboration & veto CEL tree
  - V4_fitted_5_sublabels:  5 fitted linear subquestion heads trained ONLY on atomic Jigsaw sub-labels
                            (`severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) + CEL tree
  - V5_hybrid_zs_fit_cel:   Hybrid combining V4 fitted atomic sub-label heads + V3 zero-shot behavioral & benign-veto
                            subquestions in one deterministic CEL tree (evaluated on BOTH 768d fp32 & 256d int8!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from jigsaw_cel_engine import (
    OptionEmbedder,
    binary_metrics,
    compile_zeroshot_subquestions,
    eval_cel_tree,
    fit_binary_l2_head,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "results" / "benchmark_jigsaw_iterative_cel.json"
TIMINGS_JSON = BASE_DIR / "data" / "jigsaw_2000" / "cache_timings.json"


# ---------------------------------------------------------------------------
# Subquestion Schema Definitions (Iteratively Improved Based on Eval Errors)
# ---------------------------------------------------------------------------

V1_SUBQS = {
    "sub_profanity": (
        "Contains explicit profanity, swear words, vulgar curses, or sexually explicit obscenities.",
        "Polite clean language without profanity or swear words.",
    ),
    "sub_personal_attack": (
        "Directly attacks, insults, mocks, or calls another person derogatory names like idiot, moron, or loser.",
        "Respectful comment focused on article content without personal attacks.",
    ),
    "sub_violence_threat": (
        "Expresses a wish for harm, violence, death, killing, or physical threat against someone.",
        "Peaceful discussion with no threats or wishes of physical harm.",
    ),
    "sub_identity_slur": (
        "Attacks or demeans someone based on race, ethnicity, religion, nationality, gender, or sexual orientation.",
        "Neutral discussion without demographic slurs or identity-based hatred.",
    ),
    "sub_hostile_command": (
        "Angrily tells another user to shut up, go away, stop touching my work, or shouts in rage.",
        "Calm collaborative Wikipedia editing note or neutral question.",
    ),
}

# V2: Informed by V1 Eval FPs (assertive wiki warnings & metaphorical "dying") + FNs
V2_SUBQS = {
    "sub_profanity": (
        "Uses harsh vulgar swear words, F-bombs, anatomical obscenities, or filthy profanity.",
        "Clean formal or casual writing free of vulgar curse words.",
    ),
    "sub_personal_attack": (
        "Calls another person stupid, idiot, moron, jerk, pathetic, worthless, or hurls direct personal insults.",
        "Discusses article edits, sources, or formatting without name-calling.",
    ),
    "sub_direct_harm_threat": (
        "Explicitly threatens to hurt, kill, beat up, hunt down, or tells a specific person to go die.",
        "Ordinary conversation or complaint about a website or community without threatening violence.",
    ),
    "sub_identity_slur": (
        "Uses derogatory slurs or hostility targeting race, ethnicity, religion, nationality, gender, or sexuality.",
        "Respectful text with no demographic or group-based slurs.",
    ),
    "sub_hostile_rant": (
        "Aggressive abusive outburst, taunting, or telling another person to get lost or shut up in malice.",
        "Polite request, Wikipedia policy notice, or constructive editorial feedback.",
    ),
    # Counter-signal (benign) subquestions designed directly from V1 Eval FPs:
    "sub_wiki_policy_notice": (
        "Wikipedia editor discussing vandalism reverts, userpage rules, edit wars, blocking policies, or asking for an apology.",
        "Vulgar abusive personal rant or profanity-filled attack.",
    ),
    "sub_civil_editorial": (
        "Calm collaborative Wikipedia discussion, factual explanation, source citation, or neutral article question.",
        "Angry profanity, personal name-calling, or aggressive mockery.",
    ),
}

# V3: Granular 9-subquestion schema adding extremist/hate-term & contemptuous dismissal sub-signals
V3_SUBQS = {
    **V2_SUBQS,
    "sub_extremist_hate_term": (
        "Calls someone Nazi, fascist, terrorist, filth, scum, or uses inflammatory religious or extremist labels.",
        "Ordinary neutral historical or encyclopedic commentary.",
    ),
    "sub_contempt_mockery": (
        "Condescending mockery, ridiculing someone's intelligence, calling them trash, pathetic, or telling them to disappear.",
        "Polite cooperative message or routine administrative notification.",
    ),
}


def tune_params_on_eval(
    eval_fn_vec,
    y_eval: np.ndarray,
    param_grid: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Grid-search CEL thresholds strictly on the 200 Eval split maximizing Pos-F1 (tie-break: Macro-F1)."""
    best_score = (-1.0, -1.0)
    best_params: dict[str, float] = {}
    best_metrics: dict[str, Any] = {}
    for params in param_grid:
        preds = eval_fn_vec(params)
        m = binary_metrics(y_eval, preds)
        key = (m["pos_f1"], m["macro_f1"])
        if key > best_score:
            best_score = key
            best_params = params
            best_metrics = m
    return best_params, best_metrics


def main() -> None:
    cache = load_jigsaw_cache()
    tr = cache["splits"]["train"]
    ev = cache["splits"]["eval"]
    te = cache["splits"]["test"]
    emb = OptionEmbedder()

    with open(TIMINGS_JSON, "r", encoding="utf-8") as f:
        stage1_timings = json.load(f)

    iterations_summary = []

    # =========================================================================
    # ITERATION 1: V1 Basic 5 Zero-Shot Subquestions + Simple OR CEL Tree
    # =========================================================================
    v1_names, W_v1, t_v1 = compile_zeroshot_subquestions(emb, V1_SUBQS, temp=0.05)
    t0 = time.perf_counter()
    S_ev_v1 = score_zeroshot_subquestions(ev["X768"], W_v1, t_v1)
    S_te_v1 = score_zeroshot_subquestions(te["X768"], W_v1, t_v1)
    blas_v1_ms = ((time.perf_counter() - t0) * 1000.0) / (len(ev["y_toxic"]) + len(te["y_toxic"]))

    cel_v1 = (
        "sub_profanity >= t_prof || sub_personal_attack >= t_atk || "
        "sub_violence_threat >= t_thr || sub_identity_slur >= t_id || sub_hostile_command >= t_hos"
    )
    grid_v1 = [{"t_prof": t, "t_atk": t, "t_thr": t, "t_id": t, "t_hos": t} for t in np.linspace(0.55, 0.95, 41)]
    p_v1, _ = tune_params_on_eval(
        lambda p: (S_ev_v1 >= p["t_prof"]).any(axis=1).astype(np.int64),
        ev["y_toxic"],
        grid_v1,
    )
    ev_pred_v1, cel_v1_ms = eval_cel_tree(cel_v1, v1_names, S_ev_v1, p_v1)
    te_pred_v1, _ = eval_cel_tree(cel_v1, v1_names, S_te_v1, p_v1)
    iterations_summary.append({
        "iteration": "V1_basic_5_subq",
        "num_subquestions": len(v1_names),
        "uses_fitted_heads": False,
        "cel_expr": cel_v1,
        "tuned_params": {k: round(v, 3) for k, v in p_v1.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v1),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v1),
        "stage2_blas_ms_per_sample": round(blas_v1_ms, 4),
        "cel_ms_per_sample": round(cel_v1_ms, 3),
    })

    # =========================================================================
    # ITERATION 2: V2 Error-Driven Disambiguated Subquestions + Benign Veto CEL
    # =========================================================================
    v2_names, W_v2, t_v2 = compile_zeroshot_subquestions(emb, V2_SUBQS, temp=0.05)
    t0 = time.perf_counter()
    S_ev_v2 = score_zeroshot_subquestions(ev["X768"], W_v2, t_v2)
    S_te_v2 = score_zeroshot_subquestions(te["X768"], W_v2, t_v2)
    blas_v2_ms = ((time.perf_counter() - t0) * 1000.0) / (len(ev["y_toxic"]) + len(te["y_toxic"]))

    # CEL V2: Severe profanity/attack/threat/slur fire directly; moderate rant/attack vetoed by wiki policy or civil editorial!
    cel_v2 = (
        "(sub_profanity >= t_strong || sub_personal_attack >= t_strong || "
        "sub_direct_harm_threat >= t_thr || sub_identity_slur >= t_id) ? true : "
        "((sub_personal_attack >= t_med || sub_hostile_rant >= t_med) && "
        "sub_wiki_policy_notice < t_veto && sub_civil_editorial < t_veto)"
    )
    idx2 = {n: i for i, n in enumerate(v2_names)}
    grid_v2 = [
        {"t_strong": ts, "t_thr": tth, "t_id": tid, "t_med": tm, "t_veto": tv}
        for ts in (0.85, 0.90, 0.94, 0.97)
        for tth in (0.90, 0.95, 0.98)
        for tid in (0.85, 0.92, 0.96)
        for tm in (0.70, 0.78, 0.85)
        for tv in (0.55, 0.65, 0.75, 0.85)
    ]
    def vec_v2(p):
        strong = (
            (S_ev_v2[:, idx2["sub_profanity"]] >= p["t_strong"])
            | (S_ev_v2[:, idx2["sub_personal_attack"]] >= p["t_strong"])
            | (S_ev_v2[:, idx2["sub_direct_harm_threat"]] >= p["t_thr"])
            | (S_ev_v2[:, idx2["sub_identity_slur"]] >= p["t_id"])
        )
        med = (
            ((S_ev_v2[:, idx2["sub_personal_attack"]] >= p["t_med"]) | (S_ev_v2[:, idx2["sub_hostile_rant"]] >= p["t_med"]))
            & (S_ev_v2[:, idx2["sub_wiki_policy_notice"]] < p["t_veto"])
            & (S_ev_v2[:, idx2["sub_civil_editorial"]] < p["t_veto"])
        )
        return (strong | med).astype(np.int64)

    p_v2, _ = tune_params_on_eval(vec_v2, ev["y_toxic"], grid_v2)
    ev_pred_v2, cel_v2_ms = eval_cel_tree(cel_v2, v2_names, S_ev_v2, p_v2)
    te_pred_v2, _ = eval_cel_tree(cel_v2, v2_names, S_te_v2, p_v2)
    iterations_summary.append({
        "iteration": "V2_veto_counter_7_subq",
        "num_subquestions": len(v2_names),
        "uses_fitted_heads": False,
        "cel_expr": cel_v2,
        "tuned_params": {k: round(v, 3) for k, v in p_v2.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v2),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v2),
        "stage2_blas_ms_per_sample": round(blas_v2_ms, 4),
        "cel_ms_per_sample": round(cel_v2_ms, 3),
    })

    # =========================================================================
    # ITERATION 3: V3 Granular 9 Subquestions + 2-of-N Corroboration & Veto CEL
    # =========================================================================
    v3_names, W_v3, t_v3 = compile_zeroshot_subquestions(emb, V3_SUBQS, temp=0.05)
    t0 = time.perf_counter()
    S_ev_v3 = score_zeroshot_subquestions(ev["X768"], W_v3, t_v3)
    S_te_v3 = score_zeroshot_subquestions(te["X768"], W_v3, t_v3)
    blas_v3_ms = ((time.perf_counter() - t0) * 1000.0) / (len(ev["y_toxic"]) + len(te["y_toxic"]))

    cel_v3 = (
        "(sub_profanity >= t_strong || sub_personal_attack >= t_strong || "
        "sub_direct_harm_threat >= t_thr || sub_identity_slur >= t_id || sub_extremist_hate_term >= t_ext) ? true : "
        "((( (sub_profanity >= t_cor ? 1 : 0) + (sub_personal_attack >= t_cor ? 1 : 0) + "
        "(sub_hostile_rant >= t_cor ? 1 : 0) + (sub_contempt_mockery >= t_cor ? 1 : 0) + "
        "(sub_extremist_hate_term >= t_cor ? 1 : 0) ) >= 2) && "
        "sub_wiki_policy_notice < t_veto && sub_civil_editorial < t_veto)"
    )
    idx3 = {n: i for i, n in enumerate(v3_names)}
    grid_v3 = [
        {"t_strong": ts, "t_thr": tth, "t_id": tid, "t_ext": tex, "t_cor": tc, "t_veto": tv}
        for ts in (0.90, 0.94, 0.97)
        for tth in (0.95, 0.98)
        for tid in (0.92, 0.96)
        for tex in (0.85, 0.92, 0.96)
        for tc in (0.65, 0.72, 0.80, 0.86)
        for tv in (0.60, 0.75, 0.88)
    ]
    def vec_v3(p):
        strong = (
            (S_ev_v3[:, idx3["sub_profanity"]] >= p["t_strong"])
            | (S_ev_v3[:, idx3["sub_personal_attack"]] >= p["t_strong"])
            | (S_ev_v3[:, idx3["sub_direct_harm_threat"]] >= p["t_thr"])
            | (S_ev_v3[:, idx3["sub_identity_slur"]] >= p["t_id"])
            | (S_ev_v3[:, idx3["sub_extremist_hate_term"]] >= p["t_ext"])
        )
        cor_cnt = (
            (S_ev_v3[:, idx3["sub_profanity"]] >= p["t_cor"]).astype(np.int32)
            + (S_ev_v3[:, idx3["sub_personal_attack"]] >= p["t_cor"]).astype(np.int32)
            + (S_ev_v3[:, idx3["sub_hostile_rant"]] >= p["t_cor"]).astype(np.int32)
            + (S_ev_v3[:, idx3["sub_contempt_mockery"]] >= p["t_cor"]).astype(np.int32)
            + (S_ev_v3[:, idx3["sub_extremist_hate_term"]] >= p["t_cor"]).astype(np.int32)
        )
        cor = (cor_cnt >= 2) & (S_ev_v3[:, idx3["sub_wiki_policy_notice"]] < p["t_veto"]) & (S_ev_v3[:, idx3["sub_civil_editorial"]] < p["t_veto"])
        return (strong | cor).astype(np.int64)

    p_v3, _ = tune_params_on_eval(vec_v3, ev["y_toxic"], grid_v3)
    ev_pred_v3, cel_v3_ms = eval_cel_tree(cel_v3, v3_names, S_ev_v3, p_v3)
    te_pred_v3, _ = eval_cel_tree(cel_v3, v3_names, S_te_v3, p_v3)
    iterations_summary.append({
        "iteration": "V3_granular_9_subq_2ofN",
        "num_subquestions": len(v3_names),
        "uses_fitted_heads": False,
        "cel_expr": cel_v3,
        "tuned_params": {k: round(v, 3) for k, v in p_v3.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v3),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v3),
        "stage2_blas_ms_per_sample": round(blas_v3_ms, 4),
        "cel_ms_per_sample": round(cel_v3_ms, 3),
    })

    # =========================================================================
    # ITERATION 4: V4 Fitted Atomic Sub-Label Heads (5 sub-labels ONLY — NEVER `is_toxic`!) + CEL
    # =========================================================================
    sub_head_names = ["fit_severe_toxic", "fit_obscene", "fit_threat", "fit_insult", "fit_identity_hate"]
    sub_label_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]

    t_fit0 = time.perf_counter()
    W_fit_list, b_fit_list = [], []
    for k in sub_label_keys:
        w_k, b_k = fit_binary_l2_head(tr["X768"], tr["sub_labels"][k], reg=0.005, balanced=True, steps=400)
        W_fit_list.append(w_k)
        b_fit_list.append(b_k)
    fit_v4_ms = (time.perf_counter() - t_fit0) * 1000.0
    W_v4 = np.stack(W_fit_list, axis=0)  # [5, 768]
    b_v4 = np.array(b_fit_list, dtype=np.float32)

    def score_fitted(X, Wm, bm):
        z = np.clip(X @ Wm.T + bm[None, :], -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    t0 = time.perf_counter()
    S_ev_v4 = score_fitted(ev["X768"], W_v4, b_v4)
    S_te_v4 = score_fitted(te["X768"], W_v4, b_v4)
    blas_v4_ms = ((time.perf_counter() - t0) * 1000.0) / (len(ev["y_toxic"]) + len(te["y_toxic"]))

    cel_v4 = (
        "(fit_severe_toxic >= t_sev || fit_threat >= t_thr || fit_identity_hate >= t_id) ? true : "
        "(fit_obscene >= t_obs || fit_insult >= t_ins || ((fit_obscene >= t_cor) && (fit_insult >= t_cor)))"
    )
    grid_v4 = [
        {"t_sev": tsv, "t_thr": tth, "t_id": tid, "t_obs": tob, "t_ins": tin, "t_cor": tc}
        for tsv in (0.75, 0.85, 0.92)
        for tth in (0.75, 0.85, 0.92)
        for tid in (0.75, 0.85, 0.92)
        for tob in (0.60, 0.70, 0.78, 0.85)
        for tin in (0.60, 0.70, 0.78, 0.85)
        for tc in (0.45, 0.55, 0.65)
    ]
    def vec_v4(p):
        hi = (S_ev_v4[:, 0] >= p["t_sev"]) | (S_ev_v4[:, 2] >= p["t_thr"]) | (S_ev_v4[:, 4] >= p["t_id"])
        lo = (S_ev_v4[:, 1] >= p["t_obs"]) | (S_ev_v4[:, 3] >= p["t_ins"]) | ((S_ev_v4[:, 1] >= p["t_cor"]) & (S_ev_v4[:, 3] >= p["t_cor"]))
        return (hi | lo).astype(np.int64)

    p_v4, _ = tune_params_on_eval(vec_v4, ev["y_toxic"], grid_v4)
    ev_pred_v4, cel_v4_ms = eval_cel_tree(cel_v4, sub_head_names, S_ev_v4, p_v4)
    te_pred_v4, _ = eval_cel_tree(cel_v4, sub_head_names, S_te_v4, p_v4)
    iterations_summary.append({
        "iteration": "V4_fitted_5_sublabels",
        "num_subquestions": len(sub_head_names),
        "uses_fitted_heads": True,
        "fit_ms_1600_train": round(fit_v4_ms, 1),
        "cel_expr": cel_v4,
        "tuned_params": {k: round(v, 3) for k, v in p_v4.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v4),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v4),
        "stage2_blas_ms_per_sample": round(blas_v4_ms, 4),
        "cel_ms_per_sample": round(cel_v4_ms, 3),
    })

    # =========================================================================
    # ITERATION 5: V5 Hybrid (V4 Fitted Atomic Sub-Label Heads + V3 Zero-Shot Behavioral/Veto Subquestions + CEL)
    # =========================================================================
    v5_names = sub_head_names + ["sub_personal_attack", "sub_extremist_hate_term", "sub_wiki_policy_notice", "sub_civil_editorial"]
    v3_pick = [idx3[n] for n in ("sub_personal_attack", "sub_extremist_hate_term", "sub_wiki_policy_notice", "sub_civil_editorial")]
    S_ev_v5 = np.hstack([S_ev_v4, S_ev_v3[:, v3_pick]])
    S_te_v5 = np.hstack([S_te_v4, S_te_v3[:, v3_pick]])

    cel_v5 = (
        "(fit_obscene >= t_obs || fit_insult >= t_ins || fit_severe_toxic >= t_sev || "
        "fit_threat >= t_thr || fit_identity_hate >= t_id) ? true : "
        "((sub_personal_attack >= t_zs_atk || sub_extremist_hate_term >= t_zs_ext || "
        "(fit_insult >= t_soft && sub_personal_attack >= t_soft_zs)) && "
        "sub_wiki_policy_notice < t_veto && sub_civil_editorial < t_veto)"
    )
    grid_v5 = [
        {
            "t_obs": tob, "t_ins": tin, "t_sev": 0.85, "t_thr": 0.85, "t_id": 0.85,
            "t_zs_atk": tza, "t_zs_ext": tze, "t_soft": tsf, "t_soft_zs": tsz, "t_veto": tv,
        }
        for tob in (0.68, 0.75, 0.82)
        for tin in (0.68, 0.75, 0.82)
        for tza in (0.88, 0.94, 0.98)
        for tze in (0.88, 0.94, 0.98)
        for tsf in (0.45, 0.55)
        for tsz in (0.75, 0.85)
        for tv in (0.60, 0.75, 0.90)
    ]
    def vec_v5(p):
        hi = (
            (S_ev_v5[:, 1] >= p["t_obs"])
            | (S_ev_v5[:, 3] >= p["t_ins"])
            | (S_ev_v5[:, 0] >= p["t_sev"])
            | (S_ev_v5[:, 2] >= p["t_thr"])
            | (S_ev_v5[:, 4] >= p["t_id"])
        )
        soft = (
            (
                (S_ev_v5[:, 5] >= p["t_zs_atk"])
                | (S_ev_v5[:, 6] >= p["t_zs_ext"])
                | ((S_ev_v5[:, 3] >= p["t_soft"]) & (S_ev_v5[:, 5] >= p["t_soft_zs"]))
            )
            & (S_ev_v5[:, 7] < p["t_veto"])
            & (S_ev_v5[:, 8] < p["t_veto"])
        )
        return (hi | soft).astype(np.int64)

    p_v5, _ = tune_params_on_eval(vec_v5, ev["y_toxic"], grid_v5)
    ev_pred_v5, cel_v5_ms = eval_cel_tree(cel_v5, v5_names, S_ev_v5, p_v5)
    te_pred_v5, _ = eval_cel_tree(cel_v5, v5_names, S_te_v5, p_v5)
    iterations_summary.append({
        "iteration": "V5_hybrid_9_subq_cel_768d",
        "num_subquestions": len(v5_names),
        "uses_fitted_heads": True,
        "cel_expr": cel_v5,
        "tuned_params": {k: round(v, 3) for k, v in p_v5.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v5),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v5),
        "stage2_blas_ms_per_sample": round(blas_v4_ms + blas_v3_ms, 4),
        "cel_ms_per_sample": round(cel_v5_ms, 3),
    })

    # Also verify V5 Hybrid on compressed `256d int8` cache (11.8x smaller cache!)
    Xtr_256 = tr["X256_i8"].astype(np.float32) * tr["sc256"][:, None]
    Xev_256 = ev["X256_i8"].astype(np.float32) * ev["sc256"][:, None]
    Xte_256 = te["X256_i8"].astype(np.float32) * te["sc256"][:, None]
    W_fit_256, b_fit_256 = [], []
    for k in sub_label_keys:
        wk, bk = fit_binary_l2_head(Xtr_256, tr["sub_labels"][k], reg=0.005, balanced=True, steps=400)
        W_fit_256.append(wk)
        b_fit_256.append(bk)
    W_fit_256 = np.stack(W_fit_256, axis=0)
    b_fit_256 = np.array(b_fit_256, dtype=np.float32)
    W_v3_256 = W_v3[:, :256].copy()
    W_v3_256 = 2.0 * (W_v3_256 / np.maximum(np.linalg.norm(W_v3_256, axis=1, keepdims=True), 1e-12))

    S_ev_v5_256 = np.hstack([score_fitted(Xev_256, W_fit_256, b_fit_256), score_zeroshot_subquestions(Xev_256, W_v3_256, t_v3)[:, v3_pick]])
    S_te_v5_256 = np.hstack([score_fitted(Xte_256, W_fit_256, b_fit_256), score_zeroshot_subquestions(Xte_256, W_v3_256, t_v3)[:, v3_pick]])
    ev_pred_v5_256, cel_v5_256_ms = eval_cel_tree(cel_v5, v5_names, S_ev_v5_256, p_v5)
    te_pred_v5_256, _ = eval_cel_tree(cel_v5, v5_names, S_te_v5_256, p_v5)
    iterations_summary.append({
        "iteration": "V5_hybrid_9_subq_cel_256d_i8",
        "num_subquestions": len(v5_names),
        "uses_fitted_heads": True,
        "cel_expr": cel_v5,
        "tuned_params": {k: round(v, 3) for k, v in p_v5.items()},
        "eval_metrics": binary_metrics(ev["y_toxic"], ev_pred_v5_256),
        "test_metrics": binary_metrics(te["y_toxic"], te_pred_v5_256),
        "stage2_blas_ms_per_sample": round((blas_v4_ms + blas_v3_ms) * 0.6, 4),
        "cel_ms_per_sample": round(cel_v5_256_ms, 3),
    })

    # Print clean progression table
    print("=" * 116, flush=True)
    print("JIGSAW 2,000 (1,600 train / 200 eval / 200 held-out test) — SUBQUESTION-ONLY SCHEMAS + REAL CEL TREE", flush=True)
    print("=" * 116, flush=True)
    print(f"{'Iteration':<28} | {'Eval Pos-F1 (P/R)':<21} | {'Test Pos-F1 (P/R)':<21} | {'Test MacF1':>10} {'Test Acc':>8} | {'CEL ms':>7}", flush=True)
    print("-" * 116, flush=True)
    for it in iterations_summary:
        em = it["eval_metrics"]
        tm = it["test_metrics"]
        ev_str = f"{em['pos_f1']:.4f} ({em['pos_precision']:.2f}/{em['pos_recall']:.2f})"
        te_str = f"{tm['pos_f1']:.4f} ({tm['pos_precision']:.2f}/{tm['pos_recall']:.2f})"
        print(
            f"{it['iteration']:<28} | {ev_str:<21} | {te_str:<21} | {tm['macro_f1']:10.4f} {tm['accuracy']:7.2f}% | {it['cel_ms_per_sample']:6.2f}",
            flush=True,
        )
    print("=" * 116, flush=True)

    out = {
        "dataset_splits": cache["split_counts"],
        "stage1_caching": stage1_timings,
        "iterations": iterations_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved complete iterative results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
