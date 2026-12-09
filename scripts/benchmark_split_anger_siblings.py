#!/usr/bin/env python3
"""Split `anger` into Atomic Sub-Questions + Explicit Sibling Separators
(`annoyance`, `disapproval`, `disgust`, `emphatic_praise`) to decide whether
`anger` should be accounted for or attributed to a sibling / non-anger.

Evaluates 6 architectures on GoEmotions 2,000 (1,600 train / 200 eval / 200 locked test):
  M1_Mono_ZS_Anger:                 Single monolithic zero-shot `s_anger`
  M2_Split_ZS_4Facets:              4 atomic zero-shot anger facets (no sibling vetoes)
  M3_Split_ZS_4Facets_4SibVetoes:   4 anger facets + 4 sibling-separator vetoes via CEL
  M4_Mono_Fit_Anger:                Single monolithic fitted `anger` vs all 1,529 non-anger
  M5_Fit_CleanAnger_3SibContrast:   Fitted `anger vs non-sibling` + 3 dedicated pairwise
                                    sibling-contrast heads (`vs annoyance`, `vs disapproval`,
                                    `vs disgust`) gated via parameterized CEL (`op.*`)
  M6_Hybrid_SplitAnger_CEL:         M5 + zero-shot facets + emphatic-praise veto via CEL

Reports on locked Test (200):
  - `anger` Pos-F1, Precision, Recall, TP/FP/FN
  - Exact Sibling False-Positive Rate (how many of the 19 annoyance/disapproval/disgust-only
    rows falsely trigger `anger`!)
  - Per-sibling separation AUC (`anger` vs `annoyance`, `disapproval`, `disgust`)
  - Downstream `is_negative` CEL comparison (monolithic anger vs split anger gate)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_cel_operating_points import roc_auc_and_ap
from benchmark_goemotions_and_sample_efficiency import (
    GOEMO_NEG_7_ZS,
    NEG_7_KEYS,
    load_goemotions_cache,
    make_dict,
)
from benchmark_jigsaw_v6_cel import fit_sublabel_heads_cv, score_fit
from cel_threshold_optimizer import (
    ParamBound,
    ParameterizedCEL,
    optimize_cel_thresholds,
    optimize_cel_thresholds_cv,
)
from jigsaw_cel_engine import (
    OptionEmbedder,
    binary_metrics,
    compile_zeroshot_subquestions,
    fit_binary_l2_head,
    score_zeroshot_subquestions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "results" / "benchmark_split_anger_siblings.json"

# ---------------------------------------------------------------------------
# Split `anger` Atomic Facets (Zero-Shot — NONE ask "Is this anger?")
# ---------------------------------------------------------------------------
ANGER_4_FACETS_ZS = {
    "ang_profane_rage": (
        "Explosive profanity, F-bombs, swearing in rage, or shouting in ALL CAPS out of fury.",
        "Calm, polite, lowercase text with no angry profanity or furious shouting.",
    ),
    "ang_hostile_attack": (
        "Hostile personal attack calling someone an idiot, asshole, or moron, telling them off, or wishing harm.",
        "Civil remark without personal insults, hostility, or aggressive threats.",
    ),
    "ang_outrage_condemn": (
        "Fierce indignation, furious blame, or outraged condemnation calling something unacceptable or the worst.",
        "Mild casual observation, neutral fact, or calm opinion without outrage.",
    ),
    "ang_furious_venting": (
        "Pissed-off ranting, yelling, furious rhetorical questions like 'how dare' or 'where the hell'.",
        "Relaxed conversational tone, curiosity, or gentle everyday comment.",
    ),
}

# Explicit Sibling-Separator / Veto Sub-Questions (Zero-Shot)
SIBLING_4_VETOES_ZS = {
    "sib_mild_annoyance": (
        "Mild pet peeve, mundane inconvenience, subtle irritation, or everyday impatience without rage or hostility.",
        "Furious explosive anger, screaming, or aggressive personal attack.",
    ),
    "sib_calm_disapproval": (
        "Reasoned disagreement, factual debate, policy critique, or calmly stating someone is wrong without fury.",
        "Explosive rage, profanity-laced outburst, or hostile shouting.",
    ),
    "sib_visceral_disgust": (
        "Physical revulsion, gross-out, nausea, calling something creepy, nasty, or disgusting without fury.",
        "Hot-tempered rage, shouting, or furious hostility.",
    ),
    "sib_emphatic_praise": (
        "Enthusiastic compliment, admiration, love, excitement, or positive swearing like 'fucking love this'.",
        "Hostile angry attack, furious complaint, or hateful condemnation.",
    ),
}

# Parameterized CEL Templates for `anger` Accounting Gate (`op.*`)
CEL_M1_MONO = "s_anger >= op.t_ang"

CEL_M2_SPLIT_ZS = (
    "(ang_profane_rage >= op.t_hi || ang_hostile_attack >= op.t_hi || "
    "ang_outrage_condemn >= op.t_hi || ang_furious_venting >= op.t_hi) ? true : "
    "(((ang_profane_rage >= op.t_cor ? 1 : 0) + (ang_hostile_attack >= op.t_cor ? 1 : 0) + "
    "(ang_outrage_condemn >= op.t_cor ? 1 : 0) + (ang_furious_venting >= op.t_cor ? 1 : 0)) >= 2)"
)

CEL_M3_SPLIT_ZS_VETO = (
    "((ang_profane_rage >= op.t_hi || ang_hostile_attack >= op.t_hi || "
    "ang_outrage_condemn >= op.t_hi || ang_furious_venting >= op.t_hi) && "
    "sib_emphatic_praise < op.t_praise) ? true : "
    "((((ang_profane_rage >= op.t_cor ? 1 : 0) + (ang_hostile_attack >= op.t_cor ? 1 : 0) + "
    "(ang_outrage_condemn >= op.t_cor ? 1 : 0) + (ang_furious_venting >= op.t_cor ? 1 : 0)) >= 2) && "
    "sib_mild_annoyance < op.t_sib && sib_calm_disapproval < op.t_sib && "
    "sib_visceral_disgust < op.t_sib && sib_emphatic_praise < op.t_praise)"
)

CEL_M4_MONO_FIT = "fit_anger_mono >= op.t_ang"

CEL_M5_FIT_SIB_CONTRAST = (
    "fit_ang_vs_clean >= op.t_clean && "
    "(fit_ang_vs_clean >= op.t_strong || "
    "(fit_ang_vs_annoyance >= op.t_ann && "
    "fit_ang_vs_disapproval >= op.t_disapp && "
    "fit_ang_vs_disgust >= op.t_disg))"
)

CEL_M5_FIT_SIB_SHARED = (
    "fit_ang_vs_clean >= op.t_clean && "
    "(fit_ang_vs_clean >= op.t_strong || "
    "(fit_ang_vs_annoyance >= op.t_sib && "
    "fit_ang_vs_disapproval >= op.t_sib && "
    "fit_ang_vs_disgust >= op.t_sib))"
)

CEL_M6_HYBRID = (
    "fit_ang_vs_clean >= op.t_clean && "
    "sib_emphatic_praise < op.t_praise && "
    "(fit_ang_vs_clean >= op.t_strong || "
    "((fit_ang_vs_annoyance >= op.t_sib && fit_ang_vs_disapproval >= op.t_sib && fit_ang_vs_disgust >= op.t_sib) || "
    "(ang_profane_rage >= op.t_zs || ang_hostile_attack >= op.t_zs)))"
)


def fit_head_cv_1d(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """4-fold CV L2 reg selection on a binary subset (X, y)."""
    N = len(y)
    best_reg, best_f1 = 0.01, -1.0
    for reg in (0.001, 0.005, 0.02, 0.08):
        oof = np.zeros(N, dtype=np.float32)
        for fold in range(4):
            vm = (np.arange(N) % 4) == fold
            if np.sum(y[~vm] == 1) == 0 or np.sum(y[~vm] == 0) == 0:
                continue
            wf, bf = fit_binary_l2_head(X[~vm], y[~vm], reg=reg, balanced=True, steps=250)
            oof[vm] = 1.0 / (1.0 + np.exp(-np.clip(X[vm] @ wf + bf, -30, 30)))
        f1 = binary_metrics(y, (oof >= 0.5).astype(np.int64))["pos_f1"]
        if f1 > best_f1:
            best_f1, best_reg = f1, reg
    w, b = fit_binary_l2_head(X, y, reg=best_reg, balanced=True, steps=400)
    return w, b, best_reg


def sigmoid_1d(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30.0, 30.0)))).astype(np.float32)


def sibling_fp_breakdown(preds: np.ndarray, sub_labels: dict[str, np.ndarray]) -> dict[str, Any]:
    y_ang = sub_labels["anger"]
    ann_only = (sub_labels["annoyance"] == 1) & (y_ang == 0)
    disapp_only = (sub_labels["disapproval"] == 1) & (y_ang == 0)
    disg_only = (sub_labels["disgust"] == 1) & (y_ang == 0)
    any_sib_only = ann_only | disapp_only | disg_only
    non_sib_neg = (y_ang == 0) & (~any_sib_only)

    return {
        "sib_only_total": int(np.sum(any_sib_only)),
        "sib_only_fp": int(np.sum((preds == 1) & any_sib_only)),
        "sib_fp_rate_pct": round(100.0 * float(np.sum((preds == 1) & any_sib_only)) / max(int(np.sum(any_sib_only)), 1), 1),
        "annoyance_fp": int(np.sum((preds == 1) & ann_only)),
        "disapproval_fp": int(np.sum((preds == 1) & disapp_only)),
        "disgust_fp": int(np.sum((preds == 1) & disg_only)),
        "non_sib_fp": int(np.sum((preds == 1) & non_sib_neg)),
    }


def main() -> None:
    t0 = time.perf_counter()
    go = load_goemotions_cache()
    tr, ev, te = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    emb = OptionEmbedder()
    temp = 0.05

    y_ang_tr = tr["sub_labels"]["anger"]
    y_ang_ev = ev["sub_labels"]["anger"]
    y_ang_te = te["sub_labels"]["anger"]

    # 1. Compile Zero-Shot Monolithic Anger + 4 Facets + 4 Sibling Vetoes
    _, W_mono_zs, _ = compile_zeroshot_subquestions(emb, {"s_anger": GOEMO_NEG_7_ZS["s_anger"]}, temp=temp)
    f4_names, W_f4, _ = compile_zeroshot_subquestions(emb, ANGER_4_FACETS_ZS, temp=temp)
    s4_names, W_s4, _ = compile_zeroshot_subquestions(emb, SIBLING_4_VETOES_ZS, temp=temp)

    ev_mono_zs = {"s_anger": score_zeroshot_subquestions(ev["X768"], W_mono_zs, temp)[:, 0]}
    te_mono_zs = {"s_anger": score_zeroshot_subquestions(te["X768"], W_mono_zs, temp)[:, 0]}
    ev_f4 = make_dict(f4_names, score_zeroshot_subquestions(ev["X768"], W_f4, temp))
    te_f4 = make_dict(f4_names, score_zeroshot_subquestions(te["X768"], W_f4, temp))
    ev_s4 = make_dict(s4_names, score_zeroshot_subquestions(ev["X768"], W_s4, temp))
    te_s4 = make_dict(s4_names, score_zeroshot_subquestions(te["X768"], W_s4, temp))

    # 2. Fit Monolithic Anger Head vs Sibling-Separated Contrastive Heads (strictly on train 1,600)
    # M4: Monolithic anger vs ALL 1,529 non-anger rows
    w_mono, b_mono, reg_mono = fit_head_cv_1d(tr["X768"], y_ang_tr)

    # M5a: Clean anger (71) vs NON-SIBLING negatives ONLY (excluding annoyance, disapproval, disgust)
    tr_sib_mask = (
        (tr["sub_labels"]["annoyance"] == 1)
        | (tr["sub_labels"]["disapproval"] == 1)
        | (tr["sub_labels"]["disgust"] == 1)
    )
    clean_mask = (y_ang_tr == 1) | ((y_ang_tr == 0) & (~tr_sib_mask))
    w_clean, b_clean, reg_clean = fit_head_cv_1d(tr["X768"][clean_mask], y_ang_tr[clean_mask])

    # M5b: Pairwise sibling-contrast heads (pure anger vs pure sibling!)
    contrast_info: dict[str, Any] = {
        "fit_anger_mono": {"n_pos": int(np.sum(y_ang_tr == 1)), "n_neg": int(np.sum(y_ang_tr == 0)), "reg": reg_mono},
        "fit_ang_vs_clean": {
            "n_pos": int(np.sum(y_ang_tr[clean_mask] == 1)),
            "n_neg": int(np.sum(y_ang_tr[clean_mask] == 0)),
            "reg": reg_clean,
        },
    }
    sib_heads: dict[str, tuple[np.ndarray, float]] = {}
    for sib in ("annoyance", "disapproval", "disgust"):
        y_sib = tr["sub_labels"][sib]
        pure_pos = (y_ang_tr == 1) & (y_sib == 0)
        pure_neg = (y_sib == 1) & (y_ang_tr == 0)
        mask = pure_pos | pure_neg
        w_s, b_s, r_s = fit_head_cv_1d(tr["X768"][mask], pure_pos[mask].astype(np.int64))
        sib_heads[sib] = (w_s, b_s)
        contrast_info[f"fit_ang_vs_{sib}"] = {
            "n_pos": int(np.sum(pure_pos)),
            "n_neg": int(np.sum(pure_neg)),
            "reg": r_s,
        }

    # Score all fitted heads on Eval & Test
    ev_fit = {
        "fit_anger_mono": sigmoid_1d(ev["X768"], w_mono, b_mono),
        "fit_ang_vs_clean": sigmoid_1d(ev["X768"], w_clean, b_clean),
        "fit_ang_vs_annoyance": sigmoid_1d(ev["X768"], *sib_heads["annoyance"]),
        "fit_ang_vs_disapproval": sigmoid_1d(ev["X768"], *sib_heads["disapproval"]),
        "fit_ang_vs_disgust": sigmoid_1d(ev["X768"], *sib_heads["disgust"]),
    }
    te_fit = {
        "fit_anger_mono": sigmoid_1d(te["X768"], w_mono, b_mono),
        "fit_ang_vs_clean": sigmoid_1d(te["X768"], w_clean, b_clean),
        "fit_ang_vs_annoyance": sigmoid_1d(te["X768"], *sib_heads["annoyance"]),
        "fit_ang_vs_disapproval": sigmoid_1d(te["X768"], *sib_heads["disapproval"]),
        "fit_ang_vs_disgust": sigmoid_1d(te["X768"], *sib_heads["disgust"]),
    }

    # 3. Pairwise Sibling-Separation Diagnostic on Locked Test (200)
    print("=" * 100, flush=True)
    print("PART A — PAIRWISE SIBLING SEPARATION ROC-AUC ON LOCKED TEST (Pure Anger [12] vs Each Sibling-Only)", flush=True)
    print("=" * 100, flush=True)
    print(f"{'Sibling vs Anger':<22} {'Test N (Ang/Sib)':>16} | {'Mono ZS AUC':>12} | {'Mono Fit AUC':>13} | {'Clean+Contrast Head AUC':>23}", flush=True)
    print("-" * 100, flush=True)
    pairwise_sep = []
    for sib in ("annoyance", "disapproval", "disgust"):
        y_sib_te = te["sub_labels"][sib]
        pure_pos = (y_ang_te == 1) & (y_sib_te == 0)
        pure_neg = (y_sib_te == 1) & (y_ang_te == 0)
        m = pure_pos | pure_neg
        y_pair = pure_pos[m].astype(np.int64)
        a_zs, _ = roc_auc_and_ap(y_pair, te_mono_zs["s_anger"][m])
        a_mf, _ = roc_auc_and_ap(y_pair, te_fit["fit_anger_mono"][m])
        a_ct, _ = roc_auc_and_ap(y_pair, te_fit[f"fit_ang_vs_{sib}"][m])
        pairwise_sep.append({
            "sibling": sib,
            "test_pure_anger": int(np.sum(pure_pos)),
            "test_pure_sibling": int(np.sum(pure_neg)),
            "mono_zs_auc": a_zs,
            "mono_fit_auc": a_mf,
            "contrast_head_auc": a_ct,
        })
        print(
            f"anger vs {sib:<13} {f'{int(np.sum(pure_pos))}/{int(np.sum(pure_neg))}':>16} | "
            f"{a_zs:12.4f} | {a_mf:13.4f} | {a_ct:23.4f}",
            flush=True,
        )

    # 4. Compare All 7 CEL Architectures on `anger` Accounting Decision (Locked Test 200)
    ev_all = {**ev_mono_zs, **ev_f4, **ev_s4, **ev_fit}
    te_all = {**te_mono_zs, **te_f4, **te_s4, **te_fit}

    models = [
        ("M1_Mono_ZS_Anger", ParameterizedCEL(CEL_M1_MONO), None, False),
        ("M2_Split_ZS_4Facets", ParameterizedCEL(CEL_M2_SPLIT_ZS), None, False),
        (
            "M3_Split_ZS_4Facets_4SibVetoes",
            ParameterizedCEL(CEL_M3_SPLIT_ZS_VETO),
            {
                "t_hi": ParamBound(0.60, 1.001, group="hi"),
                "t_cor": ParamBound(0.50, 0.99, group="cor"),
                "t_sib": ParamBound(0.40, 1.001, group="veto"),
                "t_praise": ParamBound(0.40, 1.001, group="veto"),
            },
            False,
        ),
        ("M4_Mono_Fit_Anger", ParameterizedCEL(CEL_M4_MONO_FIT), None, False),
        (
            "M5a_Fit_Clean_SibShared_3DOF",
            ParameterizedCEL(CEL_M5_FIT_SIB_SHARED),
            {
                "t_clean": ParamBound(0.30, 0.98, group="clean"),
                "t_strong": ParamBound(0.60, 1.001, group="strong"),
                "t_sib": ParamBound(0.15, 0.95, group="sib"),
            },
            False,
        ),
        (
            "M5b_Fit_Clean_3SibPerHead_CV",
            ParameterizedCEL(CEL_M5_FIT_SIB_CONTRAST),
            {
                "t_clean": ParamBound(0.30, 0.98, group="clean"),
                "t_strong": ParamBound(0.60, 1.001, group="strong"),
                "t_ann": ParamBound(0.15, 0.95, group="sib"),
                "t_disapp": ParamBound(0.15, 0.95, group="sib"),
                "t_disg": ParamBound(0.15, 0.95, group="sib"),
            },
            True,
        ),
        (
            "M6_Hybrid_SplitAnger_CEL",
            ParameterizedCEL(CEL_M6_HYBRID),
            {
                "t_clean": ParamBound(0.30, 0.98, group="clean"),
                "t_strong": ParamBound(0.60, 1.001, group="strong"),
                "t_sib": ParamBound(0.15, 0.95, group="sib"),
                "t_zs": ParamBound(0.75, 1.001, group="zs"),
                "t_praise": ParamBound(0.50, 1.001, group="veto"),
            },
            False,
        ),
    ]

    print("\n" + "=" * 124, flush=True)
    print("PART B — `ANGER` ACCOUNTING DECISION ON LOCKED TEST (200: 12 anger, 19 close-sibling-only, 169 other)", flush=True)
    print("=" * 124, flush=True)
    print(
        f"{'Architecture':<32} {'DOF':>3} | {'Eval F1 (P/R)':<18} | {'Test F1 (P/R)':<18} | "
        f"{'TP/FP/FN':>8} | {'Sib FP (/19)':>12} | {'Ann/Dis/Dsg':>11}",
        flush=True,
    )
    print("-" * 124, flush=True)

    arch_results = []
    test_anger_preds: dict[str, np.ndarray] = {}
    eval_anger_preds: dict[str, np.ndarray] = {}
    for name, cel, bnds, use_cv in models:
        if use_cv:
            best_p, sh, _ = optimize_cel_thresholds_cv(
                cel, ev_all, y_ang_ev, bounds=bnds, objective="max_f1",
                shrinkage_grid=(0.0, 0.1, 0.3, 0.8), n_folds=4,
            )
        else:
            best_p, _ = optimize_cel_thresholds(
                cel, ev_all, y_ang_ev, bounds=bnds, objective="max_f1",
                n_restarts=10, max_passes=5,
            )
            sh = 0.0
        ev_p, _ = cel.verify_exact(ev_all, best_p)
        te_p, cel_ms = cel.verify_exact(te_all, best_p)
        eval_anger_preds[name] = ev_p
        test_anger_preds[name] = te_p

        em = binary_metrics(y_ang_ev, ev_p)
        tm = binary_metrics(y_ang_te, te_p)
        sfp = sibling_fp_breakdown(te_p, te["sub_labels"])
        arch_results.append({
            "name": name,
            "dof": len(cel.op_params),
            "shrinkage": sh,
            "op_params": best_p,
            "cel_ms_per_sample": round(cel_ms, 3),
            "eval_metrics": em,
            "test_metrics": tm,
            "test_sibling_fp": sfp,
        })
        ev_s = f"{em['pos_f1']:.4f} ({em['pos_precision']:.2f}/{em['pos_recall']:.2f})"
        te_s = f"{tm['pos_f1']:.4f} ({tm['pos_precision']:.2f}/{tm['pos_recall']:.2f})"
        tpf = f"{tm['tp']}/{tm['fp']}/{tm['fn']}"
        s_str = f"{sfp['sib_only_fp']:>2}/19 ({sfp['sib_fp_rate_pct']:>4.1f}%)"
        b_str = f"{sfp['annoyance_fp']}/{sfp['disapproval_fp']}/{sfp['disgust_fp']}"
        print(
            f"{name:<32} {len(cel.op_params):>3} | {ev_s:<18} | {te_s:<18} | {tpf:>8} | {s_str:>12} | {b_str:>11}",
            flush=True,
        )

    # 5. Concrete Test Examples Showing Where Sibling Separation Fixed False Positives!
    p_m4 = test_anger_preds["M4_Mono_Fit_Anger"]
    p_m5a = test_anger_preds["M5a_Fit_Clean_SibShared_3DOF"]
    p_m1 = test_anger_preds["M1_Mono_ZS_Anger"]
    p_m3 = test_anger_preds["M3_Split_ZS_4Facets_4SibVetoes"]
    examples_log = []
    print("\n" + "=" * 124, flush=True)
    print("PART C — CONCRETE TEST CASES WHERE SPLIT ANGER + SIBLING SEPARATORS CHANGED THE DECISION", flush=True)
    print("=" * 124, flush=True)
    for i, s in enumerate(te["samples"]):
        if (p_m4[i] != p_m5a[i]) or (p_m1[i] != p_m3[i]):
            rec = {
                "idx": i,
                "true_emotions": s["emotions"],
                "true_anger": int(y_ang_te[i]),
                "M1_mono_zs": int(p_m1[i]),
                "M3_split_zs_veto": int(p_m3[i]),
                "M4_mono_fit": int(p_m4[i]),
                "M5a_clean_sib": int(p_m5a[i]),
                "scores": {
                    "fit_ang_vs_clean": round(float(te_fit["fit_ang_vs_clean"][i]), 3),
                    "vs_ann": round(float(te_fit["fit_ang_vs_annoyance"][i]), 3),
                    "vs_disapp": round(float(te_fit["fit_ang_vs_disapproval"][i]), 3),
                    "vs_disg": round(float(te_fit["fit_ang_vs_disgust"][i]), 3),
                },
                "text": s["text"][:110],
            }
            examples_log.append(rec)
    for rec in examples_log[:12]:
        print(
            f"  true={rec['true_emotions']} | ZS:{rec['M1_mono_zs']}->{rec['M3_split_zs_veto']} "
            f"Fit:{rec['M4_mono_fit']}->{rec['M5a_clean_sib']} | {rec['scores']} | {rec['text']}",
            flush=True,
        )

    payload = {
        "train_head_selection_counts": contrast_info,
        "pairwise_sibling_separation_test": pairwise_sep,
        "anger_accounting_architectures": arch_results,
        "concrete_diff_examples": examples_log[:15],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s | Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
