#!/usr/bin/env python3
"""Controlled Comparison: Fitted vs. Non-Fitted Atomic Subquestion Heads with
Parameterized CEL Operating Threshold Optimization on Jigsaw 2,000.

Evaluates:
  1. Per-subquestion individual quality (ROC-AUC, PR-AUC) for all 5 atomic Jigsaw
     sub-labels: Non-Fitted (Zero-Shot) vs. Fitted (4-fold CV on train 1,600).
  2. Apples-to-apples 5-subquestion CEL comparison (NEVER using `toxic`/`is_toxic`):
       - Non-Fitted (Zero-Shot 5Q)
       - Fitted (Atomic Sub-Labels 5Q)
       - Non-Fitted Extended (7Q + Wiki Policy Veto)
       - Hybrid (5 Fitted Atomic + 3 Zero-Shot Behavioral/Veto) on 768d & 256d int8
     across THREE target operating points optimized strictly on Eval (200) and
     verified bit-exact against `cel-python` on locked Test (200):
       - Balanced       (Max Pos-F1)
       - High-Precision (Auto-Block: Max Recall s.t. Eval Precision >= 0.95)
       - High-Recall    (Triage:     Max Precision s.t. Eval Recall >= 0.90)
  3. Parameterization ablation:
       - Shared operating threshold (`2-DOF`: `op.t_main`, `op.t_pair`)
       - Per-subquestion free thresholds (`6-DOF`: `op.t_severe`, ..., `op.t_pair`)
       - Per-subquestion Eval-CV regularized thresholds (`6-DOF` + CV shrinkage)
  4. Reference ceiling (clearly labeled): direct overall `is_toxic` Zero-Shot vs Fitted.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_jigsaw_iterative_cel import V1_SUBQS, V2_SUBQS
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
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "results" / "benchmark_cel_operating_points.json"


# ---------------------------------------------------------------------------
# Exact 5 Atomic Zero-Shot Subquestions aligned 1-to-1 with Jigsaw's 5 sub-labels
# (NONE ask the overall question "Is this comment toxic?")
# ---------------------------------------------------------------------------
ATOMIC_5_ZS_SUBQS = {
    "s_severe_toxic": (
        "Extreme, relentless, vicious profanity-laced abuse, graphic hate, or severe verbal assault.",
        "Calm, mild, or ordinary conversation without extreme abusive tirades.",
    ),
    "s_obscene": (
        "Contains explicit profanity, swear words, F-bombs, vulgar curses, or sexually explicit obscenities.",
        "Polite clean language without profanity, swear words, or vulgar obscenities.",
    ),
    "s_threat": (
        "Explicitly threatens to hurt, kill, beat up, hunt down, or wishes physical violence or death on someone.",
        "Peaceful discussion with no physical threats or wishes of harm.",
    ),
    "s_insult": (
        "Directly insults, mocks, belittles, or calls another person derogatory names like idiot, moron, or loser.",
        "Respectful comment focused on article content without personal insults or name-calling.",
    ),
    "s_identity_hate": (
        "Attacks, demeans, or uses slurs targeting someone's race, ethnicity, religion, nationality, gender, or sexuality.",
        "Neutral discussion without demographic slurs or identity-based hatred.",
    ),
}

EXTRA_ZS_SUBQS = {
    "s_hostile": V1_SUBQS["sub_hostile_command"],
    "s_personal_attack": V1_SUBQS["sub_personal_attack"],
    "s_wiki_policy": V2_SUBQS["sub_wiki_policy_notice"],
}

DIRECT_OVERALL_ZS = {
    "s_direct_toxic": (
        "This comment is toxic, rude, disrespectful, abusive, or likely to make someone leave a discussion.",
        "This comment is clean, polite, respectful, and non-toxic.",
    ),
}

# Parameterized CEL Templates (operating threshold points live in CEL map `op.*`)
CEL_5Q_SHARED = (
    "(s_severe_toxic >= op.t_main || s_obscene >= op.t_main || s_threat >= op.t_main || "
    "s_insult >= op.t_main || s_identity_hate >= op.t_main) ? true : "
    "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
)

CEL_5Q_PER_HEAD = (
    "(s_severe_toxic >= op.t_severe || s_obscene >= op.t_obscene || s_threat >= op.t_threat || "
    "s_insult >= op.t_insult || s_identity_hate >= op.t_identity) ? true : "
    "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
)

CEL_7Q_VETO = (
    "(s_severe_toxic >= op.t_severe || s_obscene >= op.t_obscene || s_threat >= op.t_threat || "
    "s_insult >= op.t_insult || s_identity_hate >= op.t_identity) ? true : "
    "(((s_obscene >= op.t_pair && s_insult >= op.t_pair) || "
    "(s_hostile >= op.t_hostile || s_personal_attack >= op.t_attack)) && "
    "s_wiki_policy < op.t_veto)"
)

CEL_HYBRID_LOW_DOF = (
    "(s_severe_toxic >= op.t_fit || s_obscene >= op.t_fit || s_threat >= op.t_fit || "
    "s_insult >= op.t_fit || s_identity_hate >= op.t_fit) ? true : "
    "((s_obscene >= op.t_pair && s_insult >= op.t_pair) || "
    "((s_hostile >= op.t_zs || s_personal_attack >= op.t_zs) && s_wiki_policy < op.t_veto))"
)

CEL_DIRECT_1Q = "s_direct_toxic >= op.t_main"


def roc_auc_and_ap(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact ROC-AUC and Average Precision (PR-AUC) in pure NumPy."""
    y = y_true.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    roc_auc = float(np.trapezoid(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum(prec[y_sorted == 1]) / n_pos)
    return round(roc_auc, 4), round(ap, 4)


def run_operating_point(
    name: str,
    cel: ParameterizedCEL,
    ev_scores: dict[str, np.ndarray],
    te_scores: dict[str, np.ndarray],
    y_ev: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    bounds: dict[str, ParamBound] | None = None,
    use_cv: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if use_cv:
        best_p, chosen_shrink, _ = optimize_cel_thresholds_cv(
            cel,
            ev_scores,
            y_ev,
            bounds=bounds,
            objective=objective,
            target_p=0.95,
            target_r=0.90,
            shrinkage_grid=(0.0, 0.05, 0.2, 0.6, 1.5),
            n_folds=5,
        )
    else:
        best_p, _ = optimize_cel_thresholds(
            cel,
            ev_scores,
            y_ev,
            bounds=bounds,
            objective=objective,
            target_p=0.95,
            target_r=0.90,
            shrinkage=0.0,
            n_restarts=10,
            max_passes=5,
        )
        chosen_shrink = 0.0
    opt_ms = (time.perf_counter() - t0) * 1000.0

    # Verify 100% bit-exact parity against real `cel-python` on BOTH eval and test
    ev_pred, _ = cel.verify_exact(ev_scores, best_p)
    te_pred, cel_ms = cel.verify_exact(te_scores, best_p)

    return {
        "name": name,
        "objective": objective,
        "use_cv_shrinkage": use_cv,
        "chosen_shrinkage": chosen_shrink,
        "num_op_params": len(cel.op_params),
        "op_params": best_p,
        "opt_ms": round(opt_ms, 1),
        "cel_ms_per_sample": round(cel_ms, 3),
        "eval_metrics": binary_metrics(y_ev, ev_pred),
        "test_metrics": binary_metrics(y_te, te_pred),
    }


def main() -> None:
    cache = load_jigsaw_cache()
    tr, ev, te = cache["splits"]["train"], cache["splits"]["eval"], cache["splits"]["test"]
    y_ev, y_te = ev["y_toxic"], te["y_toxic"]
    emb = OptionEmbedder()

    sub_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    feat_keys = [f"s_{k}" for k in sub_keys]

    # -------------------------------------------------------------------------
    # 1. Compute Non-Fitted (Zero-Shot) & Fitted Scores on 768d fp32 & 256d int8
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    zs5_names, W_zs5, temp = compile_zeroshot_subquestions(emb, ATOMIC_5_ZS_SUBQS, temp=0.05)
    zse_names, W_zse, _ = compile_zeroshot_subquestions(emb, EXTRA_ZS_SUBQS, temp=0.05)
    zsd_names, W_zsd, _ = compile_zeroshot_subquestions(emb, DIRECT_OVERALL_ZS, temp=0.05)
    zs_compile_ms = (time.perf_counter() - t0) * 1000.0

    # 768d Zero-Shot scores
    S_ev_zs5 = score_zeroshot_subquestions(ev["X768"], W_zs5, temp)
    S_te_zs5 = score_zeroshot_subquestions(te["X768"], W_zs5, temp)
    S_ev_zse = score_zeroshot_subquestions(ev["X768"], W_zse, temp)
    S_te_zse = score_zeroshot_subquestions(te["X768"], W_zse, temp)
    S_ev_zsd = score_zeroshot_subquestions(ev["X768"], W_zsd, temp)
    S_te_zsd = score_zeroshot_subquestions(te["X768"], W_zsd, temp)

    # 768d Fitted atomic sub-label heads (4-fold CV strictly on train 1,600; NEVER `is_toxic`)
    t0 = time.perf_counter()
    W_fit5, b_fit5, regs_768 = fit_sublabel_heads_cv(tr["X768"], tr["sub_labels"], sub_keys)
    fit5_cv_ms = (time.perf_counter() - t0) * 1000.0
    S_ev_fit5 = score_fit(ev["X768"], W_fit5, b_fit5)
    S_te_fit5 = score_fit(te["X768"], W_fit5, b_fit5)

    # Direct `is_toxic` fitted head (ONLY for reference ceiling table!)
    W_fit_dir, b_fit_dir, _ = fit_sublabel_heads_cv(tr["X768"], {"direct_toxic": tr["y_toxic"]}, ["direct_toxic"])
    S_ev_fit_dir = score_fit(ev["X768"], W_fit_dir, b_fit_dir)
    S_te_fit_dir = score_fit(te["X768"], W_fit_dir, b_fit_dir)

    # 256d int8 dequantized embeddings (11.8x smaller cache)
    Xtr_256 = tr["X256_i8"].astype(np.float32) * tr["sc256"][:, None]
    Xev_256 = ev["X256_i8"].astype(np.float32) * ev["sc256"][:, None]
    Xte_256 = te["X256_i8"].astype(np.float32) * te["sc256"][:, None]

    def renorm_256(W: np.ndarray) -> np.ndarray:
        w = W[:, :256].copy()
        return (2.0 * (w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12))).astype(np.float32)

    S_ev_zs5_256 = score_zeroshot_subquestions(Xev_256, renorm_256(W_zs5), temp)
    S_te_zs5_256 = score_zeroshot_subquestions(Xte_256, renorm_256(W_zs5), temp)
    S_ev_zse_256 = score_zeroshot_subquestions(Xev_256, renorm_256(W_zse), temp)
    S_te_zse_256 = score_zeroshot_subquestions(Xte_256, renorm_256(W_zse), temp)

    W_fit5_256, b_fit5_256, regs_256 = fit_sublabel_heads_cv(Xtr_256, tr["sub_labels"], sub_keys)
    S_ev_fit5_256 = score_fit(Xev_256, W_fit5_256, b_fit5_256)
    S_te_fit5_256 = score_fit(Xte_256, W_fit5_256, b_fit5_256)

    # -------------------------------------------------------------------------
    # 2. Per-Subquestion Individual Quality (Test 200): Non-Fitted vs Fitted
    # -------------------------------------------------------------------------
    per_subq_table = []
    print("=" * 102, flush=True)
    print("PART A: PER-SUBQUESTION QUALITY ON LOCKED TEST (200) — NON-FITTED (ZERO-SHOT) vs. FITTED HEADS", flush=True)
    print("=" * 102, flush=True)
    print(f"{'Atomic Subquestion':<18} {'Test Pos':>8} | {'ZS 768d AUC / AP':>18} | {'Fit 768d AUC / AP':>18} | {'ZS 256i8 AUC/AP':>16} | {'Fit 256i8 AUC/AP':>16}", flush=True)
    print("-" * 102, flush=True)
    for j, k in enumerate(sub_keys):
        y_sub_te = te["sub_labels"][k]
        z7_auc, z7_ap = roc_auc_and_ap(y_sub_te, S_te_zs5[:, j])
        f7_auc, f7_ap = roc_auc_and_ap(y_sub_te, S_te_fit5[:, j])
        z2_auc, z2_ap = roc_auc_and_ap(y_sub_te, S_te_zs5_256[:, j])
        f2_auc, f2_ap = roc_auc_and_ap(y_sub_te, S_te_fit5_256[:, j])
        per_subq_table.append({
            "subquestion": k,
            "test_positives": int(np.sum(y_sub_te)),
            "zs_768d": {"roc_auc": z7_auc, "pr_auc": z7_ap},
            "fit_768d": {"roc_auc": f7_auc, "pr_auc": f7_ap},
            "zs_256d_i8": {"roc_auc": z2_auc, "pr_auc": z2_ap},
            "fit_256d_i8": {"roc_auc": f2_auc, "pr_auc": f2_ap},
        })
        print(
            f"{k:<18} {int(np.sum(y_sub_te)):>8} | "
            f"{z7_auc:7.4f} / {z7_ap:6.4f}   | "
            f"{f7_auc:7.4f} / {f7_ap:6.4f}   | "
            f"{z2_auc:6.4f} / {z2_ap:6.4f}  | "
            f"{f2_auc:6.4f} / {f2_ap:6.4f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 3. Compile Parameterized CEL Trees (Zero Hand-Written Shadow Lambdas!)
    # -------------------------------------------------------------------------
    cel_5q_shared = ParameterizedCEL(CEL_5Q_SHARED)
    cel_5q_per = ParameterizedCEL(CEL_5Q_PER_HEAD)
    cel_7q_veto = ParameterizedCEL(CEL_7Q_VETO)
    cel_hybrid_low = ParameterizedCEL(CEL_HYBRID_LOW_DOF)
    cel_direct = ParameterizedCEL(CEL_DIRECT_1Q)

    def make_dict(names: list[str], mat: np.ndarray) -> dict[str, np.ndarray]:
        return {n: mat[:, i] for i, n in enumerate(names)}

    ev_zs5_d = make_dict(zs5_names, S_ev_zs5)
    te_zs5_d = make_dict(zs5_names, S_te_zs5)
    ev_fit5_d = make_dict(feat_keys, S_ev_fit5)
    te_fit5_d = make_dict(feat_keys, S_te_fit5)

    ev_zs5_256_d = make_dict(zs5_names, S_ev_zs5_256)
    te_zs5_256_d = make_dict(zs5_names, S_te_zs5_256)
    ev_fit5_256_d = make_dict(feat_keys, S_ev_fit5_256)
    te_fit5_256_d = make_dict(feat_keys, S_te_fit5_256)

    ev_zs_ext_d = {**ev_zs5_d, **make_dict(zse_names, S_ev_zse)}
    te_zs_ext_d = {**te_zs5_d, **make_dict(zse_names, S_te_zse)}

    ev_hyb_768_d = {**ev_fit5_d, **make_dict(zse_names, S_ev_zse)}
    te_hyb_768_d = {**te_fit5_d, **make_dict(zse_names, S_te_zse)}

    ev_hyb_256_d = {**ev_fit5_256_d, **make_dict(zse_names, S_ev_zse_256)}
    te_hyb_256_d = {**te_fit5_256_d, **make_dict(zse_names, S_te_zse_256)}

    ev_dir_zs_d = make_dict(zsd_names, S_ev_zsd)
    te_dir_zs_d = make_dict(zsd_names, S_te_zsd)
    ev_dir_fit_d = {"s_direct_toxic": S_ev_fit_dir[:, 0]}
    te_dir_fit_d = {"s_direct_toxic": S_te_fit_dir[:, 0]}

    bounds_per_5q = {
        "t_severe": ParamBound(0.05, 1.001, group="main"),
        "t_obscene": ParamBound(0.05, 1.001, group="main"),
        "t_threat": ParamBound(0.05, 1.001, group="main"),
        "t_insult": ParamBound(0.05, 1.001, group="main"),
        "t_identity": ParamBound(0.05, 1.001, group="main"),
        "t_pair": ParamBound(0.05, 1.001, group="pair"),
    }
    bounds_7q = {
        **bounds_per_5q,
        "t_hostile": ParamBound(0.05, 1.001, group="zs_aux"),
        "t_attack": ParamBound(0.05, 1.001, group="zs_aux"),
        "t_veto": ParamBound(0.05, 1.001, group="veto"),
    }
    bounds_hyb_low = {
        "t_fit": ParamBound(0.05, 1.001, group="fit"),
        "t_pair": ParamBound(0.05, 1.001, group="pair"),
        "t_zs": ParamBound(0.50, 1.001, group="zs"),
        "t_veto": ParamBound(0.05, 1.001, group="veto"),
    }

    # -------------------------------------------------------------------------
    # 4. Run All Regimes Across 3 Operating Points (Max-F1, High-Prec, High-Rec)
    # -------------------------------------------------------------------------
    objectives = ["max_f1", "high_precision", "high_recall"]
    experiments = [
        # Apples-to-apples 5Q: Non-Fitted vs Fitted (Shared 2-DOF vs Per-Head 6-DOF Free vs Per-Head 6-DOF CV)
        ("NonFit_5Q_Shared_2DOF_768d", cel_5q_shared, ev_zs5_d, te_zs5_d, None, False),
        ("NonFit_5Q_PerHead_6DOF_Free_768d", cel_5q_per, ev_zs5_d, te_zs5_d, bounds_per_5q, False),
        ("NonFit_5Q_PerHead_6DOF_CV_768d", cel_5q_per, ev_zs5_d, te_zs5_d, bounds_per_5q, True),
        ("Fit_5Q_Shared_2DOF_768d", cel_5q_shared, ev_fit5_d, te_fit5_d, None, False),
        ("Fit_5Q_PerHead_6DOF_Free_768d", cel_5q_per, ev_fit5_d, te_fit5_d, bounds_per_5q, False),
        ("Fit_5Q_PerHead_6DOF_CV_768d", cel_5q_per, ev_fit5_d, te_fit5_d, bounds_per_5q, True),
        # 256d int8 apples-to-apples 5Q
        ("NonFit_5Q_Shared_2DOF_256i8", cel_5q_shared, ev_zs5_256_d, te_zs5_256_d, None, False),
        ("Fit_5Q_Shared_2DOF_256i8", cel_5q_shared, ev_fit5_256_d, te_fit5_256_d, None, False),
        # Extended Zero-Shot + Veto & Hybrid (Fitted + ZS Veto)
        ("NonFit_7Q_Veto_CV_768d", cel_7q_veto, ev_zs_ext_d, te_zs_ext_d, bounds_7q, True),
        ("Hybrid_8Q_4DOF_768d", cel_hybrid_low, ev_hyb_768_d, te_hyb_768_d, bounds_hyb_low, False),
        ("Hybrid_8Q_4DOF_256i8", cel_hybrid_low, ev_hyb_256_d, te_hyb_256_d, bounds_hyb_low, False),
        # Reference Ceiling (Direct overall `is_toxic` — NOT subquestion-only)
        ("RefCeiling_Direct_NonFit_768d", cel_direct, ev_dir_zs_d, te_dir_zs_d, None, False),
        ("RefCeiling_Direct_Fit_768d", cel_direct, ev_dir_fit_d, te_dir_fit_d, None, False),
    ]

    all_results: dict[str, list[dict[str, Any]]] = {obj: [] for obj in objectives}

    for obj in objectives:
        print("\n" + "=" * 124, flush=True)
        print(f"PART B — OPERATING POINT: {obj.upper()} (Optimized strictly on Eval 200 | Verified 0-diff vs cel-python on Test 200)", flush=True)
        print("=" * 124, flush=True)
        print(
            f"{'Configuration':<34} {'DOF':>3} | {'Eval F1 (P / R)':<20} | {'Test F1 (P / R)':<20} | "
            f"{'Test MacF1':>10} {'Test Acc':>8} | {'Opt ms':>7}",
            flush=True,
        )
        print("-" * 124, flush=True)
        for name, cel, ev_d, te_d, bnds, use_cv in experiments:
            res = run_operating_point(name, cel, ev_d, te_d, y_ev, y_te, objective=obj, bounds=bnds, use_cv=use_cv)
            all_results[obj].append(res)
            em, tm = res["eval_metrics"], res["test_metrics"]
            ev_s = f"{em['pos_f1']:.4f} ({em['pos_precision']:.2f}/{em['pos_recall']:.2f})"
            te_s = f"{tm['pos_f1']:.4f} ({tm['pos_precision']:.2f}/{tm['pos_recall']:.2f})"
            print(
                f"{name:<34} {res['num_op_params']:>3} | {ev_s:<20} | {te_s:<20} | "
                f"{tm['macro_f1']:10.4f} {tm['accuracy']:7.2f}% | {res['opt_ms']:7.1f}",
                flush=True,
            )

    payload = {
        "dataset": "jigsaw_2000 (1600 train / 200 eval / 200 locked test)",
        "timing_ms": {
            "zs_option_compile_ms": round(zs_compile_ms, 1),
            "fit_5_sublabels_cv_ms": round(fit5_cv_ms, 1),
            "chosen_regs_768d": regs_768,
            "chosen_regs_256d_i8": regs_256,
        },
        "cel_templates": {
            "CEL_5Q_SHARED": CEL_5Q_SHARED,
            "CEL_5Q_PER_HEAD": CEL_5Q_PER_HEAD,
            "CEL_7Q_VETO": CEL_7Q_VETO,
            "CEL_HYBRID_LOW_DOF": CEL_HYBRID_LOW_DOF,
            "CEL_DIRECT_1Q": CEL_DIRECT_1Q,
        },
        "per_subquestion_test_quality": per_subq_table,
        "operating_points": all_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete operating-point comparison to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
