#!/usr/bin/env python3
"""1) Full Strategy & Parameterized CEL Operating-Point Evaluation on GoEmotions 2,000
   (same 1,600 train / 200 eval / 200 locked test protocol; atomic emotion subquestions ONLY).
2) Empirical Sample-Efficiency & Example-Selection Study on BOTH Jigsaw 2,000 & GoEmotions 2,000:
   - Part 2A: Training pool size sweep (`N_train` = 50, 100, 200, 400, 800, 1600) vs Zero-Shot
   - Part 2B: Per-head example selection (`k` positives = 5, 10, 20, 40, 80, all) comparing:
       * `random_1to3`:       k pos + 3k random neg (4k total per head)
       * `zs_hard_neg_1to3`:  k pos + 1k random neg + 2k Zero-Shot hard negatives (4k total)
       * `full_pool_balanced`: k pos + all train negatives (class-balanced L2 logistic)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_cel_operating_points import ATOMIC_5_ZS_SUBQS, CEL_5Q_SHARED, roc_auc_and_ap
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
GOEMO_DIR = BASE_DIR / "data" / "goemotions_2000"
OUT_JSON = BASE_DIR / "results" / "benchmark_goemotions_and_sample_efficiency.json"

NEG_7_KEYS = ["anger", "annoyance", "disapproval", "disgust", "sadness", "disappointment", "fear"]
POS_3_KEYS = ["gratitude", "admiration", "joy"]

# Strictly atomic emotion subquestions (NEVER asking "Is this comment negative?")
GOEMO_NEG_7_ZS = {
    "s_anger": (
        "Expresses strong anger, fury, rage, hostility, or aggressive shouting at someone or something.",
        "Calm, peaceful, or friendly comment with no anger or rage.",
    ),
    "s_annoyance": (
        "Expresses irritation, frustration, impatience, exasperation, or being annoyed by something.",
        "Relaxed, pleased, or neutral comment without irritation or frustration.",
    ),
    "s_disapproval": (
        "Expresses strong disagreement, criticism, condemnation, or rejecting someone's opinion or behavior.",
        "Agreeable, supportive, appreciative, or neutral factual statement.",
    ),
    "s_disgust": (
        "Expresses revulsion, repulsion, calling something gross, sickening, pathetic, or disgusting.",
        "Pleasant, positive, or neutral remark with no disgust or revulsion.",
    ),
    "s_sadness": (
        "Expresses sorrow, heartbreak, grief, crying, loneliness, or feeling deeply sad.",
        "Cheerful, happy, or neutral statement without sadness or grief.",
    ),
    "s_disappointment": (
        "Expresses being let down, discouraged, regretful, or disappointed that something failed or went badly.",
        "Satisfied, enthusiastic, encouraging, or neutral comment without disappointment.",
    ),
    "s_fear": (
        "Expresses fear, terror, dread, anxiety, panic, or being scared of something bad happening.",
        "Confident, calm, lighthearted, or neutral comment without fear or dread.",
    ),
}

GOEMO_POS_3_ZS = {
    "s_gratitude": (
        "Expresses thanks, appreciation, or gratitude toward someone.",
        "Complaint, criticism, or comment without thanks.",
    ),
    "s_admiration": (
        "Praises, compliments, or admires someone or something as awesome, impressive, or great.",
        "Critical, angry, sad, or indifferent comment without praise.",
    ),
    "s_joy": (
        "Expresses happiness, delight, excitement, celebration, or loving something.",
        "Unhappy, frustrated, angry, or neutral comment without joy.",
    ),
}

GOEMO_DIRECT_ZS = {
    "s_direct_neg": (
        "This comment has an overall negative, unhappy, critical, or unpleasant emotional sentiment.",
        "This comment has a positive, neutral, curious, or pleasant sentiment.",
    ),
}

# Parameterized CEL Templates for GoEmotions (`op.*` operating thresholds)
CEL_7Q_SHARED = (
    "(s_anger >= op.t_main || s_annoyance >= op.t_main || s_disapproval >= op.t_main || "
    "s_disgust >= op.t_main || s_sadness >= op.t_main || s_disappointment >= op.t_main || "
    "s_fear >= op.t_main) ? true : "
    "(((s_anger >= op.t_pair ? 1 : 0) + (s_annoyance >= op.t_pair ? 1 : 0) + "
    "(s_disapproval >= op.t_pair ? 1 : 0) + (s_disgust >= op.t_pair ? 1 : 0) + "
    "(s_sadness >= op.t_pair ? 1 : 0) + (s_disappointment >= op.t_pair ? 1 : 0) + "
    "(s_fear >= op.t_pair ? 1 : 0)) >= 2)"
)

CEL_7Q_PER_HEAD = (
    "(s_anger >= op.t_anger || s_annoyance >= op.t_annoyance || s_disapproval >= op.t_disapproval || "
    "s_disgust >= op.t_disgust || s_sadness >= op.t_sadness || s_disappointment >= op.t_disappointment || "
    "s_fear >= op.t_fear) ? true : "
    "(((s_anger >= op.t_pair ? 1 : 0) + (s_annoyance >= op.t_pair ? 1 : 0) + "
    "(s_disapproval >= op.t_pair ? 1 : 0) + (s_disgust >= op.t_pair ? 1 : 0) + "
    "(s_sadness >= op.t_pair ? 1 : 0) + (s_disappointment >= op.t_pair ? 1 : 0) + "
    "(s_fear >= op.t_pair ? 1 : 0)) >= 2)"
)

CEL_10Q_POS_VETO = (
    "(s_anger >= op.t_strong || s_disgust >= op.t_strong || s_sadness >= op.t_strong || s_fear >= op.t_strong) ? true : "
    "((s_anger >= op.t_main || s_annoyance >= op.t_main || s_disapproval >= op.t_main || "
    "s_disgust >= op.t_main || s_sadness >= op.t_main || s_disappointment >= op.t_main || "
    "s_fear >= op.t_main) && s_gratitude < op.t_veto && s_admiration < op.t_veto && s_joy < op.t_veto)"
)

CEL_HYBRID_10Q = (
    "(s_anger >= op.t_fit || s_annoyance >= op.t_fit || s_disapproval >= op.t_fit || "
    "s_disgust >= op.t_fit || s_sadness >= op.t_fit || s_disappointment >= op.t_fit || "
    "s_fear >= op.t_fit) ? true : "
    "((zs_anger >= op.t_zs || zs_annoyance >= op.t_zs || zs_disapproval >= op.t_zs || "
    "zs_disgust >= op.t_zs || zs_sadness >= op.t_zs || zs_disappointment >= op.t_zs) && "
    "s_gratitude < op.t_veto && s_admiration < op.t_veto && s_joy < op.t_veto)"
)

CEL_DIRECT_1Q = "s_direct_neg >= op.t_main"


def load_goemotions_cache() -> dict[str, Any]:
    ds = json.loads((GOEMO_DIR / "dataset.json").read_text(encoding="utf-8"))
    samples = ds["samples"]
    npz = np.load(GOEMO_DIR / "cached_embeddings.npz")
    embs_768 = npz["embs_768"]
    embs_256_i8 = npz["embs_256_i8"]
    scales_256 = npz["scales_256"]

    all_keys = NEG_7_KEYS + POS_3_KEYS
    splits: dict[str, dict[str, Any]] = {}
    for sp in ("train", "eval", "test"):
        idx = [i for i, s in enumerate(samples) if s["split"] == sp]
        splits[sp] = {
            "indices": idx,
            "samples": [samples[i] for i in idx],
            "X768": embs_768[idx],
            "X256_i8": embs_256_i8[idx],
            "sc256": scales_256[idx],
            "y_overall": np.array([samples[i]["is_negative"] for i in idx], dtype=np.int64),
            "sub_labels": {
                k: np.array([samples[i]["labels"][k] for i in idx], dtype=np.int64)
                for k in all_keys
            },
        }
    return {"split_counts": ds["split_counts"], "splits": splits}


def renorm_256(W: np.ndarray) -> np.ndarray:
    w = W[:, :256].copy()
    return (2.0 * (w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12))).astype(np.float32)


def make_dict(names: list[str], mat: np.ndarray) -> dict[str, np.ndarray]:
    return {n: mat[:, i] for i, n in enumerate(names)}


def run_op(
    name: str,
    cel: ParameterizedCEL,
    ev_d: dict[str, np.ndarray],
    te_d: dict[str, np.ndarray],
    y_ev: np.ndarray,
    y_te: np.ndarray,
    objective: str,
    bounds: dict[str, ParamBound] | None = None,
    use_cv: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if use_cv:
        best_p, sh, _ = optimize_cel_thresholds_cv(
            cel, ev_d, y_ev, bounds=bounds, objective=objective, target_p=0.95, target_r=0.90,
            shrinkage_grid=(0.0, 0.05, 0.2, 0.6), n_folds=5,
        )
    else:
        best_p, _ = optimize_cel_thresholds(
            cel, ev_d, y_ev, bounds=bounds, objective=objective, target_p=0.95, target_r=0.90,
            n_restarts=8, max_passes=4,
        )
        sh = 0.0
    opt_ms = (time.perf_counter() - t0) * 1000.0
    ev_pred, _ = cel.verify_exact(ev_d, best_p)
    te_pred, cel_ms = cel.verify_exact(te_d, best_p)
    return {
        "name": name,
        "objective": objective,
        "dof": len(cel.op_params),
        "shrinkage": sh,
        "op_params": best_p,
        "opt_ms": round(opt_ms, 1),
        "cel_ms_per_sample": round(cel_ms, 3),
        "eval_metrics": binary_metrics(y_ev, ev_pred),
        "test_metrics": binary_metrics(y_te, te_pred),
    }


# ---------------------------------------------------------------------------
# Sample-Efficiency & Example-Selection Engine (Runs on BOTH Jigsaw & GoEmotions)
# ---------------------------------------------------------------------------

def run_sample_efficiency_study(
    ds_name: str,
    X_tr: np.ndarray,
    y_tr_overall: np.ndarray,
    sub_tr: dict[str, np.ndarray],
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    sub_te: dict[str, np.ndarray],
    sub_keys: list[str],
    S_tr_zs: np.ndarray,
    cel_shared: ParameterizedCEL,
    zs_test_f1_bal: float,
    zs_test_f1_hp: float,
    zs_mean_ap: float,
) -> dict[str, Any]:
    feat_names = [f"s_{k}" for k in sub_keys]

    # --- 2A: Stratified Training Pool Size Sweep (N_train = 50..1600) ---
    pool_sizes = [50, 100, 200, 400, 800, 1600]
    pool_results = []
    pos_all = np.where(y_tr_overall == 1)[0]
    neg_all = np.where(y_tr_overall == 0)[0]

    for N in pool_sizes:
        seeds = [0] if N == len(y_tr_overall) else [0, 1, 2]
        f1_bal_list, f1_hp_list, ap_list, avg_pos_list = [], [], [], []
        for sd in seeds:
            rng = np.random.default_rng(100 + sd)
            n_pos = int(round(N * 0.25))
            n_neg = N - n_pos
            idx = np.concatenate([
                rng.choice(pos_all, size=min(n_pos, len(pos_all)), replace=False),
                rng.choice(neg_all, size=min(n_neg, len(neg_all)), replace=False),
            ])
            X_sub = X_tr[idx]
            W_l, b_l, aps, npos_l = [], [], [], []
            for j, k in enumerate(sub_keys):
                yk = sub_tr[k][idx]
                npos_k = int(np.sum(yk == 1))
                npos_l.append(npos_k)
                if npos_k == 0:
                    W_l.append(np.zeros(X_tr.shape[1], dtype=np.float32))
                    b_l.append(-10.0)
                else:
                    wk, bk = fit_binary_l2_head(X_sub, yk, reg=0.005, balanced=True, steps=300)
                    W_l.append(wk)
                    b_l.append(bk)
                p_te_k = 1.0 / (1.0 + np.exp(-np.clip(X_te @ W_l[-1] + b_l[-1], -30, 30)))
                _, ap_k = roc_auc_and_ap(sub_te[k], p_te_k)
                aps.append(ap_k)

            Wm, bm = np.stack(W_l, axis=0), np.array(b_l, dtype=np.float32)
            ev_d = make_dict(feat_names, score_fit(X_ev, Wm, bm))
            te_d = make_dict(feat_names, score_fit(X_te, Wm, bm))

            p_bal, _ = optimize_cel_thresholds(cel_shared, ev_d, y_ev, objective="max_f1", n_restarts=6, max_passes=3)
            p_hp, _ = optimize_cel_thresholds(cel_shared, ev_d, y_ev, objective="high_precision", target_p=0.95, n_restarts=6, max_passes=3)
            f1_bal_list.append(binary_metrics(y_te, cel_shared.eval_fast(te_d, p_bal))["pos_f1"])
            f1_hp_list.append(binary_metrics(y_te, cel_shared.eval_fast(te_d, p_hp))["pos_f1"])
            ap_list.append(float(np.mean(aps)))
            avg_pos_list.append(float(np.mean(npos_l)))

        pool_results.append({
            "n_train": N,
            "avg_pos_per_head": round(float(np.mean(avg_pos_list)), 1),
            "mean_head_pr_auc": round(float(np.mean(ap_list)), 4),
            "test_f1_balanced": round(float(np.mean(f1_bal_list)), 4),
            "test_f1_high_prec": round(float(np.mean(f1_hp_list)), 4),
        })

    # --- 2B: Per-Head Example Selection Strategy (k positives/head = 5, 10, 20, 40, 80, all) ---
    k_grid = [5, 10, 20, 40, 80, 9999]
    strategies = ["random_1to3", "zs_hard_neg_1to3", "full_pool_balanced"]
    selection_results: dict[str, list[dict[str, Any]]] = {st: [] for st in strategies}

    for st in strategies:
        for k_req in k_grid:
            seeds = [0] if (k_req == 9999 and st == "full_pool_balanced") else [0, 1, 2]
            f1_bal_l, f1_hp_l, ap_l, tot_ex_l = [], [], [], []
            for sd in seeds:
                rng = np.random.default_rng(200 + sd)
                W_l, b_l, aps, ex_counts = [], [], [], []
                for j, sk in enumerate(sub_keys):
                    yk = sub_tr[sk]
                    p_idx = np.where(yk == 1)[0]
                    n_idx = np.where(yk == 0)[0]
                    k_act = min(k_req, len(p_idx))
                    sel_p = rng.choice(p_idx, size=k_act, replace=False)

                    if st == "random_1to3":
                        n_neg_take = min(3 * k_act, len(n_idx))
                        sel_n = rng.choice(n_idx, size=n_neg_take, replace=False)
                    elif st == "zs_hard_neg_1to3":
                        # Pick 2k hardest zero-shot false-positive negatives + 1k random negatives
                        zs_neg_scores = S_tr_zs[n_idx, j]
                        n_hard = min(2 * k_act, len(n_idx))
                        hard_order = np.argsort(-zs_neg_scores)
                        hard_n = n_idx[hard_order[:n_hard]]
                        rem_n = n_idx[hard_order[n_hard:]]
                        n_rand = min(k_act, len(rem_n))
                        rand_n = rng.choice(rem_n, size=n_rand, replace=False) if n_rand > 0 else np.array([], dtype=np.int64)
                        sel_n = np.concatenate([hard_n, rand_n])
                    else:  # full_pool_balanced
                        sel_n = n_idx

                    sel = np.concatenate([sel_p, sel_n])
                    ex_counts.append(len(sel))
                    wk, bk = fit_binary_l2_head(X_tr[sel], yk[sel], reg=0.005, balanced=True, steps=300)
                    W_l.append(wk)
                    b_l.append(bk)
                    p_te_k = 1.0 / (1.0 + np.exp(-np.clip(X_te @ wk + bk, -30, 30)))
                    _, ap_k = roc_auc_and_ap(sub_te[sk], p_te_k)
                    aps.append(ap_k)

                Wm, bm = np.stack(W_l, axis=0), np.array(b_l, dtype=np.float32)
                ev_d = make_dict(feat_names, score_fit(X_ev, Wm, bm))
                te_d = make_dict(feat_names, score_fit(X_te, Wm, bm))
                p_bal, _ = optimize_cel_thresholds(cel_shared, ev_d, y_ev, objective="max_f1", n_restarts=6, max_passes=3)
                p_hp, _ = optimize_cel_thresholds(cel_shared, ev_d, y_ev, objective="high_precision", target_p=0.95, n_restarts=6, max_passes=3)
                f1_bal_l.append(binary_metrics(y_te, cel_shared.eval_fast(te_d, p_bal))["pos_f1"])
                f1_hp_l.append(binary_metrics(y_te, cel_shared.eval_fast(te_d, p_hp))["pos_f1"])
                ap_l.append(float(np.mean(aps)))
                tot_ex_l.append(float(np.mean(ex_counts)))

            selection_results[st].append({
                "k_pos_cap": "all" if k_req == 9999 else k_req,
                "avg_examples_per_head": round(float(np.mean(tot_ex_l)), 1),
                "mean_head_pr_auc": round(float(np.mean(ap_l)), 4),
                "test_f1_balanced": round(float(np.mean(f1_bal_l)), 4),
                "test_f1_high_prec": round(float(np.mean(f1_hp_l)), 4),
            })

    return {
        "dataset": ds_name,
        "zeroshot_ref": {
            "mean_head_pr_auc": round(zs_mean_ap, 4),
            "test_f1_balanced": round(zs_test_f1_bal, 4),
            "test_f1_high_prec": round(zs_test_f1_hp, 4),
        },
        "pool_size_sweep": pool_results,
        "per_head_selection_sweep": selection_results,
    }


def main() -> None:
    go = load_goemotions_cache()
    tr, ev, te = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    y_ev, y_te = ev["y_overall"], te["y_overall"]
    emb = OptionEmbedder()

    neg_feat = [f"s_{k}" for k in NEG_7_KEYS]
    pos_feat = [f"s_{k}" for k in POS_3_KEYS]

    # 1. Compile GoEmotions Zero-Shot Subquestions
    zs_neg_names, W_zs_neg, temp = compile_zeroshot_subquestions(emb, GOEMO_NEG_7_ZS, temp=0.05)
    zs_pos_names, W_zs_pos, _ = compile_zeroshot_subquestions(emb, GOEMO_POS_3_ZS, temp=0.05)
    zs_dir_names, W_zs_dir, _ = compile_zeroshot_subquestions(emb, GOEMO_DIRECT_ZS, temp=0.05)

    S_tr_zs_neg = score_zeroshot_subquestions(tr["X768"], W_zs_neg, temp)
    S_ev_zs_neg = score_zeroshot_subquestions(ev["X768"], W_zs_neg, temp)
    S_te_zs_neg = score_zeroshot_subquestions(te["X768"], W_zs_neg, temp)
    S_ev_zs_pos = score_zeroshot_subquestions(ev["X768"], W_zs_pos, temp)
    S_te_zs_pos = score_zeroshot_subquestions(te["X768"], W_zs_pos, temp)
    S_ev_zs_dir = score_zeroshot_subquestions(ev["X768"], W_zs_dir, temp)
    S_te_zs_dir = score_zeroshot_subquestions(te["X768"], W_zs_dir, temp)

    # 2. Fit GoEmotions Atomic Emotion Heads via 4-fold CV on train (1,600) — NEVER `is_negative`
    t0 = time.perf_counter()
    W_fit_neg, b_fit_neg, regs_neg = fit_sublabel_heads_cv(tr["X768"], tr["sub_labels"], NEG_7_KEYS)
    W_fit_pos, b_fit_pos, regs_pos = fit_sublabel_heads_cv(tr["X768"], tr["sub_labels"], POS_3_KEYS)
    fit_cv_ms = (time.perf_counter() - t0) * 1000.0
    S_ev_fit_neg = score_fit(ev["X768"], W_fit_neg, b_fit_neg)
    S_te_fit_neg = score_fit(te["X768"], W_fit_neg, b_fit_neg)
    S_ev_fit_pos = score_fit(ev["X768"], W_fit_pos, b_fit_pos)
    S_te_fit_pos = score_fit(te["X768"], W_fit_pos, b_fit_pos)

    # Reference direct `is_negative` head
    W_fit_dir, b_fit_dir, _ = fit_sublabel_heads_cv(tr["X768"], {"direct_neg": tr["y_overall"]}, ["direct_neg"])
    S_ev_fit_dir = score_fit(ev["X768"], W_fit_dir, b_fit_dir)
    S_te_fit_dir = score_fit(te["X768"], W_fit_dir, b_fit_dir)

    # 256d int8
    Xtr_256 = tr["X256_i8"].astype(np.float32) * tr["sc256"][:, None]
    Xev_256 = ev["X256_i8"].astype(np.float32) * ev["sc256"][:, None]
    Xte_256 = te["X256_i8"].astype(np.float32) * te["sc256"][:, None]
    S_ev_zs_neg_256 = score_zeroshot_subquestions(Xev_256, renorm_256(W_zs_neg), temp)
    S_te_zs_neg_256 = score_zeroshot_subquestions(Xte_256, renorm_256(W_zs_neg), temp)
    S_ev_zs_pos_256 = score_zeroshot_subquestions(Xev_256, renorm_256(W_zs_pos), temp)
    S_te_zs_pos_256 = score_zeroshot_subquestions(Xte_256, renorm_256(W_zs_pos), temp)
    W_fn256, b_fn256, _ = fit_sublabel_heads_cv(Xtr_256, tr["sub_labels"], NEG_7_KEYS)
    W_fp256, b_fp256, _ = fit_sublabel_heads_cv(Xtr_256, tr["sub_labels"], POS_3_KEYS)
    S_ev_fit_neg_256 = score_fit(Xev_256, W_fn256, b_fn256)
    S_te_fit_neg_256 = score_fit(Xte_256, W_fn256, b_fn256)
    S_ev_fit_pos_256 = score_fit(Xev_256, W_fp256, b_fp256)
    S_te_fit_pos_256 = score_fit(Xte_256, W_fp256, b_fp256)

    # Part 1A: Per-subquestion quality on locked Test (200)
    per_subq = []
    print("=" * 108, flush=True)
    print("GOEMOTIONS 2,000 — PART 1A: PER-SUBQUESTION QUALITY ON LOCKED TEST (200) (NON-FITTED vs. FITTED)", flush=True)
    print("=" * 108, flush=True)
    print(f"{'Atomic Emotion':<16} {'Tr Pos':>6} {'Te Pos':>6} | {'ZS 768d AUC / AP':>18} | {'Fit 768d AUC / AP':>18} | {'Fit 256i8 AUC / AP':>18}", flush=True)
    print("-" * 108, flush=True)
    zs_neg_aps = []
    for j, k in enumerate(NEG_7_KEYS):
        z_auc, z_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_zs_neg[:, j])
        f_auc, f_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_fit_neg[:, j])
        f2_auc, f2_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_fit_neg_256[:, j])
        zs_neg_aps.append(z_ap)
        per_subq.append({
            "subquestion": k, "role": "negative",
            "train_positives": int(np.sum(tr["sub_labels"][k])),
            "test_positives": int(np.sum(te["sub_labels"][k])),
            "zs_768d": {"roc_auc": z_auc, "pr_auc": z_ap},
            "fit_768d": {"roc_auc": f_auc, "pr_auc": f_ap},
            "fit_256i8": {"roc_auc": f2_auc, "pr_auc": f2_ap},
        })
        print(f"{k:<16} {int(np.sum(tr['sub_labels'][k])):>6} {int(np.sum(te['sub_labels'][k])):>6} | {z_auc:7.4f} / {z_ap:6.4f}   | {f_auc:7.4f} / {f_ap:6.4f}   | {f2_auc:7.4f} / {f2_ap:6.4f}", flush=True)
    for j, k in enumerate(POS_3_KEYS):
        z_auc, z_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_zs_pos[:, j])
        f_auc, f_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_fit_pos[:, j])
        f2_auc, f2_ap = roc_auc_and_ap(te["sub_labels"][k], S_te_fit_pos_256[:, j])
        per_subq.append({
            "subquestion": k, "role": "positive_veto",
            "train_positives": int(np.sum(tr["sub_labels"][k])),
            "test_positives": int(np.sum(te["sub_labels"][k])),
            "zs_768d": {"roc_auc": z_auc, "pr_auc": z_ap},
            "fit_768d": {"roc_auc": f_auc, "pr_auc": f_ap},
            "fit_256i8": {"roc_auc": f2_auc, "pr_auc": f2_ap},
        })
        print(f"{k + ' (veto)':<16} {int(np.sum(tr['sub_labels'][k])):>6} {int(np.sum(te['sub_labels'][k])):>6} | {z_auc:7.4f} / {z_ap:6.4f}   | {f_auc:7.4f} / {f_ap:6.4f}   | {f2_auc:7.4f} / {f2_ap:6.4f}", flush=True)

    # Part 1B: Parameterized CEL Operating Points on GoEmotions 2,000
    cel_7q_sh = ParameterizedCEL(CEL_7Q_SHARED)
    cel_7q_per = ParameterizedCEL(CEL_7Q_PER_HEAD)
    cel_10q_v = ParameterizedCEL(CEL_10Q_POS_VETO)
    cel_hyb = ParameterizedCEL(CEL_HYBRID_10Q)
    cel_dir = ParameterizedCEL(CEL_DIRECT_1Q)

    ev_zs7 = make_dict(neg_feat, S_ev_zs_neg)
    te_zs7 = make_dict(neg_feat, S_te_zs_neg)
    ev_fit7 = make_dict(neg_feat, S_ev_fit_neg)
    te_fit7 = make_dict(neg_feat, S_te_fit_neg)
    ev_zs10 = {**ev_zs7, **make_dict(pos_feat, S_ev_zs_pos)}
    te_zs10 = {**te_zs7, **make_dict(pos_feat, S_te_zs_pos)}
    ev_fit10 = {**ev_fit7, **make_dict(pos_feat, S_ev_fit_pos)}
    te_fit10 = {**te_fit7, **make_dict(pos_feat, S_te_fit_pos)}

    zs_pref_names = [f"zs_{k}" for k in NEG_7_KEYS]
    ev_hyb_768 = {**ev_fit10, **make_dict(zs_pref_names, S_ev_zs_neg)}
    te_hyb_768 = {**te_fit10, **make_dict(zs_pref_names, S_te_zs_neg)}
    ev_hyb_256 = {
        **make_dict(neg_feat, S_ev_fit_neg_256),
        **make_dict(pos_feat, S_ev_fit_pos_256),
        **make_dict(zs_pref_names, S_ev_zs_neg_256),
    }
    te_hyb_256 = {
        **make_dict(neg_feat, S_te_fit_neg_256),
        **make_dict(pos_feat, S_te_fit_pos_256),
        **make_dict(zs_pref_names, S_te_zs_neg_256),
    }

    b_7q_per = {f"t_{k}": ParamBound(0.05, 1.001, group="main") for k in NEG_7_KEYS}
    b_7q_per["t_pair"] = ParamBound(0.05, 1.001, group="pair")

    exps = [
        ("NonFit_7Q_Shared_2DOF_768d", cel_7q_sh, ev_zs7, te_zs7, None, False),
        ("NonFit_7Q_PerHead_8DOF_CV_768d", cel_7q_per, ev_zs7, te_zs7, b_7q_per, True),
        ("NonFit_10Q_PosVeto_3DOF_768d", cel_10q_v, ev_zs10, te_zs10, None, False),
        ("Fit_7Q_Shared_2DOF_768d", cel_7q_sh, ev_fit7, te_fit7, None, False),
        ("Fit_7Q_PerHead_8DOF_CV_768d", cel_7q_per, ev_fit7, te_fit7, b_7q_per, True),
        ("Fit_10Q_PosVeto_3DOF_768d", cel_10q_v, ev_fit10, te_fit10, None, False),
        ("NonFit_7Q_Shared_2DOF_256i8", cel_7q_sh, make_dict(neg_feat, S_ev_zs_neg_256), make_dict(neg_feat, S_te_zs_neg_256), None, False),
        ("Fit_7Q_Shared_2DOF_256i8", cel_7q_sh, make_dict(neg_feat, S_ev_fit_neg_256), make_dict(neg_feat, S_te_fit_neg_256), None, False),
        ("Hybrid_10Q_3DOF_768d", cel_hyb, ev_hyb_768, te_hyb_768, None, False),
        ("Hybrid_10Q_3DOF_256i8", cel_hyb, ev_hyb_256, te_hyb_256, None, False),
        ("RefCeiling_Direct_NonFit_768d", cel_dir, make_dict(zs_dir_names, S_ev_zs_dir), make_dict(zs_dir_names, S_te_zs_dir), None, False),
        ("RefCeiling_Direct_Fit_768d", cel_dir, {"s_direct_neg": S_ev_fit_dir[:, 0]}, {"s_direct_neg": S_te_fit_dir[:, 0]}, None, False),
    ]

    op_results: dict[str, list[dict[str, Any]]] = {}
    for obj in ("max_f1", "high_precision", "high_recall"):
        print("\n" + "=" * 120, flush=True)
        print(f"GOEMOTIONS 2,000 — PART 1B: {obj.upper()} (Eval 200 tuned | 0-diff verified vs cel-python on Test 200)", flush=True)
        print("=" * 120, flush=True)
        print(f"{'Configuration':<34} {'DOF':>3} | {'Eval F1 (P / R)':<20} | {'Test F1 (P / R)':<20} | {'Test MacF1':>10} {'Test Acc':>8}", flush=True)
        print("-" * 120, flush=True)
        rows = []
        for name, cel, ed, td, bnds, cv in exps:
            r = run_op(name, cel, ed, td, y_ev, y_te, obj, bounds=bnds, use_cv=cv)
            rows.append(r)
            em, tm = r["eval_metrics"], r["test_metrics"]
            print(
                f"{name:<34} {r['dof']:>3} | {em['pos_f1']:.4f} ({em['pos_precision']:.2f}/{em['pos_recall']:.2f})   | "
                f"{tm['pos_f1']:.4f} ({tm['pos_precision']:.2f}/{tm['pos_recall']:.2f})   | "
                f"{tm['macro_f1']:10.4f} {tm['accuracy']:7.2f}%",
                flush=True,
            )
        op_results[obj] = rows

    # -------------------------------------------------------------------------
    # Part 2: Sample-Efficiency & Example-Selection Study on BOTH Datasets!
    # -------------------------------------------------------------------------
    go_zs_bal = op_results["max_f1"][0]["test_metrics"]["pos_f1"]
    go_zs_hp = op_results["high_precision"][0]["test_metrics"]["pos_f1"]
    study_go = run_sample_efficiency_study(
        "goemotions_2000",
        tr["X768"], tr["y_overall"], tr["sub_labels"],
        ev["X768"], y_ev, te["X768"], y_te, te["sub_labels"],
        NEG_7_KEYS, S_tr_zs_neg, cel_7q_sh,
        go_zs_bal, go_zs_hp, float(np.mean(zs_neg_aps)),
    )

    # Also run on Jigsaw 2,000 for direct cross-dataset comparison!
    jig = load_jigsaw_cache()
    jtr, jev, jte = jig["splits"]["train"], jig["splits"]["eval"], jig["splits"]["test"]
    j_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    _, W_jzs, _ = compile_zeroshot_subquestions(emb, ATOMIC_5_ZS_SUBQS, temp=0.05)
    S_jtr_zs = score_zeroshot_subquestions(jtr["X768"], W_jzs, temp)
    S_jte_zs = score_zeroshot_subquestions(jte["X768"], W_jzs, temp)
    j_zs_aps = [roc_auc_and_ap(jte["sub_labels"][k], S_jte_zs[:, i])[1] for i, k in enumerate(j_keys)]
    cel_j5 = ParameterizedCEL(CEL_5Q_SHARED)
    study_jig = run_sample_efficiency_study(
        "jigsaw_2000",
        jtr["X768"], jtr["y_toxic"], jtr["sub_labels"],
        jev["X768"], jev["y_toxic"], jte["X768"], jte["y_toxic"], jte["sub_labels"],
        j_keys, S_jtr_zs, cel_j5,
        0.8142, 0.6923, float(np.mean(j_zs_aps)),
    )

    for st_obj in (study_jig, study_go):
        print("\n" + "=" * 110, flush=True)
        print(f"PART 2A — SAMPLE EFFICIENCY (POOL SIZE SWEEP): {st_obj['dataset'].upper()}", flush=True)
        zr = st_obj["zeroshot_ref"]
        print(f"  Zero-Shot Baseline: mean Head PR-AUC={zr['mean_head_pr_auc']:.4f} | Test Bal-F1={zr['test_f1_balanced']:.4f} | Test HP-F1={zr['test_f1_high_prec']:.4f}", flush=True)
        print(f"{'N_train':>8} {'Avg Pos/Head':>13} | {'Mean Head AP':>13} | {'Test Bal-F1':>12} | {'Test HP-F1':>11}", flush=True)
        print("-" * 70, flush=True)
        for r in st_obj["pool_size_sweep"]:
            print(f"{r['n_train']:>8} {r['avg_pos_per_head']:>13.1f} | {r['mean_head_pr_auc']:>13.4f} | {r['test_f1_balanced']:>12.4f} | {r['test_f1_high_prec']:>11.4f}", flush=True)

        print(f"\nPART 2B — PER-HEAD EXAMPLE SELECTION STRATEGIES: {st_obj['dataset'].upper()}", flush=True)
        print(f"{'Strategy':<20} {'k_pos':>6} {'Avg Ex/Head':>12} | {'Mean Head AP':>13} | {'Test Bal-F1':>12} | {'Test HP-F1':>11}", flush=True)
        print("-" * 86, flush=True)
        for sname, rows in st_obj["per_head_selection_sweep"].items():
            for r in rows:
                print(f"{sname:<20} {str(r['k_pos_cap']):>6} {r['avg_examples_per_head']:>12.1f} | {r['mean_head_pr_auc']:>13.4f} | {r['test_f1_balanced']:>12.4f} | {r['test_f1_high_prec']:>11.4f}", flush=True)

    payload = {
        "goemotions_split_counts": go["split_counts"],
        "goemotions_fit_cv_ms": round(fit_cv_ms, 1),
        "goemotions_per_subquestion": per_subq,
        "goemotions_operating_points": op_results,
        "sample_efficiency_jigsaw": study_jig,
        "sample_efficiency_goemotions": study_go,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete GoEmotions + Sample-Efficiency results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
