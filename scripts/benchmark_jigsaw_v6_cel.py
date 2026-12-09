#!/usr/bin/env python3
"""Iteration 6 (V6): Fix Eval overfitting & recall drop diagnosed in V2-V5 by:
1. Tuning L2 regularization for the 5 atomic sub-label heads via 4-fold CV strictly on `train (1,600)`
   (still NEVER training on overall `is_toxic`!).
2. Using a low-DOF (2-threshold) deterministic CEL tree combining the 5 fitted atomic sub-label heads
   + 2 zero-shot behavioral subquestions (`sub_personal_attack`, `sub_hostile_command`) + 1 benign veto
   (`sub_wiki_policy_notice`), tuned strictly on `eval (200)` and verified on locked `test (200)`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from benchmark_jigsaw_iterative_cel import V1_SUBQS, V2_SUBQS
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
PREV_JSON = BASE_DIR / "results" / "benchmark_jigsaw_iterative_cel.json"


def fit_sublabel_heads_cv(X_tr: np.ndarray, sub_labels: dict[str, np.ndarray], keys: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Select L2 reg per atomic sub-label via 4-fold CV strictly on train (1,600)."""
    N = X_tr.shape[0]
    W_list, b_list, chosen_regs = [], [], {}
    for k in keys:
        y = sub_labels[k]
        best_reg, best_f1 = 0.01, -1.0
        for reg in (0.001, 0.005, 0.02, 0.08):
            oof_p = np.zeros(N, dtype=np.float32)
            for fold in range(4):
                vm = (np.arange(N) % 4) == fold
                wf, bf = fit_binary_l2_head(X_tr[~vm], y[~vm], reg=reg, balanced=True, steps=250)
                oof_p[vm] = 1.0 / (1.0 + np.exp(-np.clip(X_tr[vm] @ wf + bf, -30, 30)))
            f1 = binary_metrics(y, (oof_p >= 0.5).astype(np.int64))["pos_f1"]
            if f1 > best_f1:
                best_f1, best_reg = f1, reg
        w_fin, b_fin = fit_binary_l2_head(X_tr, y, reg=best_reg, balanced=True, steps=400)
        W_list.append(w_fin)
        b_list.append(b_fin)
        chosen_regs[k] = best_reg
    return np.stack(W_list, axis=0), np.array(b_list, dtype=np.float32), chosen_regs


def score_fit(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(X @ W.T + b[None, :], -30.0, 30.0)))).astype(np.float32)


def main() -> None:
    cache = load_jigsaw_cache()
    tr, ev, te = cache["splits"]["train"], cache["splits"]["eval"], cache["splits"]["test"]
    emb = OptionEmbedder()

    sub_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    fit_names = [f"fit_{k}" for k in sub_keys]

    t0 = time.perf_counter()
    W_fit, b_fit, regs = fit_sublabel_heads_cv(tr["X768"], tr["sub_labels"], sub_keys)
    cv_ms = (time.perf_counter() - t0) * 1000.0
    print(f"V6 4-fold CV on 1,600 train atomic sub-labels done in {cv_ms:.0f} ms | chosen regs={regs}", flush=True)

    # Zero-shot behavioral subquestions (V1 high-recall attack/hostility + V2 wiki policy veto)
    zs_specs = {
        "zs_profanity": V1_SUBQS["sub_profanity"],
        "zs_personal_attack": V1_SUBQS["sub_personal_attack"],
        "zs_hostile_command": V1_SUBQS["sub_hostile_command"],
        "zs_wiki_policy": V2_SUBQS["sub_wiki_policy_notice"],
    }
    zs_names, W_zs, t_zs = compile_zeroshot_subquestions(emb, zs_specs, temp=0.05)

    S_ev_fit = score_fit(ev["X768"], W_fit, b_fit)
    S_te_fit = score_fit(te["X768"], W_fit, b_fit)
    S_ev_zs = score_zeroshot_subquestions(ev["X768"], W_zs, t_zs)
    S_te_zs = score_zeroshot_subquestions(te["X768"], W_zs, t_zs)

    # 1) V6a: Low-DOF Pure Fitted Atomic Sub-Label CEL (ONLY 1 shared threshold t_fit + 1 soft threshold t_pair!)
    cel_v6a = (
        "(fit_severe_toxic >= t_fit || fit_obscene >= t_fit || fit_threat >= t_fit || "
        "fit_insult >= t_fit || fit_identity_hate >= t_fit) ? true : "
        "((fit_obscene >= t_pair && fit_insult >= t_pair))"
    )
    best_a, pa = (-1.0, -1.0), {}
    for tf in np.linspace(0.45, 0.85, 41):
        for tp in (0.35, 0.45, 0.55):
            if tp > tf:
                continue
            pred = ((S_ev_fit >= tf).any(axis=1) | ((S_ev_fit[:, 1] >= tp) & (S_ev_fit[:, 3] >= tp))).astype(np.int64)
            m = binary_metrics(ev["y_toxic"], pred)
            if (m["pos_f1"], m["macro_f1"]) > best_a:
                best_a, pa = (m["pos_f1"], m["macro_f1"]), {"t_fit": round(float(tf), 3), "t_pair": round(float(tp), 3)}

    ev_p6a, cel6a_ms = eval_cel_tree(cel_v6a, fit_names, S_ev_fit, pa)
    te_p6a, _ = eval_cel_tree(cel_v6a, fit_names, S_te_fit, pa)
    m_ev_6a, m_te_6a = binary_metrics(ev["y_toxic"], ev_p6a), binary_metrics(te["y_toxic"], te_p6a)
    print(f"V6a (Low-DOF 5x Fitted Sub-Labels, {pa}):", flush=True)
    print(f"   Eval: {m_ev_6a}", flush=True)
    print(f"   Test: {m_te_6a} | CEL={cel6a_ms:.2f} ms/sample", flush=True)

    # 2) V6b: Low-DOF Hybrid (5x Fitted Sub-Labels + 3x Zero-Shot Behavioral + Wiki Policy Veto) — ONLY 3 params!
    all_names = fit_names + zs_names
    S_ev_all = np.hstack([S_ev_fit, S_ev_zs])
    S_te_all = np.hstack([S_te_fit, S_te_zs])

    cel_v6b = (
        "(fit_severe_toxic >= t_fit || fit_obscene >= t_fit || fit_threat >= t_fit || "
        "fit_insult >= t_fit || fit_identity_hate >= t_fit) ? true : "
        "((zs_profanity >= t_zs || zs_personal_attack >= t_zs || zs_hostile_command >= t_zs) && "
        "zs_wiki_policy < t_veto)"
    )
    best_b, pb = (-1.0, -1.0), {}
    for tf in np.linspace(0.50, 0.85, 15):
        for tz in np.linspace(0.75, 0.95, 9):
            for tv in (0.65, 0.78, 0.90, 1.01):
                pred = (
                    (S_ev_fit >= tf).any(axis=1)
                    | (((S_ev_zs[:, 0] >= tz) | (S_ev_zs[:, 1] >= tz) | (S_ev_zs[:, 2] >= tz)) & (S_ev_zs[:, 3] < tv))
                ).astype(np.int64)
                m = binary_metrics(ev["y_toxic"], pred)
                if (m["pos_f1"], m["macro_f1"]) > best_b:
                    best_b = (m["pos_f1"], m["macro_f1"])
                    pb = {"t_fit": round(float(tf), 3), "t_zs": round(float(tz), 3), "t_veto": round(float(tv), 3)}

    ev_p6b, cel6b_ms = eval_cel_tree(cel_v6b, all_names, S_ev_all, pb)
    te_p6b, _ = eval_cel_tree(cel_v6b, all_names, S_te_all, pb)
    m_ev_6b, m_te_6b = binary_metrics(ev["y_toxic"], ev_p6b), binary_metrics(te["y_toxic"], te_p6b)
    print(f"V6b (Low-DOF Hybrid Sub-Labels + ZS Behavioral + Wiki Veto, {pb}):", flush=True)
    print(f"   Eval: {m_ev_6b}", flush=True)
    print(f"   Test: {m_te_6b} | CEL={cel6b_ms:.2f} ms/sample", flush=True)

    # 3) V6b on 256d int8 cache (11.8x smaller cache!)
    Xtr_256 = tr["X256_i8"].astype(np.float32) * tr["sc256"][:, None]
    Xev_256 = ev["X256_i8"].astype(np.float32) * ev["sc256"][:, None]
    Xte_256 = te["X256_i8"].astype(np.float32) * te["sc256"][:, None]
    W_f256, b_f256, _ = fit_sublabel_heads_cv(Xtr_256, tr["sub_labels"], sub_keys)
    W_z256 = W_zs[:, :256].copy()
    W_z256 = 2.0 * (W_z256 / np.maximum(np.linalg.norm(W_z256, axis=1, keepdims=True), 1e-12))

    S_ev_256 = np.hstack([score_fit(Xev_256, W_f256, b_f256), score_zeroshot_subquestions(Xev_256, W_z256, t_zs)])
    S_te_256 = np.hstack([score_fit(Xte_256, W_f256, b_f256), score_zeroshot_subquestions(Xte_256, W_z256, t_zs)])
    ev_p6c, cel6c_ms = eval_cel_tree(cel_v6b, all_names, S_ev_256, pb)
    te_p6c, _ = eval_cel_tree(cel_v6b, all_names, S_te_256, pb)
    m_ev_6c, m_te_6c = binary_metrics(ev["y_toxic"], ev_p6c), binary_metrics(te["y_toxic"], te_p6c)
    print(f"V6b (256d int8 cache, 11.8x smaller):", flush=True)
    print(f"   Eval: {m_ev_6c}", flush=True)
    print(f"   Test: {m_te_6c} | CEL={cel6c_ms:.2f} ms/sample", flush=True)

    # Append V6 results to existing JSON
    with open(PREV_JSON, "r", encoding="utf-8") as f:
        prev = json.load(f)
    prev["iterations"].extend([
        {
            "iteration": "V6a_low_dof_5_fit_sublabels",
            "num_subquestions": len(fit_names),
            "uses_fitted_heads": True,
            "cel_expr": cel_v6a,
            "tuned_params": pa,
            "eval_metrics": m_ev_6a,
            "test_metrics": m_te_6a,
            "cel_ms_per_sample": round(cel6a_ms, 3),
        },
        {
            "iteration": "V6b_low_dof_hybrid_cel_768d",
            "num_subquestions": len(all_names),
            "uses_fitted_heads": True,
            "cel_expr": cel_v6b,
            "tuned_params": pb,
            "eval_metrics": m_ev_6b,
            "test_metrics": m_te_6b,
            "cel_ms_per_sample": round(cel6b_ms, 3),
        },
        {
            "iteration": "V6b_low_dof_hybrid_cel_256d_i8",
            "num_subquestions": len(all_names),
            "uses_fitted_heads": True,
            "cel_expr": cel_v6b,
            "tuned_params": pb,
            "eval_metrics": m_ev_6c,
            "test_metrics": m_te_6c,
            "cel_ms_per_sample": round(cel6c_ms, 3),
        },
    ])
    with open(PREV_JSON, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print(f"\nAppended V6 results to {PREV_JSON}", flush=True)


if __name__ == "__main__":
    main()
