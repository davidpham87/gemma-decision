#!/usr/bin/env python3
"""Standalone Fast Sample-Efficiency & Example-Selection Study on BOTH:
  - Jigsaw 2,000     (5 atomic toxicity sub-labels)
  - GoEmotions 2,000 (7 atomic negative-emotion sub-labels)

Answers empirically:
  1. Pool size sweep (`N_train` = 50, 100, 200, 400, 800, 1600): exact crossover
     where Fitted atomic heads surpass Non-Fitted (Zero-Shot) heads.
  2. Per-head example selection (`k_pos` = 5, 10, 20, 40, 80, all) comparing:
       - `random_1to3`:       k positives + 3k random negatives (4k total/head)
       - `zs_hard_neg_1to3`:  k positives + 1k random negatives + 2k Zero-Shot hard negatives (4k total/head)
       - `full_pool_balanced`: k positives + all train negatives (inverse-frequency weighted)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_cel_operating_points import ATOMIC_5_ZS_SUBQS, CEL_5Q_SHARED, roc_auc_and_ap
from benchmark_goemotions_and_sample_efficiency import (
    CEL_7Q_SHARED,
    GOEMO_NEG_7_ZS,
    NEG_7_KEYS,
    load_goemotions_cache,
    run_sample_efficiency_study,
)
from cel_threshold_optimizer import ParameterizedCEL
from jigsaw_cel_engine import (
    OptionEmbedder,
    compile_zeroshot_subquestions,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_JSON = BASE_DIR / "results" / "benchmark_sample_efficiency.json"


def main() -> None:
    t0 = time.perf_counter()
    emb = OptionEmbedder()
    temp = 0.05

    # 1. Jigsaw 2,000
    jig = load_jigsaw_cache()
    jtr, jev, jte = jig["splits"]["train"], jig["splits"]["eval"], jig["splits"]["test"]
    j_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    _, W_jzs, _ = compile_zeroshot_subquestions(emb, ATOMIC_5_ZS_SUBQS, temp=temp)
    S_jtr_zs = score_zeroshot_subquestions(jtr["X768"], W_jzs, temp)
    S_jte_zs = score_zeroshot_subquestions(jte["X768"], W_jzs, temp)
    j_zs_aps = [roc_auc_and_ap(jte["sub_labels"][k], S_jte_zs[:, i])[1] for i, k in enumerate(j_keys)]

    study_jig = run_sample_efficiency_study(
        "jigsaw_2000",
        jtr["X768"], jtr["y_toxic"], jtr["sub_labels"],
        jev["X768"], jev["y_toxic"], jte["X768"], jte["y_toxic"], jte["sub_labels"],
        j_keys, S_jtr_zs, ParameterizedCEL(CEL_5Q_SHARED),
        0.8142, 0.6923, float(np.mean(j_zs_aps)),
    )

    # 2. GoEmotions 2,000
    go = load_goemotions_cache()
    gtr, gev, gte = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    _, W_gzs, _ = compile_zeroshot_subquestions(emb, GOEMO_NEG_7_ZS, temp=temp)
    S_gtr_zs = score_zeroshot_subquestions(gtr["X768"], W_gzs, temp)
    S_gte_zs = score_zeroshot_subquestions(gte["X768"], W_gzs, temp)
    g_zs_aps = [roc_auc_and_ap(gte["sub_labels"][k], S_gte_zs[:, i])[1] for i, k in enumerate(NEG_7_KEYS)]

    study_go = run_sample_efficiency_study(
        "goemotions_2000",
        gtr["X768"], gtr["y_overall"], gtr["sub_labels"],
        gev["X768"], gev["y_overall"], gte["X768"], gte["y_overall"], gte["sub_labels"],
        NEG_7_KEYS, S_gtr_zs, ParameterizedCEL(CEL_7Q_SHARED),
        0.6306, 0.2456, float(np.mean(g_zs_aps)),
    )

    for st_obj in (study_jig, study_go):
        print("\n" + "=" * 96, flush=True)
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

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"jigsaw_2000": study_jig, "goemotions_2000": study_go}, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone in {time.perf_counter() - t0:.1f}s | Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
