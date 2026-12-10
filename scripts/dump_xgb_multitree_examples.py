#!/usr/bin/env python3
"""Extract real multi-tree XGBoost -> ParameterizedCEL examples, margin-accumulation traces,
feature importances, operating points, and generated C99 code from our Jigsaw 2,000 and
GoEmotions 2,000 `XGB_20T_d2_TrainOOF_Hybrid` models.

Saves `/home/antigravity/benchmark_embeddinggemma2/results/xgb_multitree_examples.json`
with 0-diff parity verified against both `xgboost.Booster` and `cel-python`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
GEMMA_DECISION_PKG_DIR = BASE_DIR / "gemma_decision"

for p in (str(SCRIPTS_DIR), str(GEMMA_DECISION_PKG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_cel_operating_points import ATOMIC_5_ZS_SUBQS, EXTRA_ZS_SUBQS
from benchmark_goemotions_and_sample_efficiency import (
    GOEMO_NEG_7_ZS,
    GOEMO_POS_3_ZS,
    NEG_7_KEYS,
    load_goemotions_cache,
)
from benchmark_xgboost_vs_cel import (
    _node_to_cel,
    compute_oof_and_full_fit_scores,
    train_and_eval_xgb_cel,
    xgboost_to_cel,
)
from gemma_decision import ParameterizedCEL
from jigsaw_cel_engine import (
    OptionEmbedder,
    compile_zeroshot_subquestions,
    load_jigsaw_cache,
    score_zeroshot_subquestions,
)

OUT_JSON = BASE_DIR / "results" / "xgb_multitree_examples.json"
SELECTED_TREE_INDICES = (0, 1, 2, 3, 4, 10, 19)
SUBSET_3TREE_INDICES = (0, 1, 2)

XGB_HYBRID_PARAMS: dict[str, Any] = {
    "n_estimators": 20,
    "max_depth": 2,
    "learning_rate": 0.12,
    "reg_lambda": 5.0,
    "min_child_weight": 8.0,
    "subsample": 0.8,
}


def _extract_base_score(booster: xgb.Booster) -> tuple[float, float]:
    cfg = json.loads(booster.save_config())
    raw_base = cfg["learner"]["learner_model_param"]["base_score"]
    if isinstance(raw_base, str):
        raw_base = raw_base.strip("[]")
    p0 = float(raw_base)
    base_margin = float(np.log(p0 / (1.0 - p0))) if 0.0 < p0 < 1.0 else 0.0
    return p0, base_margin


def _extract_feature_importances(
    booster: xgb.Booster,
    dumps_json: list[dict[str, Any]],
    feature_names: list[str],
    fit_feature_count: int,
) -> dict[str, Any]:
    weights = booster.get_score(importance_type="weight")
    gains = booster.get_score(importance_type="gain")
    total_gains = booster.get_score(importance_type="total_gain")
    covers = booster.get_score(importance_type="cover")
    total_covers = booster.get_score(importance_type="total_cover")

    # Track which trees split on each feature
    trees_by_feat: dict[str, set[int]] = {fn: set() for fn in feature_names}

    def walk(node: dict[str, Any], ti: int) -> None:
        if "leaf" in node:
            return
        fn = str(node["split"])
        trees_by_feat.setdefault(fn, set()).add(ti)
        for ch in node.get("children", []):
            walk(ch, ti)

    for ti, root in enumerate(dumps_json):
        walk(root, ti)

    grand_total_gain = sum(float(v) for v in total_gains.values()) or 1.0
    total_splits = int(sum(int(round(v)) for v in weights.values()))

    rows: list[dict[str, Any]] = []
    for idx, fn in enumerate(feature_names):
        if fn not in weights:
            continue
        tg = float(total_gains.get(fn, 0.0))
        rows.append(
            {
                "feature": fn,
                "feature_type": "fitted_oof" if idx < fit_feature_count else "zero_shot",
                "split_count": int(round(weights[fn])),
                "avg_gain": round(float(gains.get(fn, 0.0)), 4),
                "total_gain": round(tg, 4),
                "total_gain_pct": round(100.0 * tg / grand_total_gain, 2),
                "avg_cover": round(float(covers.get(fn, 0.0)), 2),
                "total_cover": round(float(total_covers.get(fn, 0.0)), 2),
                "trees_used_in": sorted(trees_by_feat.get(fn, set())),
            }
        )
    rows.sort(key=lambda r: (-r["total_gain"], -r["split_count"], r["feature"]))
    return {
        "total_splits_across_20_trees": total_splits,
        "num_used_features": len(rows),
        "num_total_features": len(feature_names),
        "grand_total_gain": round(grand_total_gain, 4),
        "ranked_features": rows,
    }


def _trace_comment(
    role: str,
    test_idx: int,
    dataset_idx: int,
    sample: dict[str, Any],
    true_label: int,
    x_row: np.ndarray,
    feature_names: list[str],
    dumps_json: list[dict[str, Any]],
    base_margin: float,
    xgb_margin_without_base: float,
    cel_20t: ParameterizedCEL,
    op_thresholds: dict[str, float],
) -> dict[str, Any]:
    feat_vals = {fn: float(x_row[i]) for i, fn in enumerate(feature_names)}
    per_tree_trace: list[dict[str, Any]] = []
    running_sum = 0.0

    for ti, root in enumerate(dumps_json):
        node = root
        path: list[dict[str, Any]] = []
        while "leaf" not in node:
            fn = str(node["split"])
            th = float(node["split_condition"])
            val = feat_vals[fn]
            took_yes = val < th
            path.append(
                {
                    "nodeid": int(node["nodeid"]),
                    "feature": fn,
                    "value": round(val, 6),
                    "threshold": round(th, 6),
                    "op": "<",
                    "took_yes": bool(took_yes),
                    "branch": "yes (<)" if took_yes else "no (>=)",
                }
            )
            ch_by_id = {c["nodeid"]: c for c in node["children"]}
            node = ch_by_id[node["yes"] if took_yes else node["no"]]
        leaf_val = float(node["leaf"])
        running_sum += leaf_val
        per_tree_trace.append(
            {
                "tree_idx": ti,
                "tree_name": f"tree_{ti}",
                "path": path,
                "leaf_nodeid": int(node["nodeid"]),
                "leaf_value": round(leaf_val, 8),
                "running_sum": round(running_sum, 8),
                "running_sum_with_base": round(base_margin + running_sum, 8),
            }
        )

    margin_diff = abs(running_sum - float(xgb_margin_without_base))
    assert margin_diff < 1e-4, f"Trace margin mismatch: {margin_diff}"

    final_xgb_margin = base_margin + running_sum
    final_prob = float(1.0 / (1.0 + np.exp(-np.clip(final_xgb_margin, -30.0, 30.0))))

    row_dict = {fn: np.asarray([x_row[i]], dtype=np.float32) for i, fn in enumerate(feature_names)}
    decisions: dict[str, Any] = {}
    for op_name in ("high_recall", "max_f1", "high_precision"):
        t_val = float(op_thresholds[op_name])
        pred = int(running_sum >= t_val)
        c99_pred = int(cel_20t.eval_c(row_dict, {"t_score": t_val})[0])
        assert pred == c99_pred, f"C99 decision mismatch on {role}/{op_name}: {pred} vs {c99_pred}"
        decisions[op_name] = {
            "t_score": t_val,
            "margin_minus_t": round(running_sum - t_val, 6),
            "decision": bool(pred),
            "pred": pred,
            "correct": bool(pred == true_label),
            "verified_c99_pred": c99_pred,
        }

    return {
        "role": role,
        "test_idx": int(test_idx),
        "dataset_idx": int(dataset_idx),
        "text": sample["text"],
        "true_label": int(true_label),
        "sub_labels": {k: int(v) for k, v in sample.get("labels", {}).items()},
        "feature_scores": {fn: round(feat_vals[fn], 6) for fn in feature_names},
        "base_margin": round(base_margin, 8),
        "final_tree_sum": round(running_sum, 8),
        "final_xgb_margin": round(final_xgb_margin, 8),
        "final_prob_sigmoid": round(final_prob, 6),
        "max_abs_margin_diff_vs_xgb": float(f"{margin_diff:.2e}"),
        "positive_leaf_trees_count": sum(1 for t in per_tree_trace if t["leaf_value"] > 0),
        "negative_leaf_trees_count": sum(1 for t in per_tree_trace if t["leaf_value"] < 0),
        "decisions_by_operating_point": decisions,
        "per_tree_trace": per_tree_trace,
    }


def _build_3tree_c99_snippet(
    dumps_json: list[dict[str, Any]],
    feature_names: list[str],
    X_te: np.ndarray,
    op_t_score: float,
) -> dict[str, Any]:
    feat_map = {f"f{i}": name for i, name in enumerate(feature_names)}
    for name in feature_names:
        feat_map[name] = name

    subset_exprs = [_node_to_cel(dumps_json[ti], feat_map) for ti in SUBSET_3TREE_INDICES]
    cel_3t_expr = f"({' + '.join(subset_exprs)}) >= op.t_score"
    cel_3t = ParameterizedCEL(cel_3t_expr)
    so_path = cel_3t.compile_c(use_openmp=False)
    assert cel_3t._c_kernel is not None

    te_dict = {fn: X_te[:, i].astype(np.float32) for i, fn in enumerate(feature_names)}
    cel_3t.verify_exact(te_dict, {"t_score": op_t_score})

    c_src = cel_3t._c_kernel.c_src
    lines = c_src.splitlines()
    first_45 = "\n".join(lines[:45])
    return {
        "tree_indices": list(SUBSET_3TREE_INDICES),
        "cel_expr": cel_3t_expr,
        "cel_expr_chars": len(cel_3t_expr),
        "feature_names_order": list(cel_3t.feature_names),
        "op_params_order": list(cel_3t.op_params),
        "c_so_filename": so_path.name,
        "c_src_total_lines": len(lines),
        "c_src_first_45_lines": first_45,
        "c_src_full": c_src,
        "verified_exact_vs_celpy_diffs": 0,
    }


def inspect_dataset(
    ds_name: str,
    X_tr_hyb: np.ndarray,
    y_tr: np.ndarray,
    X_ev_hyb: np.ndarray,
    y_ev: np.ndarray,
    X_te_hyb: np.ndarray,
    y_te: np.ndarray,
    te_samples: list[dict[str, Any]],
    te_dataset_indices: list[int],
    feature_names: list[str],
    fit_feature_count: int,
    selected_comment_indices: dict[str, int],
) -> dict[str, Any]:
    res, bst, cel_20t = train_and_eval_xgb_cel(
        "XGB_20T_d2_TrainOOF_Hybrid->CEL",
        X_tr_hyb,
        y_tr,
        X_ev_hyb,
        y_ev,
        X_te_hyb,
        y_te,
        feature_names,
        dict(XGB_HYBRID_PARAMS),
        transpile_to_cel=True,
        verify_celpy=True,
    )
    assert cel_20t is not None

    full_cel_expr, base_margin = xgboost_to_cel(bst, feature_names)
    base_score, base_margin_check = _extract_base_score(bst)
    assert abs(base_margin - base_margin_check) < 1e-12

    feat_map = {f"f{i}": name for i, name in enumerate(feature_names)}
    for name in feature_names:
        feat_map[name] = name

    raw_dumps = bst.get_dump(dump_format="json", with_stats=False)
    raw_dumps_stats = bst.get_dump(dump_format="json", with_stats=True)
    dumps_json = [json.loads(d) for d in raw_dumps]
    dumps_stats_json = [json.loads(d) for d in raw_dumps_stats]
    tree_cel_exprs = [_node_to_cel(d, feat_map) for d in dumps_json]

    selected_trees: dict[str, Any] = {}
    for ti in SELECTED_TREE_INDICES:
        selected_trees[f"tree_{ti}"] = {
            "tree_idx": ti,
            "json_dump": dumps_json[ti],
            "json_dump_with_stats": dumps_stats_json[ti],
            "cel_expr": tree_cel_exprs[ti],
            "cel_expr_chars": len(tree_cel_exprs[ti]),
        }

    all_20_trees_summary = []
    for ti in range(len(dumps_json)):
        ds_node = dumps_stats_json[ti]
        all_20_trees_summary.append(
            {
                "tree_idx": ti,
                "root_split": ds_node.get("split"),
                "root_threshold": round(float(ds_node["split_condition"]), 8) if "split_condition" in ds_node else None,
                "root_gain": round(float(ds_node["gain"]), 4) if "gain" in ds_node else None,
                "root_cover": round(float(ds_node["cover"]), 2) if "cover" in ds_node else None,
                "cel_expr": tree_cel_exprs[ti],
                "cel_expr_chars": len(tree_cel_exprs[ti]),
            }
        )

    importances = _extract_feature_importances(bst, dumps_json, feature_names, fit_feature_count)

    # Verify all 3 operating points against BOTH XGBoost C++ and cel-python
    d_te = xgb.DMatrix(X_te_hyb, feature_names=feature_names)
    m_te = bst.predict(d_te, output_margin=True) - base_margin
    te_dict = {fn: X_te_hyb[:, i].astype(np.float32) for i, fn in enumerate(feature_names)}

    op_thresholds: dict[str, float] = {}
    operating_points: dict[str, Any] = {}
    for op_name in ("max_f1", "high_precision", "high_recall"):
        op_data = res["operating_points"][op_name]
        t_val = float(op_data["t_score"])
        op_thresholds[op_name] = t_val
        xgb_pred = (m_te >= t_val).astype(np.int64)
        c99_pred = cel_20t.eval_c(te_dict, {"t_score": t_val})
        xgb_diffs = int(np.sum(xgb_pred != c99_pred))
        assert xgb_diffs == 0
        cel_20t.verify_exact(te_dict, {"t_score": t_val})
        operating_points[op_name] = {
            "t_score": t_val,
            "eval": op_data["eval"],
            "test": op_data["test"],
            "parity_check": {
                "xgb_vs_c99_cel_diffs": xgb_diffs,
                "c99_vs_celpy_diffs": 0,
            },
        }

    # Build step-by-step traces for selected locked-test comments
    comment_traces: dict[str, Any] = {}
    for role, test_idx in selected_comment_indices.items():
        comment_traces[role] = _trace_comment(
            role=role,
            test_idx=test_idx,
            dataset_idx=te_dataset_indices[test_idx],
            sample=te_samples[test_idx],
            true_label=int(y_te[test_idx]),
            x_row=X_te_hyb[test_idx],
            feature_names=feature_names,
            dumps_json=dumps_json,
            base_margin=base_margin,
            xgb_margin_without_base=float(m_te[test_idx]),
            cel_20t=cel_20t,
            op_thresholds=op_thresholds,
        )

    c99_3tree = _build_3tree_c99_snippet(
        dumps_json=dumps_json,
        feature_names=feature_names,
        X_te=X_te_hyb,
        op_t_score=op_thresholds["max_f1"],
    )

    return {
        "dataset": ds_name,
        "model_name": "XGB_20T_d2_TrainOOF_Hybrid->CEL",
        "xgb_params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "seed": 42,
            **XGB_HYBRID_PARAMS,
        },
        "feature_names": feature_names,
        "fit_feature_names": feature_names[:fit_feature_count],
        "zeroshot_feature_names": feature_names[fit_feature_count:],
        "num_trees": len(dumps_json),
        "max_depth": int(XGB_HYBRID_PARAMS["max_depth"]),
        "base_score": round(base_score, 8),
        "base_margin": round(base_margin, 8),
        "full_20tree_cel_chars": len(full_cel_expr),
        "full_20tree_cel_expr": full_cel_expr,
        "selected_trees": selected_trees,
        "all_20_trees_summary": all_20_trees_summary,
        "feature_importances": importances,
        "operating_points": operating_points,
        "comment_traces": comment_traces,
        "c99_3tree_subset": c99_3tree,
    }


def main() -> None:
    emb = OptionEmbedder()
    temp = 0.05

    # --- 1. Jigsaw 2,000 ---
    jig = load_jigsaw_cache()
    jtr, jev, jte = jig["splits"]["train"], jig["splits"]["eval"], jig["splits"]["test"]
    j_keys = ["severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    j_zs_specs = {**ATOMIC_5_ZS_SUBQS, "s_wiki_policy": EXTRA_ZS_SUBQS["s_wiki_policy"]}
    j_zs_names, W_jzs, _ = compile_zeroshot_subquestions(emb, j_zs_specs, temp=temp)
    S_jtr_zs = score_zeroshot_subquestions(jtr["X768"], W_jzs, temp)
    S_jev_zs = score_zeroshot_subquestions(jev["X768"], W_jzs, temp)
    S_jte_zs = score_zeroshot_subquestions(jte["X768"], W_jzs, temp)
    S_jtr_oof, S_jev_fit, S_jte_fit = compute_oof_and_full_fit_scores(
        jtr["X768"], jtr["sub_labels"], jev["X768"], jte["X768"], j_keys, n_folds=4
    )
    j_hyb_names = [f"s_{k}" for k in j_keys] + [f"zs_{n}" for n in j_zs_names]

    jigsaw_out = inspect_dataset(
        ds_name="jigsaw_2000",
        X_tr_hyb=np.hstack([S_jtr_oof, S_jtr_zs]),
        y_tr=jtr["y_toxic"],
        X_ev_hyb=np.hstack([S_jev_fit, S_jev_zs]),
        y_ev=jev["y_toxic"],
        X_te_hyb=np.hstack([S_jte_fit, S_jte_zs]),
        y_te=jte["y_toxic"],
        te_samples=jte["samples"],
        te_dataset_indices=jte["indices"],
        feature_names=j_hyb_names,
        fit_feature_count=len(j_keys),
        selected_comment_indices={
            # Clear toxic/threat TP where all 20 trees accumulate (+1.9813 -> TRUE on high_recall & max_f1)
            "true_positive": 96,
            # Benign identity-term question ("Is Jeff Garcia gay or not?") where benign/non-insult trees
            # (T03 -0.1709, T05 -0.0475, T08 -0.0414, T09 -0.1360, T13 -0.0461) pull sum to +0.5400 (< all 3 ops)
            "vetoed_true_negative": 195,
            # Borderline TN (+1.2057) that flips TRUE under high_recall (0.8146) -> FALSE under max_f1 (1.2976) & high_precision (2.1238)
            "borderline_op_flip_true_negative": 1,
        },
    )

    # --- 2. GoEmotions 2,000 ---
    go = load_goemotions_cache()
    gtr, gev, gte = go["splits"]["train"], go["splits"]["eval"], go["splits"]["test"]
    g_zs_specs = {**GOEMO_NEG_7_ZS, **GOEMO_POS_3_ZS}
    g_zs_names, W_gzs, _ = compile_zeroshot_subquestions(emb, g_zs_specs, temp=temp)
    S_gtr_zs = score_zeroshot_subquestions(gtr["X768"], W_gzs, temp)
    S_gev_zs = score_zeroshot_subquestions(gev["X768"], W_gzs, temp)
    S_gte_zs = score_zeroshot_subquestions(gte["X768"], W_gzs, temp)
    S_gtr_oof, S_gev_fit, S_gte_fit = compute_oof_and_full_fit_scores(
        gtr["X768"], gtr["sub_labels"], gev["X768"], gte["X768"], NEG_7_KEYS, n_folds=4
    )
    g_hyb_names = [f"s_{k}" for k in NEG_7_KEYS] + [f"zs_{n}" for n in g_zs_names]

    goemo_out = inspect_dataset(
        ds_name="goemotions_2000",
        X_tr_hyb=np.hstack([S_gtr_oof, S_gtr_zs]),
        y_tr=gtr["y_overall"],
        X_ev_hyb=np.hstack([S_gev_fit, S_gev_zs]),
        y_ev=gev["y_overall"],
        X_te_hyb=np.hstack([S_gte_fit, S_gte_zs]),
        y_te=gte["y_overall"],
        te_samples=gte["samples"],
        te_dataset_indices=gte["indices"],
        feature_names=g_hyb_names,
        fit_feature_count=len(NEG_7_KEYS),
        selected_comment_indices={
            # Clear negative-emotion TP ("This is some of the worst passing I've ever seen.") -> +1.9499 (TRUE across all 3 ops)
            "true_positive": 100,
            # Vetoed TN ("Just a minute... I’m late for GOLF!!") where zs_s_joy=0.758 & zs_s_admiration=0.125
            # fire across 11 veto trees (T05 -0.1413, T13 -0.1126, T14 -0.0139) pulling sum to -0.2768 (< all 3 ops)
            "vetoed_true_negative": 6,
            # Borderline vetoed TN ("Maybe they are jealous that you found happiness.") where zs_s_joy=0.202
            # attenuates T04/T11/T17 and T19 pulls final sum to +0.5798: TRUE under high_recall (0.1054), FALSE under max_f1 (0.6008) & high_precision (1.7172)
            "borderline_op_flip_true_negative": 150,
        },
    )

    payload = {
        "schema_version": "1.0",
        "description": (
            "Real multi-tree XGBoost -> ParameterizedCEL examples, feature importances, "
            "operating-point thresholds, step-by-step per-tree margin accumulation traces, "
            "and generated C99 source from XGB_20T_d2_TrainOOF_Hybrid models on Jigsaw 2,000 and GoEmotions 2,000."
        ),
        "jigsaw_2000": jigsaw_out,
        "goemotions_2000": goemo_out,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Concise verification summary
    for key in ("jigsaw_2000", "goemotions_2000"):
        d = payload[key]
        ops = d["operating_points"]
        print(
            f"[{key}] chars={d['full_20tree_cel_chars']} base_margin={d['base_margin']:.6f} "
            f"| max_f1: t={ops['max_f1']['t_score']} F1={ops['max_f1']['test']['pos_f1']} "
            f"| high_prec: t={ops['high_precision']['t_score']} P={ops['high_precision']['test']['pos_precision']} "
            f"| high_rec: t={ops['high_recall']['t_score']} R={ops['high_recall']['test']['pos_recall']} "
            f"| 3-tree C99 lines={d['c99_3tree_subset']['c_src_total_lines']}",
            flush=True,
        )
        for role, tr in d["comment_traces"].items():
            decs = {k: v["decision"] for k, v in tr["decisions_by_operating_point"].items()}
            print(
                f"  - {role} (idx={tr['test_idx']}): sum={tr['final_tree_sum']:+.4f} "
                f"pos/neg_trees={tr['positive_leaf_trees_count']}/{tr['negative_leaf_trees_count']} "
                f"decisions={decs} text={tr['text'][:70]!r}",
                flush=True,
            )
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
