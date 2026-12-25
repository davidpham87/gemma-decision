"""Full MMSD2.0 (24,635 rows) local APO, overfit, tree-CEL & speed bench."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "gemma_decision")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gemma_decision import CompiledSchema, fit_binary_head
from scripts._mmsd2_policy import (
    APO_CANDIDATE_POOL,
    BASE_SUBQUESTIONS,
    MONOLITHIC_ZS,
)
from scripts._mmsd2_tree_cel import (
    binary_metrics,
    build_prompt_lookup,
    compile_sklearn_tree_cel,
    compile_specs_to_schema,
    contrast_spec,
    dequant_l2_256d,
    eval_schema_scores,
    rubric_spec,
    scores_matrix_to_dict,
    tune_val_thresholds,
)

DATA_DIR = ROOT / "data" / "mmsd2_full_256d_int8"
OUT_JSON = Path(os.environ.get("MMSD2_OUT_JSON", str(ROOT / "results" / "benchmark_mmsd2_full_apo.json")))


def load_mmsd2_bundle(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load 24,635 int8 256d embeddings, prompts, image subqs & meta."""
    meta = json.loads((data_dir / "metadata.json").read_text("utf-8"))
    emb_p = data_dir / "embeddings_256d_int8.npz"
    with np.load(emb_p, allow_pickle=False) as z:
        txt = dequant_l2_256d(z["txt_i8"], z["txt_scale"])
        img = dequant_l2_256d(z["img_i8"], z["img_scale"])
        mm = dequant_l2_256d(z["mm_i8"], z["mm_scale"])
        labels, splits = z["labels"].astype(np.int64), z["splits"].astype(int)
    prm_p = data_dir / "prompt_embs_256d_int8.npz"
    with np.load(prm_p, allow_pickle=False) as p:
        prompts = build_prompt_lookup(p["keys"], p["embs_f32"])
    img_p = data_dir / "image_subq_embs_256d_int8.npz"
    with np.load(img_p, allow_pickle=False) as iz:
        img_subq = {k: iz[k] for k in iz.files}
    return {
        "txt": txt, "img": img, "mm": mm, "labels": labels,
        "splits": splits, "prompts": prompts,
        "img_subq": img_subq, "meta": meta,
    }


def _entry_to_spec(
    name: str, entry: dict[str, Any], prompts: dict[str, np.ndarray],
) -> dict[str, Any]:
    temp = float(entry.get("temperature", 0.05))
    if entry.get("kind") == "rubric":
        vecs = [prompts[s] for s in entry["rubric"]]
        return rubric_spec(name, vecs, temp=temp)
    return contrast_spec(
        name, prompts[entry["positive"]], prompts[entry["negative"]], temp=temp,
    )


def _eval_split_row(
    scores: np.ndarray, y: np.ndarray, splits: np.ndarray,
    tr_th: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    va, te, tr = splits == 1, splits == 2, splits == 0
    th = tr_th if tr_th is not None else tune_val_thresholds(scores[va], y[va])
    out: dict[str, dict[str, float]] = {}
    for sname, m in (("train", tr), ("val", va), ("test", te)):
        yp = (scores[m] >= th["max_f1"]).astype(np.int64)
        hp = (scores[m] >= th["hp_85"]).astype(np.int64)
        out[sname] = binary_metrics(y[m], yp, y_score=scores[m], hp_pred=hp)
    return out


def _eval_pred_row(
    preds: np.ndarray, y: np.ndarray, splits: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sname, sid in (("train", 0), ("val", 1), ("test", 2)):
        m = splits == sid
        ys = scores[m] if scores is not None else None
        out[sname] = binary_metrics(y[m], preds[m], y_score=ys)
    return out


def run_s0_monolithic(b: dict[str, Any]) -> dict[str, Any]:
    """S0: 0-shot monolithic is_sarcastic across txt, img, and mm."""
    p_pos = b["prompts"][MONOLITHIC_ZS[0]]
    p_neg = b["prompts"][MONOLITHIC_ZS[1]]
    spec = contrast_spec("is_sarcastic", p_pos, p_neg)
    schema = compile_specs_to_schema([spec])
    res: dict[str, Any] = {}
    for mod in ("txt", "img", "mm"):
        sc = eval_schema_scores(schema, b[mod])["is_sarcastic"]
        res[f"S0_zs_mono_{mod}"] = _eval_split_row(sc, b["labels"], b["splits"])
    return res


def _build_base_schema(prompts: dict[str, np.ndarray]) -> CompiledSchema:
    specs = [
        _entry_to_spec(k, v, prompts) for k, v in BASE_SUBQUESTIONS.items()
    ]
    return compile_specs_to_schema(specs, dim=256)


def _combine_base_scores(sd: dict[str, np.ndarray]) -> np.ndarray:
    pos_keys = [k for k in BASE_SUBQUESTIONS if not k.startswith("veto_")]
    neg_keys = [k for k in BASE_SUBQUESTIONS if k.startswith("veto_")]
    pos_m = np.mean(np.column_stack([sd[k] for k in pos_keys]), axis=1)
    neg_m = np.mean(np.column_stack([sd[k] for k in neg_keys]), axis=1)
    return (0.5 + 0.5 * (pos_m - neg_m)).astype(np.float32)


def run_s1_base_subq(
    b: dict[str, Any],
) -> tuple[dict[str, Any], CompiledSchema]:
    """S1: 0-shot 10 atomic sub-questions + 5-level rubrics."""
    schema = _build_base_schema(b["prompts"])
    sd = eval_schema_scores(schema, b["mm"])
    sc = _combine_base_scores(sd)
    return _eval_split_row(sc, b["labels"], b["splits"]), schema


def _build_img_proto_schema(img_subq: dict[str, Any]) -> CompiledSchema:
    specs: list[dict[str, Any]] = []
    for i, pname in enumerate(img_subq["proto_names"]):
        specs.append(contrast_spec(
            str(pname),
            img_subq["pos_centroids_f32"][i],
            img_subq["neg_centroids_f32"][i],
        ))
    for k in range(len(img_subq["global_pos_clusters_f32"])):
        specs.append(contrast_spec(
            f"img_clus_{k}",
            img_subq["global_pos_clusters_f32"][k],
            img_subq["global_neg_clusters_f32"][k],
        ))
    return compile_specs_to_schema(specs, dim=256)


def run_s2_image_examples(
    b: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """S2: 0-shot Colab train-only image-as-example sub-questions."""
    schema = _build_img_proto_schema(b["img_subq"])
    sd_img = eval_schema_scores(schema, b["img"])
    pkeys = [str(x) for x in b["img_subq"]["proto_names"]]
    sc = np.mean(np.column_stack([sd_img[k] for k in pkeys]), axis=1)
    return _eval_split_row(sc, b["labels"], b["splits"]), sd_img


def _build_full_apo_schema(prompts: dict[str, np.ndarray]) -> CompiledSchema:
    specs = [
        _entry_to_spec(k, v, prompts) for k, v in BASE_SUBQUESTIONS.items()
    ]
    for k, v in APO_CANDIDATE_POOL.items():
        specs.append(_entry_to_spec(k, v, prompts))
    return compile_specs_to_schema(specs, dim=256)


def _append_dict_cols(
    cols: list[np.ndarray], names: list[str],
    d: dict[str, np.ndarray], prefix: str = "", keys: Any = None,
) -> None:
    use_keys = d.keys() if keys is None else keys
    for k in use_keys:
        cols.append(d[k])
        names.append(f"{prefix}{k}")


def _assemble_apo_features(
    b: dict[str, Any], sd_img: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str], CompiledSchema]:
    apo_schema = _build_full_apo_schema(b["prompts"])
    sd_mm = eval_schema_scores(apo_schema, b["mm"])
    sd_txt = eval_schema_scores(apo_schema, b["txt"])
    cols: list[np.ndarray] = []
    names: list[str] = []
    _append_dict_cols(cols, names, sd_mm, prefix="mm_")
    _append_dict_cols(
        cols, names, sd_txt, prefix="txt_", keys=BASE_SUBQUESTIONS,
    )
    _append_dict_cols(cols, names, sd_img)
    cols.append(np.sum(b["txt"] * b["img"], axis=1).astype(np.float32))
    names.append("cos_txt_img")
    mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    return mat, names, apo_schema


def _rank_features_val(
    X: np.ndarray, y: np.ndarray, va: np.ndarray,
) -> np.ndarray:
    yv = y[va]
    corrs = np.array([
        abs(float(np.corrcoef(X[va, j], yv)[0, 1]))
        for j in range(X.shape[1])
    ])
    return np.argsort(-np.nan_to_num(corrs, nan=0.0))


def _fit_logreg_scores(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray,
    cols: np.ndarray, reg_c: float,
) -> np.ndarray:
    clf = LogisticRegression(C=reg_c, max_iter=500, random_state=42)
    clf.fit(X[tr][:, cols], y[tr])
    return clf.predict_proba(X[:, cols])[:, 1].astype(np.float32)


def _sweep_apo_val(
    X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
    order: np.ndarray,
) -> tuple[tuple[int, float], np.ndarray]:
    best_f1, best_cfg, best_sc = -1.0, (len(order), 1.0), np.zeros(len(y))
    for k in (10, 16, 24, 36, len(order)):
        cols = order[: min(k, len(order))]
        for c in (0.05, 0.25, 1.0, 4.0):
            sc = _fit_logreg_scores(X, y, tr, cols, c)
            th = tune_val_thresholds(sc[va], y[va])
            yp = (sc[va] >= th["max_f1"]).astype(np.int64)
            f1_v = binary_metrics(y[va], yp)["f1"]
            if f1_v > best_f1:
                best_f1, best_cfg, best_sc = f1_v, (len(cols), c), sc
    return best_cfg, best_sc


def run_s3_local_apo(
    b: dict[str, Any], X: np.ndarray, names: list[str],
) -> tuple[dict[str, Any], np.ndarray, list[str]]:
    """S3: Local APO selecting top-K sub-questions & C on val (0 leak)."""
    tr, va, y = b["splits"] == 0, b["splits"] == 1, b["labels"]
    order = _rank_features_val(X, y, va)
    best_cfg, best_sc = _sweep_apo_val(X, y, tr, va, order)
    sel_cols = order[: best_cfg[0]]
    sel_names = [names[i] for i in sel_cols]
    res = _eval_split_row(best_sc, y, b["splits"])
    res["selected_k"], res["selected_c"] = best_cfg[0], best_cfg[1]
    return res, X[:, sel_cols], sel_names


def _verify_tree_parity(
    clf: DecisionTreeClassifier, X: np.ndarray, names: list[str],
) -> tuple[Any, dict[str, float], np.ndarray]:
    cel, op_p = compile_sklearn_tree_cel(clf, names)
    sd = scores_matrix_to_dict(X, names)
    y_sk = clf.predict(X).astype(np.int64)
    y_np = cel.eval_numpy_compiled(sd, op_p)
    y_c = cel.eval_c(sd, op_p)
    mat = cel.pack_score_matrix(sd) if cel.feature_names else X[:, :1]
    y_cm = cel.eval_c_matrix(mat, op_p)
    ok = np.array_equal(y_sk, y_np) and np.array_equal(y_sk, y_c)
    if not (ok and np.array_equal(y_sk, y_cm)):
        raise AssertionError("Tree -> CEL -> C99 parity mismatch!")
    return cel, op_p, y_c


def _select_best_depth_val(
    X_sel: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
) -> tuple[int, DecisionTreeClassifier, dict[str, float]]:
    best_f1, best_d, best_clf = -1.0, 2, None
    depth_val: dict[str, float] = {}
    for d in (2, 3, 4, 6):
        clf = DecisionTreeClassifier(
            max_depth=d, min_samples_leaf=20, random_state=42,
        ).fit(X_sel[tr], y[tr])
        f1_v = binary_metrics(y[va], clf.predict(X_sel[va]))["f1"]
        depth_val[f"depth_{d}"] = f1_v
        if f1_v > best_f1:
            best_f1, best_d, best_clf = f1_v, d, clf
    assert best_clf is not None
    return best_d, best_clf, depth_val


def run_s4_single_tree_cel(
    b: dict[str, Any], X_sel: np.ndarray, sel_names: list[str],
) -> tuple[dict[str, Any], Any, dict[str, float]]:
    """S4: Single DecisionTree (depths 2,3,4,6) -> exact CEL -> C99."""
    tr, va, y = b["splits"] == 0, b["splits"] == 1, b["labels"]
    best_d, best_clf, depth_val = _select_best_depth_val(X_sel, y, tr, va)
    cel, op_p, y_c = _verify_tree_parity(best_clf, X_sel, sel_names)
    probs = best_clf.predict_proba(X_sel)[:, 1]
    res = _eval_pred_row(y_c, y, b["splits"], scores=probs)
    res["best_depth"] = best_d
    res["depth_val_f1"] = depth_val
    res["cel_expr"] = cel.cel_expr
    return res, cel, op_p


def run_s5_overfit_study(
    b: dict[str, Any], X_all: np.ndarray, names_all: list[str],
) -> dict[str, Any]:
    """S5: Explicit overfit study (depth-12 tree & low-reg 768d linear)."""
    tr, y = b["splits"] == 0, b["labels"]
    clf12 = DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=1, random_state=42,
    ).fit(X_all[tr], y[tr])
    _, _, y_c12 = _verify_tree_parity(clf12, X_all, names_all)
    p12 = clf12.predict_proba(X_all)[:, 1]
    s5_tree = _eval_pred_row(y_c12, y, b["splits"], scores=p12)
    X_cat = np.hstack([b["txt"], b["img"], b["mm"], X_all]).astype(np.float32)
    hd = fit_binary_head(X_cat[tr], y[tr], reg=1e-4, balanced=False)
    z = np.clip(X_cat @ hd.weights[0] + hd.biases[0], -30.0, 30.0)
    sc_lin = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    th_tr = tune_val_thresholds(sc_lin[tr], y[tr])
    s5_lin = _eval_split_row(sc_lin, y, b["splits"], tr_th=th_tr)
    return {"S5a_overfit_tree_d12": s5_tree, "S5b_overfit_linear_768d": s5_lin}


def _bench_ms(fn: Any, reps: int) -> float:
    gc.collect()
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def _speed_entry(ms: float, n: int, m_scale: bool = False) -> dict[str, float]:
    rate = n / max(ms / 1000.0, 1e-9)
    if m_scale:
        return {"ms": round(ms, 3), "m_docs_s": round(rate / 1e6, 2)}
    return {"ms": round(ms, 3), "docs_s": round(rate, 0)}


def _bench_cel_all(
    cel: Any, op_p: dict[str, float],
    sd_all: dict[str, np.ndarray], mat_all: np.ndarray,
    out_all: np.ndarray, n_all: int,
) -> dict[str, Any]:
    ms_np = _bench_ms(lambda: cel.eval_numpy_compiled(sd_all, op_p), 25)
    ms_cc = _bench_ms(lambda: cel.eval_c(sd_all, op_p, out=out_all), 50)
    ms_cm = _bench_ms(
        lambda: cel.eval_c_matrix(mat_all, op_p, out=out_all), 50,
    )
    return {
        "stage2b_numpy_all": _speed_entry(ms_np, n_all, True),
        "stage2b_c_cols_all": _speed_entry(ms_cc, n_all, True),
        "stage2b_c_mat_all": _speed_entry(ms_cm, n_all, True),
    }


def _bench_stage2b_cel(
    cel: Any, op_p: dict[str, float], X_sel: np.ndarray,
    sel_names: list[str], te: np.ndarray,
) -> dict[str, Any]:
    sd_all = scores_matrix_to_dict(X_sel, sel_names)
    sd_te = scores_matrix_to_dict(np.ascontiguousarray(X_sel[te]), sel_names)
    sd_200 = scores_matrix_to_dict(np.ascontiguousarray(X_sel[:200]), sel_names)
    has_f = bool(cel.feature_names)
    mat_all = cel.pack_score_matrix(sd_all) if has_f else X_sel[:, :1]
    mat_te = cel.pack_score_matrix(sd_te) if has_f else X_sel[te, :1]
    out_all = np.empty(len(X_sel), dtype=np.int64)
    _, ms_per_doc = cel.eval_celpy(sd_200, op_p)
    ms_te = _bench_ms(lambda: cel.eval_c_matrix(mat_te, op_p), 50)
    out = _bench_cel_all(cel, op_p, sd_all, mat_all, out_all, len(X_sel))
    out["stage2b_celpy_200"] = {
        "ms": round(ms_per_doc * 200.0, 2),
        "docs_s": round(1000.0 / max(ms_per_doc, 1e-9), 1),
    }
    out["stage2b_c_mat_test"] = _speed_entry(ms_te, int(np.sum(te)), True)
    return out


def _bench_stage2a(
    base_s: CompiledSchema, apo_s: CompiledSchema, mm: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    fn_b = lambda: base_s.evaluate_embeddings(X_cls=mm, return_str_labels=False)
    fn_a = lambda: apo_s.evaluate_embeddings(X_cls=mm, return_str_labels=False)
    ms_b, ms_a = _bench_ms(fn_b, 15), _bench_ms(fn_a, 15)
    return _speed_entry(ms_b, len(mm)), _speed_entry(ms_a, len(mm))


def run_speed_benchmark(
    b: dict[str, Any], base_schema: CompiledSchema,
    apo_schema: CompiledSchema, cel: Any, op_p: dict[str, float],
    X_sel: np.ndarray, sel_names: list[str],
) -> dict[str, Any]:
    """Measure Stage-2a SoA & Stage-2b CEL throughput."""
    b10, a30 = _bench_stage2a(base_schema, apo_schema, b["mm"])
    out: dict[str, Any] = {
        "stage1_t4": {
            "total_sec": b["meta"]["total_sec"],
            "items_per_sec": b["meta"]["items_per_sec"],
        },
        "stage2a_base10_all": b10, "stage2a_apo30_all": a30,
    }
    te = b["splits"] == 2
    out.update(_bench_stage2b_cel(cel, op_p, X_sel, sel_names, te))
    return out


def _fmt_row(name: str, m: dict[str, float]) -> str:
    return (
        f"{name:<24} {m['acc']:.4f} {m['f1']:.4f} {m['precision']:.4f} "
        f"{m['recall']:.4f} {m['pr_auc']:.4f} {m['roc_auc']:.4f} "
        f"{m['hp_f1']:.4f}"
    )


def _print_speed_block(sp: dict[str, Any]) -> None:
    s1 = sp["stage1_t4"]
    b10, a30 = sp["stage2a_base10_all"], sp["stage2a_apo30_all"]
    cp, np_s = sp["stage2b_celpy_200"], sp["stage2b_numpy_all"]
    cc, cm = sp["stage2b_c_cols_all"], sp["stage2b_c_mat_all"]
    t4_s, t4_r = s1["total_sec"], s1["items_per_sec"]
    print(f"Stage-1 T4:      {t4_s:.1f}s ({t4_r:.1f}/s)")
    print(f"Stage-2a Base10: {b10['ms']:.2f}ms ({b10['docs_s']:,.0f} docs/s)")
    print(f"Stage-2a APO30:  {a30['ms']:.2f}ms ({a30['docs_s']:,.0f} docs/s)")
    print(f"Stage-2b celpy:  {cp['ms']:.1f}ms/200 ({cp['docs_s']:.1f} docs/s)")
    print(f"Stage-2b NumPy:  {np_s['ms']:.3f}ms ({np_s['m_docs_s']:.2f}M/s)")
    print(f"Stage-2b C99Col: {cc['ms']:.3f}ms ({cc['m_docs_s']:.2f}M/s)")
    print(f"Stage-2b C99Mat: {cm['ms']:.3f}ms ({cm['m_docs_s']:.2f}M/s)")


def _print_overfit_block(stages: dict[str, Any]) -> None:
    print("-" * 78 + "\nOVERFIT STUDY (Train vs Val vs Test F1):")
    ov_keys = (
        "S0_zs_mono_mm", "S1_zs_subq_rubrics", "S3_local_apo_val",
        "S4_single_tree_cel_val", "S5a_overfit_tree_d12",
        "S5b_overfit_linear_768d",
    )
    for k in ov_keys:
        tr, va, te = stages[k]["train"], stages[k]["val"], stages[k]["test"]
        gap = tr["f1"] - te["f1"]
        print(
            f"  {k:<23} Tr:{tr['f1']:.4f} Va:{va['f1']:.4f} "
            f"Te:{te['f1']:.4f} {gap:+.4f}"
        )


def print_ascii_tables(report: dict[str, Any]) -> None:
    """Print <=80-char ASCII performance & speed tables."""
    hdr = (
        f"{'Stage (Test Split)':<24} {'Acc':>6} {'F1':>6} {'Prec':>6} "
        f"{'Rec':>6} {'PR-AUC':>6} {'ROC':>6} {'HP-F1':>6}"
    )
    print("\n" + "=" * 78)
    print("MMSD2.0 FULL (N=24,635 | Train=19,816 | Val=2,410 | Test=2,409)")
    print("=" * 78 + f"\n{hdr}\n" + "-" * 78)
    for k, v in report["stages"].items():
        if "test" in v:
            print(_fmt_row(k, v["test"]))
    _print_overfit_block(report["stages"])
    print("-" * 78)
    _print_speed_block(report["speed"])
    print("=" * 78)

def _run_all_stages(b: dict[str, Any]) -> tuple[Any, ...]:
    stages: dict[str, Any] = {}
    stages.update(run_s0_monolithic(b))
    s1_res, base_schema = run_s1_base_subq(b)
    stages["S1_zs_subq_rubrics"] = s1_res
    s2_res, sd_img = run_s2_image_examples(b)
    stages["S2_zs_image_examples"] = s2_res
    X_all, names_all, apo_schema = _assemble_apo_features(b, sd_img)
    s3_res, X_sel, sel_names = run_s3_local_apo(b, X_all, names_all)
    stages["S3_local_apo_val"] = s3_res
    s4_res, cel, op_p = run_s4_single_tree_cel(b, X_sel, sel_names)
    stages["S4_single_tree_cel_val"] = s4_res
    stages.update(run_s5_overfit_study(b, X_all, names_all))
    return stages, base_schema, apo_schema, cel, op_p, X_sel, sel_names

def main() -> None:
    b = load_mmsd2_bundle()
    stages, base_s, apo_s, cel, op_p, X_sel, sel_n = _run_all_stages(b)
    speed = run_speed_benchmark(b, base_s, apo_s, cel, op_p, X_sel, sel_n)
    report = {"dataset": "MMSD2.0", "n_rows": len(b["labels"]),
              "stages": stages, "speed": speed}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_ascii_tables(report)

if __name__ == "__main__":
    main()
