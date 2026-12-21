"""Pure functional helpers for 6-dataset full APO, OvR tree-CEL & splits."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import gc
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from gemma_decision import CompiledSchema, normalize_l2
from scripts._all_datasets_policy import get_policy
from scripts._mmsd2_tree_cel import (
    _auc_pair,
    _grid_prf1,
    _prf1,
    build_prompt_lookup,
    compile_sklearn_tree_cel,
    compile_specs_to_schema,
    contrast_spec,
    dequant_l2_256d,
    eval_schema_scores,
    rubric_spec,
    scores_matrix_to_dict,
)

GOEMOTIONS_NEG7_INDICES: tuple[int, ...] = (2, 3, 9, 10, 11, 14, 25)
GOEMOTIONS_ANGER_IDX: int = 2
JIGSAW_COLS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")


def carve_train_val(
    splits: np.ndarray,
    labels: np.ndarray,
    val_frac: float = 0.10,
    seed: int = 42,
    remap_test_from: int | None = None,
) -> np.ndarray:
    """Carve splits==0 into stratified 0(train)/1(val), keeping test==2."""
    out = np.asarray(splits, dtype=np.int8).copy()
    if remap_test_from is not None:
        out[splits == remap_test_from] = 2
    idx0 = np.flatnonzero(out == 0)
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=val_frac, random_state=seed,
    )
    _, va_rel = next(sss.split(idx0, labels[idx0]))
    out[idx0[va_rel]] = 1
    return out


def carve_train_val_test(
    labels: np.ndarray,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> np.ndarray:
    """Carve all-train array into stratified 0(train)/1(val)/2(test)."""
    out = np.zeros(len(labels), dtype=np.int8)
    idx = np.arange(len(labels))
    s1 = StratifiedShuffleSplit(1, test_size=test_frac, random_state=seed)
    trva_rel, te_rel = next(s1.split(idx, labels))
    out[te_rel] = 2
    rel_val = val_frac / max(1.0 - test_frac, 1e-9)
    s2 = StratifiedShuffleSplit(1, test_size=rel_val, random_state=seed)
    _, va_rel = next(s2.split(trva_rel, labels[trva_rel]))
    out[trva_rel[va_rel]] = 1
    return out


def verify_split_disjointness(splits: np.ndarray) -> dict[str, int]:
    """Assert splits partition all rows into {0, 1, 2} with 0 overlap."""
    sp = np.asarray(splits, dtype=np.int8)
    i0 = set(np.flatnonzero(sp == 0))
    i1 = set(np.flatnonzero(sp == 1))
    i2 = set(np.flatnonzero(sp == 2))
    assert len(i0 & i1) == 0 and len(i0 & i2) == 0 and len(i1 & i2) == 0
    assert len(i0) + len(i1) + len(i2) == len(sp)
    return {"train": len(i0), "val": len(i1), "test": len(i2)}


def _load_emb_npz(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as z:
        out["txt"] = dequant_l2_256d(z["txt_i8"], z["txt_scale"])
        if "img_i8" in z.files:
            out["img"] = dequant_l2_256d(z["img_i8"], z["img_scale"])
        if "mm_i8" in z.files:
            out["mm"] = dequant_l2_256d(z["mm_i8"], z["mm_scale"])
        for k in ("labels", "labels_6", "labels_28", "splits"):
            if k in z.files:
                out[k] = z[k].astype(np.int64)
        if "texts" in z.files:
            out["texts"] = [str(value) for value in z["texts"]]
    return out


def _read_text_sidecar(directory: Path) -> list[str] | None:
    jsonl = directory / "texts.jsonl"
    json_file = directory / "texts.json"
    if jsonl.exists():
        rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif json_file.exists():
        rows = json.loads(json_file.read_text(encoding="utf-8"))
    else:
        return None
    texts = []
    for index, row in enumerate(rows):
        if isinstance(row, str):
            texts.append(row)
            continue
        if int(row.get("row_idx", index)) != index:
            raise ValueError(f"Text sidecar row_idx mismatch at row {index}")
        texts.append(str(row["text"]))
    return texts


def _validate_review_texts(bundle: Mapping[str, Any], texts: Sequence[str], labels: Mapping[str, Any]) -> list[str]:
    if len(texts) != len(bundle["txt"]):
        raise ValueError(f"Text count {len(texts)} does not match embedding count {len(bundle['txt'])}")
    for key, expected in labels.items():
        if key in bundle and not np.array_equal(np.asarray(expected), np.asarray(bundle[key])):
            raise ValueError(f"Text sidecar labels do not align with embeddings for {key}")
    return list(texts)


def load_review_texts(dataset_id: str, bundle: Mapping[str, Any]) -> list[str]:
    from datasets import load_dataset

    texts: list[str] = []
    labels: dict[str, Any] = {}
    if dataset_id == "jigsaw":
        split = load_dataset("thesofakillers/jigsaw-toxic-comment-classification-challenge", split="train")
        texts = [str(value) for value in split["comment_text"]]
        matrix = np.column_stack([np.asarray(split[col], dtype=np.int8) for col in JIGSAW_COLS])
        labels = {"labels_6": matrix, "labels": matrix.max(axis=1)}
    elif dataset_id in {"ag_news", "banking77", "sst2"}:
        specs = {
            "ag_news": ("fancyzhx/ag_news", None, (("train", "text"), ("test", "text")), "label"),
            "banking77": ("mteb/banking77", None, (("train", "text"), ("test", "text")), "label"),
            "sst2": ("stanfordnlp/sst2", None, (("train", "sentence"), ("validation", "sentence")), "label"),
        }
        name, config, splits, label_key = specs[dataset_id]
        dataset = load_dataset(name, config) if config else load_dataset(name)
        values = []
        for split_name, text_key in splits:
            texts.extend(str(value) for value in dataset[split_name][text_key])
            values.extend(int(value) for value in dataset[split_name][label_key])
        labels["labels"] = np.asarray(values, dtype=np.int64)
    elif dataset_id == "goemotions":
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
        rows = []
        for split_name in ("train", "validation", "test"):
            split = dataset[split_name]
            texts.extend(str(value) for value in split["text"])
            for label_ids in split["labels"]:
                row = np.zeros(28, dtype=np.int8)
                if label_ids:
                    row[list(label_ids)] = 1
                rows.append(row)
        labels["labels_28"] = np.vstack(rows)
    elif dataset_id == "scienceqa_mm":
        dataset = load_dataset("derek-thomas/ScienceQA")
        subject = {"natural science": 0, "social science": 1, "language science": 2}
        values = []
        for split_name in ("train", "validation", "test"):
            for row in dataset[split_name]:
                if row["image"] is None:
                    continue
                texts.append(f"{row['question']} {row['hint']}".strip())
                values.append(subject.get(str(row["subject"]), 0))
        labels["labels"] = np.asarray(values, dtype=np.int64)
    else:
        raise ValueError(f"No reviewer text loader for {dataset_id}; provide texts.jsonl")
    return _validate_review_texts(bundle, texts, labels)


def load_dataset_bundle(dataset_id: str, data_root: Path) -> dict[str, Any]:
    """Load 256d int8 embeddings, prompts, metadata, and optional img_subq."""
    ddir = data_root / dataset_id
    meta = json.loads((ddir / "metadata.json").read_text("utf-8"))
    bundle = _load_emb_npz(ddir / "embeddings_256d_int8.npz")
    sidecar_texts = _read_text_sidecar(ddir)
    if sidecar_texts is not None:
        bundle["texts"] = _validate_review_texts(bundle, sidecar_texts, {})
    elif bundle.get("texts") is not None:
        bundle["texts"] = _validate_review_texts(bundle, bundle["texts"], {})
    with np.load(ddir / "prompt_embs_256d_int8.npz", allow_pickle=False) as p:
        bundle["prompts"] = build_prompt_lookup(p["keys"], p["embs_f32"])
    img_p = ddir / "image_subq_embs_256d_int8.npz"
    if img_p.exists():
        with np.load(img_p, allow_pickle=False) as iz:
            bundle["img_subq"] = {k: iz[k] for k in iz.files}
    bundle["meta"] = meta
    bundle["dataset_id"] = dataset_id
    return bundle


def goemotions_targets(labels_28: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_neg7, y_anger) binary targets from 28-col label matrix."""
    neg7 = (labels_28[:, GOEMOTIONS_NEG7_INDICES].max(axis=1) > 0).astype(
        np.int64,
    )
    anger = (labels_28[:, GOEMOTIONS_ANGER_IDX] > 0).astype(np.int64)
    return neg7, anger


def banking77_top10_binary(
    labels: np.ndarray, splits: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Build binary target for top-10 train intents (zero test leakage)."""
    tr_y = labels[splits == 0]
    uniq, cnts = np.unique(tr_y, return_counts=True)
    top10 = [int(uniq[i]) for i in np.argsort(-cnts)[:10]]
    y_bin = np.isin(labels, top10).astype(np.int64)
    return y_bin, top10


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


def build_policy_schemas(
    dataset_id: str, prompts: dict[str, np.ndarray],
) -> tuple[CompiledSchema, CompiledSchema, CompiledSchema, list[str]]:
    """Compile mono, base-subq, and full APO schemas for a dataset."""
    pol = get_policy(dataset_id)
    mp = pol["monolithic_zs"]
    ms = compile_specs_to_schema(
        [contrast_spec("mono_zs", prompts[mp[0]], prompts[mp[1]])], dim=256,
    )
    bd = pol["base_subquestions"]
    bs = [_entry_to_spec(k, v, prompts) for k, v in bd.items()]
    ap = bs + [
        _entry_to_spec(k, v, prompts) for k, v in pol["apo_candidates"].items()
    ]
    return (
        ms, compile_specs_to_schema(bs, 256), compile_specs_to_schema(ap, 256),
        list(bd.keys()),
    )


def build_prompt_score_matrix(
    dataset_id: str,
    emb: np.ndarray,
    prompts: dict[str, np.ndarray],
    extra_cols: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str], CompiledSchema, CompiledSchema]:
    """Evaluate cached policy prompts on [N, 256] embeddings -> [N, F]."""
    _, base_s, apo_s, _ = build_policy_schemas(dataset_id, prompts)
    sd = eval_schema_scores(apo_s, emb)
    names = list(sd.keys())
    cols = [sd[k] for k in names]
    if extra_cols:
        for k, v in extra_cols.items():
            names.append(k)
            cols.append(np.asarray(v, dtype=np.float32))
    mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    return mat, names, base_s, apo_s


def combine_base_subq_scores(
    sd: dict[str, np.ndarray], base_keys: Sequence[str],
) -> np.ndarray:
    """Combine base sub-questions (veto_* subtracted) into [0, 1] score."""
    pos_k = [k for k in base_keys if not k.startswith("veto_")]
    neg_k = [k for k in base_keys if k.startswith("veto_")]
    pos_m = np.mean(np.column_stack([sd[k] for k in pos_k]), axis=1)
    if not neg_k:
        return pos_m.astype(np.float32)
    neg_m = np.mean(np.column_stack([sd[k] for k in neg_k]), axis=1)
    return (0.5 + 0.5 * (pos_m - neg_m)).astype(np.float32)


def tune_val_thresholds_clean(
    scores_val: np.ndarray, y_val: np.ndarray, target_p: float = 0.85,
) -> dict[str, Any]:
    """Tune max-F1 & P>=target_p thresholds on val (hp_85=None if unmet)."""
    sc = np.asarray(scores_val, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_val, dtype=np.int64).reshape(-1)
    cands = np.unique(np.quantile(sc, np.linspace(0.01, 0.99, 199)))
    prec, _, f1 = _grid_prf1(yv, sc[None, :] >= cands[:, None])
    hp_mask = prec >= target_p
    hit = bool(np.any(hp_mask))
    hp_th = (
        float(cands[int(np.argmax(np.where(hp_mask, f1, -1.0)))])
        if hit else None
    )
    return {
        "max_f1": float(cands[int(np.argmax(f1))]),
        "hp_85": hp_th,
        "val_hit_hp": hit,
    }


def clean_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    hp_pred: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Binary metrics with None for hp_f1 when N/A (hard tree or unmet)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    acc, f1, prec, rec = _prf1(yt, yp)
    hp_v = (
        round(_prf1(yt, np.asarray(hp_pred, np.int64))[1], 4)
        if hp_pred is not None else None
    )
    pr_a, roc_a = _auc_pair(yt, y_score)
    return {
        "acc": round(acc, 4), "f1": round(f1, 4),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "pr_auc": round(pr_a, 4), "roc_auc": round(roc_a, 4), "hp_f1": hp_v,
    }


def multiclass_metrics(
    y_true: np.ndarray, y_pred: np.ndarray,
) -> dict[str, float | None]:
    """Compute Acc & Macro-F1 for multiclass tasks (hp_f1=None)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    acc = float(accuracy_score(yt, yp))
    mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    return {"acc": round(acc, 4), "f1": round(mf1, 4), "hp_f1": None}


def _check_one_cel_parity(
    clf: DecisionTreeClassifier, cel: Any, op_p: dict[str, float],
    X: np.ndarray, sd: dict[str, np.ndarray],
    sd_cp: dict[str, np.ndarray], n_cp: int,
) -> np.ndarray:
    y_sk = clf.predict(X).astype(np.int64)
    y_np = cel.eval_numpy_compiled(sd, op_p)
    y_c = cel.eval_c(sd, op_p)
    mat = cel.pack_score_matrix(sd) if cel.feature_names else X[:, :1]
    y_cm = cel.eval_c_matrix(mat, op_p)
    y_cp, _ = cel.eval_celpy(sd_cp, op_p)
    ok = (
        np.array_equal(y_sk, y_np) and np.array_equal(y_sk, y_c)
        and np.array_equal(y_sk, y_cm) and np.array_equal(y_sk[:n_cp], y_cp)
    )
    if not ok:
        raise AssertionError("Tree -> CEL -> C99 parity mismatch!")
    return y_c


def verify_binary_tree_cel_parity(
    clf: DecisionTreeClassifier,
    X: np.ndarray,
    feature_names: Sequence[str],
    cache_dir: str | Path | None = None,
    celpy_limit: int = 200,
) -> tuple[Any, dict[str, float], np.ndarray]:
    """Compile tree -> CEL -> C99 and assert 0-diff across all backends."""
    cel, op_p = compile_sklearn_tree_cel(clf, feature_names, cache_dir)
    sd = scores_matrix_to_dict(X, feature_names)
    n_cp = min(len(X), celpy_limit)
    sd_cp = scores_matrix_to_dict(np.ascontiguousarray(X[:n_cp]), feature_names)
    y_c = _check_one_cel_parity(clf, cel, op_p, X, sd, sd_cp, n_cp)
    return cel, op_p, y_c


def compile_ovr_trees_cel(
    X_train: np.ndarray, y_train: np.ndarray, feature_names: Sequence[str],
    n_classes: int, max_depth: int, min_samples_leaf: int = 20,
    cache_dir: str | Path | None = None,
) -> list[tuple[DecisionTreeClassifier, Any, dict[str, float]]]:
    """Fit n_classes OvR binary trees and compile each to C99 CEL."""
    out: list[tuple[DecisionTreeClassifier, Any, dict[str, float]]] = []
    for c in range(n_classes):
        yc = (y_train == c).astype(np.int64)
        clf = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            random_state=42,
        ).fit(X_train, yc)
        cel, op_p = compile_sklearn_tree_cel(clf, feature_names, cache_dir)
        out.append((clf, cel, op_p))
    return out


def predict_ovr_trees_cel(
    ovr_list: Sequence[tuple[DecisionTreeClassifier, Any, dict[str, float]]],
    X: np.ndarray,
    feature_names: Sequence[str],
    celpy_limit: int = 200,
) -> np.ndarray:
    """Predict multiclass argmax via OvR C99 CEL with 0-diff verification."""
    sd = scores_matrix_to_dict(X, feature_names)
    n_cp = min(len(X), celpy_limit)
    sd_cp = scores_matrix_to_dict(np.ascontiguousarray(X[:n_cp]), feature_names)
    cols_c = [
        _check_one_cel_parity(clf, cel, op_p, X, sd, sd_cp, n_cp)
        for clf, cel, op_p in ovr_list
    ]
    return np.argmax(np.column_stack(cols_c), axis=1).astype(np.int64)


def train_centroid_prototypes(
    X_train: np.ndarray, y_train: np.ndarray, n_classes: int,
) -> np.ndarray:
    """Compute L2-normalized class centroids from train split ONLY."""
    protos = []
    for c in range(n_classes):
        m = y_train == c
        vec = np.mean(X_train[m], axis=0) if np.any(m) else X_train[0]
        protos.append(vec)
    return normalize_l2(np.vstack(protos).astype(np.float32))


def bench_ms(fn: Any, reps: int) -> float:
    """Measure best-of-reps execution time in milliseconds."""
    gc.collect()
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


def sp_ent(ms: float, n: int, m_scale: bool = False) -> dict[str, float]:
    """Build speed entry with ms and docs/s (or M docs/s)."""
    rate = n / max(ms / 1000.0, 1e-9)
    if m_scale:
        return {"ms": round(ms, 3), "m_docs_s": round(rate / 1e6, 2)}
    return {"ms": round(ms, 3), "docs_s": round(rate, 0)}


def _celpy_ent(ms_per_doc: float, n_s: int = 200) -> dict[str, float]:
    return {
        "ms": round(ms_per_doc * n_s, 2),
        "docs_s": round(1000.0 / max(ms_per_doc, 1e-9), 1),
    }


def pack_sd(
    cel: Any, X: np.ndarray, names: Sequence[str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pack feature matrix into score dict and contiguous SoA matrix."""
    sd = scores_matrix_to_dict(X, names)
    mat = cel.pack_score_matrix(sd) if cel.feature_names else X[:, :1]
    return sd, mat


def _sp_bundle(
    ms_cp: float, times: tuple[float, float, float, float],
    n: int, n_te: int, n_s: int = 200,
) -> dict[str, Any]:
    t_np, t_cc, t_cm, t_ct = times
    return {
        "stage2b_celpy_200": _celpy_ent(ms_cp, n_s),
        "stage2b_numpy_all": sp_ent(t_np, n, True),
        "stage2b_c_cols_all": sp_ent(t_cc, n, True),
        "stage2b_c_mat_all": sp_ent(t_cm, n, True),
        "stage2b_c_mat_test": sp_ent(t_ct, n_te, True),
    }


def bench_cel_speed(
    cel: Any, op_p: dict[str, float], X: np.ndarray,
    names: Sequence[str], te: np.ndarray,
) -> dict[str, Any]:
    """Benchmark binary CEL backends (celpy, NumPy, C99 cols/mat)."""
    sd_a, m_a = pack_sd(cel, X, names)
    _, m_t = pack_sd(cel, np.ascontiguousarray(X[te]), names)
    n_s = min(len(X), 200)
    sd_2 = scores_matrix_to_dict(np.ascontiguousarray(X[:n_s]), names)
    out = np.empty(len(X), dtype=np.int64)
    _, ms_d = cel.eval_celpy(sd_2, op_p)
    times = (
        bench_ms(lambda: cel.eval_numpy_compiled(sd_a, op_p), 15),
        bench_ms(lambda: cel.eval_c(sd_a, op_p, out=out), 30),
        bench_ms(lambda: cel.eval_c_matrix(m_a, op_p, out=out), 30),
        bench_ms(lambda: cel.eval_c_matrix(m_t, op_p), 30),
    )
    return _sp_bundle(ms_d, times, len(X), int(np.sum(te)), n_s)


def bench_ovr_cel_speed(
    ovr: Sequence[Any], X: np.ndarray, names: Sequence[str], te: np.ndarray,
) -> dict[str, Any]:
    """Benchmark OvR multiclass CEL backends with per-tree packed matrices."""
    sd_a, n_s = scores_matrix_to_dict(X, names), min(len(X), 200)
    sd_2 = scores_matrix_to_dict(np.ascontiguousarray(X[:n_s]), names)
    X_te = np.ascontiguousarray(X[te])
    ms_cp = sum(c.eval_celpy(sd_2, p)[1] for _, c, p in ovr)
    ma_l = [(pack_sd(c, X, names)[1], c, p) for _, c, p in ovr]
    mt_l = [(pack_sd(c, X_te, names)[1], c, p) for _, c, p in ovr]
    t_np = bench_ms(
        lambda: [c.eval_numpy_compiled(sd_a, p) for _, c, p in ovr], 10,
    )
    times = (
        t_np,
        bench_ms(lambda: [c.eval_c(sd_a, p) for _, c, p in ovr], 20),
        bench_ms(lambda: [c.eval_c_matrix(m, p) for m, c, p in ma_l], 20),
        bench_ms(lambda: [c.eval_c_matrix(m, p) for m, c, p in mt_l], 20),
    )
    return _sp_bundle(ms_cp, times, len(X), int(np.sum(te)), n_s)


def bench_stage2a(
    base_s: Any, apo_s: Any, emb: np.ndarray, meta: dict[str, Any],
) -> dict[str, Any]:
    """Benchmark Stage-2a schema dot-product speeds and record Stage-1 T4."""
    f_b = lambda: base_s.evaluate_embeddings(X_cls=emb, return_str_labels=False)
    f_a = lambda: apo_s.evaluate_embeddings(X_cls=emb, return_str_labels=False)
    ms_b, ms_a = bench_ms(f_b, 10), bench_ms(f_a, 10)
    t4_s = float(meta["total_sec"])
    return {
        "stage1_t4": {
            "total_sec": round(t4_s, 1),
            "items_per_sec": round(len(emb) / max(t4_s, 1e-9), 1),
        },
        "stage2a_base_all": sp_ent(ms_b, len(emb)),
        "stage2a_apo_all": sp_ent(ms_a, len(emb)),
    }


def fmt_val(v: float | None) -> str:
    """Format metric float or N/A."""
    return f"{v:.4f}" if v is not None else "   N/A"


def print_speed(sp: dict[str, Any]) -> None:
    """Print <=80-char Stage-1 / Stage-2a / Stage-2b speed summary."""
    print("-" * 78)
    s1, b, a = sp["stage1_t4"], sp["stage2a_base_all"], sp["stage2a_apo_all"]
    print(
        f"Stage-1 T4: {s1['total_sec']:.1f}s ({s1['items_per_sec']:.1f}/s) | "
        f"S2a Base: {b['docs_s']:,.0f}/s | APO: {a['docs_s']:,.0f}/s"
    )
    if "stage2b_c_mat_all" in sp:
        cp, np_s = sp["stage2b_celpy_200"], sp["stage2b_numpy_all"]
        cm = sp["stage2b_c_mat_all"]
        print(
            f"Stage-2b celpy: {cp['docs_s']:.1f}/s | "
            f"NumPy: {np_s['m_docs_s']:.2f}M/s | "
            f"C99Mat: {cm['m_docs_s']:.2f}M/s"
        )


def print_task_table(res: dict[str, Any]) -> None:
    """Print <=80-char ASCII summary table with Train/Val/Test & Gap."""
    sp = res["splits"]
    t, tr_n, va_n, te_n = res["task"], sp["train"], sp["val"], sp["test"]
    hdr = f"{t} (Tr={tr_n:,} | Va={va_n:,} | Te={te_n:,})"
    print("\n" + "=" * 78 + "\n" + hdr + "\n" + "-" * 78)
    print(
        f"{'Stage':<20} {'TrF1':>6} {'VaF1':>6} {'TeF1':>6} "
        f"{'TeAcc':>6} {'Prec':>6} {'Rec':>6} {'HP-F1':>6} {'Gap':>6}"
    )
    for k, v in res["stages"].items():
        tr, va, te = v["train"], v["val"], v["test"]
        pr, rc = fmt_val(te.get("precision")), fmt_val(te.get("recall"))
        hp, gap = fmt_val(te.get("hp_f1")), tr["f1"] - te["f1"]
        print(
            f"{k:<20} {tr['f1']:.4f} {va['f1']:.4f} {te['f1']:.4f} "
            f"{te['acc']:.4f} {pr:>6} {rc:>6} {hp:>6} {gap:>+6.3f}"
        )
    print_speed(res["speed"])
