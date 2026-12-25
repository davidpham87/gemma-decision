"""Empirical projection baselines, metadata loader, and artifact scanner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATHS: dict[str, str] = {
    "jigsaw": "data/full_256d_int8/jigsaw/metadata.json",
    "goemotions": "data/full_256d_int8/goemotions/metadata.json",
    "sst2": "data/full_256d_int8/sst2/metadata.json",
    "ag_news": "data/full_256d_int8/ag_news/metadata.json",
    "banking77": "data/full_256d_int8/banking77/metadata.json",
    "scienceqa_mm": "data/full_256d_int8/scienceqa_mm/metadata.json",
    "mmsd2": "data/mmsd2_full_256d_int8/metadata.json",
}

ARTIFACT_TOKENS: dict[str, list[str]] = {
    "jigsaw": ["jigsaw"],
    "goemotions": ["goemotions"],
    "sst2": ["sst2"],
    "ag_news": ["agnews", "ag_news"],
    "banking77": ["banking77"],
    "scienceqa_mm": ["scienceqa"],
    "mmsd2": ["mmsd2"],
    "the_cauldron": ["prompt_opt_cel", "multimodal_fitted_cached",
                     "multimodal_apo_sqlite", "images_help_text"],
    "food101": ["multimodal_real_mrl", "multimodal_fitted_cached"],
    "flickr8k": ["multimodal_real_mrl"],
    "squad_v2": ["240q", "download_dataset", "build_80q"],
    "synthetic_age": ["benchmark_age_", "gate_modalities",
                      "choice_vs_binary"],
    "synthetic_tickets": ["apo_asset_cache", "fitted_heads_example",
                          "multimodal_example"],
}

SHARED_RESULT_FILES: dict[str, list[str]] = {
    "jigsaw": ["results/benchmark_all6_full_apo.json",
               "results/benchmark_apo_v2_10rounds.json",
               "results/benchmark_wave4_atomic_fact_tree.json"],
    "goemotions": ["results/benchmark_all6_full_apo.json",
                   "results/benchmark_apo_v2_10rounds.json",
                   "results/benchmark_apo_v2_all5_10rounds.json",
                   "results/benchmark_wave4_atomic_fact_tree.json"],
    "sst2": ["results/benchmark_all6_full_apo.json",
             "results/benchmark_apo_v2_all5_10rounds.json",
             "results/benchmark_wave4_atomic_fact_tree.json"],
    "ag_news": ["results/benchmark_all6_full_apo.json",
                "results/benchmark_apo_v2_all5_10rounds.json",
                "results/benchmark_wave4_atomic_fact_tree.json"],
    "banking77": ["results/benchmark_all6_full_apo.json",
                  "results/benchmark_apo_v2_all5_10rounds.json",
                  "results/benchmark_wave4_atomic_fact_tree.json"],
    "scienceqa_mm": ["results/benchmark_all6_full_apo.json",
                     "results/benchmark_apo_v2_all5_10rounds.json",
                     "results/benchmark_wave4_atomic_fact_tree.json"],
    "mmsd2": ["results/benchmark_apo_v2_all5_10rounds.json",
              "results/benchmark_wave4_atomic_fact_tree.json",
              "results/benchmark_apo_plus_fitted_heads.json",
              "results/benchmark_loss_guided_apo.json"],
}

UNWRAPPED_MODALITIES = {
    "audio-only",
    "audio+text",
    "video+audio",
    "video+audio+text",
    "omni-modal",
}


def load_json(rel_path: str) -> dict[str, Any]:
    with (REPO_ROOT / rel_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_metadata() -> dict[str, dict[str, Any]]:
    return {
        ds_id: load_json(rel)
        for ds_id, rel in METADATA_PATHS.items()
        if (REPO_ROOT / rel).exists()
    }


def _extract_vt_scaling(vt_json: dict[str, Any]) -> list[dict[str, Any]]:
    runs = vt_json["runtime"]["raw_metadata"]["runs"]
    base_ips = float(runs["70"]["img_per_sec"])
    rows: list[dict[str, Any]] = []
    for vt in (70, 140, 280, 560, 1120):
        rec = runs[str(vt)]
        ips = float(rec["img_per_sec"])
        rows.append({
            "vt": vt,
            "t4_img_ips": round(ips, 4),
            "mult": round(base_ips / ips, 4),
            "measured_sec": round(float(rec["elapsed_sec"]), 3),
            "measured_n_images": int(rec["n_images"]),
        })
    return rows


def _cpu_baseline() -> dict[str, Any]:
    same = load_json("results/benchmark_same_schema_models.json")
    m440 = same["models"]["440M_text_vision"]
    return {
        "short_text_ips": round(1000.0 / m440["eval_schema_text_ms"]["50t"], 4),
        "medium_text_ips": round(1000.0 / m440["ue_text_200t_ms"], 4),
        "long_text_ips": round(1000.0 / m440["eval_schema_text_ms"]["800t"], 4),
        "img_vt70_ips": round(1000.0 / m440["img_embed_warm_ms"], 4),
        "source": "results/benchmark_same_schema_models.json (440M/270M x86_64)",
    }


def _t4_baseline(meta_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ag, jg = meta_map["ag_news"], meta_map["jigsaw"]
    sq, mm = meta_map["scienceqa_mm"], meta_map["mmsd2"]
    return {
        "short_text_ips": 445.0,
        "medium_text_ips": round(ag["n_rows"] / ag["text_sec"], 2),
        "long_text_ips": round(jg["n_rows"] / jg["text_sec"], 2),
        "img_vt70_ips": round(mm["n_rows"] / mm["image_sec"], 2),
        "img_diagram_vt70_ips": round(sq["n_rows"] / sq["image_sec"], 2),
        "source": "data/**/metadata.json (Tesla T4, vt=70)",
    }


def build_baselines(meta_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vt_json = load_json("results/mmsd2_vt_2k_distances.json")
    return {
        "cpu": _cpu_baseline(),
        "t4": _t4_baseline(meta_map),
        "a100": {
            "speedup_low": 5.0,
            "speedup_high": 8.0,
            "source": "results/mmsd2_vt_2k_distances.json (5x-8x T4 mult)",
        },
        "vt_scaling": _extract_vt_scaling(vt_json),
    }


UPSTREAM_SOURCE_SPECS: dict[str, dict[str, Any]] = {
    "jigsaw": {
        "source_dataset": "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        "filter": None,
    },
    "goemotions": {
        "source_dataset": "google-research-datasets/go_emotions",
        "filter": None,
    },
    "sst2": {"source_dataset": "stanfordnlp/sst2", "filter": None},
    "ag_news": {"source_dataset": "fancyzhx/ag_news", "filter": None},
    "banking77": {"source_dataset": "mteb/banking77", "filter": None},
    "scienceqa_mm": {
        "source_dataset": "derek-thomas/ScienceQA",
        "filter": "image is not None",
    },
    "mmsd2": {"source_dataset": "coderchen01/MMSD2.0", "filter": None},
}


def _classify_artifact(rel_path: str) -> str:
    if rel_path.endswith("row_keys.npz"):
        return "row-keys"
    if rel_path.endswith("metadata.json"):
        return "metadata"
    if rel_path.startswith("policies/"):
        return "policy"
    if rel_path.startswith("webapp/public/data/"):
        return "webapp-data"
    if rel_path.startswith("scripts/"):
        return "script"
    return "result"


def _add_metadata_artifacts(ds_id: str, found: set[str]) -> None:
    if ds_id not in METADATA_PATHS:
        return
    meta_rel = METADATA_PATHS[ds_id]
    found.add(meta_rel)
    rk_rel = (Path(meta_rel).parent / "row_keys.npz").as_posix()
    if (REPO_ROOT / rk_rel).exists():
        found.add(rk_rel)


def scan_linked_artifacts(ds_id: str) -> list[dict[str, str]]:
    tokens = ARTIFACT_TOKENS.get(ds_id, [])
    found: set[str] = set(SHARED_RESULT_FILES.get(ds_id, []))
    _add_metadata_artifacts(ds_id, found)
    for folder in ("results", "policies", "webapp/public/data", "scripts"):
        root = REPO_ROOT / folder
        if not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and any(tok in p.name for tok in tokens):
                found.add(p.relative_to(REPO_ROOT).as_posix())
    sub = REPO_ROOT / "results" / "multidataset_1k" / ds_id / "final_report.json"
    if sub.exists():
        found.add(sub.relative_to(REPO_ROOT).as_posix())
    return [
        {"kind": _classify_artifact(rel), "path": rel}
        for rel in sorted(found)
        if (REPO_ROOT / rel).exists()
    ]


def _inspect_row_keys(ds_id: str, base_dir: str) -> dict[str, Any] | None:
    rel = f"{base_dir}/row_keys.npz"
    full = REPO_ROOT / rel
    if not full.exists():
        return None
    import numpy as np

    with np.load(full, allow_pickle=False) as z:
        n_rows = int(len(z["native_ids"]))
        cfg = str(z["configs"][0]) if n_rows else "default"
        splits = list(dict.fromkeys(str(v) for v in z["splits"].tolist()))
        skeys = sorted(set(str(v) for v in z["source_keys"].tolist()))
        hashed = bool(n_rows > 0 and np.all(z["content_hashes"] != ""))
    spec = UPSTREAM_SOURCE_SPECS.get(ds_id, {})
    return {
        "path": rel, "bytes": int(full.stat().st_size), "n_rows": n_rows,
        "source_dataset": spec.get("source_dataset", ds_id),
        "source_config": cfg, "splits": splits, "source_keys": skeys,
        "content_hashed": hashed, "filter": spec.get("filter"),
    }


DRIVE_VT140_MANIFEST = REPO_ROOT / "data" / "catalog" / "drive_vt140_manifest.json"


def load_drive_vt140_manifest() -> dict[str, dict[str, Any]]:
    if not DRIVE_VT140_MANIFEST.exists():
        return {}
    data = json.loads(DRIVE_VT140_MANIFEST.read_text(encoding="utf-8"))
    return dict(data.get("datasets", {}))


def _drive_vt140_row_keys(ds_id: str, raw: dict[str, Any], drv: dict[str, Any]) -> dict[str, Any]:
    srcs = raw.get("sources") or []
    src_ds = srcs[0]["label"] if srcs else ds_id
    filt = None if str(drv.get("status", "completed")) == "completed" else f"partial ({drv['n_chunks']} chunks)"
    if (rk := drv.get("row_keys")):
        return {
            "path": f"gdrive://gemma-decision-npz/vt140_256d_int8/{ds_id}/row_keys.npz",
            "bytes": int(rk["bytes"]), "n_rows": int(rk["n_rows"]),
            "source_dataset": src_ds, "source_config": str(rk["source_config"]),
            "splits": list(rk["splits"]), "source_keys": list(rk["source_keys"]),
            "content_hashed": bool(rk["content_hashed"]), "filter": filt,
            "drive_file_id": rk["file_id"], "source_mode": rk["source_mode"],
        }
    return {
        "path": "inline:row_indices+splits", "bytes": 0, "n_rows": int(drv["rows_done"]),
        "source_dataset": src_ds, "source_config": "mmsd-v2" if ds_id == "mmsd2" else "default",
        "splits": ["stream-ordered"], "source_keys": ["inline_row_indices"],
        "content_hashed": False, "filter": filt,
    }


def _drive_vt140_location(
    ds_id: str, drv: dict[str, Any],
) -> tuple[str, int, str | None, str]:
    mg, nc = drv.get("merged_file"), int(drv["n_chunks"])
    lk = "row_keys.npz sidecar" if drv.get("row_keys") else "inline row_indices+splits"
    if mg:
        path = f"gdrive://gemma-decision-npz/vt140_256d_int8/{ds_id}/embeddings_vt140_256d_int8.npz"
        return path, int(mg["bytes"]), mg["id"], f"Drive vt=140 merged NPZ ({nc} chunks, {lk})"
    rng = f"{drv.get('first_chunk', 'chunk_00000.npz')}..{drv.get('last_chunk', 'chunk_N.npz')}"
    path = f"gdrive://gemma-decision-npz/vt140_256d_int8/{ds_id}/chunks/{rng}"
    return path, int(drv["chunks_bytes"]), None, f"Drive vt=140 chunked NPZs ({nc} chunks, {lk})"


def _drive_vt140_emb_row(
    ds_id: str, raw: dict[str, Any], drv: dict[str, Any],
) -> dict[str, Any]:
    path, bsize, fid, note = _drive_vt140_location(ds_id, drv)
    st = "completed" if drv.get("status") == "completed" else "in-progress"
    return {
        "path": path, "kind": "doc_embeddings_vt140", "dim": 256,
        "quant": "int8_vt140", "bytes": bsize, "gpu": ",".join(drv.get("gpus") or ["T4"]),
        "measured_sec": drv.get("elapsed_sec"), "measured_ips": drv.get("ips"),
        "notes": note, "storage": "gdrive", "status": st,
        "n_chunks": int(drv["n_chunks"]), "drive_folder_id": drv.get("drive_folder_id"),
        "drive_file_id": fid, "row_keys": _drive_vt140_row_keys(ds_id, raw, drv),
    }


def _emb_row(
    ds_id: str, base_dir: str, fname: str, bsize: int, meta: dict[str, Any],
) -> dict[str, Any]:
    total_sec, n_rows = float(meta.get("total_sec", 0.0)), int(meta.get("n_rows", 0))
    kind = "image_subq_embeddings" if fname.startswith("image_subq_") else (
        "doc_embeddings" if fname.startswith("embeddings_") else "prompt_embeddings"
    )
    is_doc = kind == "doc_embeddings"
    row: dict[str, Any] = {
        "path": f"{base_dir}/{fname}", "kind": kind, "storage": "local",
        "status": "completed", "dim": int(meta.get("mrl_dim", 256)),
        "quant": meta.get("quant", "int8"), "bytes": int(bsize),
        "gpu": meta.get("gpu_name", "Tesla T4"),
        "measured_sec": round(total_sec, 3) if is_doc else None,
        "measured_ips": round(n_rows / total_sec, 2) if (is_doc and total_sec > 0) else None,
        "notes": meta.get("mm_fusion", "256d MRL symmetric int8 cache"),
    }
    if is_doc and (rk := _inspect_row_keys(ds_id, base_dir)) is not None:
        row["row_keys"] = rk
    return row


def build_embeddings_list(
    ds_id: str, meta: dict[str, Any] | None,
    raw: dict[str, Any] | None = None,
    drive_map: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if meta is not None and ds_id in METADATA_PATHS:
        base_dir = str(Path(METADATA_PATHS[ds_id]).parent.as_posix())
        fbytes = meta.get("file_bytes", {})
        rows.extend(_emb_row(ds_id, base_dir, f, int(b), meta) for f, b in sorted(fbytes.items()))
    if drive_map and ds_id in drive_map and raw is not None:
        rows.append(_drive_vt140_emb_row(ds_id, raw, drive_map[ds_id]))
    return rows


def _tier_rate(hw: dict[str, Any], tier: str) -> float:
    return {
        "short": float(hw["short_text_ips"]),
        "medium": float(hw["medium_text_ips"]),
        "long": float(hw["long_text_ips"]),
        "none": 0.0,
    }.get(tier, 0.0)


def _t4_secs(
    n_rows: int,
    tier: str,
    n_imgs: float,
    is_diagram: bool,
    t4: dict[str, Any],
    meta: dict[str, Any] | None,
) -> tuple[float, str]:
    if meta and meta.get("total_sec") and n_rows == int(meta.get("n_rows", -1)):
        return float(meta["total_sec"]), "measured"
    if meta and meta.get("n_rows"):
        mn = float(meta["n_rows"])
        t_r = (float(meta.get("text_sec", 0.0)) / mn) if tier != "none" else 0.0
        i_r = (float(meta.get("image_sec", 0.0)) / mn) if n_imgs > 0 else 0.0
        return n_rows * (t_r + i_r), "projected"
    t_ips = _tier_rate(t4, tier)
    i_ips = float(t4["img_diagram_vt70_ips"] if is_diagram else t4["img_vt70_ips"])
    t_part = n_rows / t_ips if t_ips > 0 else 0.0
    i_part = (n_rows * n_imgs) / i_ips if n_imgs > 0 else 0.0
    return t_part + i_part, "projected"


def _compute_row_secs(
    n_rows: int,
    text_tier: str,
    n_imgs: float,
    is_diagram: bool,
    baselines: dict[str, Any],
    meta: dict[str, Any] | None,
) -> tuple[float, float, str]:
    cpu = baselines["cpu"]
    c_ips = _tier_rate(cpu, text_tier)
    c_txt = n_rows / c_ips if c_ips > 0 else 0.0
    c_img = (n_rows * n_imgs) / float(cpu["img_vt70_ips"]) if n_imgs > 0 else 0.0
    t_sec, basis = _t4_secs(n_rows, text_tier, n_imgs, is_diagram, baselines["t4"], meta)
    return c_txt + c_img, t_sec, basis


def _make_proj_entry(
    n_rows: int | None, c_sec: float | None, t_sec: float | None,
    basis: str, notes: str, baselines: dict[str, Any],
) -> dict[str, Any]:
    if n_rows is None or c_sec is None or t_sec is None:
        return {
            "n_rows": n_rows, "cpu_sec": None, "t4_sec": None,
            "a100_5x_sec": None, "a100_8x_sec": None,
            "basis": "projected", "notes": notes,
        }
    low, high = float(baselines["a100"]["speedup_low"]), float(baselines["a100"]["speedup_high"])
    return {
        "n_rows": n_rows, "cpu_sec": round(c_sec, 1), "t4_sec": round(t_sec, 1),
        "a100_5x_sec": round(t_sec / low, 1), "a100_8x_sec": round(t_sec / high, 1),
        "basis": basis, "notes": notes,
    }


def _full_proj(
    n_rows: int | None,
    tier: str,
    n_imgs: float,
    is_diag: bool,
    baselines: dict[str, Any],
    meta: dict[str, Any] | None,
) -> dict[str, Any]:
    if n_rows is None:
        return _make_proj_entry(None, None, None, "projected",
                                "Total row count not fixed in HF /info", baselines)
    cf, tf, bf = _compute_row_secs(n_rows, tier, n_imgs, is_diag, baselines, meta)
    note = "T4 measured via metadata.json" if bf == "measured" else "Projected from T4/CPU empirical baselines"
    return _make_proj_entry(n_rows, cf, tf, bf, note, baselines)


def compute_projections(
    ds: dict[str, Any],
    baselines: dict[str, Any],
    meta: dict[str, Any] | None,
) -> dict[str, Any]:
    n_rows = ds["n_rows"]
    if ds["modality"] in UNWRAPPED_MODALITIES:
        msg = "Requires audio/video wrapper extension before measuring"
        return {
            "full": _make_proj_entry(n_rows, None, None, "projected", msg, baselines),
            "sample_10k": _make_proj_entry(10000, None, None, "projected", msg, baselines),
        }
    tier, n_imgs = ds["text_length_tier"], float(ds["n_images_per_row"])
    is_diag = bool(ds.get("_diagram_images", False))
    full = _full_proj(n_rows, tier, n_imgs, is_diag, baselines, meta)
    sample_n = min(n_rows, 10000) if n_rows is not None else 10000
    cs, ts, bs = _compute_row_secs(sample_n, tier, n_imgs, is_diag, baselines, meta)
    src = "metadata.json" if meta else "baselines"
    note_s = f"Rate-projected {sample_n:,}-row sample from {src}"
    return {"full": full, "sample_10k": _make_proj_entry(sample_n, cs, ts, bs, note_s, baselines)}
