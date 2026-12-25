"""Build canonical EDN dataset catalog, JSON mirror, and real examples JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _catalog_edn import Kw, dumps_edn  # noqa: E402
from _catalog_examples import collect_examples  # noqa: E402
from _catalog_projections import (  # noqa: E402
    build_baselines,
    build_embeddings_list,
    compute_projections,
    load_all_metadata,
    load_drive_vt140_manifest,
    scan_linked_artifacts,
)
from _catalog_seed_other import OTHER_DATASETS  # noqa: E402
from _catalog_seed_ready import READY_IMAGE_TEXT_DATASETS  # noqa: E402
from _catalog_seed_trained import TRAINED_DATASETS, cmt  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
OUT_EDN = REPO_ROOT / "data" / "catalog" / "datasets.edn"
OUT_JSON = REPO_ROOT / "webapp" / "public" / "data" / "datasets_catalog.json"
OUT_EX = REPO_ROOT / "webapp" / "public" / "data" / "dataset_examples.json"
UPDATED_AT = "2026-12-25"


def _build_entry(
    raw: dict[str, Any], baselines: dict[str, Any],
    meta_map: dict[str, dict[str, Any]], example_count: int,
    drive_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ds_id, meta = raw["id"], meta_map.get(raw["id"])
    copy_keys = (
        "id", "name", "status", "domain", "modality", "task_schema",
        "n_rows", "size_label", "text_length_tier", "n_images_per_row",
        "access", "license",
    )
    return {
        **{k: raw[k] for k in copy_keys},
        "aliases": list(raw["aliases"]), "sources": list(raw["sources"]),
        "caveats": list(raw["caveats"]),
        "embeddings": build_embeddings_list(ds_id, meta, raw, drive_map),
        "linked_artifacts": scan_linked_artifacts(ds_id),
        "projections": compute_projections(raw, baselines, meta),
        "comments": list(raw["comments"]), "example_count": example_count,
    }


def _comment_to_edn(c: dict[str, Any]) -> dict[Any, Any]:
    return {
        Kw("comment/id"): c["id"],
        Kw("comment/author"): c["author"],
        Kw("comment/created-at"): c["created_at"],
        Kw("comment/body"): c["body"],
        Kw("comment/tags"): [Kw(t) for t in c.get("tags", [])],
    }


def _proj_to_edn(p: dict[str, Any]) -> dict[Any, Any]:
    return {
        Kw("n-rows"): p["n_rows"], Kw("cpu-sec"): p["cpu_sec"],
        Kw("t4-sec"): p["t4_sec"], Kw("a100-5x-sec"): p["a100_5x_sec"],
        Kw("a100-8x-sec"): p["a100_8x_sec"], Kw("basis"): Kw(p["basis"]),
        Kw("notes"): p["notes"],
    }


def _row_keys_to_edn(rk: dict[str, Any]) -> dict[Any, Any]:
    out: dict[Any, Any] = {
        Kw("row-keys/path"): rk["path"],
        Kw("row-keys/bytes"): rk["bytes"],
        Kw("row-keys/n-rows"): rk["n_rows"],
        Kw("row-keys/source-dataset"): rk["source_dataset"],
        Kw("row-keys/source-config"): rk["source_config"],
        Kw("row-keys/splits"): rk["splits"],
        Kw("row-keys/source-keys"): rk["source_keys"],
        Kw("row-keys/content-hashed?"): rk["content_hashed"],
    }
    if rk.get("filter") is not None:
        out[Kw("row-keys/filter")] = rk["filter"]
    if rk.get("drive_file_id") is not None:
        out[Kw("row-keys/drive-file-id")] = rk["drive_file_id"]
    if rk.get("source_mode") is not None:
        out[Kw("row-keys/source-mode")] = rk["source_mode"]
    return out


def _add_opt_emb_keys(out: dict[Any, Any], e: dict[str, Any]) -> None:
    for src_k, dst_k, is_kw in (
        ("storage", "emb/storage", True), ("status", "emb/status", True),
        ("n_chunks", "emb/n-chunks", False),
        ("drive_folder_id", "emb/drive-folder-id", False),
        ("drive_file_id", "emb/drive-file-id", False),
    ):
        if src_k in e and e[src_k] is not None:
            out[Kw(dst_k)] = Kw(e[src_k]) if is_kw else e[src_k]


def _emb_to_edn(e: dict[str, Any]) -> dict[Any, Any]:
    out: dict[Any, Any] = {
        Kw("emb/path"): e["path"], Kw("emb/kind"): e["kind"],
        Kw("emb/dim"): e["dim"], Kw("emb/quant"): e["quant"],
        Kw("emb/bytes"): e["bytes"], Kw("emb/gpu"): e["gpu"],
        Kw("emb/measured-sec"): e["measured_sec"],
        Kw("emb/measured-ips"): e["measured_ips"],
        Kw("emb/notes"): e["notes"],
    }
    _add_opt_emb_keys(out, e)
    if "row_keys" in e:
        out[Kw("emb/row-keys")] = _row_keys_to_edn(e["row_keys"])
    return out


def _ds_scalar_edn(d: dict[str, Any]) -> dict[Any, Any]:
    return {
        Kw("dataset/id"): d["id"], Kw("dataset/name"): d["name"],
        Kw("dataset/aliases"): d["aliases"], Kw("dataset/status"): Kw(d["status"]),
        Kw("dataset/domain"): Kw(d["domain"]), Kw("dataset/modality"): Kw(d["modality"]),
        Kw("dataset/task-schema"): d["task_schema"], Kw("dataset/n-rows"): d["n_rows"],
        Kw("dataset/size-label"): d["size_label"],
        Kw("dataset/text-length-tier"): Kw(d["text_length_tier"]),
        Kw("dataset/n-images-per-row"): d["n_images_per_row"],
        Kw("dataset/access"): Kw(d["access"]), Kw("dataset/license"): d["license"],
        Kw("dataset/example-count"): d["example_count"],
    }


def _dataset_to_edn(d: dict[str, Any]) -> dict[Any, Any]:
    return {
        **_ds_scalar_edn(d),
        Kw("dataset/sources"): [
            {Kw("source/kind"): Kw(s["kind"]), Kw("source/label"): s["label"], Kw("source/url"): s["url"]}
            for s in d["sources"]
        ],
        Kw("dataset/caveats"): d["caveats"],
        Kw("dataset/embeddings"): [_emb_to_edn(e) for e in d["embeddings"]],
        Kw("dataset/linked-artifacts"): [
            {Kw("artifact/kind"): a["kind"], Kw("artifact/path"): a["path"]}
            for a in d["linked_artifacts"]
        ],
        Kw("dataset/projections"): {
            Kw("full"): _proj_to_edn(d["projections"]["full"]),
            Kw("sample-10k"): _proj_to_edn(d["projections"]["sample_10k"]),
        },
        Kw("dataset/comments"): [_comment_to_edn(c) for c in d["comments"]],
    }


def _baselines_to_edn(b: dict[str, Any]) -> dict[Any, Any]:
    return {
        Kw("cpu"): {Kw(k.replace("_", "-")): v for k, v in b["cpu"].items()},
        Kw("t4"): {Kw(k.replace("_", "-")): v for k, v in b["t4"].items()},
        Kw("a100"): {Kw(k.replace("_", "-")): v for k, v in b["a100"].items()},
        Kw("vt-scaling"): [
            {Kw(k.replace("_", "-")): v for k, v in row.items()}
            for row in b["vt_scaling"]
        ],
    }


def _catalog_to_edn(cat: dict[str, Any]) -> dict[Any, Any]:
    return {
        Kw("catalog/version"): cat["version"],
        Kw("catalog/updated-at"): cat["updated_at"],
        Kw("catalog/model-id"): cat["model_id"],
        Kw("catalog/projection-baselines"): _baselines_to_edn(cat["projection_baselines"]),
        Kw("catalog/comments"): [_comment_to_edn(c) for c in cat["comments"]],
        Kw("catalog/datasets"): [_dataset_to_edn(d) for d in cat["datasets"]],
    }


def _write_outputs(catalog: dict[str, Any], examples: dict[str, Any]) -> None:
    OUT_EDN.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    header = ";; Canonical gemma-decision dataset catalog (generated by build_dataset_catalog.py)\n"
    OUT_EDN.write_text(header + dumps_edn(_catalog_to_edn(catalog)) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_EX.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _print_summary(n_ds: int, fetch_errors: list[str]) -> None:
    print(f"Built {n_ds} datasets -> {OUT_EDN.name}, {OUT_JSON.name}, {OUT_EX.name}")
    print(f"File sizes: EDN={OUT_EDN.stat().st_size}B JSON={OUT_JSON.stat().st_size}B EX={OUT_EX.stat().st_size}B")
    if fetch_errors:
        print(f"HF fetch fallbacks ({len(fetch_errors)}):")
        for err in fetch_errors:
            print(f"  - {err}")


def _load_or_collect_examples(
    seeds: list[dict[str, Any]], reuse: bool
) -> tuple[dict[str, Any], list[str], str]:
    if reuse and OUT_EX.exists():
        existing = json.loads(OUT_EX.read_text(encoding="utf-8"))
        return existing["examples_by_dataset"], [], existing.get("generated_at", UPDATED_AT)
    ex_by_id, fetch_errors = collect_examples(seeds)
    return ex_by_id, fetch_errors, UPDATED_AT


def main() -> None:
    reuse = "--reuse-examples" in sys.argv[1:]
    meta_map, drive_map = load_all_metadata(), load_drive_vt140_manifest()
    baselines = build_baselines(meta_map)
    seeds = TRAINED_DATASETS + READY_IMAGE_TEXT_DATASETS + OTHER_DATASETS
    ex_by_id, fetch_errors, ex_gen = _load_or_collect_examples(seeds, reuse)
    datasets = [
        _build_entry(s, baselines, meta_map, len(ex_by_id[s["id"]]), drive_map)
        for s in seeds
    ]
    catalog = {
        "version": "1.0.0", "updated_at": UPDATED_AT,
        "model_id": "google/embeddinggemma-2",
        "projection_baselines": baselines,
        "comments": [cmt("cat-init", "Initial verified catalog combining repo audit #7 and unseen audit #11.", ["v1", "verified"])],
        "datasets": datasets,
    }
    _write_outputs(catalog, {"generated_at": ex_gen, "examples_by_dataset": ex_by_id})
    _print_summary(len(datasets), fetch_errors)


if __name__ == "__main__":
    main()
