"""Build and verify bijective row_keys.npz sidecars for the 3 APO datasets.

Uses the aligned non-image sidecars (`texts_and_sublabels.jsonl.gz`) to assign
native IDs (`tweet_id` / `image_id` / positional), SHA-256 `content_hashes`,
and assert 100% split & label parity against `embeddings_vt140_256d_int8.npz`.
Never stores raw text, URLs, or image bytes in `row_keys.npz`.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "gemma_decision")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gemma_decision.row_index import (  # noqa: E402
    DEFAULT_ROW_KEYS_NAME,
    RowKeyError,
    RowKeyMap,
    ensure_unique_native_ids,
    extract_native_id,
    hash_row_content,
    load_embeddings_with_keys,
)

DATA_DIR = _ROOT / "data" / "embed_vt140"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")


def _load_sidecar(ds_id: str) -> list[dict[str, Any]]:
    path = DATA_DIR / ds_id / "texts_and_sublabels.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _row_text(ds_id: str, row: Mapping[str, Any]) -> str:
    if ds_id == "thruvislies_covid19":
        return str(row.get("text") or "")
    if ds_id == "crisismmd":
        return str(row.get("tweet_text") or row.get("text") or "")
    t = str(row.get("product_title") or row.get("title") or "").strip()
    d = str(row.get("product_description") or row.get("description") or "").strip()
    return f"{t} {d}".strip()


def _id_cols_for(ds_id: str) -> tuple[str, ...]:
    if ds_id == "thruvislies_covid19":
        return ("tweet_id",)
    if ds_id == "crisismmd":
        return ("image_id", "tweet_id")
    return ()


def _assert_label_parity(ds_id: str, rows: list[dict[str, Any]], raw_labels: list[Any]) -> None:
    if len(rows) != len(raw_labels):
        raise RowKeyError(f"{ds_id}: length mismatch {len(rows)} vs {len(raw_labels)}")
    if ds_id == "thruvislies_covid19":
        mism = sum(int(bool(r["is_misleading"])) != int(bool(lbl)) for r, lbl in zip(rows, raw_labels))
    elif ds_id == "crisismmd":
        mism = sum((0 if str(r.get("label")) == "informative" else 1) != int(lbl)
                   for r, lbl in zip(rows, raw_labels))
    else:
        mism = sum(
            (bool(r["ground_truth_is_secondhand"]) != bool(lbl["ground_truth_is_secondhand"]))
            or (str(r["ground_truth_category"]) != str(lbl["ground_truth_category"]))
            for r, lbl in zip(rows, raw_labels)
        )
    if mism:
        raise RowKeyError(f"{ds_id}: {mism} label parity mismatches!")


def _collect_key_columns(
    ds_id: str, rows: list[dict[str, Any]], emb_splits: np.ndarray,
) -> dict[str, list[Any]]:
    id_cols, counters = _id_cols_for(ds_id), {}
    acc: dict[str, list[Any]] = {k: [] for k in ("raw_ids", "skeys", "cfgs", "sps", "sidxs", "gidxs", "hashes")}
    for gidx, (row, emb_sp) in enumerate(zip(rows, emb_splits)):
        sp = str(row.get("_split") or emb_sp)
        if sp != str(emb_sp):
            raise RowKeyError(f"{ds_id} row {gidx}: split {sp!r} != {str(emb_sp)!r}")
        sidx = counters.get(sp, 0)
        counters[sp] = sidx + 1
        nid, skey = extract_native_id(row, id_cols, config="default", split=sp, split_idx=sidx)
        for k, v in (("raw_ids", nid), ("skeys", skey), ("cfgs", "default"), ("sps", sp),
                     ("sidxs", sidx), ("gidxs", gidx), ("hashes", hash_row_content(text=_row_text(ds_id, row)))):
            acc[k].append(v)
    return acc


def _build_key_map(ds_id: str, rows: list[dict[str, Any]], emb_splits: np.ndarray) -> RowKeyMap:
    acc = _collect_key_columns(ds_id, rows, emb_splits)
    uniq_ids = ensure_unique_native_ids(acc["raw_ids"], acc["cfgs"], acc["sps"], acc["sidxs"])
    return RowKeyMap.from_arrays({
        "native_ids": np.asarray(uniq_ids, dtype=np.str_),
        "configs": np.asarray(acc["cfgs"], dtype=np.str_),
        "splits": np.asarray(acc["sps"], dtype=np.str_),
        "split_idxs": np.asarray(acc["sidxs"], dtype=np.int64),
        "global_idxs": np.asarray(acc["gidxs"], dtype=np.int64),
        "source_keys": np.asarray(acc["skeys"], dtype=np.str_),
        "content_hashes": np.asarray(acc["hashes"], dtype=np.str_),
    })


def build_and_verify_dataset(ds_id: str) -> dict[str, Any]:
    """Build, save, and round-trip verify row_keys.npz for one dataset."""
    emb_path = DATA_DIR / ds_id / "embeddings_vt140_256d_int8.npz"
    out_path = DATA_DIR / ds_id / DEFAULT_ROW_KEYS_NAME
    with np.load(emb_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    rows = _load_sidecar(ds_id)
    _assert_label_parity(ds_id, rows, json.loads(str(arrays["labels_json"].item())))
    km = _build_key_map(ds_id, rows, arrays["splits"])
    km.verify_against_embeddings(arrays)
    km.save(out_path)
    _, loaded_km = load_embeddings_with_keys(emb_path)
    assert len(loaded_km) == len(rows)
    return {
        "dataset": ds_id, "rows": len(loaded_km),
        "source_key": str(loaded_km.source_keys[0]),
        "sample_id": str(loaded_km.native_ids[0]),
        "sample_hash": str(loaded_km.content_hashes[0]),
        "path": str(out_path),
    }


def main() -> None:
    for ds_id in DATASETS:
        info = build_and_verify_dataset(ds_id)
        print(
            f"[OK] {info['dataset']}: n={info['rows']} source={info['source_key']} "
            f"id[0]={info['sample_id']} hash[0]={info['sample_hash']}"
        )


if __name__ == "__main__":
    main()
