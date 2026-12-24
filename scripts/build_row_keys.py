"""Build and verify redacted-safe row_keys.npz sidecars for embeddings.

Links every embedding row index <-> unique native_id <-> (config, split,
split_idx, global_idx, source_key, content_hash) without storing raw text,
URLs, or image bytes.

Usage:
  python scripts/build_row_keys.py --from-npz path/to/embeddings.npz
  python scripts/build_row_keys.py --from-hf ag_news --emb path/to/emb.npz
  python scripts/build_row_keys.py --verify path/to/embeddings.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
def _load_row_index() -> Any:
    """Import row_index directly so pure-NumPy envs skip cel-python."""
    import importlib.util

    path = REPO_ROOT / "gemma_decision" / "gemma_decision" / "row_index.py"
    spec = importlib.util.spec_from_file_location("gd_row_index", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_RI = _load_row_index()
DEFAULT_ROW_KEYS_NAME = _RI.DEFAULT_ROW_KEYS_NAME
RowKeyError = _RI.RowKeyError
RowKeyMap = _RI.RowKeyMap
ensure_unique_native_ids = _RI.ensure_unique_native_ids
extract_native_id = _RI.extract_native_id
hash_row_content = _RI.hash_row_content
load_embeddings_with_keys = _RI.load_embeddings_with_keys

SUBJ_MAP = {"natural science": 0, "social science": 1, "language science": 2}
JIGSAW_COLS = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)
HF_SPECS: dict[str, dict[str, Any]] = {
    "ag_news": {
        "hf_id": "fancyzhx/ag_news",
        "cfg": None,
        "splits": ("train", "test"),
        "txt_col": "text",
    },
    "banking77": {
        "hf_id": "mteb/banking77",
        "cfg": None,
        "splits": ("train", "test"),
        "txt_col": "text",
    },
    "sst2": {
        "hf_id": "stanfordnlp/sst2",
        "cfg": None,
        "splits": ("train", "validation"),
        "txt_col": "sentence",
    },
    "goemotions": {
        "hf_id": "google-research-datasets/go_emotions",
        "cfg": "simplified",
        "splits": ("train", "validation", "test"),
        "txt_col": "text",
    },
    "jigsaw": {
        "hf_id": "thesofakillers/jigsaw-toxic-comment-classification-challenge",
        "cfg": None,
        "splits": ("train",),
        "txt_col": "comment_text",
    },
    "scienceqa_mm": {
        "hf_id": "derek-thomas/ScienceQA",
        "cfg": None,
        "splits": ("train", "validation", "test"),
        "txt_col": "question",
    },
    "mmsd2": {
        "hf_id": "coderchen01/MMSD2.0",
        "cfg": "mmsd-v2",
        "splits": ("train", "validation", "test"),
        "txt_col": "text",
    },
}


def build_keys_from_npz(
    emb_path: Path, *, default_config: str = "default",
) -> RowKeyMap:
    """Derive positional RowKeyMap from an existing NPZ with splits."""
    with np.load(emb_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if {"native_ids", "splits", "split_idxs"} <= set(arrays.keys()):
        key_map = RowKeyMap.from_arrays(arrays)
    elif "splits" in arrays:
        key_map = RowKeyMap.from_positional_splits(
            arrays["splits"], configs=arrays.get("configs"),
            global_idxs=arrays.get("row_indices"), default_config=default_config,
        )
    else:
        raise RowKeyError(f"{emb_path} lacks both native_ids and splits.")
    key_map.verify_against_embeddings(arrays)
    return key_map


def _append_meta(
    acc: dict[str, list[Any]], row: Mapping[str, Any], *,
    id_cols: Sequence[str], cfg: str, split: str,
    split_idx: int, global_idx: int, txt: str | None,
) -> None:
    nid, skey = extract_native_id(
        row, id_cols, config=cfg, split=split, split_idx=split_idx
    )
    acc["raw_ids"].append(nid)
    acc["source_keys"].append(skey)
    acc["configs"].append(cfg)
    acc["splits"].append(split)
    acc["split_idxs"].append(split_idx)
    acc["global_idxs"].append(global_idx)
    acc["content_hashes"].append(hash_row_content(text=txt))


def _row_label_value(did: str, row: Mapping[str, Any]) -> Any:
    if did == "scienceqa_mm":
        return SUBJ_MAP.get(str(row["subject"]), 0)
    if did == "jigsaw":
        return [int(row[c]) for c in JIGSAW_COLS]
    if did == "goemotions":
        vec = np.zeros(28, dtype=np.int8)
        for idx in row["labels"]:
            vec[int(idx)] = 1
        return vec
    return int(row["label"])


def _row_text_for_hash(did: str, row: Mapping[str, Any], col: str) -> str:
    if did == "scienceqa_mm":
        return f"{row['question']} {row['hint']}".strip()
    return str(row.get(col, ""))


def _empty_acc() -> dict[str, list[Any]]:
    keys = (
        "raw_ids", "source_keys", "configs", "splits",
        "split_idxs", "global_idxs", "content_hashes",
    )
    return {k: [] for k in keys}


def _load_hf_dataset_rows(
    did: str, id_cols: Sequence[str]
) -> tuple[dict[str, list[Any]], dict[str, np.ndarray]]:
    from datasets import load_dataset

    spec = HF_SPECS[did]
    ds = load_dataset(spec["hf_id"], spec["cfg"]) if spec["cfg"] else load_dataset(spec["hf_id"])
    cfg, acc, labels_acc, gidx = str(spec["cfg"] or "default"), _empty_acc(), [], 0
    for sn in spec["splits"]:
        for sidx, row in enumerate(ds[sn]):
            if did == "scienceqa_mm" and row["image"] is None:
                continue
            txt = _row_text_for_hash(did, row, spec["txt_col"])
            _append_meta(acc, row, id_cols=id_cols, cfg=cfg, split=sn,
                         split_idx=sidx, global_idx=gidx, txt=txt)
            labels_acc.append(_row_label_value(did, row))
            gidx += 1
    return acc, _pack_expected_labels(did, labels_acc)


def _pack_expected_labels(
    did: str, labels_acc: list[Any]
) -> dict[str, np.ndarray]:
    if did == "jigsaw":
        mat = np.asarray(labels_acc, dtype=np.int8)
        return {"labels_6": mat, "labels": mat.max(axis=1).astype(np.int8)}
    if did == "goemotions":
        return {"labels_28": np.vstack(labels_acc).astype(np.int8)}
    return {"labels": np.asarray(labels_acc, dtype=np.int64)}


def _assert_labels_match(
    emb_arrays: Mapping[str, np.ndarray],
    expected: Mapping[str, np.ndarray],
) -> None:
    for key, exp in expected.items():
        if key not in emb_arrays:
            continue
        got = np.asarray(emb_arrays[key], dtype=exp.dtype)
        if not np.array_equal(got, exp):
            raise RowKeyError(f"Label alignment mismatch on {key!r}.")


def build_keys_from_hf(
    dataset_id: str, emb_path: Path, id_cols: Sequence[str] = (),
) -> RowKeyMap:
    """Replay HF split order, assert label parity, and return RowKeyMap."""
    with np.load(emb_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    acc, expected = _load_hf_dataset_rows(dataset_id, id_cols)
    _assert_labels_match(arrays, expected)
    nids = ensure_unique_native_ids(
        acc["raw_ids"], acc["configs"], acc["splits"], acc["split_idxs"]
    )
    key_map = RowKeyMap.from_rows(
        nids, configs=acc["configs"], splits=acc["splits"],
        split_idxs=acc["split_idxs"], global_idxs=acc["global_idxs"],
        source_keys=acc["source_keys"], content_hashes=acc["content_hashes"],
    )
    key_map.verify_against_embeddings(arrays)
    return key_map


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build or verify row_keys.npz sidecars."
    )
    p.add_argument("--from-npz", type=Path, help="Derive positional keys.")
    p.add_argument("--from-hf", choices=sorted(HF_SPECS), help="HF dataset.")
    p.add_argument("--emb", type=Path, help="Target embeddings .npz.")
    p.add_argument("--verify", type=Path, help="Verify embeddings .npz.")
    p.add_argument("--keys", type=Path, help="Explicit row_keys.npz path.")
    p.add_argument("--out", type=Path, help="Output row_keys.npz path.")
    p.add_argument("--config", default="default", help="Default config name.")
    p.add_argument("--id-col", action="append", default=[], help="ID column.")
    return p.parse_args()


def _run_build(args: argparse.Namespace) -> dict[str, Any]:
    if args.from_hf:
        if not args.emb:
            raise RowKeyError("--from-hf requires --emb <embeddings.npz>.")
        emb_path = args.emb
        key_map = build_keys_from_hf(args.from_hf, emb_path, args.id_col)
    else:
        emb_path = args.from_npz
        key_map = build_keys_from_npz(emb_path, default_config=args.config)
    out_path = args.out or (emb_path.parent / DEFAULT_ROW_KEYS_NAME)
    key_map.save(out_path)
    return {
        "ok": True,
        "out": str(out_path),
        "n_rows": len(key_map),
        "source_keys": sorted(set(key_map.source_keys.tolist())),
    }


def main() -> int:
    """CLI entrypoint for building or verifying row_keys.npz sidecars."""
    args = _parse_args()
    if args.verify:
        _, km = load_embeddings_with_keys(args.verify, args.keys)
        info = {"ok": True, "verified": str(args.verify), "n_rows": len(km)}
        print(json.dumps(info))
        return 0
    if args.from_npz or args.from_hf:
        print(json.dumps(_run_build(args)))
        return 0
    raise SystemExit("Specify --from-npz, --from-hf, or --verify.")


if __name__ == "__main__":
    raise SystemExit(main())
