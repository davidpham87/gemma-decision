#!/usr/bin/env python3
"""Populate resumable SQLite caches for cauldron_120 (N=128) and mmsd2_300 (N=300)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts._mm_hard_data import (
    SHARED_DATA_ROOT,
    SHARED_MODEL_PATH,
    ensure_cauldron_128,
    ensure_mmsd2_300,
    populate_sqlite_embeddings,
    verify_zero_split_overlap,
)


def _write_manifest_stats(ds_dir: Path, ds: dict[str, Any], stats: dict[str, Any]) -> None:
    ds["cold_embed_stats"] = stats
    (ds_dir / "dataset.json").write_text(json.dumps(ds, indent=2), encoding="utf-8")


def _run_cauldron(model_path: Path, data_root: Path) -> dict[str, Any]:
    ds_dir = data_root / "cauldron_120"
    print("Preparing HuggingFaceM4/the_cauldron (N=128)...", flush=True)
    ds = ensure_cauldron_128(ds_dir)
    expected = {
        (sp, lbl): cnt
        for sp, cnt in (("train", 16), ("val", 8), ("test", 8))
        for lbl in range(4)
    }
    verify_zero_split_overlap(ds["items"], expected=expected)
    db_path = ds_dir / "cauldron_cache.sqlite"
    res = populate_sqlite_embeddings(db_path, model_path, ds["items"], include_mm=False, batch_size=10)
    _write_manifest_stats(ds_dir, ds, res["cold_embed_stats"])
    print(f"cauldron_120 done: sqlite_stats={res['sqlite_stats']}", flush=True)
    return res


def _run_mmsd2(model_path: Path, data_root: Path) -> dict[str, Any]:
    ds_dir = data_root / "mmsd2_300"
    print("Preparing coderchen01/MMSD2.0 (N=300)...", flush=True)
    ds = ensure_mmsd2_300(ds_dir)
    expected = {
        (sp, lbl): cnt
        for sp, cnt in (("train", 80), ("val", 35), ("test", 35))
        for lbl in (0, 1)
    }
    verify_zero_split_overlap(ds["items"], expected=expected)
    db_path = ds_dir / "mmsd2_cache.sqlite"
    res = populate_sqlite_embeddings(db_path, model_path, ds["items"], include_mm=True, batch_size=10)
    _write_manifest_stats(ds_dir, ds, res["cold_embed_stats"])
    print(f"mmsd2_300 done: sqlite_stats={res['sqlite_stats']}", flush=True)
    return res


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "cauldron", "mmsd2"), default="all")
    parser.add_argument("--model", type=Path, default=SHARED_MODEL_PATH)
    parser.add_argument("--data-root", type=Path, default=SHARED_DATA_ROOT)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.only in ("all", "cauldron"):
        _run_cauldron(args.model, args.data_root)
    if args.only in ("all", "mmsd2"):
        _run_mmsd2(args.model, args.data_root)


if __name__ == "__main__":
    main()
