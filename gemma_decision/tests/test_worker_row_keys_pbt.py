"""Hypothesis PBT & contract tests for cloud worker inline row keys."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_RI = _load_mod("gd_ri_wk", REPO_ROOT / "gemma_decision/gemma_decision/row_index.py")
_CODEC = _load_mod("_embed_row_codec", SCRIPTS_DIR / "_embed_row_codec.py")
_WORKER = _load_mod("_embed_colab_worker", SCRIPTS_DIR / "_embed_colab_worker.py")


def _build_meta(rids: list[str], splits: list[str]) -> dict[str, list[Any]]:
    n, counts, sidxs = len(rids), {}, []
    for sp in splits:
        sidxs.append(counts.get(sp, 0))
        counts[sp] = sidxs[-1] + 1
    return {
        "valid": [True] * n, "ws": [64] * n, "hs": [64] * n, "seqs": [3] * n,
        "lbls": [i % 2 for i in range(n)], "idxs": list(range(10, 10 + n)),
        "sidxs": sidxs, "sps": splits, "cfgs": ["default"] * n, "rids": rids,
        "skeys": ["id"] * n,
        "hashes": [_CODEC.hash_row_content(text=f"t{i}") for i in range(n)],
    }


@settings(max_examples=30, deadline=None)
@given(
    raw_ids=st.lists(st.sampled_from(["d1", "d2", "u1", "u2"]), min_size=1, max_size=20),
    sps=st.lists(st.sampled_from(["train", "validation", "test"]), min_size=1, max_size=20),
)
def test_worker_payload_satisfies_row_key_map_bijection(
    raw_ids: list[str], sps: list[str],
) -> None:
    """_build_npz_payload always emits valid RowKeyMap inline arrays."""
    n = min(len(raw_ids), len(sps))
    meta = _build_meta(raw_ids[:n], sps[:n])
    payload = _WORKER._build_npz_payload(meta, "image-only", np.ones((n, 256), np.float32), None, None)
    km = _RI.RowKeyMap.from_arrays(payload)
    assert km.verify_against_embeddings(payload)["ok"] is True
    assert np.array_equal(payload["row_indices"], payload["global_idxs"])
    for i in range(n):
        assert km.row_for_id(km.id_for_row(i)) == i


def test_codec_hash_and_id_parity_with_row_index() -> None:
    """Codec extract_native_id and hash_row_content match row_index.py."""
    row = {"tweet_id": "9988", "text": "hello"}
    assert _CODEC.extract_native_id(row, split="val", split_idx=4) == (
        _RI.extract_native_id(row, split="val", split_idx=4)
    )
    assert _CODEC.hash_row_content(text="abc", image_bytes=b"xy") == (
        _RI.hash_row_content(text="abc", image_bytes=b"xy")
    )
    assert _CODEC.hash_row_content(text="", image_bytes=None) == ""
    assert _CODEC.raw_image_bytes({"bytes": b"\x89PNG"}) == b"\x89PNG"
