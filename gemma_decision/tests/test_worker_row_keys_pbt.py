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
    for txt, img in (("abc", b"xy"), ("", None), (None, None)):
        assert _CODEC.hash_row_content(text=txt, image_bytes=img) == (
            _RI.hash_row_content(text=txt, image_bytes=img)
        )
    assert _CODEC.raw_image_bytes({"bytes": b"\x89PNG"}) == b"\x89PNG"


def test_pass2_collision_and_bad_scalars() -> None:
    """Pass-2 disambiguation stays unique even with adversarial IDs."""
    raw = ["foo", "foo", "c:s:foo", "c:s:0:foo"]
    cfgs, sps, sidxs = ["c"] * 4, ["s"] * 4, [0, 1, 2, 3]
    u_c = _CODEC.ensure_unique_native_ids(raw, cfgs, sps, sidxs)
    u_r = _RI.ensure_unique_native_ids(raw, cfgs, sps, sidxs)
    assert len(set(u_c)) == 4 and u_c == u_r
    for bad in (float("nan"), float("inf"), np.bool_(True), {1}, np.array([1])):
        assert _CODEC.extract_native_id({"id": bad}, split="t", split_idx=2) == ("default:t:2", "positional")
        assert _RI.extract_native_id({"id": bad}, split="t", split_idx=2) == ("default:t:2", "positional")


def test_image_text_and_empty_chunk_payload() -> None:
    """Worker handles image+text and n=0 chunks cleanly."""
    pl_mm = _WORKER._build_npz_payload(
        _build_meta(["a", "b"], ["train", "test"]), "image+text",
        np.ones((2, 256), np.float32), np.ones((2, 256), np.float32), np.ones((2, 256), np.float32),
    )
    assert {"txt_i8", "mm_i8", "native_ids"} <= set(pl_mm.keys())
    assert _RI.RowKeyMap.from_arrays(pl_mm).verify_against_embeddings(pl_mm)["ok"]
    pl0 = _WORKER._build_npz_payload(
        _build_meta([], []), "image-only", np.zeros((0, 256), np.float32), None, None,
    )
    assert len(_RI.RowKeyMap.from_arrays(pl0)) == 0

