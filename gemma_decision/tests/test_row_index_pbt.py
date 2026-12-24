"""Hypothesis property-based & unit tests for RowKeyMap & build_row_keys."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "gemma_decision"
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_row_keys.py"
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_row_keys as brk  # noqa: E402

DEFAULT_ROW_KEYS_NAME = brk.DEFAULT_ROW_KEYS_NAME
RowKeyError = brk.RowKeyError
RowKeyMap = brk.RowKeyMap
ensure_unique_native_ids = brk.ensure_unique_native_ids
extract_native_id = brk.extract_native_id
hash_row_content = brk.hash_row_content
load_embeddings_with_keys = brk.load_embeddings_with_keys

SPLIT_CODES = st.integers(min_value=0, max_value=2)
CLEAN_TEXT = st.text(
    alphabet=st.characters(
        whitelist_categories=("Ll", "Lu", "Nd"),
        whitelist_characters="_-",
    ),
    min_size=1,
    max_size=12,
)


def _sample_rows(
    n: int,
) -> tuple[list[str], list[str], list[str], list[int]]:
    cfgs = ["default"] * n
    sps = [["train", "validation", "test"][i % 3] for i in range(n)]
    sidxs = [i // 3 for i in range(n)]
    nids = [f"item-{i}" for i in range(n)]
    return nids, cfgs, sps, sidxs


@settings(max_examples=40, deadline=None)
@given(
    splits=st.lists(SPLIT_CODES, min_size=1, max_size=40),
    config=CLEAN_TEXT,
)
def test_positional_bijection_and_vector_lookup(
    splits: list[int], config: str
) -> None:
    """Every row satisfies id <-> row_idx bijection and exact vector fetch."""
    km = RowKeyMap.from_positional_splits(splits, default_config=config)
    n = len(splits)
    rng = np.random.default_rng(7)
    mat = rng.integers(-127, 127, size=(n, 16), dtype=np.int8)
    assert len(km) == n
    for i in range(n):
        nid = km.id_for_row(i)
        assert km.row_for_id(nid) == i
        assert np.array_equal(km.vector_for_id(nid, mat), mat[i])
    order = list(reversed(range(n)))
    assert km.rows_for_ids(km.ids_for_rows(order)).tolist() == order


@settings(max_examples=40, deadline=None)
@given(
    raw_ids=st.lists(
        st.sampled_from(["dupA", "dupB", "uniq1", "uniq2"]),
        min_size=1,
        max_size=24,
    ),
    split_codes=st.lists(SPLIT_CODES, min_size=1, max_size=24),
)
def test_ensure_unique_native_ids_always_bijective(
    raw_ids: list[str], split_codes: list[int]
) -> None:
    """Colliding raw IDs across rows always disambiguate to unique IDs."""
    n = min(len(raw_ids), len(split_codes))
    rids = raw_ids[:n]
    sps = [["train", "validation", "test"][c] for c in split_codes[:n]]
    cfgs = ["default"] * n
    counts: dict[str, int] = {}
    sidxs: list[int] = []
    for sp in sps:
        idx = counts.get(sp, 0)
        sidxs.append(idx)
        counts[sp] = idx + 1
    unique = ensure_unique_native_ids(rids, cfgs, sps, sidxs)
    assert len(unique) == n
    assert len(set(unique)) == n
    assert all(u.strip() for u in unique)


def test_save_load_npz_round_trip(tmp_path: Path) -> None:
    """Saved row_keys.npz reloads pickle-free with identical lookups."""
    nids, cfgs, sps, sidxs = _sample_rows(9)
    hashes = [hash_row_content(text=f"row {i}") for i in range(9)]
    km = RowKeyMap.from_rows(
        nids, configs=cfgs, splits=sps, split_idxs=sidxs,
        source_keys=["id"] * 9, content_hashes=hashes,
    )
    out = km.save(tmp_path / DEFAULT_ROW_KEYS_NAME)
    loaded = RowKeyMap.load(out)
    assert len(loaded) == 9
    for i, nid in enumerate(nids):
        assert loaded.row_for_id(nid) == i
        assert loaded.record_for_id(nid) == km.record_for_row(i)


def test_rejects_duplicates_blanks_and_oob() -> None:
    """Validation rejects duplicate IDs, blank IDs, dup triples, and OOB."""
    with pytest.raises(RowKeyError, match="Duplicate native_id"):
        RowKeyMap.from_rows(["a", "a"], splits=["train", "test"])
    with pytest.raises(RowKeyError, match="Empty native_id"):
        RowKeyMap.from_rows(["a", "  "], splits=["train", "test"])
    with pytest.raises(RowKeyError, match="Duplicate coordinate triple"):
        RowKeyMap.from_rows(["a", "b"], splits=["train", "train"], split_idxs=[0, 0])
    km = RowKeyMap.from_rows(["a", "b"], splits=["train", "test"])
    with pytest.raises(IndexError):
        km.id_for_row(-1)
    with pytest.raises(IndexError):
        km.id_for_row(2)
    assert km.get_row("missing") is None


def test_extract_native_id_priority() -> None:
    """Explicit id_cols win over COMMON_ID_COLS, else positional fallback."""
    row = {"id": "generic", "custom_pk": "pk-42", "text": "hello"}
    assert extract_native_id(row, ("custom_pk",), split="test", split_idx=3) == (
        "pk-42", "custom_pk",
    )
    assert extract_native_id({"id": 7}, (), split="train", split_idx=0) == (
        "7", "id",
    )
    assert extract_native_id({"text": "no id"}, (), config="c", split="val", split_idx=5) == (
        "c:val:5", "positional",
    )


def test_verify_inline_sidecar_and_tamper_detection(tmp_path: Path) -> None:
    """load_embeddings_with_keys accepts inline/sidecar and rejects drift."""
    emb_path = tmp_path / "vt140.npz"
    np.savez_compressed(
        emb_path, img_i8=np.zeros((4, 8), dtype=np.int8),
        splits=np.asarray(["train", "train", "validation", "test"]),
        row_indices=np.asarray([10, 11, 12, 13], dtype=np.int64),
        configs=np.asarray(["cfgA"] * 4),
    )
    with pytest.raises(RowKeyError, match="No row key mapping"):
        load_embeddings_with_keys(emb_path)
    brk.build_keys_from_npz(emb_path).save(tmp_path / DEFAULT_ROW_KEYS_NAME)
    arrays, loaded = load_embeddings_with_keys(emb_path)
    assert loaded.record_for_id("cfgA:validation:0")["global_idx"] == 12
    bad = dict(arrays, row_indices=np.asarray([0, 1, 2, 3], dtype=np.int64))
    with pytest.raises(RowKeyError, match="row_indices"):
        loaded.verify_against_embeddings(bad)


def test_cli_from_npz_and_verify(tmp_path: Path) -> None:
    """build_row_keys.py CLI generates and verifies row_keys.npz cleanly."""
    emb_path = tmp_path / "embeddings_256d_int8.npz"
    np.savez_compressed(
        emb_path,
        txt_i8=np.zeros((5, 4), dtype=np.int8),
        splits=np.asarray([0, 0, 1, 2, 2], dtype=np.int8),
    )
    res_build = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--from-npz", str(emb_path)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(res_build.stdout)["n_rows"] == 5
    res_ver = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--verify", str(emb_path)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(res_ver.stdout)["ok"] is True


def test_real_banking77_npz_positional_check() -> None:
    """build_keys_from_npz succeeds read-only on committed banking77 NPZ."""
    p = REPO_ROOT / "data" / "full_256d_int8" / "banking77" / "embeddings_256d_int8.npz"
    if not p.exists():
        pytest.skip("banking77 NPZ not present")
    km = brk.build_keys_from_npz(p)
    assert len(km) == 13069
    assert km.row_for_id("default:train:0") == 0
    assert km.id_for_row(13068).startswith("default:test:")
