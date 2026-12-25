"""Bidirectional native_id <-> row_index <-> embedding vector mapping.

Pure NumPy + stdlib value module (zero MediaPipe / datasets dependencies).
Persists redacted-safe compressed `.npz` sidecars (`allow_pickle=False`) with
no raw text, URLs, or image bytes.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ROW_KEYS_NAME = "row_keys.npz"
COMMON_ID_COLS: tuple[str, ...] = (
    "id",
    "doc_id",
    "item_id",
    "image_id",
    "tweet_id",
    "comment_id",
    "question_id",
    "qid",
    "uid",
    "uuid",
    "filename",
    "file_name",
    "filepath",
    "key",
)
SPLIT_ID_TO_NAME: dict[int, str] = {0: "train", 1: "validation", 2: "test"}
EMB_MATRIX_KEYS: tuple[str, ...] = ("txt_i8", "img_i8", "mm_i8", "embeddings")
CANONICAL_KEY_FIELDS: tuple[str, ...] = (
    "native_ids",
    "configs",
    "splits",
    "split_idxs",
    "global_idxs",
    "source_keys",
    "content_hashes",
)


class RowKeyError(ValueError):
    """Raised when native_id <-> embedding alignment invariants fail."""


def _is_valid_id_scalar(val: Any) -> bool:
    """Return True when val is a usable non-empty finite scalar ID."""
    import math

    if val is None or isinstance(val, (bool, np.bool_, bytes, dict, list, tuple, set, np.ndarray)):
        return False
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        return False
    return bool(str(val).strip())


def extract_native_id(
    row: Mapping[str, Any],
    id_cols: Sequence[str] = (),
    *,
    config: str = "default",
    split: str = "train",
    split_idx: int = 0,
) -> tuple[str, str]:
    """Extract (native_id, source_key) from a row or use positional key."""
    candidates = tuple(id_cols) + tuple(
        c for c in COMMON_ID_COLS if c not in id_cols
    )
    for col in candidates:
        val = row.get(col)
        if _is_valid_id_scalar(val):
            return str(val).strip(), col
    return f"{config}:{split}:{int(split_idx)}", "positional"


def _check_unique_triples(
    configs: Sequence[str], splits: Sequence[str], split_idxs: Sequence[int]
) -> None:
    """Raise RowKeyError if any (config, split, split_idx) triple repeats."""
    seen: set[tuple[str, str, int]] = set()
    for cfg, sp, sidx in zip(configs, splits, split_idxs):
        triple = (str(cfg), str(sp), int(sidx))
        if triple in seen:
            raise RowKeyError(f"Duplicate coordinate triple: {triple!r}")
        seen.add(triple)


def _find_duplicate_strings(values: Sequence[str]) -> set[str]:
    """Return the set of strings occurring more than once."""
    seen: set[str] = set()
    dups: set[str] = set()
    for v in values:
        if v in seen:
            dups.add(v)
        seen.add(v)
    return dups


def _resolve_unique(candidates: Sequence[str], raw: Sequence[str], cs: Sequence[tuple[str, str, int]]) -> list[str]:
    dups, used, out = _find_duplicate_strings(candidates), set(candidates), []
    for cand, r, (c, s, i) in zip(candidates, raw, cs):
        if cand not in dups:
            out.append(cand)
            continue
        alt, k = f"{c}:{s}:{i}:{r}", 0
        while alt in used:
            k += 1
            alt = f"{c}:{s}:{i}:{k}:{r}"
        used.add(alt)
        out.append(alt)
    return out


def _disambiguate_ids(
    cleaned: Sequence[str],
    configs: Sequence[str],
    splits: Sequence[str],
    split_idxs: Sequence[int],
) -> list[str]:
    dups = _find_duplicate_strings(cleaned)
    if not dups:
        return list(cleaned)
    out = [f"{c}:{s}:{r}" if r in dups else r for r, c, s in zip(cleaned, configs, splits)]
    cs = [(c, s, int(i)) for c, s, i in zip(configs, splits, split_idxs)]
    return _resolve_unique(out, cleaned, cs)


def ensure_unique_native_ids(
    raw_ids: Sequence[str],
    configs: Sequence[str],
    splits: Sequence[str],
    split_idxs: Sequence[int],
) -> list[str]:
    """Ensure every native_id is non-empty and unique across the dataset."""
    n = len(raw_ids)
    if not (len(configs) == len(splits) == len(split_idxs) == n):
        raise RowKeyError("Length mismatch across id/config/split/split_idx.")
    _check_unique_triples(configs, splits, split_idxs)
    cleaned = [str(v).strip() for v in raw_ids]
    if any(not v for v in cleaned):
        raise RowKeyError("Empty native_id encountered.")
    return _disambiguate_ids(cleaned, configs, splits, split_idxs)


def hash_row_content(
    text: str | None = None,
    image_bytes: bytes | None = None,
    *,
    prefix_len: int = 16,
) -> str:
    """Compute a redacted-safe SHA-256 hex prefix for drift verification."""
    if text is None and image_bytes is None:
        return ""
    h = hashlib.sha256()
    if text is not None:
        h.update(text.encode("utf-8"))
    h.update(b"\x00")
    if image_bytes is not None:
        h.update(image_bytes)
    digest = h.hexdigest()
    return digest[:prefix_len] if prefix_len > 0 else digest


def _normalize_split_names(splits: Sequence[Any] | np.ndarray) -> list[str]:
    """Convert numeric (0/1/2) or string split labels to canonical strings."""
    out: list[str] = []
    for raw in splits:
        if isinstance(raw, (int, np.integer)):
            code = int(raw)
            out.append(SPLIT_ID_TO_NAME.get(code, str(code)))
        else:
            out.append(str(raw))
    return out


def _compute_split_idxs(
    configs: Sequence[str], splits: Sequence[str]
) -> np.ndarray:
    """Compute 0-based per-(config, split) row indices preserving order."""
    counts: dict[tuple[str, str], int] = {}
    out = np.empty(len(splits), dtype=np.int64)
    for i, (cfg, sp) in enumerate(zip(configs, splits)):
        key = (cfg, sp)
        idx = counts.get(key, 0)
        out[i] = idx
        counts[key] = idx + 1
    return out


def _as_str_array(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert sequence of strings to a non-object numpy unicode array."""
    strs = [str(v) for v in values]
    width = max((len(s) for s in strs), default=1)
    return np.asarray(strs, dtype=f"<U{max(1, width)}")


def _atomic_savez(path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    """Atomically write a compressed .npz archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.stem}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **dict(arrays))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _validate_index_bounds(row_idx: int, total: int) -> int:
    """Return validated non-negative row index or raise IndexError."""
    idx = int(row_idx)
    if idx < 0 or idx >= total:
        raise IndexError(f"row_idx {idx} out of range [0, {total})")
    return idx


def _build_id_map(native_ids: np.ndarray) -> dict[str, int]:
    """Build O(1) native_id -> row_idx dict, rejecting duplicates/blanks."""
    id_to_row: dict[str, int] = {}
    for i, raw in enumerate(native_ids):
        key = str(raw)
        if not key.strip():
            raise RowKeyError(f"Empty native_id at row {i}.")
        if key in id_to_row:
            prev = id_to_row[key]
            raise RowKeyError(f"Duplicate native_id {key!r} at {prev}, {i}.")
        id_to_row[key] = i
    return id_to_row


def _check_vector_lengths(
    arrays: Mapping[str, np.ndarray], expected: int
) -> list[str]:
    """Verify every present embedding matrix has expected row count."""
    checked: list[str] = []
    for key in EMB_MATRIX_KEYS:
        if key not in arrays:
            continue
        arr = arrays[key]
        if arr.shape[0] != expected:
            raise RowKeyError(
                f"Length mismatch: {key} has {arr.shape[0]}, keys={expected}."
            )
        checked.append(key)
    return checked


def _check_optional_seq_match(
    arrays: Mapping[str, np.ndarray],
    key: str,
    expected: list[str],
    normalize: bool = False,
) -> None:
    if key not in arrays:
        return
    raw = arrays[key]
    got = _normalize_split_names(raw) if normalize else [str(v) for v in raw]
    if got != expected:
        raise RowKeyError(f"{key} do not match RowKeyMap {key}.")


def _check_coord_alignment(
    keys: RowKeyMap, arrays: Mapping[str, np.ndarray]
) -> None:
    """Verify optional split/config/row_indices/native_ids match keys."""
    n = len(keys)
    if "row_indices" in arrays:
        got = np.asarray(arrays["row_indices"], dtype=np.int64)
        if got.shape != (n,) or not np.array_equal(got, keys.global_idxs):
            raise RowKeyError("row_indices do not match RowKeyMap global_idxs.")
    _check_optional_seq_match(arrays, "splits", keys.splits.tolist(), True)
    _check_optional_seq_match(arrays, "configs", keys.configs.tolist())
    _check_optional_seq_match(arrays, "native_ids", keys.native_ids.tolist())


@dataclass(frozen=True)
class RowKeyMap:
    """Immutable bijective map between embedding rows and native dataset IDs."""

    native_ids: np.ndarray
    configs: np.ndarray
    splits: np.ndarray
    split_idxs: np.ndarray
    global_idxs: np.ndarray
    source_keys: np.ndarray
    content_hashes: np.ndarray
    _id_to_row: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        id_map = _build_id_map(self.native_ids)
        object.__setattr__(self, "_id_to_row", id_map)
        self.validate()

    def __len__(self) -> int:
        return int(len(self.native_ids))

    def validate(self) -> None:
        """Assert equal lengths, non-negative indices, unique coordinates."""
        n = len(self.native_ids)
        for name in CANONICAL_KEY_FIELDS:
            arr = getattr(self, name)
            if arr.ndim != 1 or len(arr) != n:
                raise RowKeyError(f"Field {name!r} has shape {arr.shape}, != {n}.")
        if n > 0 and (int(self.split_idxs.min()) < 0 or int(self.global_idxs.min()) < 0):
            raise RowKeyError("split_idxs and global_idxs must be non-negative.")
        _check_unique_triples(
            self.configs.tolist(),
            self.splits.tolist(),
            self.split_idxs.tolist(),
        )

    @classmethod
    def from_rows(
        cls, native_ids: Sequence[str], *, configs: Sequence[str] | None = None,
        splits: Sequence[Any] | None = None, split_idxs: Sequence[int] | None = None,
        global_idxs: Sequence[int] | None = None,
        source_keys: Sequence[str] | None = None,
        content_hashes: Sequence[str] | None = None,
    ) -> RowKeyMap:
        """Construct a validated RowKeyMap from Python sequences."""
        n = len(native_ids)
        cfgs = ["default"] * n if configs is None else [str(c) for c in configs]
        sps = ["train"] * n if splits is None else _normalize_split_names(splits)
        sidxs = _compute_split_idxs(cfgs, sps) if split_idxs is None else np.asarray(split_idxs, np.int64)
        gidxs = np.arange(n, dtype=np.int64) if global_idxs is None else np.asarray(global_idxs, np.int64)
        skeys = ["native"] * n if source_keys is None else list(source_keys)
        chash = [""] * n if content_hashes is None else list(content_hashes)
        return cls(_as_str_array(native_ids), _as_str_array(cfgs), _as_str_array(sps),
                   sidxs, gidxs, _as_str_array(skeys), _as_str_array(chash))

    @classmethod
    def from_arrays(cls, mapping: Mapping[str, np.ndarray]) -> RowKeyMap:
        """Build a RowKeyMap from canonical numpy arrays."""
        missing = [k for k in ("native_ids", "splits", "split_idxs") if k not in mapping]
        if missing:
            raise RowKeyError(f"Missing required RowKeyMap arrays: {missing}")
        n = len(mapping["native_ids"])
        return cls.from_rows(
            native_ids=[str(v) for v in mapping["native_ids"]],
            configs=mapping["configs"] if "configs" in mapping else ["default"] * n,
            splits=mapping["splits"],
            split_idxs=mapping["split_idxs"],
            global_idxs=mapping.get("global_idxs", mapping.get("row_indices")),
            source_keys=mapping["source_keys"] if "source_keys" in mapping else ["unknown"] * n,
            content_hashes=mapping["content_hashes"] if "content_hashes" in mapping else [""] * n,
        )

    @classmethod
    def from_positional_splits(
        cls, splits: Sequence[Any] | np.ndarray, *,
        configs: Sequence[str] | np.ndarray | None = None,
        global_idxs: Sequence[int] | np.ndarray | None = None,
        default_config: str = "default",
    ) -> RowKeyMap:
        """Build deterministic positional RowKeyMap for legacy NPZs."""
        sps = _normalize_split_names(splits)
        n = len(sps)
        cfgs = [default_config] * n if configs is None else [str(c) for c in configs]
        sidxs = _compute_split_idxs(cfgs, sps)
        ids = [f"{c}:{s}:{int(i)}" for c, s, i in zip(cfgs, sps, sidxs)]
        return cls.from_rows(ids, configs=cfgs, splits=sps, split_idxs=sidxs,
                             global_idxs=global_idxs, source_keys=["positional"] * n)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Serialize to a pickle-free dict of numpy arrays."""
        return {name: getattr(self, name) for name in CANONICAL_KEY_FIELDS}

    def save(self, path: str | Path) -> Path:
        """Atomically save RowKeyMap as compressed .npz sidecar."""
        return _atomic_savez(Path(path), self.to_arrays())

    @classmethod
    def load(cls, path: str | Path) -> RowKeyMap:
        """Load and validate a RowKeyMap from a .npz file."""
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            return cls.from_arrays({k: z[k] for k in z.files})

    def row_for_id(self, native_id: str) -> int:
        """Return embedding row index for native_id or raise KeyError."""
        return self._id_to_row[str(native_id)]

    def get_row(self, native_id: str) -> int | None:
        """Return embedding row index for native_id, or None if absent."""
        return self._id_to_row.get(str(native_id))

    def id_for_row(self, row_idx: int) -> str:
        """Return native_id for row_idx with strict bounds checking."""
        idx = _validate_index_bounds(row_idx, len(self))
        return str(self.native_ids[idx])

    def rows_for_ids(self, native_ids: Sequence[str]) -> np.ndarray:
        """Map a sequence of native_ids to an int64 array of row indices."""
        return np.asarray([self.row_for_id(k) for k in native_ids], dtype=np.int64)

    def ids_for_rows(self, row_idxs: Sequence[int] | np.ndarray) -> list[str]:
        """Map a sequence of row indices to native_ids."""
        return [self.id_for_row(int(i)) for i in row_idxs]

    def vector_for_id(self, native_id: str, matrix: np.ndarray) -> np.ndarray:
        """Return the embedding vector row corresponding to native_id."""
        if matrix.shape[0] != len(self):
            raise RowKeyError(
                f"Matrix rows {matrix.shape[0]} != key count {len(self)}."
            )
        return matrix[self.row_for_id(native_id)]

    def record_for_row(self, row_idx: int) -> dict[str, Any]:
        """Return plain metadata dict for one embedding row index."""
        idx = _validate_index_bounds(row_idx, len(self))
        return {
            "row_idx": idx,
            "native_id": str(self.native_ids[idx]),
            "config": str(self.configs[idx]),
            "split": str(self.splits[idx]),
            "split_idx": int(self.split_idxs[idx]),
            "global_idx": int(self.global_idxs[idx]),
            "source_key": str(self.source_keys[idx]),
            "content_hash": str(self.content_hashes[idx]),
        }

    def record_for_id(self, native_id: str) -> dict[str, Any]:
        """Return plain metadata dict for one native_id."""
        return self.record_for_row(self.row_for_id(native_id))

    def record_meta(self, row_idx: int) -> dict[str, Any]:
        """Return canonical metadata dict for one embedding row index."""
        return self.record_for_row(row_idx)

    def verify_content_hash(
        self,
        row_idx: int,
        *,
        text: str | None = None,
        image_bytes: bytes | None = None,
    ) -> bool:
        """Verify text/image content against stored content_hash for row_idx."""
        idx = _validate_index_bounds(row_idx, len(self))
        expected = str(self.content_hashes[idx]).strip()
        if not expected:
            return False
        actual = hash_row_content(
            text=text, image_bytes=image_bytes, prefix_len=len(expected)
        )
        return bool(actual) and actual == expected

    def resolve_batch(
        self, row_indices: Sequence[int] | np.ndarray
    ) -> list[dict[str, Any]]:
        """Resolve a batch of embedding row indices to metadata dicts."""
        return [self.record_meta(int(i)) for i in row_indices]

    def verify_against_embeddings(
        self, arrays: Mapping[str, np.ndarray]
    ) -> dict[str, Any]:
        """Verify lengths and coordinate alignment against embedding arrays."""
        checked = _check_vector_lengths(arrays, len(self))
        _check_coord_alignment(self, arrays)
        return {
            "ok": True,
            "n_rows": len(self),
            "checked_matrices": checked,
        }


def _load_key_map_for_embeddings(
    emb_path: Path, arrays: Mapping[str, np.ndarray], keys_path: Path | None
) -> RowKeyMap:
    """Resolve RowKeyMap from explicit path, inline NPZ keys, or sidecar."""
    if keys_path is not None:
        return RowKeyMap.load(keys_path)
    if {"native_ids", "splits", "split_idxs"} <= set(arrays.keys()):
        return RowKeyMap.from_arrays(arrays)
    sidecar = emb_path.parent / DEFAULT_ROW_KEYS_NAME
    if sidecar.exists():
        return RowKeyMap.load(sidecar)
    raise RowKeyError(
        f"No row key mapping found inline in {emb_path} or at {sidecar}."
    )


def load_embeddings_with_keys(
    emb_path: str | Path, keys_path: str | Path | None = None
) -> tuple[dict[str, np.ndarray], RowKeyMap]:
    """Load an embedding .npz alongside its verified RowKeyMap."""
    ep = Path(emb_path)
    with np.load(ep, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    kp = Path(keys_path) if keys_path is not None else None
    key_map = _load_key_map_for_embeddings(ep, arrays, kp)
    key_map.verify_against_embeddings(arrays)
    return arrays, key_map
