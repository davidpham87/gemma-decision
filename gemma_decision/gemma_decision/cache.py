"""Content-addressed Input Embedding Cache for EmbeddingGemma 2 (zero MediaPipe imports).

Fixes & Hickey decomplecting:
  - Pure value-store dependency: imports only `_math` + `numpy`, zero MediaPipe dependency.
  - Explicit `has_768` invariant so `compact_only=True` reloaded caches never corrupt indices.
  - Atomic batch commit in `get_or_embed` (embeds all misses first, then commits once — no half-state,
    no O(N^2) matrix restacking).
  - Automatic `model_id` provenance stamping & mismatch guard.
  - Atomic disk writes via temp file + `os.replace`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ._math import MultimodalInput, PromptMode, compress_mrl, dequantize_int8

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder


def _to_multimodal(item: str | MultimodalInput) -> MultimodalInput:
    return MultimodalInput(text=item) if isinstance(item, str) else item


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


class InputCache:
    """In-memory + disk-persisted cache of EmbeddingGemma 2 input embeddings."""

    def __init__(
        self,
        store_256_int8: bool = True,
        model_id: str = "",
    ) -> None:
        self.store_256_int8 = store_256_int8
        self.model_id = model_id
        self.has_768 = True
        self._key_to_idx: dict[str, int] = {}
        self._keys: list[str] = []
        self._vecs_768: list[np.ndarray] = []
        self._vecs_256_i8: list[np.ndarray] = []
        self._scales_256: list[float] = []
        self._mat_768_cache: np.ndarray | None = None
        self._mat_256_i8_cache: np.ndarray | None = None
        self._scales_256_cache: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._keys)

    def _invalidate_arrays(self) -> None:
        self._mat_768_cache = None
        self._mat_256_i8_cache = None
        self._scales_256_cache = None

    def verify_model_id(self, expected_model_id: str) -> None:
        """Raise ValueError if both cache and caller specify incompatible model IDs."""
        if self.model_id and expected_model_id and self.model_id != expected_model_id:
            raise ValueError(
                f"Model provenance mismatch: InputCache has model_id={self.model_id!r}, "
                f"but caller expects {expected_model_id!r}."
            )

    def key_for(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> str:
        return _to_multimodal(item).content_key(mode=mode)

    def index_of(self, key: str) -> int | None:
        """Return the integer row index for `key`, or None if absent."""
        return self._key_to_idx.get(key)

    def contains(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> bool:
        return self.key_for(item, mode=mode) in self._key_to_idx

    def _set_256_slot(self, idx: int, v: np.ndarray, append: bool) -> None:
        if not self.store_256_int8:
            return
        q, sc = compress_mrl(v, dim=256, quantize_int8=True)
        if append:
            self._vecs_256_i8.append(q)
            self._scales_256.append(float(sc[0]))
        else:
            self._vecs_256_i8[idx] = q
            self._scales_256[idx] = float(sc[0])

    def _insert_one_unlocked(self, key: str, vec_768: np.ndarray) -> int:
        if not self.has_768:
            raise RuntimeError("Cannot insert 768d into compact_only InputCache.")
        v = np.ascontiguousarray(vec_768, dtype=np.float32).reshape(-1)
        if key in self._key_to_idx:
            idx = self._key_to_idx[key]
            self._vecs_768[idx] = v
            self._set_256_slot(idx, v, append=False)
            return idx
        idx = len(self._keys)
        self._key_to_idx[key] = idx
        self._keys.append(key)
        self._vecs_768.append(v)
        self._set_256_slot(idx, v, append=True)
        return idx

    def put_vector(self, key: str, vec_768: np.ndarray) -> int:
        """Insert a single precomputed 768d float32 embedding under `key`."""
        idx = self._insert_one_unlocked(key, vec_768)
        self._invalidate_arrays()
        return idx

    def put_vectors_batch(self, items: Sequence[tuple[str, np.ndarray]]) -> list[int]:
        """Commit a batch of `(key, vec_768)` entries with a single cache invalidation."""
        indices = [self._insert_one_unlocked(k, v) for k, v in items]
        if items:
            self._invalidate_arrays()
        return indices

    def _plan_misses(
        self, items: Sequence[str | MultimodalInput], keys: Sequence[str]
    ) -> tuple[list[tuple[str, str | MultimodalInput]], int]:
        seen: set[str] = set()
        unique: list[tuple[str, str | MultimodalInput]] = []
        misses = 0
        for it, key in zip(items, keys):
            if key not in self._key_to_idx:
                misses += 1
                if key not in seen:
                    seen.add(key)
                    unique.append((key, it))
        return unique, misses

    def get_or_embed(
        self, embedder: GemmaEmbedder | None, items: Sequence[str | MultimodalInput],
        mode: PromptMode = "cls", dim: int = 768, use_int8: bool = False,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Return contiguous `[N, dim]` float32 matrix, embedding misses atomically."""
        if embedder is not None:
            self.verify_model_id(embedder.model_id)
        keys = [self.key_for(it, mode=mode) for it in items]
        unique, misses = self._plan_misses(items, keys)
        if unique:
            if embedder is None:
                raise KeyError(f"Cache miss for {len(unique)} item(s) without embedder.")
            computed = [(k, embedder.embed_item(it, mode=mode)) for k, it in unique]
            if not self.model_id:
                self.model_id = embedder.model_id
            self.put_vectors_batch(computed)
        mat = self.get_matrix_by_indices([self._key_to_idx[k] for k in keys], dim=dim, use_int8=use_int8)
        return mat, {"hits": len(items) - misses, "misses": misses}

    def _slice_int8(self, idx_arr: np.ndarray, dim: int) -> np.ndarray:
        if dim != 256 or not self.store_256_int8:
            raise ValueError("int8 cache storage requires dim=256 and store_256_int8=True.")
        if self._mat_256_i8_cache is None:
            self._mat_256_i8_cache = np.stack(self._vecs_256_i8, axis=0)
            self._scales_256_cache = np.asarray(self._scales_256, dtype=np.float32)
        assert self._scales_256_cache is not None
        deq = dequantize_int8(self._mat_256_i8_cache[idx_arr], self._scales_256_cache[idx_arr])
        return np.ascontiguousarray(deq, dtype=np.float32)

    def get_matrix_by_indices(
        self, indices: Sequence[int], dim: int = 768, use_int8: bool = False,
    ) -> np.ndarray:
        """Fast contiguous slice `[N, dim]` float32 from cached storage."""
        if len(indices) == 0:
            return np.zeros((0, dim), dtype=np.float32)
        idx_arr = np.asarray(indices, dtype=np.int64)
        if use_int8:
            return self._slice_int8(idx_arr, dim)
        if not self.has_768:
            raise ValueError("InputCache is compact_only (256d int8); pass dim=256, use_int8=True.")
        if self._mat_768_cache is None:
            self._mat_768_cache = np.stack(self._vecs_768, axis=0)
        mat = self._mat_768_cache[idx_arr]
        if dim == 768:
            return np.ascontiguousarray(mat, dtype=np.float32)
        trunc, _ = compress_mrl(mat, dim=dim, quantize_int8=False)
        return np.ascontiguousarray(trunc, dtype=np.float32)

    @classmethod
    def from_compact_256_int8(
        cls,
        keys: Sequence[str],
        vecs_256_i8: Sequence[np.ndarray],
        scales_256: Sequence[float],
        model_id: str = "",
    ) -> "InputCache":
        """Construct a compact_only (256d int8) InputCache from pre-quantized vectors."""
        if not (len(keys) == len(vecs_256_i8) == len(scales_256)):
            raise ValueError("keys, vecs_256_i8, and scales_256 must have equal length.")
        ic = cls(store_256_int8=True, model_id=model_id)
        ic.has_768 = False
        ic._keys = list(keys)
        ic._key_to_idx = {k: i for i, k in enumerate(keys)}
        ic._vecs_256_i8 = [np.ascontiguousarray(v, dtype=np.int8) for v in vecs_256_i8]
        ic._scales_256 = [float(s) for s in scales_256]
        ic._invalidate_arrays()
        return ic

    def save(self, path: str | Path, compact_only: bool = False) -> Path:
        """Atomically persist cache to `<path>.npz` + `<path>.json`."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        if not compact_only and self.has_768 and self._vecs_768:
            arrays["embs_768"] = np.stack(self._vecs_768, axis=0).astype(np.float32)
        if self.store_256_int8 and self._vecs_256_i8:
            arrays["embs_256_i8"] = np.stack(self._vecs_256_i8, axis=0).astype(np.int8)
            arrays["scales_256"] = np.asarray(self._scales_256, dtype=np.float32)
        _atomic_savez(npz_path, **arrays)
        meta = {
            "version": 1, "model_id": self.model_id, "keys": self._keys,
            "store_256_int8": self.store_256_int8,
            "compact_only": compact_only or (not self.has_768),
        }
        _atomic_write_text(npz_path.with_suffix(".json"), json.dumps(meta))
        return npz_path

    def _populate_loaded_arrays(self, npz: Any, n_keys: int) -> None:
        self.has_768 = "embs_768" in npz
        if self.has_768:
            arr768 = npz["embs_768"].astype(np.float32)
            self._vecs_768 = [arr768[i] for i in range(n_keys)]
            self._mat_768_cache = np.ascontiguousarray(arr768, dtype=np.float32)
        if "embs_256_i8" in npz:
            arr256 = npz["embs_256_i8"].astype(np.int8)
            sc256 = npz["scales_256"].astype(np.float32)
            self._vecs_256_i8 = [arr256[i] for i in range(n_keys)]
            self._scales_256 = [float(x) for x in sc256]
            self._mat_256_i8_cache = np.ascontiguousarray(arr256, dtype=np.int8)
            self._scales_256_cache = sc256

    @classmethod
    def load(cls, path: str | Path) -> "InputCache":
        """Reload a persisted InputCache from disk in milliseconds."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as npz:
            cache = cls(
                store_256_int8=bool(meta.get("store_256_int8", "embs_256_i8" in npz)),
                model_id=str(meta.get("model_id", "")),
            )
            keys: list[str] = meta["keys"]
            cache._keys = list(keys)
            cache._key_to_idx = {k: i for i, k in enumerate(keys)}
            cache._populate_loaded_arrays(npz, len(keys))
            return cache
