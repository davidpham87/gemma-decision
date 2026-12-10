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

    def contains(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> bool:
        return self.key_for(item, mode=mode) in self._key_to_idx

    def _insert_one_unlocked(self, key: str, vec_768: np.ndarray) -> int:
        if not self.has_768:
            raise RuntimeError(
                "Cannot insert 768d vectors into a compact_only (256d int8-only) reloaded InputCache."
            )
        v = np.ascontiguousarray(vec_768, dtype=np.float32).reshape(-1)
        if key in self._key_to_idx:
            idx = self._key_to_idx[key]
            self._vecs_768[idx] = v
            if self.store_256_int8:
                q, sc = compress_mrl(v, dim=256, quantize_int8=True)
                self._vecs_256_i8[idx] = q
                self._scales_256[idx] = float(sc[0])
            return idx

        idx = len(self._keys)
        self._key_to_idx[key] = idx
        self._keys.append(key)
        self._vecs_768.append(v)
        if self.store_256_int8:
            q, sc = compress_mrl(v, dim=256, quantize_int8=True)
            self._vecs_256_i8.append(q)
            self._scales_256.append(float(sc[0]))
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

    def get_or_embed(
        self,
        embedder: GemmaEmbedder | None,
        items: Sequence[str | MultimodalInput],
        mode: PromptMode = "cls",
        dim: int = 768,
        use_int8: bool = False,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Return contiguous `[N, dim]` float32 matrix, embedding only misses in one atomic commit."""
        if embedder is not None:
            self.verify_model_id(embedder.model_id)

        keys = [self.key_for(it, mode=mode) for it in items]
        miss_positions: list[tuple[int, str, str | MultimodalInput]] = []
        seen_miss_keys: dict[str, int] = {}
        unique_misses: list[tuple[str, str | MultimodalInput]] = []

        for pos, (it, key) in enumerate(zip(items, keys)):
            if key not in self._key_to_idx:
                if key not in seen_miss_keys:
                    seen_miss_keys[key] = len(unique_misses)
                    unique_misses.append((key, it))
                miss_positions.append((pos, key, it))

        if unique_misses:
            if embedder is None:
                raise KeyError(f"Cache miss for {len(unique_misses)} item(s) and no embedder was provided.")
            # Compute all embeddings BEFORE mutating cache state (all-or-nothing epochal transition)
            computed = [(k, embedder.embed_item(it, mode=mode)) for k, it in unique_misses]
            if not self.model_id:
                self.model_id = embedder.model_id
            self.put_vectors_batch(computed)

        indices = [self._key_to_idx[k] for k in keys]
        misses = len(miss_positions)
        hits = len(items) - misses
        mat = self.get_matrix_by_indices(indices, dim=dim, use_int8=use_int8)
        return mat, {"hits": hits, "misses": misses}

    def get_matrix_by_indices(
        self,
        indices: Sequence[int],
        dim: int = 768,
        use_int8: bool = False,
    ) -> np.ndarray:
        """Fast contiguous slice `[N, dim]` float32 from cached storage."""
        if len(indices) == 0:
            return np.zeros((0, dim), dtype=np.float32)

        idx_arr = np.asarray(indices, dtype=np.int64)
        if use_int8:
            if dim != 256 or not self.store_256_int8:
                raise ValueError("int8 cache storage requires dim=256 and store_256_int8=True.")
            if self._mat_256_i8_cache is None:
                self._mat_256_i8_cache = np.stack(self._vecs_256_i8, axis=0)
                self._scales_256_cache = np.asarray(self._scales_256, dtype=np.float32)
            assert self._scales_256_cache is not None
            return np.ascontiguousarray(
                dequantize_int8(self._mat_256_i8_cache[idx_arr], self._scales_256_cache[idx_arr]),
                dtype=np.float32,
            )

        if not self.has_768:
            raise ValueError("This InputCache was loaded as compact_only (256d int8); pass dim=256, use_int8=True.")
        if self._mat_768_cache is None:
            self._mat_768_cache = np.stack(self._vecs_768, axis=0)
        mat = self._mat_768_cache[idx_arr]
        if dim == 768:
            return np.ascontiguousarray(mat, dtype=np.float32)
        trunc, _ = compress_mrl(mat, dim=dim, quantize_int8=False)
        return np.ascontiguousarray(trunc, dtype=np.float32)

    def save(self, path: str | Path, compact_only: bool = False) -> Path:
        """Atomically persist cache to `<path>.npz` + `<path>.json`."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {}
        if not compact_only and self.has_768 and self._vecs_768:
            arrays["embs_768"] = np.stack(self._vecs_768, axis=0).astype(np.float32)
        if self.store_256_int8 and self._vecs_256_i8:
            arrays["embs_256_i8"] = np.stack(self._vecs_256_i8, axis=0).astype(np.int8)
            arrays["scales_256"] = np.asarray(self._scales_256, dtype=np.float32)

        _atomic_savez(npz_path, **arrays)
        meta = {
            "version": 1,
            "model_id": self.model_id,
            "store_256_int8": self.store_256_int8,
            "compact_only": compact_only or (not self.has_768),
            "keys": self._keys,
        }
        _atomic_write_text(meta_path, json.dumps(meta))
        return npz_path

    @classmethod
    def load(cls, path: str | Path) -> "InputCache":
        """Reload a persisted InputCache from disk in milliseconds."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npz = np.load(npz_path)

        cache = cls(
            store_256_int8=bool(meta.get("store_256_int8", "embs_256_i8" in npz)),
            model_id=str(meta.get("model_id", "")),
        )
        keys: list[str] = meta["keys"]
        cache._keys = list(keys)
        cache._key_to_idx = {k: i for i, k in enumerate(keys)}
        cache.has_768 = "embs_768" in npz
        if cache.has_768:
            arr768 = npz["embs_768"].astype(np.float32)
            cache._vecs_768 = [arr768[i] for i in range(len(keys))]
            cache._mat_768_cache = np.ascontiguousarray(arr768, dtype=np.float32)
        if "embs_256_i8" in npz:
            arr256 = npz["embs_256_i8"].astype(np.int8)
            sc256 = npz["scales_256"].astype(np.float32)
            cache._vecs_256_i8 = [arr256[i] for i in range(len(keys))]
            cache._scales_256 = [float(x) for x in sc256]
            cache._mat_256_i8_cache = np.ascontiguousarray(arr256, dtype=np.int8)
            cache._scales_256_cache = sc256
        return cache
