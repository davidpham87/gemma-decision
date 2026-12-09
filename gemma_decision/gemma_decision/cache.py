"""Content-addressed Input Embedding Cache for EmbeddingGemma 2.

Avoids re-running MediaPipe UniversalEmbedder across repeated schema iterations,
multiple schemas, or CEL threshold sweeps. Persists to disk as compressed `.npz`
plus a JSON manifest and supports both `768d fp32` and `256d int8` (`11.8x` smaller).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .embedder import (
    GemmaEmbedder,
    MultimodalInput,
    PromptMode,
    compress_mrl,
    dequantize_int8,
)


def _to_multimodal(item: str | MultimodalInput) -> MultimodalInput:
    return MultimodalInput(text=item) if isinstance(item, str) else item


class InputCache:
    """In-memory + disk-persisted cache of EmbeddingGemma 2 input embeddings.

    Keys are SHA-256 hashes of `(mode, text, image_bytes)`. Supports:
      - Automatic miss-only embedding via `get_or_embed(embedder, items, mode=...)`
      - Instant matrix extraction for fast NumPy BLAS inference (`get_matrix(...)`)
      - Lossless `768d fp32` AND compact `256d int8` persistence (`save()` / `load()`)
    """

    def __init__(
        self,
        store_256_int8: bool = True,
        model_id: str = "",
    ) -> None:
        self.store_256_int8 = store_256_int8
        self.model_id = model_id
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

    def key_for(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> str:
        return _to_multimodal(item).content_key(mode=mode)

    def contains(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> bool:
        return self.key_for(item, mode=mode) in self._key_to_idx

    def put_vector(self, key: str, vec_768: np.ndarray) -> int:
        """Insert a precomputed 768d float32 embedding under `key`."""
        v = np.ascontiguousarray(vec_768, dtype=np.float32).reshape(-1)
        if key in self._key_to_idx:
            idx = self._key_to_idx[key]
            self._vecs_768[idx] = v
            if self.store_256_int8:
                q, sc = compress_mrl(v, dim=256, quantize_int8=True)
                self._vecs_256_i8[idx] = q
                self._scales_256[idx] = float(sc[0])
            self._invalidate_arrays()
            return idx

        idx = len(self._keys)
        self._key_to_idx[key] = idx
        self._keys.append(key)
        self._vecs_768.append(v)
        if self.store_256_int8:
            q, sc = compress_mrl(v, dim=256, quantize_int8=True)
            self._vecs_256_i8.append(q)
            self._scales_256.append(float(sc[0]))
        self._invalidate_arrays()
        return idx

    def get_or_embed(
        self,
        embedder: GemmaEmbedder | None,
        items: Sequence[str | MultimodalInput],
        mode: PromptMode = "cls",
        dim: int = 768,
        use_int8: bool = False,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Return contiguous `[N, dim]` float32 matrix for `items`, embedding only cache misses.

        If `use_int8=True` and `dim=256`, reconstructs from the compact `256d int8` store.
        Returns `(matrix, stats)` where `stats = {"hits": ..., "misses": ...}`.
        """
        keys = [self.key_for(it, mode=mode) for it in items]
        hits = 0
        misses = 0
        indices: list[int] = []
        for it, key in zip(items, keys):
            if key in self._key_to_idx:
                hits += 1
                indices.append(self._key_to_idx[key])
            else:
                if embedder is None:
                    raise KeyError(f"Cache miss for key={key[:12]}... and no embedder was provided.")
                misses += 1
                vec = embedder.embed_item(it, mode=mode)
                indices.append(self.put_vector(key, vec))

        mat = self.get_matrix_by_indices(indices, dim=dim, use_int8=use_int8)
        return mat, {"hits": hits, "misses": misses}

    def get_matrix_by_indices(
        self,
        indices: Sequence[int],
        dim: int = 768,
        use_int8: bool = False,
    ) -> np.ndarray:
        """Fast contiguous slice `[N, dim]` float32 from cached storage."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        if use_int8:
            if dim != 256 or not self.store_256_int8:
                raise ValueError("int8 cache storage is configured for dim=256 with store_256_int8=True.")
            if self._mat_256_i8_cache is None:
                self._mat_256_i8_cache = np.stack(self._vecs_256_i8, axis=0)
                self._scales_256_cache = np.asarray(self._scales_256, dtype=np.float32)
            return np.ascontiguousarray(
                dequantize_int8(self._mat_256_i8_cache[idx_arr], self._scales_256_cache[idx_arr]),
                dtype=np.float32,
            )

        if self._mat_768_cache is None:
            self._mat_768_cache = np.stack(self._vecs_768, axis=0)
        mat = self._mat_768_cache[idx_arr]
        if dim == 768:
            return np.ascontiguousarray(mat, dtype=np.float32)
        trunc, _ = compress_mrl(mat, dim=dim, quantize_int8=False)
        return np.ascontiguousarray(trunc, dtype=np.float32)

    def save(self, path: str | Path, compact_only: bool = False) -> Path:
        """Persist cache to `<path>.npz` + `<path>.json` (or `.npz` if suffix provided)."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {}
        if not compact_only and self._vecs_768:
            arrays["embs_768"] = np.stack(self._vecs_768, axis=0).astype(np.float32)
        if self.store_256_int8 and self._vecs_256_i8:
            arrays["embs_256_i8"] = np.stack(self._vecs_256_i8, axis=0).astype(np.int8)
            arrays["scales_256"] = np.asarray(self._scales_256, dtype=np.float32)

        np.savez_compressed(npz_path, **arrays)
        meta = {
            "version": 1,
            "model_id": self.model_id,
            "store_256_int8": self.store_256_int8,
            "compact_only": compact_only,
            "keys": self._keys,
        }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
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
        if "embs_768" in npz:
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
