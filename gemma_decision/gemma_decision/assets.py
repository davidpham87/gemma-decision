"""Content-addressed relational AssetCache for multimodal APO & schema compilation.

Composes `InputCache` (768d fp32 + 256d int8 MRL vectors) with a relational
asset table mapping id / description / bytes_sha256 / bytes[opt] / path[opt].
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ._math import MultimodalInput, PromptMode
from .asset_types import (
    ExampleInput,
    ExampleRef,
    MediaAsset,
    asset_content_key,
    auto_asset_id,
    hash_bytes,
    merge_asset,
    normalize_example_ref,
    option_content_key,
)
from .cache import InputCache, _atomic_write_text

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder

__all__ = [
    "AssetCache", "MediaAsset", "ExampleRef", "ExampleInput",
    "hash_bytes", "asset_content_key", "option_content_key",
    "normalize_example_ref",
]


def _stat_path(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    st = resolved.stat()
    return str(resolved), int(st.st_mtime_ns), int(st.st_size)


class AssetCache:
    """Relational cache linking id/description/embedding/bytes[opt]/path[opt]."""

    def __init__(
        self,
        vectors: InputCache | None = None,
        store_256_int8: bool = True,
        model_id: str = "",
    ) -> None:
        self.vectors = (
            vectors if vectors is not None
            else InputCache(store_256_int8=store_256_int8, model_id=model_id)
        )
        self._by_id: dict[str, MediaAsset] = {}
        self._sig_to_id: dict[tuple[str | None, str | None], str] = {}
        self._bytes_sha_to_id: dict[str, str] = {}
        self._path_stat: dict[str, tuple[int, int, str]] = {}

    @property
    def model_id(self) -> str:
        return self.vectors.model_id

    def __len__(self) -> int:
        return len(self._by_id)

    def has_id(self, asset_id: str) -> bool:
        return asset_id in self._by_id

    def get(self, asset_id: str) -> MediaAsset:
        if asset_id not in self._by_id:
            raise KeyError(f"Unknown asset id: {asset_id!r}")
        return self._by_id[asset_id]

    def find_by_bytes(self, data: bytes) -> MediaAsset | None:
        aid = self._bytes_sha_to_id.get(hash_bytes(bytes(data)))
        return self._by_id.get(aid) if aid is not None else None

    def find_by_path(self, path: str | Path) -> MediaAsset | None:
        _, _, _, sha, _ = self._resolve_path_sha(path)
        aid = self._bytes_sha_to_id.get(sha)
        return self._by_id.get(aid) if aid is not None else None

    def _index_asset(self, asset: MediaAsset) -> MediaAsset:
        old = self._by_id.get(asset.id)
        if old is not None:
            old_sig = (old.description, old.bytes_sha256)
            if self._sig_to_id.get(old_sig) == asset.id:
                del self._sig_to_id[old_sig]
            if old.bytes_sha256 is not None and old.bytes_sha256 != asset.bytes_sha256:
                if self._bytes_sha_to_id.get(old.bytes_sha256) == asset.id:
                    del self._bytes_sha_to_id[old.bytes_sha256]
        self._by_id[asset.id] = asset
        if asset.description is not None or asset.bytes_sha256 is not None:
            self._sig_to_id[(asset.description, asset.bytes_sha256)] = asset.id
        if asset.bytes_sha256 is not None:
            self._bytes_sha_to_id.setdefault(asset.bytes_sha256, asset.id)
        if asset.path and asset.mtime_ns is not None and asset.size_bytes is not None and asset.bytes_sha256:
            self._path_stat[asset.path] = (asset.mtime_ns, asset.size_bytes, asset.bytes_sha256)
        return asset

    def _resolve_path_sha(
        self, path: str | Path
    ) -> tuple[str, int, int, str, bytes | None]:
        p_str, mtime, size = _stat_path(Path(path))
        cached = self._path_stat.get(p_str)
        if cached and cached[0] == mtime and cached[1] == size:
            return p_str, mtime, size, cached[2], None
        raw = Path(p_str).read_bytes()
        sha = hash_bytes(raw)
        self._path_stat[p_str] = (mtime, size, sha)
        return p_str, mtime, size, sha, raw

    def _extract_media_meta(
        self, image_bytes: bytes | None, path: str | Path | None
    ) -> tuple[bytes | None, str | None, tuple[str | None, int | None, int | None]]:
        raw = bytes(image_bytes) if image_bytes is not None else None
        sha = hash_bytes(raw) if raw is not None else None
        p_info: tuple[str | None, int | None, int | None] = (None, None, None)
        if path is not None:
            p_str, mtime, size, path_sha, loaded = self._resolve_path_sha(path)
            p_info = (p_str, mtime, size)
            if sha is None:
                sha, raw = path_sha, loaded
            elif sha != path_sha:
                raise ValueError("image_bytes do not match bytes at path.")
        return raw, sha, p_info

    def _build_asset(
        self, aid: str | None, description: str | None,
        raw: bytes | None, sha: str | None,
        p_info: tuple[str | None, int | None, int | None], keep_bytes: bool,
    ) -> MediaAsset:
        sig_id = None if (description is None and sha is None) else self._sig_to_id.get((description, sha))
        resolved_id = aid or sig_id or auto_asset_id(description, sha)
        return MediaAsset(
            id=resolved_id, description=description, bytes_sha256=sha,
            image_bytes=raw if keep_bytes else None,
            path=p_info[0], mtime_ns=p_info[1], size_bytes=p_info[2],
        )

    def register(
        self, id: str | None = None, description: str | None = None,
        image_bytes: bytes | None = None, path: str | Path | None = None,
        embedding: np.ndarray | None = None, mode: PromptMode = "cls",
        keep_bytes: bool = False,
    ) -> MediaAsset:
        """Register or enrich an asset record and optional embedding vector."""
        raw, sha, p_info = self._extract_media_meta(image_bytes, path)
        if description is None and sha is None and not (id and embedding is not None):
            raise ValueError("Asset requires description, image_bytes, path, or id+embedding.")
        asset = self._build_asset(id, description, raw, sha, p_info, keep_bytes)
        self._index_asset(asset)
        if embedding is not None:
            self.vectors.put_vector(asset.content_key(mode=mode), embedding)
        return asset

    def _find_existing_id(
        self, description: str | None, sha: str | None
    ) -> str | None:
        existing_id = self._sig_to_id.get((description, sha))
        if existing_id is None and description is None and sha is not None:
            return self._bytes_sha_to_id.get(sha)
        return existing_id

    def _resolve_ref(self, ref: ExampleRef) -> tuple[MediaAsset, bytes | None]:
        if ref.id and ref.image_bytes is None and ref.path is None:
            if ref.description is None:
                asset = self.get(ref.id)
                return asset, asset.image_bytes
        raw, sha, p_info = self._extract_media_meta(ref.image_bytes, ref.path)
        existing_id = self._find_existing_id(ref.description, sha)
        if existing_id is not None:
            merged = merge_asset(
                self._by_id[existing_id], ref.description, raw, p_info, False
            )
            return self._index_asset(merged), raw
        asset = self._build_asset(ref.id, ref.description, raw, sha, p_info, False)
        return self._index_asset(asset), raw

    def resolve_example(self, item: ExampleInput) -> tuple[MediaAsset, bytes | None]:
        """Resolve an ID, bytes, Path, text, or ref into (MediaAsset, raw)."""
        if isinstance(item, str) and item in self._by_id:
            asset = self._by_id[item]
            return asset, asset.image_bytes
        return self._resolve_ref(normalize_example_ref(item))

    def _to_embed_input(self, asset: MediaAsset, raw: bytes | None) -> MultimodalInput:
        img = raw if raw is not None else asset.image_bytes
        if img is None and asset.path is not None:
            img = Path(asset.path).read_bytes()
        if asset.bytes_sha256 is not None and img is None:
            raise KeyError(f"Cache miss for asset {asset.id!r} without bytes/path.")
        return MultimodalInput(
            text=asset.description, image_bytes=img, item_id=asset.id
        )

    def _collect_misses(
        self,
        resolved: Sequence[tuple[MediaAsset, bytes | None]],
        keys: Sequence[str],
    ) -> tuple[list[tuple[str, MediaAsset, bytes | None]], int]:
        seen: set[str] = set()
        unique: list[tuple[str, MediaAsset, bytes | None]] = []
        total_misses = 0
        for (asset, raw), key in zip(resolved, keys):
            if self.vectors.index_of(key) is None:
                total_misses += 1
                if key not in seen:
                    seen.add(key)
                    unique.append((key, asset, raw))
        return unique, total_misses

    def _commit_misses(
        self, embedder: GemmaEmbedder | None,
        unique_misses: Sequence[tuple[str, MediaAsset, bytes | None]],
        mode: PromptMode,
    ) -> None:
        if not unique_misses:
            return
        if embedder is None:
            raise KeyError(f"AssetCache miss ({len(unique_misses)}) without embedder.")
        computed = [
            (k, embedder.embed_item(self._to_embed_input(a, r), mode=mode))
            for k, a, r in unique_misses
        ]
        if not self.vectors.model_id:
            self.vectors.model_id = embedder.model_id
        self.vectors.put_vectors_batch(computed)

    def _require_index(self, key: str) -> int:
        idx = self.vectors.index_of(key)
        if idx is None:
            raise KeyError(f"Missing vector index for key {key!r}")
        return idx

    def get_or_embed_examples(
        self, embedder: GemmaEmbedder | None, items: Sequence[ExampleInput],
        mode: PromptMode = "cls", dim: int = 768, use_int8: bool = False,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Resolve examples by ID/bytes/path, embed misses, return [N, D]."""
        if embedder is not None:
            self.vectors.verify_model_id(embedder.model_id)
        resolved = [self.resolve_example(it) for it in items]
        keys = [asset.content_key(mode=mode) for asset, _ in resolved]
        unique, misses = self._collect_misses(resolved, keys)
        self._commit_misses(embedder, unique, mode)
        indices = [self._require_index(k) for k in keys]
        mat = self.vectors.get_matrix_by_indices(indices, dim=dim, use_int8=use_int8)
        stats = {"hits": len(items) - misses, "misses": misses, "unique_misses": len(unique)}
        return mat, stats

    def get_or_embed_option(
        self, embedder: GemmaEmbedder | None, text: str,
        title: str = "none", dim: int = 768,
    ) -> tuple[np.ndarray, bool]:
        """Return cached zero-shot option vector and hit boolean."""
        if embedder is not None:
            self.vectors.verify_model_id(embedder.model_id)
        key = option_content_key(text=text, title=title)
        idx = self.vectors.index_of(key)
        if idx is not None:
            return self.vectors.get_matrix_by_indices([idx], dim=dim)[0], True
        if embedder is None:
            raise KeyError(f"Option cache miss for {text!r} without embedder.")
        vec768 = embedder.embed_option(text, title=title)
        if not self.vectors.model_id:
            self.vectors.model_id = embedder.model_id
        new_idx = self.vectors.put_vector(key, vec768)
        return self.vectors.get_matrix_by_indices([new_idx], dim=dim)[0], False

    def save(
        self, path: str | Path, compact_only: bool = False,
        include_bytes: bool = False,
    ) -> Path:
        """Persist embeddings + relational asset table atomically to disk."""
        npz_path = self.vectors.save(path, compact_only=compact_only)
        assets_path = npz_path.with_suffix(".assets.json")
        assets = [a.to_dict(include_bytes=include_bytes) for a in self._by_id.values()]
        _atomic_write_text(assets_path, json.dumps({"version": 1, "assets": assets}, indent=2))
        return npz_path

    @classmethod
    def load(cls, path: str | Path) -> "AssetCache":
        """Reload embeddings + relational asset table from disk in <2 ms."""
        vectors = InputCache.load(path)
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        assets_path = npz_path.with_suffix(".assets.json")
        cache = cls(vectors=vectors)
        if assets_path.exists():
            raw = json.loads(assets_path.read_text(encoding="utf-8"))
            for item in raw.get("assets", []):
                cache._index_asset(MediaAsset.from_dict(item))
        return cache
