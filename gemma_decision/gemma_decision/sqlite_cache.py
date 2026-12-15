"""Managed L1-RAM + L2-SQLite relational cache for text, images, options, and batches.

Zero top-level MediaPipe imports. Persists embeddings, asset metadata, optional
image blobs, and packed/shuffled `DatasetBatch` slabs across runs via WAL SQLite.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ._math import EmbeddingDtype, MultimodalInput, PromptMode, validate_embedding_dtype
from ._sqlite_io import (
    DEFAULT_CACHE_DB, StoredEmbedding, decode_vector_matrix, default_cache_db_path,
    encode_slab_data, entry_is_better_or_equal, entry_satisfies, fetch_blob, fetch_distinct_model_id,
    fetch_embeddings_batch, fetch_export_rows, load_assets_meta, make_slab_key, max_store_spec,
    open_sqlite_conn, populate_input_cache_from_rows, prepare_embedding_entry, prune_embeddings_lru,
    query_db_stats, read_slab, upsert_asset, upsert_embeddings_batch, write_slab,
)
from .asset_types import (
    DatasetBatch, ExampleInput, ExampleRef, MediaAsset, auto_asset_id,
    hash_bytes, merge_asset, normalize_example_ref, option_content_key,
)
from .cache import InputCache

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder

__all__ = ["DEFAULT_CACHE_DB", "default_cache_db_path", "SqliteAssetCache",
           "open_managed_cache", "clear_managed_cache_pool"]


class SqliteAssetCache:
    """Managed L1-RAM + L2-SQLite relational cache for text, image, and option vectors."""

    def __init__(
        self, db_path: str | Path | None = None, model_id: str = "", store_256_int8: bool = True,
        store_bytes: bool = False, embedding_dim: int = 256, embedding_dtype: EmbeddingDtype = "int8",
    ) -> None:
        if embedding_dim < 1 or embedding_dim > 768:
            raise ValueError(f"embedding_dim must be in [1, 768], got {embedding_dim}")
        self.embedding_dim = int(embedding_dim)
        self.embedding_dtype = validate_embedding_dtype(embedding_dtype)
        self._db_target = self._resolve_db_target(db_path)
        self._model_id, self.store_256_int8, self.store_bytes = model_id, store_256_int8, store_bytes
        self._lock = threading.RLock()
        self._conn = open_sqlite_conn(self._db_target)
        self._closed = False
        self._init_l1()

    @staticmethod
    def _resolve_db_target(db_path: str | Path | None) -> str:
        if db_path is None or str(db_path) == "auto":
            return str(default_cache_db_path())
        return ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).expanduser().resolve())

    def _resolve_read_spec(self, dim: int | None, dtype: EmbeddingDtype | None, use_int8: bool) -> tuple[int, EmbeddingDtype]:
        eff_dim = self.embedding_dim if dim is None else int(dim)
        eff_dtype: EmbeddingDtype = validate_embedding_dtype(dtype) if dtype is not None else ("int8" if use_int8 else self.embedding_dtype)
        return eff_dim, eff_dtype

    def _init_l1(self) -> None:
        self._by_id: dict[str, MediaAsset] = {}
        self._sig_to_id: dict[tuple[str | None, str | None], str] = {}
        self._bytes_sha_to_id: dict[str, str] = {}
        self._path_stat: dict[str, tuple[int, int, str]] = {}
        self._vec_l1: dict[tuple[str, str], StoredEmbedding] = {}
        for asset in load_assets_meta(self._conn):
            self._index_asset(asset)

    @property
    def db_path(self) -> str:
        return self._db_target

    @property
    def model_id(self) -> str:
        return self._model_id

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_id)

    def __enter__(self) -> "SqliteAssetCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def verify_model_id(self, expected_model_id: str) -> None:
        """Raise ValueError if both cache and caller specify incompatible model IDs."""
        if self._model_id and expected_model_id and self._model_id != expected_model_id:
            raise ValueError(f"Model mismatch: cache={self._model_id!r}, caller={expected_model_id!r}.")

    def _effective_model_id(self, embedder: GemmaEmbedder | None) -> str:
        if self._model_id:
            return self._model_id
        if embedder is not None:
            return embedder.model_id
        with self._lock:
            return fetch_distinct_model_id(self._conn)

    def has_id(self, asset_id: str) -> bool:
        with self._lock:
            return asset_id in self._by_id

    def get(self, asset_id: str) -> MediaAsset:
        with self._lock:
            if asset_id not in self._by_id:
                raise KeyError(f"Unknown asset id: {asset_id!r}")
            return self._by_id[asset_id]

    def find_by_bytes(self, data: bytes) -> MediaAsset | None:
        sha = hash_bytes(bytes(data))
        with self._lock:
            aid = self._bytes_sha_to_id.get(sha)
            return self._by_id.get(aid) if aid is not None else None

    def find_by_path(self, path: str | Path) -> MediaAsset | None:
        _, _, _, sha, _ = self._resolve_path_sha(path)
        with self._lock:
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

    def _resolve_path_sha(self, path: str | Path) -> tuple[str, int, int, str, bytes | None]:
        resolved = Path(path).resolve()
        st = resolved.stat()
        p_str, mtime, size = str(resolved), int(st.st_mtime_ns), int(st.st_size)
        with self._lock:
            cached = self._path_stat.get(p_str)
            if cached and cached[0] == mtime and cached[1] == size:
                return p_str, mtime, size, cached[2], None
        raw = Path(p_str).read_bytes()
        sha = hash_bytes(raw)
        with self._lock:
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
        self, aid: str | None, description: str | None, raw: bytes | None,
        sha: str | None, p_info: tuple[str | None, int | None, int | None], keep_bytes: bool,
    ) -> MediaAsset:
        sig_id = None if (description is None and sha is None) else self._sig_to_id.get((description, sha))
        resolved = aid or sig_id or auto_asset_id(description, sha)
        return MediaAsset(
            id=resolved, description=description, bytes_sha256=sha,
            image_bytes=raw if keep_bytes else None,
            path=p_info[0], mtime_ns=p_info[1], size_bytes=p_info[2],
        )

    def register(
        self, id: str | None = None, description: str | None = None,
        image_bytes: bytes | None = None, path: str | Path | None = None,
        embedding: np.ndarray | None = None, mode: PromptMode = "cls",
        keep_bytes: bool | None = None,
    ) -> MediaAsset:
        """Register/enrich an asset in L1 + SQLite and store optional embedding."""
        keep = self.store_bytes if keep_bytes is None else keep_bytes
        raw, sha, p_info = self._extract_media_meta(image_bytes, path)
        if description is None and sha is None and not (id and embedding is not None):
            raise ValueError("Asset requires description, image_bytes, path, or id+embedding.")
        with self._lock:
            asset = self._build_asset(id, description, raw, sha, p_info, keep)
            self._persist_registered(asset, raw if keep else None, embedding, mode)
        return asset

    def _persist_registered(
        self, asset: MediaAsset, blob: bytes | None,
        embedding: np.ndarray | None, mode: PromptMode,
    ) -> None:
        now = time.time()
        self._index_asset(asset)
        with self._conn:
            upsert_asset(self._conn, asset, now, blob)
            if embedding is not None:
                mid = self._effective_model_id(None)
                key = asset.content_key(mode=mode)
                l1, sql_row = prepare_embedding_entry(
                    embedding, self.embedding_dim, self.embedding_dtype, self.store_256_int8
                )
                upsert_embeddings_batch(self._conn, mid, mode, [(key, sql_row)], now)
                if entry_is_better_or_equal(l1, self._vec_l1.get((mid, key))):
                    self._vec_l1[(mid, key)] = l1

    def _find_existing_id(self, description: str | None, sha: str | None) -> str | None:
        eid = self._sig_to_id.get((description, sha))
        if eid is None and description is None and sha is not None:
            return self._bytes_sha_to_id.get(sha)
        return eid

    def resolve_example(self, item: ExampleInput) -> tuple[MediaAsset, bytes | None]:
        """Resolve an ID, bytes, Path, text, or ref into `(MediaAsset, raw)`."""
        if isinstance(item, str):
            with self._lock:
                if item in self._by_id:
                    return self._by_id[item], self._by_id[item].image_bytes
        ref = normalize_example_ref(item)
        if ref.embedding is not None:
            raise TypeError("Direct ndarray embeddings must use register(id=..., embedding=...) or CompiledSchema.")
        if ref.id and ref.image_bytes is None and ref.path is None and ref.description is None:
            a = self.get(ref.id)
            return a, a.image_bytes
        raw, sha, p_info = self._extract_media_meta(ref.image_bytes, ref.path)
        with self._lock:
            eid = self._find_existing_id(ref.description, sha)
            if eid is not None:
                return self._index_asset(merge_asset(self._by_id[eid], ref.description, raw, p_info, False)), raw
            return self._index_asset(self._build_asset(ref.id, ref.description, raw, sha, p_info, False)), raw

    def _to_embed_input(self, asset: MediaAsset, raw: bytes | None) -> MultimodalInput:
        img = raw if raw is not None else asset.image_bytes
        if img is None and asset.path is not None and Path(asset.path).exists():
            img = Path(asset.path).read_bytes()
        if img is None and asset.bytes_sha256 is not None:
            with self._lock:
                img = fetch_blob(self._conn, asset.bytes_sha256)
        if asset.bytes_sha256 is not None and img is None:
            raise KeyError(f"Cache miss for asset {asset.id!r} without bytes/path.")
        return MultimodalInput(text=asset.description, image_bytes=img, item_id=asset.id)

    def _merge_l2_hits(
        self, mid: str, miss: Sequence[str], req_dim: int,
        req_dtype: EmbeddingDtype, has_embedder: bool,
        hits: dict[str, StoredEmbedding],
    ) -> int:
        if not miss:
            return 0
        db_rows = fetch_embeddings_batch(self._conn, mid, miss)
        for k, row in db_rows.items():
            if entry_is_better_or_equal(row, self._vec_l1.get((mid, k))):
                self._vec_l1[(mid, k)] = row
            if entry_satisfies(row, req_dim, req_dtype, has_embedder):
                hits[k] = row
        return sum(1 for k in miss if k in hits)

    def _lookup_hits(
        self, mid: str, keys: Sequence[str], req_dim: int,
        req_dtype: EmbeddingDtype, has_embedder: bool,
    ) -> tuple[dict[str, StoredEmbedding], int, int]:
        hits: dict[str, StoredEmbedding] = {}
        miss: list[str] = []
        with self._lock:
            for k in keys:
                e = self._vec_l1.get((mid, k))
                if e is not None and entry_satisfies(e, req_dim, req_dtype, has_embedder):
                    hits[k] = e
                else:
                    miss.append(k)
            l2_hits = self._merge_l2_hits(mid, miss, req_dim, req_dtype, has_embedder, hits)
        return hits, len(keys) - len(miss), l2_hits

    @staticmethod
    def _collect_true_misses(
        resolved: Sequence[tuple[MediaAsset, bytes | None]],
        keys: Sequence[str], hits: dict[str, StoredEmbedding],
    ) -> tuple[list[tuple[str, MediaAsset, bytes | None]], int]:
        seen: set[str] = set()
        unique: list[tuple[str, MediaAsset, bytes | None]] = []
        misses = 0
        for (asset, raw), key in zip(resolved, keys):
            if key not in hits:
                misses += 1
                if key not in seen:
                    seen.add(key)
                    unique.append((key, asset, raw))
        return unique, misses

    def _store_batch_db(
        self, mid: str, mode: PromptMode, assets: Sequence[tuple[MediaAsset, bytes | None]],
        rows: Sequence[tuple[str, tuple[Any, ...]]], bind_mid: str,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            for a, r in assets:
                upsert_asset(self._conn, a, now, r if self.store_bytes else None)
            upsert_embeddings_batch(self._conn, mid, mode, rows, now)
            if not self._model_id:
                self._model_id = bind_mid

    def _commit_misses(
        self, embedder: GemmaEmbedder | None, mid: str, mode: PromptMode,
        unique: Sequence[tuple[str, MediaAsset, bytes | None]], store_dim: int, store_dtype: EmbeddingDtype,
    ) -> dict[str, StoredEmbedding]:
        if not unique:
            return {}
        if embedder is None:
            raise KeyError(f"SqliteAssetCache miss ({len(unique)}) without embedder.")
        prep = [(k, a, r, *prepare_embedding_entry(
            embedder.embed_item(self._to_embed_input(a, r), mode=mode), store_dim, store_dtype, self.store_256_int8
        )) for k, a, r in unique]
        self._store_batch_db(mid, mode, [(a, r) for _, a, r, _, _ in prep], [(k, sr) for k, _, _, _, sr in prep], embedder.model_id)
        with self._lock:
            for k, _, _, l1, _ in prep:
                if entry_is_better_or_equal(l1, self._vec_l1.get((mid, k))):
                    self._vec_l1[(mid, k)] = l1
        return {k: l1 for k, _, _, l1, _ in prep}

    def _embed_examples_core(
        self, embedder: GemmaEmbedder | None, items: Sequence[ExampleInput], mode: PromptMode,
        dim: int | None, use_int8: bool, dtype: EmbeddingDtype | None,
    ) -> tuple[np.ndarray, dict[str, int], list[StoredEmbedding]]:
        if embedder is not None:
            self.verify_model_id(embedder.model_id)
        d, dt = self._resolve_read_spec(dim, dtype, use_int8)
        mid, has_emb = self._effective_model_id(embedder), embedder is not None
        resolved = [self.resolve_example(it) for it in items]
        keys = [asset.content_key(mode=mode) for asset, _ in resolved]
        hits, l1_hits, l2_hits = self._lookup_hits(mid, keys, d, dt, has_emb)
        unique, misses = self._collect_true_misses(resolved, keys, hits)
        sd, sdt = max_store_spec(self.embedding_dim, self.embedding_dtype, d, dt)
        merged = {**hits, **self._commit_misses(embedder, mid, mode, unique, sd, sdt)}
        entries = [merged[k] for k in keys]
        stats = {"hits": l1_hits + l2_hits, "l1_hits": l1_hits, "l2_hits": l2_hits,
                 "misses": misses, "unique_misses": len(unique)}
        return decode_vector_matrix(entries, d, dt), stats, entries

    def get_or_embed_examples(
        self, embedder: GemmaEmbedder | None, items: Sequence[ExampleInput], mode: PromptMode = "cls",
        dim: int | None = None, use_int8: bool = False, dtype: EmbeddingDtype | None = None,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Resolve examples by ID/bytes/path/text, check L1->L2 SQLite, embed misses."""
        mat, stats, _ = self._embed_examples_core(embedder, items, mode, dim, use_int8, dtype)
        return mat, stats

    def get_or_embed_option(
        self, embedder: GemmaEmbedder | None, text: str, title: str = "none",
        dim: int | None = None, dtype: EmbeddingDtype | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Return cached zero-shot option vector from L1/SQLite and hit boolean."""
        if embedder is not None:
            self.verify_model_id(embedder.model_id)
        d, dt = self._resolve_read_spec(dim, dtype, False)
        mid, key = self._effective_model_id(embedder), option_content_key(text, title)
        hits, _, _ = self._lookup_hits(mid, [key], d, dt, embedder is not None)
        if key in hits:
            return decode_vector_matrix([hits[key]], d, dt)[0], True
        if embedder is None:
            raise KeyError(f"Option cache miss for {text!r} without embedder.")
        sd, sdt = max_store_spec(self.embedding_dim, self.embedding_dtype, d, dt)
        l1, sql_row = prepare_embedding_entry(embedder.embed_option(text, title=title), sd, sdt, self.store_256_int8)
        self._store_batch_db(mid, "option", (), [(key, sql_row)], embedder.model_id)
        with self._lock:
            self._vec_l1[(mid, key)] = l1 if entry_is_better_or_equal(l1, self._vec_l1.get((mid, key))) else self._vec_l1[(mid, key)]
        return decode_vector_matrix([l1], d, dt)[0], False

    def get_rows_from_db_only(
        self, keys: Sequence[str], model_id: str = "", dim: int | None = None,
        use_int8: bool = False, dtype: EmbeddingDtype | None = None,
    ) -> np.ndarray:
        """Bypass L1 RAM and fetch per-row vectors directly from SQLite."""
        d, dt = self._resolve_read_spec(dim, dtype, use_int8)
        mid = model_id or self._effective_model_id(None)
        with self._lock:
            rows = fetch_embeddings_batch(self._conn, mid, keys)
        if len(rows) < len(set(keys)):
            raise KeyError("Missing keys in SQLite embeddings table.")
        return decode_vector_matrix([rows[k] for k in keys], d, dt)

    def _fast_id_for(self, item: ExampleInput) -> str:
        if isinstance(item, str):
            with self._lock:
                if item in self._by_id:
                    return item
        return self.resolve_example(item)[0].id

    def _materialize_one_mode(
        self, embedder: GemmaEmbedder | None, items: Sequence[ExampleInput],
        id_list: Sequence[str], perm: np.ndarray | None, mode: PromptMode,
        dim: int, dtype: EmbeddingDtype, shuffle_seed: int | None, slab_name: str | None,
    ) -> tuple[tuple[str, ...], np.ndarray]:
        mid = self._effective_model_id(embedder)
        with self._lock:
            ckeys = [self._by_id[aid].content_key(mode=mode) for aid in id_list] if slab_name else []
            skey = make_slab_key(slab_name, mid, mode, dim, dtype, shuffle_seed, id_list, ckeys) if slab_name else None
            hit = read_slab(self._conn, skey) if skey is not None else None
        if hit is not None:
            return hit
        mat, _, entries = self._embed_examples_core(embedder, items, mode, dim, False, dtype)
        mat = np.ascontiguousarray(mat[perm]) if perm is not None else mat
        out_ids = tuple(id_list[int(i)] for i in perm) if perm is not None else tuple(id_list)
        if skey is not None:
            out_ents = [entries[int(i)] for i in perm] if perm is not None else entries
            self._save_slab(skey, mid, mode, dim, dtype, shuffle_seed, out_ids, mat, out_ents)
        return out_ids, mat

    def _save_slab(
        self, skey: str, mid: str, mode: PromptMode, dim: int, dtype: EmbeddingDtype,
        shuffle_seed: int | None, out_ids: Sequence[str], mat: np.ndarray,
        entries: Sequence[StoredEmbedding],
    ) -> None:
        data, scales = encode_slab_data(entries, mat, dim, dtype)
        with self._lock, self._conn:
            write_slab(self._conn, skey, mid, mode, dim, dtype, shuffle_seed, out_ids, data, scales, time.time())

    def materialize_batch(
        self, embedder: GemmaEmbedder | None, items: Sequence[ExampleInput],
        labels: Sequence[Any] | np.ndarray | None = None, modes: Sequence[PromptMode] = ("cls",),
        dim: int | None = None, use_int8: bool = False, shuffle_seed: int | None = None,
        slab_name: str | None = None, dtype: EmbeddingDtype | None = None,
    ) -> DatasetBatch:
        """Build or load a contiguous, optionally shuffled `DatasetBatch` slab."""
        d, dt = self._resolve_read_spec(dim, dtype, use_int8)
        id_list = [self._fast_id_for(it) for it in items]
        perm = np.random.default_rng(shuffle_seed).permutation(len(id_list)) if shuffle_seed is not None else None
        lbl = np.asarray(labels)[perm] if (labels is not None and perm is not None) else (np.asarray(labels) if labels is not None else None)
        mats: dict[str, np.ndarray] = {}
        final_ids: tuple[str, ...] = tuple(id_list[int(i)] for i in perm) if perm is not None else tuple(id_list)
        for m in modes:
            final_ids, mats[m] = self._materialize_one_mode(embedder, items, id_list, perm, m, d, dt, shuffle_seed, slab_name)
        return DatasetBatch(ids=final_ids, X_cls=mats.get("cls"), X_qa=mats.get("qa"), labels=lbl, seed=shuffle_seed)

    def export_input_cache(self, model_id: str | None = None) -> InputCache:
        """Export vectors for `model_id` into a standalone `InputCache` (.npz)."""
        mid = model_id if model_id is not None else self._effective_model_id(None)
        with self._lock:
            rows = fetch_export_rows(self._conn, mid)
        return populate_input_cache_from_rows(InputCache, rows, store_256_int8=self.store_256_int8, model_id=mid)

    def prune_lru(self, max_embeddings: int) -> int:
        """Evict oldest embeddings above `max_embeddings` from SQLite and L1."""
        with self._lock, self._conn:
            removed = prune_embeddings_lru(self._conn, max_embeddings)
            self._vec_l1.clear()
        return removed

    def stats(self) -> dict[str, Any]:
        """Return DB row counts, L1 size, and active model ID."""
        with self._lock:
            return {"db_path": self._db_target, "model_id": self._model_id, "l1_entries": len(self._vec_l1), **query_db_stats(self._conn)}


_POOL_LOCK = threading.Lock()
_MANAGED_POOL: dict[tuple[str, str, int, str], SqliteAssetCache] = {}

def open_managed_cache(
    cache_spec: str | Path, model_id: str = "", embedding_dim: int = 256, embedding_dtype: EmbeddingDtype = "int8",
) -> SqliteAssetCache:
    """Open or reuse a pooled `SqliteAssetCache` for `'auto'` or a DB path."""
    if str(cache_spec) == ":memory:":
        return SqliteAssetCache(":memory:", model_id=model_id, embedding_dim=embedding_dim, embedding_dtype=embedding_dtype)
    p = default_cache_db_path() if str(cache_spec) == "auto" else Path(cache_spec).expanduser()
    key = (str(p.resolve()), model_id, embedding_dim, embedding_dtype)
    with _POOL_LOCK:
        cached = _MANAGED_POOL.get(key)
        if cached is not None and not cached._closed:
            return cached
        inst = SqliteAssetCache(p, model_id=model_id, embedding_dim=embedding_dim, embedding_dtype=embedding_dtype)
        _MANAGED_POOL[key] = inst
        return inst

def clear_managed_cache_pool() -> None:
    """Close and clear all pooled `SqliteAssetCache` instances."""
    with _POOL_LOCK:
        for inst in _MANAGED_POOL.values():
            inst.close()
        _MANAGED_POOL.clear()
