"""Low-level SQLite DDL, row encoding, and packed dataset-slab I/O helpers.

Zero MediaPipe imports. Every function is <=20 lines for clean auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Sequence

import numpy as np

from ._math import (
    DTYPE_PRECISION_RANK,
    EmbeddingDtype,
    compress_mrl,
    decode_embedding,
    dequantize_int8,
    dtype_precision_rank,
    encode_embedding,
)
from .asset_types import MediaAsset

DEFAULT_CACHE_DB = Path.home() / ".cache" / "gemma_decision" / "assets.sqlite"

_DDL_STMTS = (
    """CREATE TABLE IF NOT EXISTS assets (
        id TEXT PRIMARY KEY,
        description TEXT,
        bytes_sha256 TEXT,
        path TEXT,
        mtime_ns INTEGER,
        size_bytes INTEGER,
        last_used_at REAL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_assets_sha ON assets(bytes_sha256)",
    "CREATE INDEX IF NOT EXISTS idx_assets_path ON assets(path)",
    """CREATE TABLE IF NOT EXISTS embeddings (
        model_id TEXT NOT NULL,
        content_key TEXT NOT NULL,
        mode TEXT NOT NULL,
        vec_768 BLOB NOT NULL,
        vec_256_i8 BLOB,
        scale_256 REAL,
        stored_dim INTEGER NOT NULL DEFAULT 768,
        stored_dtype TEXT NOT NULL DEFAULT 'float32',
        vec_blob BLOB,
        scale_main REAL,
        created_at REAL,
        last_used_at REAL,
        PRIMARY KEY (model_id, content_key)
    )""",
    """CREATE TABLE IF NOT EXISTS asset_blobs (
        bytes_sha256 TEXT PRIMARY KEY,
        image_bytes BLOB NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS dataset_slabs (
        slab_key TEXT PRIMARY KEY,
        model_id TEXT NOT NULL,
        mode TEXT NOT NULL,
        dim INTEGER NOT NULL,
        use_int8 INTEGER NOT NULL,
        dtype TEXT NOT NULL DEFAULT 'float32',
        count INTEGER NOT NULL,
        seed INTEGER,
        ids_json TEXT NOT NULL,
        data_blob BLOB NOT NULL,
        scales_blob BLOB,
        created_at REAL
    )""",
)

_EMB_MIGRATIONS = (
    ("stored_dim", "INTEGER NOT NULL DEFAULT 768"),
    ("stored_dtype", "TEXT NOT NULL DEFAULT 'float32'"),
    ("vec_blob", "BLOB"),
    ("scale_main", "REAL"),
)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    emb_cols = {r[1] for r in conn.execute("PRAGMA table_info(embeddings)").fetchall()}
    for col, spec in _EMB_MIGRATIONS:
        if col not in emb_cols:
            conn.execute(f"ALTER TABLE embeddings ADD COLUMN {col} {spec}")
    slab_cols = {r[1] for r in conn.execute("PRAGMA table_info(dataset_slabs)").fetchall()}
    if "dtype" not in slab_cols:
        conn.execute("ALTER TABLE dataset_slabs ADD COLUMN dtype TEXT NOT NULL DEFAULT 'float32'")


def default_cache_db_path() -> Path:
    """Return managed SQLite path (`GEMMA_DECISION_CACHE_DB` or ~/.cache)."""
    override = os.environ.get("GEMMA_DECISION_CACHE_DB", "").strip()
    return Path(override).expanduser() if override else DEFAULT_CACHE_DB


def open_sqlite_conn(db_target: str) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode and initialize schema tables."""
    if db_target != ":memory:":
        Path(db_target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_target, check_same_thread=False, timeout=15.0)
    if db_target != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    for stmt in _DDL_STMTS:
        conn.execute(stmt)
    _migrate_schema(conn)
    conn.commit()
    return conn


def load_assets_meta(conn: sqlite3.Connection) -> list[MediaAsset]:
    """Load lightweight asset metadata rows without touching image blobs."""
    rows = conn.execute(
        "SELECT id, description, bytes_sha256, path, mtime_ns, size_bytes FROM assets"
    ).fetchall()
    return [
        MediaAsset(id=r[0], description=r[1], bytes_sha256=r[2],
                   path=r[3], mtime_ns=r[4], size_bytes=r[5])
        for r in rows
    ]


_UPSERT_ASSET_SQL = (
    "INSERT INTO assets (id, description, bytes_sha256, path, mtime_ns, size_bytes, last_used_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(id) DO UPDATE SET "
    "description=excluded.description, "
    "bytes_sha256=excluded.bytes_sha256, "
    "path=excluded.path, "
    "mtime_ns=excluded.mtime_ns, "
    "size_bytes=excluded.size_bytes, "
    "last_used_at=excluded.last_used_at"
)

def _dtype_rank_case(col: str) -> str:
    whens = " ".join(f"WHEN '{dt}' THEN {rank}" for dt, rank in DTYPE_PRECISION_RANK.items())
    return f"(CASE {col} {whens} ELSE 0 END)"


_UPSERT_EMB_SQL = (
    "INSERT INTO embeddings (model_id, content_key, mode, vec_768, vec_256_i8, "
    "scale_256, stored_dim, stored_dtype, vec_blob, scale_main, created_at, last_used_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(model_id, content_key) DO UPDATE SET "
    "mode=excluded.mode, "
    "vec_768=excluded.vec_768, vec_256_i8=excluded.vec_256_i8, "
    "scale_256=excluded.scale_256, stored_dim=excluded.stored_dim, "
    "stored_dtype=excluded.stored_dtype, vec_blob=excluded.vec_blob, "
    "scale_main=excluded.scale_main, last_used_at=excluded.last_used_at "
    "WHERE excluded.stored_dim > embeddings.stored_dim "
    "OR (excluded.stored_dim = embeddings.stored_dim "
    f"AND {_dtype_rank_case('excluded.stored_dtype')} >= {_dtype_rank_case('embeddings.stored_dtype')})"
)


@dataclass(frozen=True)
class StoredEmbedding:
    """Decoded L1/L2 embedding entry with storage metadata."""

    stored_dim: int
    stored_dtype: EmbeddingDtype
    blob: bytes
    scale_main: float | None
    vec_256_i8: np.ndarray | None
    scale_256: float


def prepare_embedding_entry(
    vec: np.ndarray, embedding_dim: int, embedding_dtype: EmbeddingDtype,
    store_256_int8: bool,
) -> tuple[StoredEmbedding, tuple[Any, ...]]:
    """Encode vector per zero-double-storage rule into StoredEmbedding and SQL row."""
    if embedding_dim == 768 and embedding_dtype == "float32":
        v768 = np.ascontiguousarray(vec, dtype=np.float32).reshape(-1)
        if v768.size != 768:
            raise ValueError(f"Expected 768d vector, got {v768.size}.")
        b768 = v768.tobytes()
        q256, sc256 = compress_mrl(v768, dim=256, quantize_int8=True) if store_256_int8 else (None, None)
        sc_f = float(sc256[0]) if sc256 is not None else None
        q_arr = np.ascontiguousarray(q256, np.int8) if q256 is not None else None
        l1 = StoredEmbedding(768, "float32", b768, None, q_arr, sc_f or 0.0)
        return l1, (b768, q256, sc_f, 768, "float32", None, None)
    blob, sc = encode_embedding(vec, embedding_dim, embedding_dtype)
    l1 = StoredEmbedding(embedding_dim, embedding_dtype, blob, sc, None, 0.0)
    return l1, (b"", None, None, embedding_dim, embedding_dtype, blob, sc)


def upsert_asset(
    conn: sqlite3.Connection, asset: MediaAsset, now: float, blob: bytes | None
) -> None:
    """Insert or update an asset metadata row and optional binary blob."""
    conn.execute(
        _UPSERT_ASSET_SQL,
        (asset.id, asset.description, asset.bytes_sha256,
         asset.path, asset.mtime_ns, asset.size_bytes, now),
    )
    if blob is not None and asset.bytes_sha256 is not None:
        conn.execute(
            "INSERT OR IGNORE INTO asset_blobs(bytes_sha256, image_bytes) VALUES (?, ?)",
            (asset.bytes_sha256, sqlite3.Binary(blob)),
        )


def fetch_blob(conn: sqlite3.Connection, sha: str) -> bytes | None:
    """Fetch stored raw image bytes by SHA-256 digest if present."""
    row = conn.execute(
        "SELECT image_bytes FROM asset_blobs WHERE bytes_sha256=?", (sha,)
    ).fetchone()
    return bytes(row[0]) if row is not None else None


def _decode_row(row: tuple[Any, ...]) -> StoredEmbedding:
    q256 = np.frombuffer(row[2], dtype=np.int8).copy() if row[2] is not None else None
    sc256 = float(row[3]) if row[3] is not None else 0.0
    s_dim, s_dtype = int(row[4]), str(row[5])
    main_blob = bytes(row[6]) if row[6] is not None else bytes(row[1])
    sc_main = float(row[7]) if row[7] is not None else None
    return StoredEmbedding(s_dim, s_dtype, main_blob, sc_main, q256, sc256)  # type: ignore[arg-type]


def fetch_embeddings_batch(
    conn: sqlite3.Connection, model_id: str, keys: Sequence[str]
) -> dict[str, StoredEmbedding]:
    """Batch-select embedding vectors by `(model_id, content_key)` in chunks."""
    out: dict[str, StoredEmbedding] = {}
    unique = list(dict.fromkeys(keys))
    for i in range(0, len(unique), 400):
        chunk = unique[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        sql = (
            "SELECT content_key, vec_768, vec_256_i8, scale_256, "
            "stored_dim, stored_dtype, vec_blob, scale_main "
            f"FROM embeddings WHERE model_id=? AND content_key IN ({ph})"
        )
        for r in conn.execute(sql, [model_id, *chunk]).fetchall():
            out[str(r[0])] = _decode_row(r)
    return out


def upsert_embeddings_batch(
    conn: sqlite3.Connection, model_id: str, mode: str,
    rows: Sequence[tuple[str, tuple[Any, ...]]], now: float,
) -> None:
    """Batch-upsert `(content_key, sql_row_tuple)` embedding rows."""
    params = [
        (model_id, k, mode, sqlite3.Binary(r[0]),
         sqlite3.Binary(r[1].tobytes()) if r[1] is not None else None,
         r[2], r[3], r[4],
         sqlite3.Binary(r[5]) if r[5] is not None else None, r[6], now, now)
        for k, r in rows
    ]
    conn.executemany(_UPSERT_EMB_SQL, params)


def decode_vector_matrix(
    entries: Sequence[StoredEmbedding], dim: int, dtype: EmbeddingDtype = "float32",
) -> np.ndarray:
    """Materialize contiguous `[N, dim]` float32 matrix from cached entries."""
    if not entries:
        return np.zeros((0, dim), dtype=np.float32)
    if dim == 256 and dtype == "int8" and all(e.vec_256_i8 is not None for e in entries):
        q = np.stack([e.vec_256_i8 for e in entries if e.vec_256_i8 is not None], axis=0)
        sc = np.asarray([e.scale_256 for e in entries], dtype=np.float32)
        return np.ascontiguousarray(dequantize_int8(q, sc), dtype=np.float32)
    vecs = [
        decode_embedding(e.blob, e.stored_dim, e.stored_dtype, e.scale_main, dim, dtype)
        for e in entries
    ]
    return np.ascontiguousarray(np.stack(vecs, axis=0), dtype=np.float32)


def make_slab_key(
    slab_name: str, model_id: str, mode: str, dim: int, dtype: str,
    shuffle_seed: int | None, ids: Sequence[str],
    content_keys: Sequence[str] = (),
) -> str:
    """Content-addressed key for a packed dataset slab preventing stale hits."""
    h = hashlib.sha256()
    header = f"{slab_name}|{model_id}|{mode}|{dim}|{dtype}|{shuffle_seed}"
    h.update(header.encode("utf-8"))
    ckeys = content_keys if content_keys else ("",) * len(ids)
    for item_id, ckey in zip(ids, ckeys):
        h.update(b"\x00" + item_id.encode("utf-8") + b"\x01" + ckey.encode("utf-8"))
    return h.hexdigest()


def read_slab(conn: sqlite3.Connection, slab_key: str) -> tuple[tuple[str, ...], np.ndarray] | None:
    """Read a packed contiguous dataset slab in a single SQLite query."""
    sql = "SELECT dim, dtype, use_int8, count, ids_json, data_blob, scales_blob FROM dataset_slabs WHERE slab_key=?"
    row = conn.execute(sql, (slab_key,)).fetchone()
    if row is None:
        return None
    dim, dtype_s, use_int8, count, ids_json, data_blob, scales_blob = row
    eff_dtype = str(dtype_s or ("int8" if use_int8 else "float32"))
    ids = tuple(json.loads(ids_json))
    if eff_dtype == "int8":
        q = np.frombuffer(data_blob, dtype=np.int8).reshape(count, dim)
        return ids, np.ascontiguousarray(dequantize_int8(q, np.frombuffer(scales_blob, np.float32)), np.float32)
    if eff_dtype == "float16":
        return ids, np.ascontiguousarray(np.frombuffer(data_blob, dtype=np.float16).reshape(count, dim), np.float32)
    return ids, np.frombuffer(data_blob, dtype=np.float32).reshape(count, dim).copy()


def write_slab(
    conn: sqlite3.Connection, slab_key: str, model_id: str, mode: str,
    dim: int, dtype: str, shuffle_seed: int | None,
    ids: Sequence[str], data: np.ndarray, scales: np.ndarray | None, now: float,
) -> None:
    """Persist a packed contiguous (optionally shuffled) slab atomically."""
    sc_blob = sqlite3.Binary(np.ascontiguousarray(scales, np.float32).tobytes()) if scales is not None else None
    arr_blob = sqlite3.Binary(np.ascontiguousarray(data).tobytes())
    conn.execute(
        """INSERT OR REPLACE INTO dataset_slabs
           (slab_key, model_id, mode, dim, use_int8, dtype, count, seed, ids_json,
            data_blob, scales_blob, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (slab_key, model_id, mode, dim, int(dtype == "int8"), dtype, len(ids),
         shuffle_seed, json.dumps(list(ids)), arr_blob, sc_blob, now),
    )


def encode_slab_data(
    entries: Sequence[StoredEmbedding], mat: np.ndarray, dim: int, dtype: EmbeddingDtype
) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode slab matrix as float32, float16, or lossless-passthrough int8."""
    if dtype == "float16":
        return np.ascontiguousarray(mat, dtype=np.float16), None
    if dtype != "int8":
        return mat, None
    if not entries:
        return np.zeros((0, dim), dtype=np.int8), np.zeros((0,), dtype=np.float32)
    if dim == 256 and all(e.vec_256_i8 is not None for e in entries):
        q = np.stack([e.vec_256_i8 for e in entries if e.vec_256_i8 is not None], axis=0)
        return q, np.asarray([e.scale_256 for e in entries], np.float32)
    if all(e.stored_dim == dim and e.stored_dtype == "int8" for e in entries):
        q = np.stack([np.frombuffer(e.blob, dtype=np.int8) for e in entries], axis=0)
        return q, np.asarray([e.scale_main or 0.0 for e in entries], np.float32)
    scales = np.maximum(np.max(np.abs(mat), axis=1) / 127.0, 1e-8).astype(np.float32)
    return np.ascontiguousarray(np.clip(np.round(mat / scales[:, None]), -127, 127), np.int8), scales


def prune_embeddings_lru(conn: sqlite3.Connection, max_embeddings: int) -> int:
    """Delete oldest embeddings beyond `max_embeddings`; returns removed count."""
    cur = conn.execute(
        """DELETE FROM embeddings WHERE rowid IN (
             SELECT rowid FROM embeddings
             ORDER BY last_used_at DESC LIMIT -1 OFFSET ?
           )""",
        (max(0, int(max_embeddings)),),
    )
    return int(cur.rowcount or 0)


def query_db_stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return SQLite table row counts for observability."""
    counts = {}
    for tbl in ("assets", "embeddings", "asset_blobs", "dataset_slabs"):
        counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    return counts


def fetch_distinct_model_id(conn: sqlite3.Connection) -> str:
    """Return the sole model_id in embeddings table, or empty string."""
    rows = conn.execute("SELECT DISTINCT model_id FROM embeddings LIMIT 2").fetchall()
    return str(rows[0][0]) if len(rows) == 1 else ""


def fetch_export_rows(
    conn: sqlite3.Connection, model_id: str
) -> list[tuple[str, int, EmbeddingDtype, bytes, float | None]]:
    """Fetch raw `(content_key, stored_dim, stored_dtype, blob, scale_main)` rows."""
    rows = conn.execute(
        "SELECT content_key, vec_768, stored_dim, stored_dtype, vec_blob, scale_main "
        "FROM embeddings WHERE model_id=? AND mode!='option'",
        (model_id,),
    ).fetchall()
    return [
        (str(k), int(sd), sdt, bytes(vb) if vb is not None else bytes(v7), sm)
        for k, v7, sd, sdt, vb, sm in rows
    ]


def populate_input_cache_from_rows(
    ic_cls: type[Any],
    rows: Sequence[tuple[str, int, EmbeddingDtype, bytes, float | None]],
    store_256_int8: bool = True,
    model_id: str = "",
) -> Any:
    """Build `InputCache` in 768d or compact 256d-int8 mode via public APIs."""
    if rows and all(sd == 256 and sdt == "int8" for _, sd, sdt, _, _ in rows):
        keys = [k for k, _, _, _, _ in rows]
        vecs = [np.frombuffer(blob, dtype=np.int8).copy() for _, _, _, blob, _ in rows]
        scales = [float(sm or 0.0) for _, _, _, _, sm in rows]
        return ic_cls.from_compact_256_int8(keys, vecs, scales, model_id=model_id)
    bad = [sd for _, sd, _, _, _ in rows if sd != 768]
    if bad:
        raise ValueError(f"InputCache export requires 768d or 256d-int8 rows; got stored_dim={bad[0]}.")
    ic = ic_cls(store_256_int8=store_256_int8, model_id=model_id)
    batch = [(k, decode_embedding(blob, sd, sdt, sm, 768, "float32")) for k, sd, sdt, blob, sm in rows]
    ic.put_vectors_batch(batch)
    return ic


def entry_satisfies(
    entry: StoredEmbedding, req_dim: int, req_dtype: EmbeddingDtype, has_embedder: bool,
) -> bool:
    """Return True if stored entry meets requested dim/precision; raise if embedder absent."""
    if entry.stored_dim < req_dim:
        if not has_embedder:
            raise ValueError(f"Requested dim {req_dim} > stored dim {entry.stored_dim}")
        return False
    if has_embedder and dtype_precision_rank(entry.stored_dtype) < dtype_precision_rank(req_dtype):
        return False
    return True


def entry_is_better_or_equal(new: StoredEmbedding, old: StoredEmbedding | None) -> bool:
    """Return True if `new` has higher dim or >= precision rank than `old`."""
    if old is None:
        return True
    if new.stored_dim != old.stored_dim:
        return new.stored_dim > old.stored_dim
    return dtype_precision_rank(new.stored_dtype) >= dtype_precision_rank(old.stored_dtype)


def max_store_spec(
    base_dim: int, base_dtype: EmbeddingDtype, req_dim: int, req_dtype: EmbeddingDtype,
) -> tuple[int, EmbeddingDtype]:
    """Return the higher dim and precision between cache default and caller request."""
    dim = max(base_dim, req_dim)
    dtype = req_dtype if dtype_precision_rank(req_dtype) > dtype_precision_rank(base_dtype) else base_dtype
    return dim, dtype

