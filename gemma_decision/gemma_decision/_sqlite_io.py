"""Low-level SQLite DDL, row encoding, and packed dataset-slab I/O helpers.

Zero MediaPipe imports. Every function is <=20 lines for clean auditing.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Sequence

import numpy as np

from ._math import compress_mrl, dequantize_int8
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
        count INTEGER NOT NULL,
        seed INTEGER,
        ids_json TEXT NOT NULL,
        data_blob BLOB NOT NULL,
        scales_blob BLOB,
        created_at REAL
    )""",
)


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
    "description=COALESCE(excluded.description, assets.description), "
    "bytes_sha256=COALESCE(excluded.bytes_sha256, assets.bytes_sha256), "
    "path=COALESCE(excluded.path, assets.path), "
    "mtime_ns=COALESCE(excluded.mtime_ns, assets.mtime_ns), "
    "size_bytes=COALESCE(excluded.size_bytes, assets.size_bytes), "
    "last_used_at=excluded.last_used_at"
)

_UPSERT_EMB_SQL = (
    "INSERT INTO embeddings (model_id, content_key, mode, vec_768, vec_256_i8, "
    "scale_256, created_at, last_used_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(model_id, content_key) DO UPDATE SET "
    "vec_768=excluded.vec_768, vec_256_i8=excluded.vec_256_i8, "
    "scale_256=excluded.scale_256, last_used_at=excluded.last_used_at"
)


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


def _decode_row(
    row: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray | None, float]:
    v768 = np.frombuffer(row[1], dtype=np.float32).copy()
    q256 = np.frombuffer(row[2], dtype=np.int8).copy() if row[2] is not None else None
    sc = float(row[3]) if row[3] is not None else 0.0
    return v768, q256, sc


def fetch_embeddings_batch(
    conn: sqlite3.Connection, model_id: str, keys: Sequence[str]
) -> dict[str, tuple[np.ndarray, np.ndarray | None, float]]:
    """Batch-select embedding vectors by `(model_id, content_key)` in chunks."""
    out: dict[str, tuple[np.ndarray, np.ndarray | None, float]] = {}
    unique = list(dict.fromkeys(keys))
    for i in range(0, len(unique), 400):
        chunk = unique[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        sql = (
            "SELECT content_key, vec_768, vec_256_i8, scale_256 "
            f"FROM embeddings WHERE model_id=? AND content_key IN ({ph})"
        )
        for r in conn.execute(sql, [model_id, *chunk]).fetchall():
            out[str(r[0])] = _decode_row(r)
    return out


def upsert_embeddings_batch(
    conn: sqlite3.Connection, model_id: str, mode: str,
    rows: Sequence[tuple[str, np.ndarray, np.ndarray | None, float | None]],
    now: float,
) -> None:
    """Batch-upsert `(content_key, vec_768, vec_256_i8, scale_256)` rows."""
    params = [
        (model_id, k, mode, sqlite3.Binary(v768.tobytes()),
         sqlite3.Binary(q.tobytes()) if q is not None else None, sc, now, now)
        for k, v768, q, sc in rows
    ]
    conn.executemany(_UPSERT_EMB_SQL, params)


def decode_vector_matrix(
    entries: Sequence[tuple[np.ndarray, np.ndarray | None, float]],
    dim: int, use_int8: bool,
) -> np.ndarray:
    """Materialize contiguous `[N, dim]` float32 matrix from cached entries."""
    if not entries:
        return np.zeros((0, dim), dtype=np.float32)
    if use_int8:
        if dim != 256 or any(e[1] is None for e in entries):
            raise ValueError("int8 cache read requires dim=256 and store_256_int8=True.")
        q = np.stack([e[1] for e in entries if e[1] is not None], axis=0)
        sc = np.asarray([e[2] for e in entries], dtype=np.float32)
        return np.ascontiguousarray(dequantize_int8(q, sc), dtype=np.float32)
    mat = np.stack([e[0] for e in entries], axis=0)
    if dim == mat.shape[1]:
        return np.ascontiguousarray(mat, dtype=np.float32)
    if dim > mat.shape[1]:
        raise ValueError(f"Requested dim {dim} > cached dim {mat.shape[1]}")
    return np.ascontiguousarray(compress_mrl(mat, dim=dim, quantize_int8=False)[0], np.float32)


def make_slab_key(
    slab_name: str, model_id: str, mode: str, dim: int, use_int8: bool,
    shuffle_seed: int | None, ids: Sequence[str],
    content_keys: Sequence[str] = (),
) -> str:
    """Content-addressed key for a packed dataset slab preventing stale hits."""
    h = hashlib.sha256()
    header = f"{slab_name}|{model_id}|{mode}|{dim}|{int(use_int8)}|{shuffle_seed}"
    h.update(header.encode("utf-8"))
    ckeys = content_keys if content_keys else ("",) * len(ids)
    for item_id, ckey in zip(ids, ckeys):
        h.update(b"\x00" + item_id.encode("utf-8") + b"\x01" + ckey.encode("utf-8"))
    return h.hexdigest()


def read_slab(
    conn: sqlite3.Connection, slab_key: str
) -> tuple[tuple[str, ...], np.ndarray] | None:
    """Read a packed contiguous dataset slab in a single SQLite query."""
    row = conn.execute(
        "SELECT dim, use_int8, count, ids_json, data_blob, scales_blob "
        "FROM dataset_slabs WHERE slab_key=?",
        (slab_key,),
    ).fetchone()
    if row is None:
        return None
    dim, use_int8, count, ids_json, data_blob, scales_blob = row
    ids = tuple(json.loads(ids_json))
    if use_int8:
        q = np.frombuffer(data_blob, dtype=np.int8).reshape(count, dim)
        sc = np.frombuffer(scales_blob, dtype=np.float32)
        return ids, np.ascontiguousarray(dequantize_int8(q, sc), dtype=np.float32)
    mat = np.frombuffer(data_blob, dtype=np.float32).reshape(count, dim).copy()
    return ids, mat


def write_slab(
    conn: sqlite3.Connection, slab_key: str, model_id: str, mode: str,
    dim: int, use_int8: bool, shuffle_seed: int | None,
    ids: Sequence[str], data: np.ndarray, scales: np.ndarray | None, now: float,
) -> None:
    """Persist a packed contiguous (optionally shuffled) slab atomically."""
    sc_blob = sqlite3.Binary(np.ascontiguousarray(scales, np.float32).tobytes()) if scales is not None else None
    arr_blob = sqlite3.Binary(np.ascontiguousarray(data).tobytes())
    conn.execute(
        """INSERT OR REPLACE INTO dataset_slabs
           (slab_key, model_id, mode, dim, use_int8, count, seed, ids_json,
            data_blob, scales_blob, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (slab_key, model_id, mode, dim, int(use_int8), len(ids), shuffle_seed,
         json.dumps(list(ids)), arr_blob, sc_blob, now),
    )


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


def fetch_export_rows(conn: sqlite3.Connection, model_id: str) -> list[tuple[str, bytes]]:
    """Fetch `(content_key, vec_768)` rows for InputCache export."""
    return conn.execute(
        "SELECT content_key, vec_768 FROM embeddings WHERE model_id=? AND mode!='option'",
        (model_id,),
    ).fetchall()

