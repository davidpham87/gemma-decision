"""Pure value types, deterministic hashing, and packed batches for asset caching.

Zero I/O, zero state, zero MediaPipe imports. Defines:
  - MediaAsset: id <-> description [opt] <-> bytes_sha256 <-> bytes [opt] <-> path [opt]
  - ExampleRef: reference by ID, bytes, path, text, or direct embedding ndarray
  - DatasetBatch: contiguous, deterministically shuffled, zero-copy sliceable batch
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Union

import numpy as np

from ._math import MultimodalInput, PromptMode


def _freeze_1d_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.flags.writeable:
        arr.setflags(write=False)
    return arr


def _freeze_2d_mat(arr: np.ndarray | None, n: int, name: str) -> np.ndarray | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError(f"{name} must be 2D with {n} rows, got {a.shape}")
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.float32)
    if a.flags.writeable:
        a.setflags(write=False)
    return a


def _freeze_labels(arr: np.ndarray | None, n: int) -> np.ndarray | None:
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.shape[0] != n:
        raise ValueError(f"labels length {a.shape[0]} != batch size {n}")
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    if a.flags.writeable:
        a.setflags(write=False)
    return a


@dataclass(frozen=True)
class MediaAsset:
    """Immutable relational record linking id, text, hash, bytes, and path."""

    id: str
    description: str | None = None
    bytes_sha256: str | None = None
    image_bytes: bytes | None = None
    path: str | None = None
    mtime_ns: int | None = None
    size_bytes: int | None = None

    def content_key(self, mode: PromptMode = "cls") -> str:
        """Stable embedding cache key derived from (mode, text, sha)."""
        desc = f"__id__:{self.id}" if self.description is None and self.bytes_sha256 is None else self.description
        return asset_content_key(mode, desc, self.bytes_sha256)

    def to_dict(self, include_bytes: bool = False) -> dict[str, Any]:
        """Serialize metadata to a JSON-safe plain dictionary."""
        out: dict[str, Any] = {
            "id": self.id, "description": self.description,
            "bytes_sha256": self.bytes_sha256, "path": self.path,
            "mtime_ns": self.mtime_ns, "size_bytes": self.size_bytes,
        }
        if include_bytes and self.image_bytes is not None:
            b64 = base64.b64encode(self.image_bytes).decode("ascii")
            out["image_bytes_b64"] = b64
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MediaAsset":
        """Reconstruct a MediaAsset value from a plain dictionary."""
        b64 = data.get("image_bytes_b64")
        raw = base64.b64decode(b64) if isinstance(b64, str) else None
        return cls(
            id=str(data["id"]), description=data.get("description"),
            bytes_sha256=data.get("bytes_sha256"), image_bytes=raw,
            path=data.get("path"), mtime_ns=data.get("mtime_ns"),
            size_bytes=data.get("size_bytes"),
        )


@dataclass(frozen=True)
class ExampleRef:
    """Explicit reference to a training/schema example by ID, bytes, path, or vector."""

    id: str | None = None
    description: str | None = None
    image_bytes: bytes | None = None
    path: str | Path | None = None
    embedding: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.embedding is not None:
            object.__setattr__(self, "embedding", _freeze_1d_vec(self.embedding))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExampleRef):
            return NotImplemented
        same_meta = (self.id, self.description, self.image_bytes, self.path) == (
            other.id, other.description, other.image_bytes, other.path
        )
        if not same_meta:
            return False
        if self.embedding is None or other.embedding is None:
            return self.embedding is other.embedding
        return bool(np.array_equal(self.embedding, other.embedding))

    @classmethod
    def by_id(cls, asset_id: str) -> "ExampleRef":
        return cls(id=asset_id)

    @classmethod
    def from_bytes(cls, data: bytes, description: str | None = None) -> "ExampleRef":
        return cls(image_bytes=bytes(data), description=description)

    @classmethod
    def from_path(
        cls, path: str | Path, description: str | None = None
    ) -> "ExampleRef":
        return cls(path=Path(path), description=description)

    @classmethod
    def from_text(cls, text: str) -> "ExampleRef":
        return cls(description=text)

    @classmethod
    def from_embedding(
        cls, vec: np.ndarray, id: str | None = None, description: str | None = None
    ) -> "ExampleRef":
        return cls(id=id, description=description, embedding=vec)


@dataclass(frozen=True)
class DatasetBatch:
    """Contiguous, immutable, deterministically shuffled batch of cached embeddings."""

    ids: tuple[str, ...]
    X_cls: np.ndarray | None = None
    X_qa: np.ndarray | None = None
    labels: np.ndarray | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        ids_t = tuple(self.ids)
        n = len(ids_t)
        object.__setattr__(self, "ids", ids_t)
        object.__setattr__(self, "X_cls", _freeze_2d_mat(self.X_cls, n, "X_cls"))
        object.__setattr__(self, "X_qa", _freeze_2d_mat(self.X_qa, n, "X_qa"))
        object.__setattr__(self, "labels", _freeze_labels(self.labels, n))

    def __len__(self) -> int:
        return len(self.ids)

    def slice(self, start: int, end: int) -> "DatasetBatch":
        """Zero-copy contiguous view slice `[start:end]` for fast APO screening."""
        xc = self.X_cls[start:end] if self.X_cls is not None else None
        xq = self.X_qa[start:end] if self.X_qa is not None else None
        lb = self.labels[start:end] if self.labels is not None else None
        return DatasetBatch(self.ids[start:end], xc, xq, lb, self.seed)

    def shuffled(self, seed: int) -> "DatasetBatch":
        """Return a deterministically shuffled contiguous DatasetBatch."""
        perm = np.random.default_rng(seed).permutation(len(self.ids))
        ids = tuple(self.ids[int(i)] for i in perm)
        xc = np.ascontiguousarray(self.X_cls[perm]) if self.X_cls is not None else None
        xq = np.ascontiguousarray(self.X_qa[perm]) if self.X_qa is not None else None
        lb = np.ascontiguousarray(self.labels[perm]) if self.labels is not None else None
        return DatasetBatch(ids, xc, xq, lb, seed=seed)

    def iter_minibatches(self, batch_size: int) -> list["DatasetBatch"]:
        """Yield zero-copy contiguous minibatches of size <= `batch_size`."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        return [self.slice(i, i + batch_size) for i in range(0, len(self), batch_size)]


ExampleInput = Union[
    str, bytes, bytearray, memoryview, Path, np.ndarray,
    ExampleRef, MediaAsset, MultimodalInput, Mapping[str, Any],
]


def hash_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def asset_content_key(
    mode: PromptMode = "cls",
    description: str | None = None,
    bytes_sha256: str | None = None,
) -> str:
    """Pure SHA-256 cache key for a (mode, description, bytes_sha256) tuple."""
    h = hashlib.sha256()
    h.update(b"asset_v1\x00" + mode.encode("utf-8") + b"\x00")
    if description is not None:
        h.update(description.encode("utf-8"))
    h.update(b"\x01")
    if bytes_sha256 is not None:
        h.update(bytes_sha256.encode("ascii"))
    return h.hexdigest()


def option_content_key(text: str, title: str = "none") -> str:
    """Pure SHA-256 cache key for a zero-shot option/criterion embedding."""
    h = hashlib.sha256()
    h.update(b"option_v1\x00" + title.encode("utf-8") + b"\x01")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def auto_asset_id(description: str | None, bytes_sha256: str | None) -> str:
    """Derive a stable canonical asset ID when caller omits one."""
    if bytes_sha256 and description is None:
        return f"img:{bytes_sha256[:16]}"
    sig = asset_content_key("raw", description, bytes_sha256)
    return f"asset:{sig[:16]}"


def _mapping_to_ref(data: Mapping[str, Any]) -> ExampleRef:
    raw = data.get("image_bytes", data.get("bytes"))
    raw_b = bytes(raw) if raw is not None else None
    desc = data.get("description", data.get("text"))
    p = data.get("path")
    emb = data.get("embedding")
    return ExampleRef(
        id=data.get("id"),
        description=str(desc) if desc is not None else None,
        image_bytes=raw_b,
        path=Path(p) if p is not None else None,
        embedding=np.asarray(emb, dtype=np.float32) if emb is not None else None,
    )


def _object_to_ref(item: Any) -> ExampleRef | None:
    if isinstance(item, np.ndarray):
        return ExampleRef.from_embedding(item)
    if isinstance(item, ExampleRef):
        return item
    if isinstance(item, MediaAsset):
        return ExampleRef(item.id, item.description, item.image_bytes, item.path)
    if isinstance(item, MultimodalInput):
        return ExampleRef(item.item_id, item.text, item.image_bytes, None)
    return None


def normalize_example_ref(item: ExampleInput) -> ExampleRef:
    """Purely convert any supported ExampleInput into an ExampleRef value."""
    obj = _object_to_ref(item)
    if obj is not None:
        return obj
    if isinstance(item, Path):
        return ExampleRef(path=item)
    if isinstance(item, (bytes, bytearray, memoryview)):
        return ExampleRef(image_bytes=bytes(item))
    if isinstance(item, Mapping):
        return _mapping_to_ref(item)
    if isinstance(item, str):
        return ExampleRef(description=item)
    raise TypeError(f"Unsupported example input type: {type(item).__name__}")


def merge_asset(
    existing: MediaAsset,
    description: str | None,
    image_bytes: bytes | None,
    path_info: tuple[str | None, int | None, int | None],
    keep_bytes: bool,
) -> MediaAsset:
    """Non-destructively enrich an existing MediaAsset with optional fields."""
    p_str, mtime, size = path_info
    desc = existing.description if description is None else description
    kept = image_bytes if keep_bytes else existing.image_bytes
    return MediaAsset(
        id=existing.id, description=desc, bytes_sha256=existing.bytes_sha256,
        image_bytes=kept, path=p_str or existing.path,
        mtime_ns=mtime if mtime is not None else existing.mtime_ns,
        size_bytes=size if size is not None else existing.size_bytes,
    )
