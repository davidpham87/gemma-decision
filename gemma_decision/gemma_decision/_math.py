"""Zero-dependency pure NumPy & stdlib value types and math primitives.

Kept strictly free of MediaPipe imports so cached serving (`InputCache.load`,
`CompiledSchema.load`, `heads.fit_*`, `ParameterizedCEL`) runs with zero
MediaPipe / LiteRT runtime overhead.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

PromptMode = Literal["cls", "qa", "raw"]
EmbeddingDtype = Literal["float32", "float16", "int8"]
VALID_EMBEDDING_DTYPES: tuple[str, ...] = ("float32", "float16", "int8")

TASK_PREFIXES: dict[PromptMode, str] = {
    "cls": "task: classification | query: ",
    "qa": "task: question answering | query: ",
    "raw": "",
}


DTYPE_PRECISION_RANK: dict[str, int] = {"int8": 1, "float16": 2, "float32": 3}


def validate_embedding_dtype(dtype: str) -> EmbeddingDtype:
    """Validate embedding storage/eval dtype against supported codecs."""
    if dtype not in VALID_EMBEDDING_DTYPES:
        raise ValueError(f"Unsupported embedding_dtype={dtype!r}; expected {VALID_EMBEDDING_DTYPES}.")
    return dtype  # type: ignore[return-value]


def dtype_precision_rank(dtype: str) -> int:
    """Return monotonic precision rank (int8=1 < float16=2 < float32=3)."""
    validate_embedding_dtype(dtype)
    return DTYPE_PRECISION_RANK[dtype]


@dataclass(frozen=True)
class MultimodalInput:
    """Immutable input value consisting of text, raw image bytes (PNG/JPEG), or both."""

    text: str | None = None
    image_bytes: bytes | None = None
    item_id: str | None = None

    def content_key(self, mode: PromptMode = "cls", model_id: str = "") -> str:
        """Stable SHA-256 content hash for deduplicating and caching embeddings."""
        h = hashlib.sha256()
        h.update(mode.encode("utf-8"))
        h.update(b"\x00")
        if model_id:
            h.update(model_id.encode("utf-8"))
        h.update(b"\x00")
        if self.text is not None:
            h.update(self.text.encode("utf-8"))
        h.update(b"\x01")
        if self.image_bytes is not None:
            h.update(self.image_bytes)
        return h.hexdigest()


def normalize_l2(x: np.ndarray) -> np.ndarray:
    """L2-normalize 1D `[D]` or 2D `[N, D]` float32 embeddings safely."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / max(n, 1e-12)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def compress_mrl(
    embeddings: np.ndarray, dim: int = 256, quantize_int8: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Matryoshka Representation Learning (MRL) truncation + optional symmetric int8 quantization."""
    arr = np.asarray(embeddings, dtype=np.float32)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    trunc = normalize_l2(arr[:, :dim].copy())
    if not quantize_int8:
        return (trunc[0] if was_1d else np.ascontiguousarray(trunc, dtype=np.float32)), None

    scales = np.maximum(np.max(np.abs(trunc), axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(trunc / scales[:, None]), -127, 127).astype(np.int8)
    if was_1d:
        return q[0], scales[0:1]
    return np.ascontiguousarray(q, dtype=np.int8), scales


def dequantize_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize symmetric int8 MRL vectors back to float32."""
    arr = q.astype(np.float32)
    if arr.ndim == 1:
        return arr * float(scales[0] if np.ndim(scales) else scales)
    return arr * scales[:, None]


def encode_embedding(
    vec: np.ndarray, dim: int, dtype: EmbeddingDtype
) -> tuple[bytes, float | None]:
    """MRL-truncate/normalize `vec` to `dim` and encode as float32, float16, or int8."""
    validate_embedding_dtype(dtype)
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if dim < 1 or dim > arr.size:
        raise ValueError(f"Requested embedding_dim={dim} outside [1, {arr.size}].")
    v = normalize_l2(arr[:dim].copy()) if dim < arr.size else np.ascontiguousarray(arr, np.float32)
    if dtype == "float32":
        return v.tobytes(), None
    if dtype == "float16":
        return np.ascontiguousarray(v, dtype=np.float16).tobytes(), None
    sc = max(float(np.max(np.abs(v))) / 127.0, 1e-8)
    q = np.clip(np.round(v / sc), -127, 127).astype(np.int8)
    return q.tobytes(), sc


def _decode_raw_blob(
    blob: bytes, stored_dtype: EmbeddingDtype, scale: float | None
) -> np.ndarray:
    if stored_dtype == "float32":
        return np.frombuffer(blob, dtype=np.float32).copy()
    if stored_dtype == "float16":
        return np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    q = np.frombuffer(blob, dtype=np.int8)
    return dequantize_int8(q, np.asarray([scale or 0.0], dtype=np.float32))


def decode_embedding(
    blob: bytes, stored_dim: int, stored_dtype: EmbeddingDtype, scale: float | None,
    target_dim: int, target_dtype: EmbeddingDtype,
) -> np.ndarray:
    """Decode stored blob, MRL-truncate to `target_dim`, and apply `target_dtype`."""
    validate_embedding_dtype(stored_dtype)
    validate_embedding_dtype(target_dtype)
    if target_dim < 1 or target_dim > stored_dim:
        raise ValueError(f"Requested dim {target_dim} > stored dim {stored_dim}")
    v = _decode_raw_blob(blob, stored_dtype, scale)
    if target_dim < stored_dim:
        v = normalize_l2(v[:target_dim].copy())
    if target_dtype == "float16" and (stored_dtype != "float16" or target_dim < stored_dim):
        v = v.astype(np.float16).astype(np.float32)
    elif target_dtype == "int8" and (stored_dtype != "int8" or target_dim < stored_dim):
        sc = max(float(np.max(np.abs(v))) / 127.0, 1e-8)
        v = np.clip(np.round(v / sc), -127, 127).astype(np.int8).astype(np.float32) * sc
    return np.ascontiguousarray(v, dtype=np.float32)


def adapt_vector(
    vec: np.ndarray, dim: int, dtype: EmbeddingDtype = "float32"
) -> np.ndarray:
    """MRL-truncate/normalize `vec` to `dim` and apply `dtype` quantization."""
    validate_embedding_dtype(dtype)
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    if v.size < dim:
        raise ValueError(f"Embedding dim {v.size} < target dim {dim}.")
    if v.size > dim:
        v = normalize_l2(v[:dim].copy())
    if dtype == "float16":
        return np.ascontiguousarray(v.astype(np.float16), dtype=np.float32)
    if dtype == "int8":
        sc = max(float(np.max(np.abs(v))) / 127.0, 1e-8)
        q = np.clip(np.round(v / sc), -127, 127).astype(np.int8)
        return np.ascontiguousarray(q.astype(np.float32) * sc, dtype=np.float32)
    return np.ascontiguousarray(v, dtype=np.float32)


def adapt_matrix(
    mat: np.ndarray, dim: int, dtype: EmbeddingDtype = "float32"
) -> np.ndarray:
    """Adapt `[N, D]` float32 matrix to `(dim, dtype)` via MRL + quantization."""
    if mat.shape[0] == 0:
        return np.zeros((0, dim), dtype=np.float32)
    rows = [adapt_vector(row, dim, dtype) for row in mat]
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)
