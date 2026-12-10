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

TASK_PREFIXES: dict[PromptMode, str] = {
    "cls": "task: classification | query: ",
    "qa": "task: question answering | query: ",
    "raw": "",
}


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
    embeddings: np.ndarray,
    dim: int = 256,
    quantize_int8: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Matryoshka Representation Learning (MRL) truncation + optional symmetric int8 quantization.

    256d int8 reduces cache footprint by ~11.8x (3072 B -> 260 B per vector).
    """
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
