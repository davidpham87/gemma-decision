"""MediaPipe UniversalEmbedder wrapper for EmbeddingGemma 2 (270M / 440M / 740M).

Handles text, image, and multimodal (text + image) inputs using exact
MediaPipe DecisionMaker task prefixes, plus MRL truncation and symmetric int8
quantization.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.retrieval import (
    ImagePart,
    TextPart,
    UniversalEmbedder,
    UniversalEmbedderOptions,
)

PromptMode = Literal["cls", "qa", "raw"]

TASK_PREFIXES: dict[PromptMode, str] = {
    "cls": "task: classification | query: ",
    "qa": "task: question answering | query: ",
    "raw": "",
}


@dataclass(frozen=True)
class MultimodalInput:
    """An input item consisting of text, raw image bytes (PNG/JPEG), or both."""

    text: str | None = None
    image_bytes: bytes | None = None
    item_id: str | None = None

    def content_key(self, mode: PromptMode = "cls") -> str:
        """Stable SHA-256 content hash for deduplicating and caching embeddings."""
        h = hashlib.sha256()
        h.update(mode.encode("utf-8"))
        h.update(b"\x00")
        if self.text is not None:
            h.update(self.text.encode("utf-8"))
        h.update(b"\x01")
        if self.image_bytes is not None:
            h.update(self.image_bytes)
        return h.hexdigest()


def normalize_l2(x: np.ndarray) -> np.ndarray:
    """L2-normalize 1D [D] or 2D [N, D] float32 embeddings safely."""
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


class GemmaEmbedder:
    """Thin MediaPipe UniversalEmbedder wrapper for EmbeddingGemma 2 `.litertlm` models."""

    def __init__(
        self,
        model_path: str | Path,
        l2_normalize: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"EmbeddingGemma 2 model not found: {self.model_path}")
        self.l2_normalize = l2_normalize
        self._embedder = UniversalEmbedder.create_from_options(
            UniversalEmbedderOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                l2_normalize=l2_normalize,
            )
        )
        self._closed = False

    def __enter__(self) -> "GemmaEmbedder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._embedder.close()
            self._closed = True

    def embed_text(self, text: str, mode: PromptMode = "cls") -> np.ndarray:
        """Embed a single text string with exact DecisionMaker task prefix -> [768] float32."""
        prompted = f"{TASK_PREFIXES[mode]}{text}"
        res = self._embedder.embed_text(prompted)
        return np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    def embed_option(self, text: str, title: str = "none") -> np.ndarray:
        """Embed a question option/criterion string -> [768] float32."""
        prompted = f"title: {title} | text: {text}"
        res = self._embedder.embed_text(prompted)
        return np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    def embed_image(self, image_bytes: bytes, prompt_text: str | None = None, mode: PromptMode = "cls") -> np.ndarray:
        """Embed an image (or image + optional text) using 440M / 740M multimodal models."""
        parts = []
        if prompt_text is not None:
            parts.append(TextPart(text=f"{TASK_PREFIXES[mode]}{prompt_text}"))
        elif TASK_PREFIXES[mode]:
            parts.append(TextPart(text=TASK_PREFIXES[mode]))
        parts.append(ImagePart(image_bytes=image_bytes))
        res = self._embedder.embed_content(parts)
        return np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    def embed_item(self, item: str | MultimodalInput, mode: PromptMode = "cls") -> np.ndarray:
        """Embed either a plain string or a MultimodalInput (text, image, or both)."""
        if isinstance(item, str):
            return self.embed_text(item, mode=mode)
        if item.image_bytes is not None:
            return self.embed_image(item.image_bytes, prompt_text=item.text, mode=mode)
        if item.text is not None:
            return self.embed_text(item.text, mode=mode)
        raise ValueError("MultimodalInput must specify text, image_bytes, or both.")

    def embed_batch(self, items: Sequence[str | MultimodalInput], mode: PromptMode = "cls") -> np.ndarray:
        """Embed a sequence of inputs -> contiguous [N, 768] float32 matrix."""
        if not items:
            return np.zeros((0, 768), dtype=np.float32)
        vecs = [self.embed_item(it, mode=mode) for it in items]
        return np.ascontiguousarray(np.stack(vecs, axis=0), dtype=np.float32)
