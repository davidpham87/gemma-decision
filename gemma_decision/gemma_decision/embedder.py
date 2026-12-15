"""MediaPipe UniversalEmbedder wrapper for EmbeddingGemma 2 (270M / 440M / 740M).

Defers MediaPipe imports until instantiation so pure cached NumPy serving incurs
zero MediaPipe / LiteRT runtime import cost.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._math import (
    TASK_PREFIXES,
    MultimodalInput,
    PromptMode,
    compress_mrl,
    dequantize_int8,
    normalize_l2,
)

__all__ = [
    "GemmaEmbedder",
    "MultimodalInput",
    "PromptMode",
    "TASK_PREFIXES",
    "normalize_l2",
    "compress_mrl",
    "dequantize_int8",
]


def _init_mp_embedder(
    model_path: Path, l2_normalize: bool, vision_tokens_per_image: int | None
) -> tuple[Any, Any, Any]:
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.retrieval import (
        ImagePart, TextPart, UniversalEmbedder, UniversalEmbedderOptions,
    )

    opts = UniversalEmbedderOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        l2_normalize=l2_normalize,
        vision_tokens_per_image=vision_tokens_per_image,
    )
    return UniversalEmbedder.create_from_options(opts), TextPart, ImagePart


class GemmaEmbedder:
    """Thin MediaPipe UniversalEmbedder boundary for EmbeddingGemma 2 `.litertlm` models."""

    def __init__(
        self,
        model_path: str | Path,
        l2_normalize: bool = True,
        vision_tokens_per_image: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        self.l2_normalize = l2_normalize
        self.vision_tokens_per_image = vision_tokens_per_image
        emb, tp, ip = _init_mp_embedder(
            self.model_path, l2_normalize, vision_tokens_per_image
        )
        self._embedder, self._TextPart, self._ImagePart = emb, tp, ip
        self._closed = False

    @property
    def model_id(self) -> str:
        if self.vision_tokens_per_image is not None:
            return f"{self.model_path.name}:vt{self.vision_tokens_per_image}"
        return self.model_path.name

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("GemmaEmbedder is already closed.")

    def __enter__(self) -> "GemmaEmbedder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._embedder.close()
            self._closed = True

    def embed_text(self, text: str, mode: PromptMode = "cls") -> np.ndarray:
        """Embed a single text string with exact DecisionMaker task prefix -> `[768]` float32."""
        self._check_open()
        prompted = f"{TASK_PREFIXES[mode]}{text}"
        res = self._embedder.embed_text(prompted)
        return np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    def embed_option(self, text: str, title: str = "none") -> np.ndarray:
        """Embed a question option/criterion string -> `[768]` float32."""
        self._check_open()
        prompted = f"title: {title} | text: {text}"
        res = self._embedder.embed_text(prompted)
        return np.asarray(res.embeddings[0].embedding, dtype=np.float32)

    def embed_image(self, image_bytes: bytes, prompt_text: str | None = None, mode: PromptMode = "cls") -> np.ndarray:
        """Embed an image (or image + optional text) using 440M / 740M multimodal models."""
        self._check_open()
        parts = []
        if prompt_text is not None:
            parts.append(self._TextPart(text=f"{TASK_PREFIXES[mode]}{prompt_text}"))
        elif TASK_PREFIXES[mode]:
            parts.append(self._TextPart(text=TASK_PREFIXES[mode]))
        parts.append(self._ImagePart(image_bytes=image_bytes))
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
        """Embed a sequence of inputs -> contiguous `[N, 768]` float32 matrix."""
        self._check_open()
        if not items:
            return np.zeros((0, 768), dtype=np.float32)
        vecs = [self.embed_item(it, mode=mode) for it in items]
        return np.ascontiguousarray(np.stack(vecs, axis=0), dtype=np.float32)
