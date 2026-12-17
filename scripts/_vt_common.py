"""Shared pure utilities for MMSD2.0 visual-token scaling experiments."""

from __future__ import annotations

from typing import Any

import numpy as np

DATASET_ID = "coderchen01/MMSD2.0"
DATASET_CFG = "mmsd-v2"
MODEL_ID = "google/embeddinggemma-2"
MRL_DIM = 256
SAMPLE_N = 2000
FULL_N = 24635
SAMPLE_SEED = 42
TEST_GLOBAL_OFFSET = 19816 + 2410
VALID_SOFT_TOKENS = (70, 140, 280, 560, 1120)


def sample_stratified_test_indices(
    test_labels: np.ndarray,
    n_per_class: int = 1000,
    seed: int = SAMPLE_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic stratified test and global row indices."""
    rng = np.random.default_rng(seed)
    idx0 = np.sort(
        rng.choice(
            np.where(test_labels == 0)[0], size=n_per_class, replace=False
        )
    )
    idx1 = np.sort(
        rng.choice(
            np.where(test_labels == 1)[0], size=n_per_class, replace=False
        )
    )
    test_idx = np.sort(np.concatenate([idx0, idx1])).astype(np.int32)
    global_idx = (test_idx + TEST_GLOBAL_OFFSET).astype(np.int32)
    return test_idx, global_idx


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-12)).astype(np.float32)


def quantize_256d_int8(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 256d MRL, L2-normalize, and quantize to int8 + float32 scale."""
    normed = l2_normalize(vecs[:, :MRL_DIM].astype(np.float32))
    scale = np.maximum(np.max(np.abs(normed), axis=-1) / 127.0, 1e-12)
    q = np.clip(np.round(normed / scale[:, None]), -127, 127)
    return q.astype(np.int8), scale.astype(np.float32), normed


def dequantize_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize per-row symmetric int8 vectors back to float32."""
    return (q.astype(np.float32) * scale[:, None]).astype(np.float32)


def predict_full_runtime(
    elapsed_sec: float,
    n_images: int = SAMPLE_N,
    full_n: int = FULL_N,
) -> dict[str, Any]:
    """Project full 24,635-image runtime on 1x T4, 4x T4, and A100 est."""
    dt = max(float(elapsed_sec), 1e-6)
    n = max(int(n_images), 1)
    p1 = round((dt / n) * full_n / 60.0, 2)
    return {
        "img_per_sec": round(n / dt, 2),
        "ms_per_img": round(1000.0 * dt / n, 2),
        "pred_full_24635_1xT4_min": p1,
        "pred_full_24635_4xT4_min": round(p1 / 4.0, 2),
        "pred_full_24635_a100_est_range_min": [
            round(p1 / 8.0, 2), round(p1 / 5.0, 2),
        ],
        "a100_est_note": "Est. 5x-8x Ampere Tensor Core + SDPA factor",
    }
