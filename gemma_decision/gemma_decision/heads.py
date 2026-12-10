"""Fitted linear head utilities compatible with MediaPipe `.head` binaries and fast NumPy inference.

Zero top-level MediaPipe imports (MediaPipe is imported lazily only inside
`fit_mediapipe_choice_head`). All linear heads mark weight/bias arrays read-only
for true value semantics.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class FittedLinearHead:
    """Immutable linear classification head `logits = (X @ W.T + b) / temperature`."""

    class_names: tuple[str, ...]
    weights: np.ndarray        # [K, D] float32 (or [1, D] for binary sigmoid head), read-only
    biases: np.ndarray         # [K] float32 (or [1] for binary sigmoid head), read-only
    temperature: float = 1.0
    is_binary_sigmoid: bool = False
    prompt_mode: str = "cls"

    def __post_init__(self) -> None:
        w = np.ascontiguousarray(self.weights, dtype=np.float32)
        b = np.ascontiguousarray(self.biases, dtype=np.float32)
        w.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "biases", b)

    @property
    def dim(self) -> int:
        return int(self.weights.shape[1])


# ---------------------------------------------------------------------------
# MediaPipe `.head` Binary Protobuf Parser (Zero-Dependency)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    val, sh = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << sh
        if not (b & 0x80):
            return val, i
        sh += 7


def _read_pb_fields(buf: bytes) -> list[tuple[int, int, object]]:
    i, n = 0, len(buf)
    out: list[tuple[int, int, object]] = []
    while i < n:
        tag, i = _read_varint(buf, i)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, i = _read_varint(buf, i)
            out.append((fnum, wtype, v))
        elif wtype == 2:
            ln, i = _read_varint(buf, i)
            out.append((fnum, wtype, buf[i : i + ln]))
            i += ln
        elif wtype == 5:
            out.append((fnum, wtype, struct.unpack("<f", buf[i : i + 4])[0]))
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wtype} in MediaPipe .head")
    return out


def parse_mediapipe_head(head_bytes: bytes | Path) -> FittedLinearHead:
    """Extract exact `(class_names, W [K, D], b [K])` from a MediaPipe `.head` binary."""
    raw = head_bytes.read_bytes() if isinstance(head_bytes, Path) else head_bytes
    top = _read_pb_fields(raw)
    dim = int(next(v for f, w, v in top if f == 3 and w == 0))
    lin_bytes = next(v for f, w, v in top if f == 10 and w == 2)
    assert isinstance(lin_bytes, (bytes, bytearray))
    sub = _read_pb_fields(bytes(lin_bytes))

    class_names: list[str] = []
    weights_list: list[np.ndarray] = []
    biases_list: list[float] = []
    for fnum, wtype, val in sub:
        if fnum == 1 and wtype == 2:
            assert isinstance(val, (bytes, bytearray))
            class_names.append(val.decode("utf-8"))
        elif fnum == 2 and wtype == 2:
            assert isinstance(val, (bytes, bytearray))
            arr = np.frombuffer(val, dtype=np.float32).copy()
            if arr.size == dim:
                weights_list.append(arr)
            elif arr.size % dim == 0:
                weights_list.extend(arr.reshape(-1, dim))
        elif fnum == 3 and wtype == 2:
            assert isinstance(val, (bytes, bytearray))
            biases_list.extend(np.frombuffer(val, dtype=np.float32).tolist())
        elif fnum == 3 and wtype == 5:
            biases_list.append(float(val))  # type: ignore[arg-type]

    W = np.stack(weights_list, axis=0).astype(np.float32)
    b = np.asarray(biases_list, dtype=np.float32)
    return FittedLinearHead(
        class_names=tuple(class_names),
        weights=W,
        biases=b,
        temperature=1.0,
        is_binary_sigmoid=False,
        prompt_mode="cls",
    )


def fit_mediapipe_choice_head(
    model_path: str | Path,
    examples: Mapping[str, Sequence[str]],
    balance_class_weights: bool = True,
) -> bytes:
    """Fit a native MediaPipe `.head` binary via `DecisionMaker.fit_choice_head` (lazy MP import)."""
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.decision import DecisionMaker, DecisionMakerOptions

    dm = DecisionMaker.create_from_options(
        DecisionMakerOptions(base_options=BaseOptions(model_asset_path=str(model_path)))
    )
    try:
        return dm.fit_choice_head(examples=dict(examples), balance_class_weights=balance_class_weights)
    finally:
        dm.close()


# ---------------------------------------------------------------------------
# Fast Cached-Vector Linear Head Fitters (<50 ms on cached embeddings)
# ---------------------------------------------------------------------------

def fit_binary_head(
    X: np.ndarray,
    y: np.ndarray,
    reg: float = 0.005,
    balanced: bool = True,
    steps: int = 400,
    lr: float = 0.15,
    prompt_mode: str = "cls",
) -> FittedLinearHead:
    """Fast L2-regularized binary logistic regression on cached embeddings `[N, D]`."""
    X64 = np.asarray(X, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64).reshape(-1)
    N, D = X64.shape
    if balanced:
        n_pos = max(float(np.sum(y_f == 1)), 1.0)
        n_neg = max(float(np.sum(y_f == 0)), 1.0)
        sw = np.where(y_f == 1, N / (2.0 * n_pos), N / (2.0 * n_neg))
    else:
        sw = np.ones(N, dtype=np.float64)
    sw /= np.sum(sw)

    w = np.zeros(D, dtype=np.float64)
    b = 0.0
    m_w, v_w = np.zeros(D, dtype=np.float64), np.zeros(D, dtype=np.float64)
    m_b, v_b = 0.0, 0.0
    for t in range(1, steps + 1):
        z = np.clip(X64 @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y_f) * sw
        gw = X64.T @ err + reg * w
        gb = float(np.sum(err))
        m_w = 0.9 * m_w + 0.1 * gw
        v_w = 0.999 * v_w + 0.001 * (gw * gw)
        m_b = 0.9 * m_b + 0.1 * gb
        v_b = 0.999 * v_b + 0.001 * (gb * gb)
        w -= lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
        b -= lr * (m_b / (1.0 - 0.9 ** t)) / (np.sqrt(v_b / (1.0 - 0.999 ** t)) + 1e-8)
        if t % 50 == 0 and np.max(np.abs(gw)) < 1e-5:
            break

    return FittedLinearHead(
        class_names=("true",),
        weights=w[None, :].astype(np.float32),
        biases=np.asarray([b], dtype=np.float32),
        temperature=1.0,
        is_binary_sigmoid=True,
        prompt_mode=prompt_mode,
    )


def fit_binary_head_cv(
    X: np.ndarray,
    y: np.ndarray,
    reg_grid: Sequence[float] = (0.001, 0.005, 0.02, 0.08),
    n_folds: int = 4,
    balanced: bool = True,
    prompt_mode: str = "cls",
) -> tuple[FittedLinearHead, float]:
    """Select L2 regularization via stratified K-fold CV on `(X, y)`, masking skipped folds."""
    y_i = np.asarray(y, dtype=np.int64).reshape(-1)
    N = len(y_i)
    pos_idx = np.where(y_i == 1)[0]
    neg_idx = np.where(y_i == 0)[0]
    folds = np.zeros(N, dtype=np.int64)
    folds[pos_idx] = np.arange(len(pos_idx)) % n_folds
    folds[neg_idx] = np.arange(len(neg_idx)) % n_folds

    best_reg = reg_grid[0]
    best_f1 = -1.0
    for reg in reg_grid:
        oof = np.zeros(N, dtype=np.float32)
        evaluated = np.zeros(N, dtype=bool)
        for f in range(n_folds):
            vm = folds == f
            if np.sum(y_i[~vm] == 1) == 0 or np.sum(y_i[~vm] == 0) == 0:
                continue
            hd = fit_binary_head(X[~vm], y_i[~vm], reg=reg, balanced=balanced, steps=250, prompt_mode=prompt_mode)
            z = np.clip(X[vm] @ hd.weights[0] + hd.biases[0], -30.0, 30.0)
            oof[vm] = 1.0 / (1.0 + np.exp(-z))
            evaluated[vm] = True
        if not np.any(evaluated):
            continue
        ye = y_i[evaluated]
        pe = (oof[evaluated] >= 0.5).astype(np.int64)
        tp = int(np.sum((ye == 1) & (pe == 1)))
        fp = int(np.sum((ye == 0) & (pe == 1)))
        fn = int(np.sum((ye == 1) & (pe == 0)))
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_reg = f1, reg

    head = fit_binary_head(X, y_i, reg=best_reg, balanced=balanced, steps=400, prompt_mode=prompt_mode)
    return head, float(best_reg)


def fit_multiclass_head(
    X: np.ndarray,
    y_indices: np.ndarray,
    class_names: Sequence[str],
    reg: float = 0.005,
    balanced: bool = True,
    steps: int = 400,
    lr: float = 0.15,
    prompt_mode: str = "cls",
) -> FittedLinearHead:
    """Fast L2-regularized multinomial softmax regression on cached embeddings `[N, D]`."""
    X64 = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_indices, dtype=np.int64).reshape(-1)
    N, D = X64.shape
    K = len(class_names)
    Y_oh = np.eye(K, dtype=np.float64)[y]

    if balanced:
        counts = np.maximum(np.bincount(y, minlength=K).astype(np.float64), 1.0)
        sw = N / (K * counts[y])
    else:
        sw = np.ones(N, dtype=np.float64)
    sw /= np.sum(sw)

    W = np.zeros((K, D), dtype=np.float64)
    b = np.zeros(K, dtype=np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)

    for t in range(1, steps + 1):
        Z = X64 @ W.T + b[None, :]
        Z -= np.max(Z, axis=1, keepdims=True)
        E = np.exp(Z)
        P = E / np.sum(E, axis=1, keepdims=True)
        diff = (P - Y_oh) * sw[:, None]
        gW = diff.T @ X64 + reg * W
        gb = np.sum(diff, axis=0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * (gW * gW)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb * gb)
        W -= lr * (mW / (1.0 - 0.9 ** t)) / (np.sqrt(vW / (1.0 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1.0 - 0.9 ** t)) / (np.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)
        if t % 50 == 0 and np.max(np.abs(gW)) < 1e-5:
            break

    return FittedLinearHead(
        class_names=tuple(class_names),
        weights=W.astype(np.float32),
        biases=b.astype(np.float32),
        temperature=1.0,
        is_binary_sigmoid=False,
        prompt_mode=prompt_mode,
    )


def fit_sibling_contrast_heads(
    X: np.ndarray,
    y_target: np.ndarray,
    sibling_labels: Mapping[str, np.ndarray],
    target_name: str = "target",
) -> dict[str, FittedLinearHead]:
    """Train a clean non-sibling head + dedicated pairwise sibling-contrast heads."""
    yt = np.asarray(y_target, dtype=np.int64).reshape(-1)
    sib_any = np.zeros(len(yt), dtype=bool)
    for ys in sibling_labels.values():
        sib_any |= np.asarray(ys, dtype=np.int64).reshape(-1) == 1

    clean_mask = (yt == 1) | ((yt == 0) & (~sib_any))
    clean_head, _ = fit_binary_head_cv(X[clean_mask], yt[clean_mask])
    out: dict[str, FittedLinearHead] = {f"{target_name}_vs_clean": clean_head}

    for sib_name, ys_raw in sibling_labels.items():
        ys = np.asarray(ys_raw, dtype=np.int64).reshape(-1)
        pure_pos = (yt == 1) & (ys == 0)
        pure_neg = (ys == 1) & (yt == 0)
        mask = pure_pos | pure_neg
        if np.sum(pure_pos) == 0 or np.sum(pure_neg) == 0:
            continue
        hd, _ = fit_binary_head_cv(X[mask], pure_pos[mask].astype(np.int64))
        out[f"{target_name}_vs_{sib_name}"] = hd
    return out
