"""Compiled, Disk-Cacheable Schema with Single-Matmul OpenBLAS NumPy Inference.

Zero top-level MediaPipe imports: `CompiledSchema.load(...)` and
`evaluate_embeddings(...)` run in pure NumPy + stdlib without importing MediaPipe.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ._math import MultimodalInput, normalize_l2
from .cache import InputCache, _atomic_savez, _atomic_write_text
from .heads import FittedLinearHead, parse_mediapipe_head

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder

DEFAULT_CHOICE_TEMP = 0.08
DEFAULT_SCORE_TEMP = 0.08
DEFAULT_CONTRAST_TEMP = 0.05


@dataclass(frozen=True)
class ContrastQuestion:
    """Zero-shot binary sub-question defined by positive vs. negative prototype descriptions."""

    positive: str
    negative: str
    temperature: float = DEFAULT_CONTRAST_TEMP
    prompt_mode: str = "cls"


@dataclass(frozen=True)
class _QuestionSlot:
    name: str
    kind: str                  # "choice", "score", "binary_sigmoid", "binary_softmax"
    prompt_mode: str           # "cls" or "qa"
    row_start: int
    row_end: int
    class_names: tuple[str, ...]
    temperature: float
    threshold: float = 0.5
    is_zeroshot: bool = False


@dataclass(frozen=True)
class BatchDecisionResult:
    """Immutable vectorized output from `CompiledSchema.evaluate_embeddings(...)`."""

    num_samples: int
    probs: dict[str, np.ndarray]           # [N, K] for choice/score, [N] for binary
    selected: dict[str, Any]               # list[str] for choice, [N] bool for binary, [N] float for score
    scores_for_cel: dict[str, np.ndarray]  # [N] float32 per binary/score/class (ready for ParameterizedCEL)
    kinds: dict[str, str] = None  # type: ignore[assignment]

    def for_sample(self, idx: int) -> dict[str, Any]:
        """Extract single-sample human-readable decision dictionary."""
        out: dict[str, Any] = {}
        kinds = self.kinds or {}
        for k, sel in self.selected.items():
            p = self.probs[k]
            kind = kinds.get(k, "binary_sigmoid" if p.ndim == 1 else "choice")
            if kind in ("binary_sigmoid", "binary_softmax"):
                out[k] = {"value": bool(sel[idx]), "probability": float(p[idx])}
            elif kind == "score":
                out[k] = {"expected_score": float(sel[idx]), "probabilities": p[idx].tolist()}
            else:
                out[k] = {"selected": sel[idx], "probabilities": p[idx].tolist()}
        return out


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)


def _require_embedder(embedder: GemmaEmbedder | None, qname: str) -> GemmaEmbedder:
    if embedder is None:
        raise ValueError(f"Zero-shot question '{qname}' requires a GemmaEmbedder.")
    return embedder


def _compile_zeroshot_contrast(
    embedder: GemmaEmbedder,
    positive: str,
    negative: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Within-question centroid-whitened binary contrast vector: 2 * norm(v_pos - v_neg)."""
    vp = embedder.embed_option(positive, title="yes")
    vn = embedder.embed_option(negative, title="no")
    diff = normalize_l2(vp - vn)
    return (2.0 * diff)[None, :].astype(np.float32), np.zeros(1, dtype=np.float32)


def _compile_zeroshot_rubric(
    embedder: GemmaEmbedder,
    descriptions: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Within-question centroid-whitened multi-option matrix matching MediaPipe DecisionMaker."""
    vecs = np.stack([embedder.embed_option(d, title="none") for d in descriptions], axis=0)
    centered = normalize_l2(vecs - np.mean(vecs, axis=0, keepdims=True))
    return centered.astype(np.float32), np.zeros(len(descriptions), dtype=np.float32)


def _readonly(arr: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(arr, dtype=np.float32)
    c.setflags(write=False)
    return c


class CompiledSchema:
    """Packed, immutable, disk-cacheable schema scored via OpenBLAS NumPy matrix multiplication."""

    def __init__(
        self,
        slots: Sequence[_QuestionSlot],
        W_cls: np.ndarray,
        b_cls: np.ndarray,
        W_qa: np.ndarray,
        b_qa: np.ndarray,
        dim: int = 768,
        model_id: str = "",
    ) -> None:
        self._slots: tuple[_QuestionSlot, ...] = tuple(slots)
        self.W_cls = _readonly(W_cls)
        self.b_cls = _readonly(b_cls)
        self.W_qa = _readonly(W_qa)
        self.b_qa = _readonly(b_qa)
        self.W_cls_T = _readonly(self.W_cls.T)
        self.W_qa_T = _readonly(self.W_qa.T)
        self.dim = dim
        self.model_id = model_id
        self._sliced_lock = threading.Lock()
        self._sliced_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def question_names(self) -> list[str]:
        return [s.name for s in self._slots]

    @property
    def needs_cls(self) -> bool:
        return self.W_cls.shape[0] > 0

    @property
    def needs_qa(self) -> bool:
        return self.W_qa.shape[0] > 0

    @classmethod
    def compile(
        cls,
        questions: Mapping[str, Any],
        embedder: GemmaEmbedder | None = None,
        model_id: str = "",
    ) -> "CompiledSchema":
        """Compile MediaPipe / contrast / fitted questions into packed BLAS weight matrices."""
        cls_W: list[np.ndarray] = []
        cls_b: list[np.ndarray] = []
        qa_W: list[np.ndarray] = []
        qa_b: list[np.ndarray] = []
        slots: list[_QuestionSlot] = []
        dim: int | None = None

        # Lazy import MediaPipe question dataclasses only if needed
        mp_types: tuple[type, type, type] | None = None

        def get_mp_types() -> tuple[type, type, type]:
            nonlocal mp_types
            if mp_types is None:
                from mediapipe.tasks.python.decision import BooleanQuestion, ChoiceQuestion, ScoreQuestion
                mp_types = (BooleanQuestion, ChoiceQuestion, ScoreQuestion)
            return mp_types

        def add_block(mode: str, W_blk: np.ndarray, b_blk: np.ndarray) -> tuple[int, int]:
            nonlocal dim
            if mode not in ("cls", "qa"):
                raise ValueError(f"Invalid prompt_mode={mode!r}; expected 'cls' or 'qa'.")
            W_f = np.ascontiguousarray(W_blk, dtype=np.float32)
            b_f = np.ascontiguousarray(b_blk, dtype=np.float32)
            if dim is None:
                dim = int(W_f.shape[1])
            elif W_f.shape[1] != dim:
                raise ValueError(f"Dimension mismatch in schema: got {W_f.shape[1]}, expected {dim}")
            W_list, b_list = (cls_W, cls_b) if mode == "cls" else (qa_W, qa_b)
            start = sum(x.shape[0] for x in W_list)
            W_list.append(W_f)
            b_list.append(b_f)
            return start, start + W_f.shape[0]

        for name, q in questions.items():
            if isinstance(q, FittedLinearHead):
                rs, re = add_block(q.prompt_mode, q.weights, q.biases)
                kind = "binary_sigmoid" if q.is_binary_sigmoid else "choice"
                slots.append(_QuestionSlot(
                    name=name, kind=kind, prompt_mode=q.prompt_mode,
                    row_start=rs, row_end=re, class_names=q.class_names,
                    temperature=q.temperature, is_zeroshot=False,
                ))
                continue

            if isinstance(q, ContrastQuestion):
                emb = _require_embedder(embedder, name)
                W_blk, b_blk = _compile_zeroshot_contrast(emb, q.positive, q.negative)
                rs, re = add_block(q.prompt_mode, W_blk, b_blk)
                slots.append(_QuestionSlot(
                    name=name, kind="binary_sigmoid", prompt_mode=q.prompt_mode,
                    row_start=rs, row_end=re, class_names=("true",),
                    temperature=q.temperature, is_zeroshot=True,
                ))
                continue

            BooleanQuestion, ChoiceQuestion, ScoreQuestion = get_mp_types()
            if isinstance(q, ChoiceQuestion):
                if q.fitted_head is not None:
                    hd = parse_mediapipe_head(q.fitted_head)
                    temp = q.temperature if q.temperature > 0 else hd.temperature
                    rs, re = add_block("cls", hd.weights, hd.biases)
                    slots.append(_QuestionSlot(
                        name=name, kind="choice", prompt_mode="cls",
                        row_start=rs, row_end=re, class_names=hd.class_names,
                        temperature=temp, is_zeroshot=False,
                    ))
                else:
                    emb = _require_embedder(embedder, name)
                    keys = tuple(q.criteria.keys())
                    W_blk, b_blk = _compile_zeroshot_rubric(emb, [q.criteria[k] for k in keys])
                    temp = q.temperature if q.temperature > 0 else DEFAULT_CHOICE_TEMP
                    rs, re = add_block("qa", W_blk, b_blk)
                    slots.append(_QuestionSlot(
                        name=name, kind="choice", prompt_mode="qa",
                        row_start=rs, row_end=re, class_names=keys,
                        temperature=temp, is_zeroshot=True,
                    ))
            elif isinstance(q, ScoreQuestion):
                emb = _require_embedder(embedder, name)
                keys = tuple(str(i + 1) for i in range(len(q.rubric)))
                W_blk, b_blk = _compile_zeroshot_rubric(emb, q.rubric)
                temp = q.temperature if q.temperature > 0 else DEFAULT_SCORE_TEMP
                rs, re = add_block("cls", W_blk, b_blk)
                slots.append(_QuestionSlot(
                    name=name, kind="score", prompt_mode="cls",
                    row_start=rs, row_end=re, class_names=keys,
                    temperature=temp, is_zeroshot=True,
                ))
            elif isinstance(q, BooleanQuestion):
                if q.fitted_head is not None:
                    hd = parse_mediapipe_head(q.fitted_head)
                    temp = q.temperature if q.temperature > 0 else hd.temperature
                    rs, re = add_block("cls", hd.weights, hd.biases)
                    slots.append(_QuestionSlot(
                        name=name, kind="binary_softmax", prompt_mode="cls",
                        row_start=rs, row_end=re, class_names=hd.class_names,
                        temperature=temp, threshold=q.threshold, is_zeroshot=False,
                    ))
                else:
                    emb = _require_embedder(embedder, name)
                    W_blk, b_blk = _compile_zeroshot_contrast(emb, q.condition, f"Not: {q.condition}")
                    temp = q.temperature if q.temperature > 0 else DEFAULT_CONTRAST_TEMP
                    rs, re = add_block("qa", W_blk, b_blk)
                    slots.append(_QuestionSlot(
                        name=name, kind="binary_sigmoid", prompt_mode="qa",
                        row_start=rs, row_end=re, class_names=("true",),
                        temperature=temp, threshold=q.threshold, is_zeroshot=True,
                    ))
            else:
                raise TypeError(f"Unsupported question type for '{name}': {type(q)}")

        final_dim = dim if dim is not None else 768
        W_cls_arr = np.vstack(cls_W) if cls_W else np.zeros((0, final_dim), dtype=np.float32)
        b_cls_arr = np.concatenate(cls_b) if cls_b else np.zeros((0,), dtype=np.float32)
        W_qa_arr = np.vstack(qa_W) if qa_W else np.zeros((0, final_dim), dtype=np.float32)
        b_qa_arr = np.concatenate(qa_b) if qa_b else np.zeros((0,), dtype=np.float32)
        return cls(
            slots=slots, W_cls=W_cls_arr, b_cls=b_cls_arr, W_qa=W_qa_arr, b_qa=b_qa_arr,
            dim=final_dim, model_id=model_id or (embedder.model_id if embedder else ""),
        )

    def _get_transposed_weights(self, target_dim: int) -> tuple[np.ndarray, np.ndarray]:
        if target_dim == self.dim:
            return self.W_cls_T, self.W_qa_T
        with self._sliced_lock:
            if target_dim in self._sliced_cache:
                return self._sliced_cache[target_dim]
            if target_dim > self.dim:
                raise ValueError(f"Input dim {target_dim} exceeds compiled schema dim {self.dim}")

            W_cls_d = self.W_cls[:, :target_dim].copy()
            W_qa_d = self.W_qa[:, :target_dim].copy()
            for s in self._slots:
                if not s.is_zeroshot:
                    continue
                mat = W_cls_d if s.prompt_mode == "cls" else W_qa_d
                blk = mat[s.row_start : s.row_end]
                scale = 2.0 if s.kind == "binary_sigmoid" else 1.0
                mat[s.row_start : s.row_end] = scale * normalize_l2(blk)

            pair = (_readonly(W_cls_d.T), _readonly(W_qa_d.T))
            self._sliced_cache[target_dim] = pair
            return pair

    def evaluate_embeddings(
        self,
        X_cls: np.ndarray | None = None,
        X_qa: np.ndarray | None = None,
    ) -> BatchDecisionResult:
        """Ultra-fast OpenBLAS NumPy matmul inference over precomputed `[N, D]` embeddings."""
        if self.needs_cls and X_cls is None:
            raise ValueError("Schema contains `cls`-mode questions; pass `X_cls`.")
        if self.needs_qa and X_qa is None:
            raise ValueError("Schema contains `qa`-mode questions; pass `X_qa`.")

        # Validate shapes independently so mismatched 1D/2D inputs never silently broadcast
        def _to_2d(arr: np.ndarray | None, label: str) -> np.ndarray | None:
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 1:
                a = a[None, :]
            elif a.ndim != 2:
                raise ValueError(f"{label} must be 1D or 2D, got shape {a.shape}")
            return np.ascontiguousarray(a, dtype=np.float32)

        Xc = _to_2d(X_cls, "X_cls")
        Xq = _to_2d(X_qa, "X_qa")
        if Xc is not None and Xq is not None and Xc.shape != Xq.shape:
            raise ValueError(f"Shape mismatch: X_cls={Xc.shape} vs X_qa={Xq.shape}")

        ref_arr = Xc if Xc is not None else Xq
        assert ref_arr is not None
        N, D = ref_arr.shape
        W_cls_T, W_qa_T = self._get_transposed_weights(D)

        L_cls = (Xc @ W_cls_T + self.b_cls) if (self.needs_cls and Xc is not None) else None
        L_qa = (Xq @ W_qa_T + self.b_qa) if (self.needs_qa and Xq is not None) else None

        probs: dict[str, np.ndarray] = {}
        selected: dict[str, Any] = {}
        scores_for_cel: dict[str, np.ndarray] = {}
        kinds: dict[str, str] = {}

        for s in self._slots:
            L = L_cls if s.prompt_mode == "cls" else L_qa
            assert L is not None
            z = L[:, s.row_start : s.row_end] / s.temperature
            kinds[s.name] = s.kind

            if s.kind == "binary_sigmoid":
                p = _sigmoid(z[:, 0])
                probs[s.name] = p
                selected[s.name] = p >= s.threshold
                scores_for_cel[s.name] = p
            elif s.kind == "binary_softmax":
                p2 = _softmax_2d(z)
                true_idx = s.class_names.index("true") if "true" in s.class_names else (1 if p2.shape[1] > 1 else 0)
                p_true = p2[:, true_idx]
                probs[s.name] = p_true
                selected[s.name] = p_true >= s.threshold
                scores_for_cel[s.name] = p_true
            elif s.kind == "choice":
                pk = _softmax_2d(z)
                arg = np.argmax(pk, axis=1)
                probs[s.name] = pk
                selected[s.name] = [s.class_names[int(j)] for j in arg]
                for j, cname in enumerate(s.class_names):
                    scores_for_cel[f"{s.name}_{cname}"] = pk[:, j]
            elif s.kind == "score":
                pk = _softmax_2d(z)
                k = pk.shape[1]
                weights = np.linspace(0.0, 1.0, k, dtype=np.float32)
                exp_score = pk @ weights
                probs[s.name] = pk
                selected[s.name] = exp_score
                scores_for_cel[s.name] = exp_score

        return BatchDecisionResult(
            num_samples=N,
            probs=probs,
            selected=selected,
            scores_for_cel=scores_for_cel,
            kinds=kinds,
        )

    def evaluate(
        self,
        items: Sequence[str | MultimodalInput],
        cache: InputCache,
        embedder: GemmaEmbedder | None = None,
        dim: int = 768,
        use_int8: bool = False,
    ) -> tuple[BatchDecisionResult, dict[str, Any]]:
        """End-to-end cached inference with provenance check: embed misses, score via NumPy BLAS."""
        cache.verify_model_id(self.model_id)
        stats: dict[str, Any] = {}
        X_cls = None
        X_qa = None
        if self.needs_cls:
            X_cls, stats["cls"] = cache.get_or_embed(embedder, items, mode="cls", dim=dim, use_int8=use_int8)
        if self.needs_qa:
            X_qa, stats["qa"] = cache.get_or_embed(embedder, items, mode="qa", dim=dim, use_int8=use_int8)
        res = self.evaluate_embeddings(X_cls=X_cls, X_qa=X_qa)
        return res, stats

    def save(self, path: str | Path) -> Path:
        """Atomically persist compiled schema matrices & manifest to `<path>.npz` + `<path>.json`."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        _atomic_savez(npz_path, W_cls=self.W_cls, b_cls=self.b_cls, W_qa=self.W_qa, b_qa=self.b_qa)
        manifest = {
            "version": 1,
            "dim": self.dim,
            "model_id": self.model_id,
            "slots": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "prompt_mode": s.prompt_mode,
                    "row_start": s.row_start,
                    "row_end": s.row_end,
                    "class_names": list(s.class_names),
                    "temperature": s.temperature,
                    "threshold": s.threshold,
                    "is_zeroshot": s.is_zeroshot,
                }
                for s in self._slots
            ],
        }
        _atomic_write_text(meta_path, json.dumps(manifest, indent=2))
        return npz_path

    @classmethod
    def load(cls, path: str | Path) -> "CompiledSchema":
        """Reload a compiled schema from disk in <1 ms (zero MediaPipe imports)."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        npz = np.load(npz_path)

        slots = [
            _QuestionSlot(
                name=d["name"],
                kind=d["kind"],
                prompt_mode=d["prompt_mode"],
                row_start=int(d["row_start"]),
                row_end=int(d["row_end"]),
                class_names=tuple(d["class_names"]),
                temperature=float(d["temperature"]),
                threshold=float(d["threshold"]),
                is_zeroshot=bool(d["is_zeroshot"]),
            )
            for d in manifest["slots"]
        ]
        return cls(
            slots=slots,
            W_cls=npz["W_cls"],
            b_cls=npz["b_cls"],
            W_qa=npz["W_qa"],
            b_qa=npz["b_qa"],
            dim=int(manifest["dim"]),
            model_id=str(manifest.get("model_id", "")),
        )
