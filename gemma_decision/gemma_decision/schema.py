"""Compiled, Disk-Cacheable Schema with Single-Matmul OpenBLAS NumPy Inference.

Compiles a schema of mixed MediaPipe questions (`ChoiceQuestion`, `ScoreQuestion`,
`BooleanQuestion`), zero-shot `ContrastQuestion` pairs, MediaPipe `.head` binaries,
and `FittedLinearHead`s into packed contiguous weight matrices `(W_cls, b_cls)` and
`(W_qa, b_qa)`.

Once compiled and saved to disk (`schema.save(...)`), inference over 1 or N cached
inputs requires ZERO MediaPipe calls and runs as 1–2 OpenBLAS NumPy matrix
multiplications (`X @ W.T + b`), delivering >100,000 docs/sec on CPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    ScoreQuestion,
)

from .cache import InputCache
from .embedder import GemmaEmbedder, MultimodalInput, normalize_l2
from .heads import FittedLinearHead, parse_mediapipe_head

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


@dataclass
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


@dataclass
class BatchDecisionResult:
    """Vectorized output from `CompiledSchema.evaluate_embeddings(...)`."""

    num_samples: int
    probs: dict[str, np.ndarray]        # [N, K] for choice/score, [N] for binary
    selected: dict[str, Any]            # list[str] for choice, [N] bool for binary, [N] float expected_score for score
    scores_for_cel: dict[str, np.ndarray]  # [N] float32 per binary/score question (ready for ParameterizedCEL!)

    def for_sample(self, idx: int) -> dict[str, Any]:
        """Extract single-sample human-readable decision dictionary."""
        out: dict[str, Any] = {}
        for k, sel in self.selected.items():
            p = self.probs[k]
            if p.ndim == 1:
                out[k] = {"value": bool(sel[idx]), "probability": float(p[idx])}
            else:
                out[k] = {"selected": sel[idx], "probabilities": p[idx].tolist()}
        return out


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)


class CompiledSchema:
    """Packed, disk-cacheable decision schema scored via NumPy OpenBLAS matrix multiplication."""

    def __init__(
        self,
        slots: list[_QuestionSlot],
        W_cls: np.ndarray,
        b_cls: np.ndarray,
        W_qa: np.ndarray,
        b_qa: np.ndarray,
        dim: int = 768,
        model_id: str = "",
    ) -> None:
        self._slots = slots
        self.W_cls = np.ascontiguousarray(W_cls, dtype=np.float32)
        self.b_cls = np.ascontiguousarray(b_cls, dtype=np.float32)
        self.W_qa = np.ascontiguousarray(W_qa, dtype=np.float32)
        self.b_qa = np.ascontiguousarray(b_qa, dtype=np.float32)
        self.W_cls_T = np.ascontiguousarray(self.W_cls.T, dtype=np.float32)
        self.W_qa_T = np.ascontiguousarray(self.W_qa.T, dtype=np.float32)
        self.dim = dim
        self.model_id = model_id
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
        """Compile MediaPipe / contrast / fitted questions into packed BLAS weight matrices.

        Zero-shot questions require `embedder`; pure fitted-head schemas need no embedder.
        """
        cls_W_blocks: list[np.ndarray] = []
        cls_b_blocks: list[np.ndarray] = []
        qa_W_blocks: list[np.ndarray] = []
        qa_b_blocks: list[np.ndarray] = []
        slots: list[_QuestionSlot] = []
        dim: int | None = None

        def add_block(mode: str, W_blk: np.ndarray, b_blk: np.ndarray) -> tuple[int, int]:
            nonlocal dim
            W_f = np.ascontiguousarray(W_blk, dtype=np.float32)
            b_f = np.ascontiguousarray(b_blk, dtype=np.float32)
            if dim is None:
                dim = int(W_f.shape[1])
            elif W_f.shape[1] != dim:
                raise ValueError(f"Dimension mismatch in schema: got {W_f.shape[1]}, expected {dim}")
            if mode == "cls":
                start = sum(x.shape[0] for x in cls_W_blocks)
                cls_W_blocks.append(W_f)
                cls_b_blocks.append(b_f)
                return start, start + W_f.shape[0]
            start = sum(x.shape[0] for x in qa_W_blocks)
            qa_W_blocks.append(W_f)
            qa_b_blocks.append(b_f)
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
            elif isinstance(q, ContrastQuestion):
                if embedder is None:
                    raise ValueError(f"Zero-shot ContrastQuestion '{name}' requires a GemmaEmbedder.")
                vp = embedder.embed_option(q.positive, title="yes")
                vn = embedder.embed_option(q.negative, title="no")
                diff = normalize_l2(vp - vn)
                # Centroid whitening: w_pos = +diff, w_neg = -diff -> logit_yes - logit_no = 2*(x . diff)/T
                W_blk = (2.0 * diff)[None, :]
                b_blk = np.zeros(1, dtype=np.float32)
                rs, re = add_block(q.prompt_mode, W_blk, b_blk)
                slots.append(_QuestionSlot(
                    name=name, kind="binary_sigmoid", prompt_mode=q.prompt_mode,
                    row_start=rs, row_end=re, class_names=("true",),
                    temperature=q.temperature, is_zeroshot=True,
                ))
            elif isinstance(q, ChoiceQuestion):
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
                    if embedder is None:
                        raise ValueError(f"Zero-shot ChoiceQuestion '{name}' requires a GemmaEmbedder.")
                    keys = tuple(q.criteria.keys())
                    vecs = np.stack(
                        [embedder.embed_option(q.criteria[k], title="none") for k in keys],
                        axis=0,
                    )
                    # Within-question centroid whitening (matches MediaPipe DecisionMaker)
                    centered = normalize_l2(vecs - np.mean(vecs, axis=0, keepdims=True))
                    temp = q.temperature if q.temperature > 0 else DEFAULT_CHOICE_TEMP
                    rs, re = add_block("qa", centered, np.zeros(len(keys), dtype=np.float32))
                    slots.append(_QuestionSlot(
                        name=name, kind="choice", prompt_mode="qa",
                        row_start=rs, row_end=re, class_names=keys,
                        temperature=temp, is_zeroshot=True,
                    ))
            elif isinstance(q, ScoreQuestion):
                if embedder is None:
                    raise ValueError(f"ScoreQuestion '{name}' requires a GemmaEmbedder.")
                keys = tuple(str(i + 1) for i in range(len(q.rubric)))
                vecs = np.stack(
                    [embedder.embed_option(desc, title="none") for desc in q.rubric],
                    axis=0,
                )
                centered = normalize_l2(vecs - np.mean(vecs, axis=0, keepdims=True))
                temp = q.temperature if q.temperature > 0 else DEFAULT_SCORE_TEMP
                rs, re = add_block("cls", centered, np.zeros(len(keys), dtype=np.float32))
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
                    if embedder is None:
                        raise ValueError(f"Zero-shot BooleanQuestion '{name}' requires a GemmaEmbedder.")
                    vp = embedder.embed_option(q.condition, title="yes")
                    vn = embedder.embed_option(f"Not: {q.condition}", title="no")
                    diff = normalize_l2(vp - vn)
                    temp = q.temperature if q.temperature > 0 else DEFAULT_CONTRAST_TEMP
                    rs, re = add_block("qa", (2.0 * diff)[None, :], np.zeros(1, dtype=np.float32))
                    slots.append(_QuestionSlot(
                        name=name, kind="binary_sigmoid", prompt_mode="qa",
                        row_start=rs, row_end=re, class_names=("true",),
                        temperature=temp, threshold=q.threshold, is_zeroshot=True,
                    ))
            else:
                raise TypeError(f"Unsupported question type for '{name}': {type(q)}")

        final_dim = dim if dim is not None else 768
        W_cls = np.vstack(cls_W_blocks) if cls_W_blocks else np.zeros((0, final_dim), dtype=np.float32)
        b_cls = np.concatenate(cls_b_blocks) if cls_b_blocks else np.zeros((0,), dtype=np.float32)
        W_qa = np.vstack(qa_W_blocks) if qa_W_blocks else np.zeros((0, final_dim), dtype=np.float32)
        b_qa = np.concatenate(qa_b_blocks) if qa_b_blocks else np.zeros((0,), dtype=np.float32)
        return cls(
            slots=slots, W_cls=W_cls, b_cls=b_cls, W_qa=W_qa, b_qa=b_qa,
            dim=final_dim, model_id=model_id or (embedder.model_path.name if embedder else ""),
        )

    def _get_transposed_weights(self, target_dim: int) -> tuple[np.ndarray, np.ndarray]:
        if target_dim == self.dim:
            return self.W_cls_T, self.W_qa_T
        if target_dim in self._sliced_cache:
            return self._sliced_cache[target_dim]
        if target_dim > self.dim:
            raise ValueError(f"Input dim {target_dim} exceeds compiled schema dim {self.dim}")

        W_cls_d = self.W_cls[:, :target_dim].copy()
        W_qa_d = self.W_qa[:, :target_dim].copy()
        # Re-normalize zero-shot prototype rows after MRL truncation so cosine scale stays calibrated
        for s in self._slots:
            if not s.is_zeroshot:
                continue
            mat = W_cls_d if s.prompt_mode == "cls" else W_qa_d
            blk = mat[s.row_start : s.row_end]
            scale = 2.0 if s.kind == "binary_sigmoid" else 1.0
            mat[s.row_start : s.row_end] = scale * normalize_l2(blk)

        pair = (
            np.ascontiguousarray(W_cls_d.T, dtype=np.float32),
            np.ascontiguousarray(W_qa_d.T, dtype=np.float32),
        )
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

        ref_arr = X_cls if X_cls is not None else X_qa
        assert ref_arr is not None
        if ref_arr.ndim == 1:
            X_cls = X_cls[None, :] if X_cls is not None else None
            X_qa = X_qa[None, :] if X_qa is not None else None
            ref_arr = X_cls if X_cls is not None else X_qa
            assert ref_arr is not None

        N, D = ref_arr.shape
        W_cls_T, W_qa_T = self._get_transposed_weights(D)

        # Single BLAS SGEMM per prompt mode across ALL questions & ALL N samples!
        L_cls = (np.ascontiguousarray(X_cls, dtype=np.float32) @ W_cls_T + self.b_cls) if self.needs_cls else None
        L_qa = (np.ascontiguousarray(X_qa, dtype=np.float32) @ W_qa_T + self.b_qa) if self.needs_qa else None

        probs: dict[str, np.ndarray] = {}
        selected: dict[str, Any] = {}
        scores_for_cel: dict[str, np.ndarray] = {}

        for s in self._slots:
            L = L_cls if s.prompt_mode == "cls" else L_qa
            assert L is not None
            z = L[:, s.row_start : s.row_end] / s.temperature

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
                # Expose per-class probabilities to CEL as `<name>_<class>`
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
        )

    def evaluate(
        self,
        items: Sequence[str | MultimodalInput],
        cache: InputCache,
        embedder: GemmaEmbedder | None = None,
        dim: int = 768,
        use_int8: bool = False,
    ) -> tuple[BatchDecisionResult, dict[str, Any]]:
        """End-to-end cached inference: embed misses via MediaPipe, score all via NumPy BLAS."""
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
        """Persist compiled schema matrices & metadata to `<path>.npz` + `<path>.json`."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        meta_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            npz_path,
            W_cls=self.W_cls,
            b_cls=self.b_cls,
            W_qa=self.W_qa,
            b_qa=self.b_qa,
        )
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
        meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return npz_path

    @classmethod
    def load(cls, path: str | Path) -> "CompiledSchema":
        """Reload a compiled schema from disk in <1 ms (zero MediaPipe calls)."""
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
