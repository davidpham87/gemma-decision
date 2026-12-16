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

from ._math import EmbeddingDtype, MultimodalInput, normalize_l2
from .assets import AssetCache, ExampleInput
from .cache import InputCache, _atomic_savez, _atomic_write_text
from .heads import FittedLinearHead, parse_mediapipe_head
from .schema_compile import (
    BinaryExamplesQuestion,
    CacheSpec,
    ChoiceExamplesQuestion,
    SchemaCache,
    compile_question_spec,
    fetch_examples_with_stats,
    new_compile_stats,
    resolve_schema_cache,
    verify_cache_model,
)
from .sqlite_cache import SqliteAssetCache

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder

DEFAULT_CHOICE_TEMP = 0.08
DEFAULT_SCORE_TEMP = 0.08
DEFAULT_CONTRAST_TEMP = 0.05


@dataclass(frozen=True)
class ContrastQuestion:
    """Zero-shot binary sub-question defined by positive vs. negative prototypes."""

    positive: ExampleInput
    negative: ExampleInput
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
    selected: dict[str, Any]  # list[str] or [N] int32 (when return_str_labels=False) for choice, [N] bool/float
    scores_for_cel: dict[str, np.ndarray]  # [N] float32 per binary/score/class (ready for ParameterizedCEL)
    kinds: dict[str, str] = None  # type: ignore[assignment]
    class_names: dict[str, tuple[str, ...]] | None = None

    def for_sample(self, idx: int) -> dict[str, Any]:
        """Extract single-sample human-readable decision dictionary."""
        out: dict[str, Any] = {}
        kinds, cnames = self.kinds or {}, self.class_names or {}
        for k, sel in self.selected.items():
            p = self.probs[k]
            kind = kinds.get(k, "binary_sigmoid" if p.ndim == 1 else "choice")
            if kind in ("binary_sigmoid", "binary_softmax"):
                out[k] = {"value": bool(sel[idx]), "probability": float(p[idx])}
            elif kind == "score":
                out[k] = {"expected_score": float(sel[idx]), "probabilities": p[idx].tolist()}
            else:
                lbl = _resolve_choice_label(sel, idx, cnames, k)
                out[k] = {"selected": lbl, "probabilities": p[idx].tolist()}
        return out


def _resolve_choice_label(
    sel: Any, idx: int, cnames: dict[str, tuple[str, ...]], k: str,
) -> Any:
    if isinstance(sel, np.ndarray) and sel.dtype.kind in "iu":
        val = int(sel[idx])
        return cnames[k][val] if k in cnames else val
    return sel[idx]


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)


def _resolve_compile_mid(
    model_id: str, embedder: GemmaEmbedder | None, cache: SchemaCache | None
) -> str:
    if model_id:
        return model_id
    if embedder is not None:
        return embedder.model_id
    if isinstance(cache, SqliteAssetCache):
        return cache._effective_model_id(None)
    return cache.model_id if cache is not None else ""


def _readonly(arr: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(arr, dtype=np.float32)
    c.setflags(write=False)
    return c


def _append_spec(
    sp: dict[str, Any], buckets: dict[str, tuple[list[np.ndarray], list[np.ndarray]]],
    dim: int | None,
) -> tuple[_QuestionSlot, int]:
    mode = sp["prompt_mode"]
    if mode not in buckets:
        raise ValueError(f"Invalid prompt_mode={mode!r}; expected cls/qa.")
    W_f = np.ascontiguousarray(sp["W"], dtype=np.float32)
    b_f = np.ascontiguousarray(sp["b"], dtype=np.float32)
    if dim is not None and W_f.shape[1] != dim:
        raise ValueError(f"Dim mismatch: {W_f.shape[1]} vs {dim}")
    W_list, b_list = buckets[mode]
    start = sum(x.shape[0] for x in W_list)
    W_list.append(W_f)
    b_list.append(b_f)
    slot = _QuestionSlot(
        sp["name"], sp["kind"], mode, start, start + W_f.shape[0],
        sp["class_names"], sp["temperature"], sp["threshold"], sp["is_zeroshot"],
    )
    return slot, int(W_f.shape[1])


def _pack_question_specs(
    specs: Sequence[dict[str, Any]],
) -> tuple[list[_QuestionSlot], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack per-question weight blocks into contiguous cls/qa matrices."""
    buckets: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "cls": ([], []), "qa": ([], []),
    }
    slots: list[_QuestionSlot] = []
    dim: int | None = None
    for sp in specs:
        slot, dim = _append_spec(sp, buckets, dim)
        slots.append(slot)
    d = dim if dim is not None else 768
    cW, cb = buckets["cls"]
    qW, qb = buckets["qa"]
    Wc = np.vstack(cW) if cW else np.zeros((0, d), np.float32)
    bc = np.concatenate(cb) if cb else np.zeros((0,), np.float32)
    Wq = np.vstack(qW) if qW else np.zeros((0, d), np.float32)
    bq = np.concatenate(qb) if qb else np.zeros((0,), np.float32)
    return slots, Wc, bc, Wq, bq, d


def _to_2d_embeddings(arr: np.ndarray | None, label: str) -> np.ndarray | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    elif a.ndim != 2:
        raise ValueError(f"{label} must be 1D or 2D, got shape {a.shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


def _score_choice_or_score(
    s: _QuestionSlot, z: np.ndarray, probs: dict[str, np.ndarray],
    selected: dict[str, Any], scores_for_cel: dict[str, np.ndarray],
    return_str_labels: bool = True,
) -> None:
    pk = _softmax_2d(z)
    probs[s.name] = pk
    if s.kind == "choice":
        idxs = np.argmax(pk, axis=1)
        selected[s.name] = (
            [s.class_names[int(j)] for j in idxs]
            if return_str_labels else idxs.astype(np.int32)
        )
        for j, cname in enumerate(s.class_names):
            scores_for_cel[f"{s.name}_{cname}"] = pk[:, j]
        return
    exp_score = pk @ np.linspace(0.0, 1.0, pk.shape[1], dtype=np.float32)
    selected[s.name], scores_for_cel[s.name] = exp_score, exp_score


def _score_slot(
    s: _QuestionSlot, z: np.ndarray, probs: dict[str, np.ndarray],
    selected: dict[str, Any], scores_for_cel: dict[str, np.ndarray],
    return_str_labels: bool = True,
) -> None:
    if s.kind == "binary_sigmoid":
        p = _sigmoid(z[:, 0])
        probs[s.name], selected[s.name], scores_for_cel[s.name] = p, p >= s.threshold, p
    elif s.kind == "binary_softmax":
        p2 = _softmax_2d(z)
        idx = s.class_names.index("true") if "true" in s.class_names else (1 if p2.shape[1] > 1 else 0)
        pt = p2[:, idx]
        probs[s.name], selected[s.name], scores_for_cel[s.name] = pt, pt >= s.threshold, pt
    else:
        _score_choice_or_score(
            s, z, probs, selected, scores_for_cel, return_str_labels,
        )


def _slice_renorm_weights(
    slots: Sequence[_QuestionSlot], W_cls: np.ndarray, W_qa: np.ndarray, target_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    W_cls_d = W_cls[:, :target_dim].copy()
    W_qa_d = W_qa[:, :target_dim].copy()
    for s in slots:
        if not s.is_zeroshot:
            continue
        mat = W_cls_d if s.prompt_mode == "cls" else W_qa_d
        blk = mat[s.row_start : s.row_end]
        scale = 2.0 if s.kind == "binary_sigmoid" else 1.0
        mat[s.row_start : s.row_end] = scale * normalize_l2(blk)
    return (_readonly(W_cls_d.T), _readonly(W_qa_d.T))


def _slot_to_dict(s: _QuestionSlot) -> dict[str, Any]:
    return {
        "name": s.name, "kind": s.kind, "prompt_mode": s.prompt_mode,
        "row_start": s.row_start, "row_end": s.row_end,
        "class_names": list(s.class_names), "temperature": s.temperature,
        "threshold": s.threshold, "is_zeroshot": s.is_zeroshot,
    }


def _dict_to_slot(d: Mapping[str, Any]) -> _QuestionSlot:
    return _QuestionSlot(
        name=d["name"], kind=d["kind"], prompt_mode=d["prompt_mode"],
        row_start=int(d["row_start"]), row_end=int(d["row_end"]),
        class_names=tuple(d["class_names"]), temperature=float(d["temperature"]),
        threshold=float(d["threshold"]), is_zeroshot=bool(d["is_zeroshot"]),
    )


class CompiledSchema:
    """Packed, immutable, disk-cacheable schema scored via OpenBLAS NumPy matrix multiplication."""

    def __init__(
        self, slots: Sequence[_QuestionSlot], W_cls: np.ndarray, b_cls: np.ndarray,
        W_qa: np.ndarray, b_qa: np.ndarray, dim: int = 768, model_id: str = "",
    ) -> None:
        self._slots: tuple[_QuestionSlot, ...] = tuple(slots)
        self.W_cls, self.b_cls = _readonly(W_cls), _readonly(b_cls)
        self.W_qa, self.b_qa = _readonly(W_qa), _readonly(b_qa)
        self.W_cls_T, self.W_qa_T = _readonly(self.W_cls.T), _readonly(self.W_qa.T)
        self.dim, self.model_id = dim, model_id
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

    @staticmethod
    def _resolve_dim_dtype(
        resolved: SchemaCache | None, dim: int | None, dtype: EmbeddingDtype | None,
    ) -> tuple[int, EmbeddingDtype | None]:
        eff_dim = (resolved.embedding_dim if isinstance(resolved, SqliteAssetCache) else 768) if dim is None else int(dim)
        return eff_dim, dtype

    @classmethod
    def compile_with_stats(
        cls, questions: Mapping[str, Any], embedder: GemmaEmbedder | None = None,
        model_id: str = "", cache: CacheSpec = None,
        dim: int | None = None, use_int8: bool = False,
        dtype: EmbeddingDtype | None = None,
    ) -> tuple["CompiledSchema", dict[str, Any]]:
        """Compile questions with optional/managed cache and return stats."""
        stats = new_compile_stats()
        mid_hint = model_id or (embedder.model_id if embedder else "")
        cache_dtype: EmbeddingDtype | None = "int8" if (use_int8 and dtype is None) else dtype
        resolved = resolve_schema_cache(cache, mid_hint, dim, cache_dtype)
        eff_dim, eff_dtype = cls._resolve_dim_dtype(resolved, dim, dtype)
        dflts = (DEFAULT_CHOICE_TEMP, DEFAULT_SCORE_TEMP, DEFAULT_CONTRAST_TEMP)
        specs = [
            compile_question_spec(n, q, ContrastQuestion, embedder, resolved, eff_dim, use_int8, stats, dflts, dtype=eff_dtype)
            for n, q in questions.items()
        ]
        slots, Wc, bc, Wq, bq, final_dim = _pack_question_specs(specs)
        mid = _resolve_compile_mid(model_id, embedder, resolved)
        return cls(slots, Wc, bc, Wq, bq, dim=final_dim, model_id=mid), stats

    @classmethod
    def compile(
        cls, questions: Mapping[str, Any], embedder: GemmaEmbedder | None = None,
        model_id: str = "", cache: CacheSpec = None,
        dim: int | None = None, use_int8: bool = False,
        dtype: EmbeddingDtype | None = None,
    ) -> "CompiledSchema":
        """Compile MediaPipe / contrast / fitted / example questions into BLAS weights."""
        schema, _ = cls.compile_with_stats(
            questions, embedder=embedder, model_id=model_id,
            cache=cache, dim=dim, use_int8=use_int8, dtype=dtype,
        )
        return schema

    def _get_transposed_weights(self, target_dim: int) -> tuple[np.ndarray, np.ndarray]:
        if target_dim == self.dim:
            return self.W_cls_T, self.W_qa_T
        with self._sliced_lock:
            if target_dim in self._sliced_cache:
                return self._sliced_cache[target_dim]
            if target_dim > self.dim:
                raise ValueError(f"Input dim {target_dim} exceeds compiled schema dim {self.dim}")
            pair = _slice_renorm_weights(self._slots, self.W_cls, self.W_qa, target_dim)
            self._sliced_cache[target_dim] = pair
            return pair

    def _prepare_eval_matrices(
        self, X_cls: np.ndarray | None, X_qa: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
        if self.needs_cls and X_cls is None:
            raise ValueError("Schema contains `cls`-mode questions; pass `X_cls`.")
        if self.needs_qa and X_qa is None:
            raise ValueError("Schema contains `qa`-mode questions; pass `X_qa`.")
        Xc, Xq = _to_2d_embeddings(X_cls, "X_cls"), _to_2d_embeddings(X_qa, "X_qa")
        if Xc is not None and Xq is not None and Xc.shape != Xq.shape:
            raise ValueError(f"Shape mismatch: X_cls={Xc.shape} vs X_qa={Xq.shape}")
        ref = Xc if Xc is not None else Xq
        assert ref is not None
        return Xc, Xq, ref.shape[0], ref.shape[1]

    def evaluate_embeddings(
        self, X_cls: np.ndarray | None = None, X_qa: np.ndarray | None = None,
        return_str_labels: bool = True,
    ) -> BatchDecisionResult:
        """Ultra-fast OpenBLAS NumPy matmul inference over precomputed `[N, D]` embeddings."""
        Xc, Xq, n_samples, dim = self._prepare_eval_matrices(X_cls, X_qa)
        W_cls_T, W_qa_T = self._get_transposed_weights(dim)
        L_cls = (Xc @ W_cls_T + self.b_cls) if (self.needs_cls and Xc is not None) else None
        L_qa = (Xq @ W_qa_T + self.b_qa) if (self.needs_qa and Xq is not None) else None
        probs, selected, scores_for_cel, kinds, cnames = {}, {}, {}, {}, {}
        for s in self._slots:
            L = L_cls if s.prompt_mode == "cls" else L_qa
            assert L is not None
            kinds[s.name], cnames[s.name] = s.kind, s.class_names
            z = L[:, s.row_start : s.row_end] / s.temperature
            _score_slot(s, z, probs, selected, scores_for_cel, return_str_labels)
        return BatchDecisionResult(
            n_samples, probs, selected, scores_for_cel, kinds, cnames,
        )

    def _resolve_eval_cache(
        self, cache: CacheSpec, embedder: GemmaEmbedder | None,
        dim: int | None, use_int8: bool, dtype: EmbeddingDtype | None,
    ) -> tuple[SchemaCache, int]:
        eff_dim = self.dim if dim is None else int(dim)
        cdtype: EmbeddingDtype | None = (
            "int8" if (use_int8 and dtype is None) else dtype
        )
        mid = self.model_id or (embedder.model_id if embedder else "")
        resolved = resolve_schema_cache(cache, mid, eff_dim, cdtype)
        if resolved is None:
            raise ValueError(
                "evaluate() requires a cache instance, 'auto', or SQLite path."
            )
        verify_cache_model(resolved, self.model_id)
        return resolved, eff_dim

    def evaluate(
        self, items: Sequence[ExampleInput], cache: CacheSpec,
        embedder: GemmaEmbedder | None = None, dim: int | None = None,
        use_int8: bool = False, dtype: EmbeddingDtype | None = None,
        return_str_labels: bool = True,
    ) -> tuple[BatchDecisionResult, dict[str, Any]]:
        """End-to-end cached inference supporting InputCache, AssetCache, and SQLite."""
        resolved, eff_dim = self._resolve_eval_cache(
            cache, embedder, dim, use_int8, dtype,
        )
        stats, Xc, Xq = {}, None, None
        if self.needs_cls:
            Xc, stats["cls"] = fetch_examples_with_stats(embedder, resolved, items, "cls", eff_dim, use_int8, dtype=dtype)
        if self.needs_qa:
            Xq, stats["qa"] = fetch_examples_with_stats(embedder, resolved, items, "qa", eff_dim, use_int8, dtype=dtype)
        res = self.evaluate_embeddings(
            X_cls=Xc, X_qa=Xq, return_str_labels=return_str_labels,
        )
        return res, stats

    def save(self, path: str | Path) -> Path:
        """Atomically persist compiled schema matrices & manifest to `<path>.npz` + `<path>.json`."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_savez(npz_path, W_cls=self.W_cls, b_cls=self.b_cls, W_qa=self.W_qa, b_qa=self.b_qa)
        manifest = {
            "version": 1, "dim": self.dim, "model_id": self.model_id,
            "slots": [_slot_to_dict(s) for s in self._slots],
        }
        _atomic_write_text(npz_path.with_suffix(".json"), json.dumps(manifest, indent=2))
        return npz_path

    @classmethod
    def load(cls, path: str | Path) -> "CompiledSchema":
        """Reload a compiled schema from disk in <1 ms (zero MediaPipe imports)."""
        p = Path(path)
        npz_path = p if p.suffix == ".npz" else p.with_suffix(".npz")
        manifest = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as npz:
            slots = [_dict_to_slot(d) for d in manifest["slots"]]
            return cls(
                slots=slots, W_cls=npz["W_cls"], b_cls=npz["b_cls"],
                W_qa=npz["W_qa"], b_qa=npz["b_qa"],
                dim=int(manifest["dim"]), model_id=str(manifest.get("model_id", "")),
            )
