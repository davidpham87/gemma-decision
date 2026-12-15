"""Cache-aware schema compilation helpers and example-based fitted questions.

Allows `CompiledSchema.compile(..., cache=asset_cache)` to reuse cached image
and text embeddings (resolved by ID, SHA-256 bytes, or stat-cached Path) for
both zero-shot prototypes and fitted linear heads during APO loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ._math import (
    EmbeddingDtype, MultimodalInput, PromptMode, adapt_matrix, adapt_vector, normalize_l2,
)
from .asset_types import ExampleInput, ExampleRef
from .assets import AssetCache, normalize_example_ref, option_content_key
from .cache import InputCache
from .heads import (
    FittedLinearHead, fit_binary_head, fit_binary_head_cv, fit_multiclass_head,
    parse_mediapipe_head,
)
from .sqlite_cache import SqliteAssetCache, open_managed_cache

if TYPE_CHECKING:
    from .embedder import GemmaEmbedder

SchemaCache = AssetCache | SqliteAssetCache | InputCache
CacheSpec = SchemaCache | str | Path | None


def resolve_schema_cache(
    cache: CacheSpec,
    model_id: str = "",
    embedding_dim: int | None = None,
    embedding_dtype: EmbeddingDtype | None = None,
) -> SchemaCache | None:
    """Resolve `'auto'` or a SQLite path into a pooled `SqliteAssetCache`."""
    if isinstance(cache, (str, Path)):
        eff_dim = 256 if embedding_dim is None else int(embedding_dim)
        eff_dtype: EmbeddingDtype = "int8" if embedding_dtype is None else embedding_dtype
        return open_managed_cache(
            cache, model_id=model_id,
            embedding_dim=eff_dim, embedding_dtype=eff_dtype,
        )
    return cache


def verify_cache_model(cache: SchemaCache, model_id: str) -> None:
    """Verify cache provenance matches `model_id` across all cache backends."""
    if isinstance(cache, AssetCache):
        cache.vectors.verify_model_id(model_id)
    else:
        cache.verify_model_id(model_id)


@dataclass(frozen=True)
class BinaryExamplesQuestion:
    """Binary linear head compiled from cached/embeddable/direct examples."""

    positive_examples: Sequence[ExampleInput]
    negative_examples: Sequence[ExampleInput]
    reg_grid: tuple[float, ...] = (0.001, 0.005, 0.02, 0.08)
    n_folds: int = 4
    balanced: bool = True
    threshold: float = 0.5
    temperature: float = 1.0
    prompt_mode: PromptMode = "cls"


@dataclass(frozen=True)
class ChoiceExamplesQuestion:
    """K-way linear head compiled from cached/embeddable/direct examples."""

    examples: Mapping[str, Sequence[ExampleInput]]
    reg: float = 0.005
    balanced: bool = True
    temperature: float = 1.0
    prompt_mode: PromptMode = "cls"


def new_compile_stats() -> dict[str, Any]:
    """Create a fresh compilation cache & timing stats dictionary."""
    return {
        "option_hits": 0, "option_misses": 0,
        "example_hits": 0, "example_misses": 0, "unique_example_misses": 0,
        "direct_embeddings": 0, "embed_ms": 0.0, "fit_ms": 0.0,
    }


def _embed_option_input_cache(
    cache: InputCache, embedder: GemmaEmbedder | None, text: str, title: str,
    dim: int = 768, dtype: EmbeddingDtype = "float32",
) -> tuple[np.ndarray, bool]:
    key = option_content_key(text=text, title=title)
    idx = cache.index_of(key)
    if idx is not None:
        return cache.get_matrix_by_indices([idx], dim=dim)[0], True
    if embedder is None:
        raise KeyError(f"Option cache miss for {text!r} with no embedder.")
    vec = embedder.embed_option(text, title=title)
    if not cache.model_id:
        cache.model_id = embedder.model_id
    cache.put_vector(key, vec)
    return _adapt_direct_vec(vec, dim, dtype), False


def embed_option_cached(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None, text: str,
    title: str, stats: dict[str, Any], dim: int = 768, dtype: EmbeddingDtype | None = None,
) -> np.ndarray:
    """Fetch or compute a zero-shot option vector, updating cache stats."""
    t0, eff_dt = time.perf_counter(), dtype or "float32"
    if isinstance(cache, SqliteAssetCache):
        vec, hit = cache.get_or_embed_option(embedder, text, title=title, dim=dim, dtype=dtype)
    elif isinstance(cache, AssetCache):
        vec, hit = cache.get_or_embed_option(embedder, text, title=title, dim=dim)
    elif isinstance(cache, InputCache):
        vec, hit = _embed_option_input_cache(cache, embedder, text, title, dim=dim, dtype=eff_dt)
    elif embedder is None:
        raise ValueError("Zero-shot question requires a GemmaEmbedder.")
    else:
        vec, hit = _adapt_direct_vec(embedder.embed_option(text, title=title), dim, eff_dt), False
    stats["embed_ms"] += (time.perf_counter() - t0) * 1000.0
    k = "option_hits" if hit else "option_misses"
    stats[k] = stats.get(k, 0) + 1
    return vec


def _is_plain_text_proto(proto: ExampleInput, cache: SchemaCache | None) -> bool:
    if not isinstance(proto, str):
        return False
    return not (isinstance(cache, (AssetCache, SqliteAssetCache)) and cache.has_id(proto))


def _to_direct_mm(item: ExampleInput) -> MultimodalInput:
    ref = normalize_example_ref(item)
    if ref.id and ref.image_bytes is None and ref.path is None and ref.description is None:
        raise ValueError(f"ExampleRef(id={ref.id!r}) requires an AssetCache.")
    img = ref.image_bytes
    if img is None and ref.path is not None:
        img = Path(ref.path).read_bytes()
    return MultimodalInput(text=ref.description, image_bytes=img, item_id=ref.id)


def _extract_direct_vec(item: ExampleInput) -> np.ndarray | None:
    if isinstance(item, np.ndarray):
        return item
    if isinstance(item, ExampleRef) and item.embedding is not None:
        return item.embedding
    return None


def _adapt_direct_vec(
    vec: np.ndarray, dim: int, dtype: EmbeddingDtype = "float32"
) -> np.ndarray:
    return adapt_vector(vec, dim, dtype)


def _fetch_examples_matrix(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    items: Sequence[ExampleInput], mode: PromptMode, dim: int, use_int8: bool,
    dtype: EmbeddingDtype | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    if isinstance(cache, SqliteAssetCache):
        return cache.get_or_embed_examples(embedder, items, mode=mode, dim=dim, use_int8=use_int8, dtype=dtype)
    if isinstance(cache, AssetCache):
        return cache.get_or_embed_examples(embedder, items, mode=mode, dim=dim, use_int8=use_int8)
    mm = [_to_direct_mm(it) for it in items]
    if isinstance(cache, InputCache):
        X, st = cache.get_or_embed(embedder, mm, mode=mode, dim=dim, use_int8=(use_int8 or dtype == "int8"))
        return X, {**st, "unique_misses": st["misses"]}
    if embedder is None:
        raise ValueError("Example question requires an embedder or cache.")
    eff_dt: EmbeddingDtype = dtype if dtype is not None else ("int8" if use_int8 else "float32")
    raw_mat = embedder.embed_batch(mm, mode=mode)
    return adapt_matrix(raw_mat, dim, eff_dt), {
        "hits": 0, "misses": len(items), "unique_misses": len(items),
    }


def _merge_direct_and_fetched(
    n_total: int, direct: Sequence[tuple[int, np.ndarray]],
    fetch: Sequence[tuple[int, ExampleInput]], X_f: np.ndarray,
    dtype: EmbeddingDtype = "float32",
) -> np.ndarray:
    out = np.empty((n_total, X_f.shape[1]), dtype=np.float32)
    for pos, vec in direct:
        out[pos] = _adapt_direct_vec(vec, X_f.shape[1], dtype)
    for idx, (pos, _) in enumerate(fetch):
        out[pos] = X_f[idx]
    return out


def fetch_examples_with_stats(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    items: Sequence[ExampleInput], mode: PromptMode, dim: int, use_int8: bool,
    dtype: EmbeddingDtype | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Resolve direct embeddings + cached/embedded items into `[N, D]` + stats."""
    eff_dt: EmbeddingDtype = dtype if dtype is not None else ("int8" if use_int8 else "float32")
    direct = [(i, v) for i, it in enumerate(items) if (v := _extract_direct_vec(it)) is not None]
    fetch = [(i, it) for i, it in enumerate(items) if _extract_direct_vec(it) is None]
    if not fetch:
        mat = np.stack([_adapt_direct_vec(v, dim, eff_dt) for _, v in direct], axis=0) if direct else np.zeros((0, dim), np.float32)
        return np.ascontiguousarray(mat, np.float32), {"hits": 0, "misses": 0, "unique_misses": 0, "direct_embeddings": len(direct)}
    if not direct:
        X, st = _fetch_examples_matrix(embedder, cache, items, mode, dim, use_int8, dtype=dtype)
        return X, {**st, "direct_embeddings": 0}
    X_f, st = _fetch_examples_matrix(embedder, cache, [it for _, it in fetch], mode, dim, use_int8, dtype=dtype)
    return _merge_direct_and_fetched(len(items), direct, fetch, X_f, dtype=eff_dt), {**st, "direct_embeddings": len(direct)}


def embed_examples_cached(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    items: Sequence[ExampleInput], mode: PromptMode, dim: int, use_int8: bool,
    stats: dict[str, Any], dtype: EmbeddingDtype | None = None,
) -> np.ndarray:
    """Resolve direct/cached/new examples, updating compile timing and stats."""
    t0 = time.perf_counter()
    X, st = fetch_examples_with_stats(embedder, cache, items, mode, dim, use_int8, dtype=dtype)
    stats["embed_ms"] += (time.perf_counter() - t0) * 1000.0
    stats["example_hits"] += st["hits"]
    stats["example_misses"] += st["misses"]
    stats["unique_example_misses"] += st["unique_misses"]
    stats["direct_embeddings"] += st["direct_embeddings"]
    return X


def _embed_proto(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    proto: ExampleInput, title: str, mode: PromptMode,
    dim: int, use_int8: bool, stats: dict[str, Any],
    dtype: EmbeddingDtype | None = None,
) -> np.ndarray:
    if _is_plain_text_proto(proto, cache):
        return embed_option_cached(embedder, cache, str(proto), title, stats, dim=dim, dtype=dtype)
    return embed_examples_cached(embedder, cache, [proto], mode, dim, use_int8, stats, dtype=dtype)[0]


def compile_contrast_cached(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    positive: ExampleInput, negative: ExampleInput,
    prompt_mode: PromptMode, dim: int, use_int8: bool, stats: dict[str, Any],
    dtype: EmbeddingDtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compile a ContrastQuestion whose prototypes may be text OR images."""
    vp = _embed_proto(embedder, cache, positive, "yes", prompt_mode, dim, use_int8, stats, dtype=dtype)
    vn = _embed_proto(embedder, cache, negative, "no", prompt_mode, dim, use_int8, stats, dtype=dtype)
    diff = normalize_l2(vp - vn)
    return (2.0 * diff)[None, :].astype(np.float32), np.zeros(1, np.float32)


def compile_rubric_cached(
    embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    descriptions: Sequence[str], stats: dict[str, Any], dim: int = 768,
    dtype: EmbeddingDtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compile zero-shot choice/score options with optional cache reuse."""
    vecs = np.stack(
        [embed_option_cached(embedder, cache, d, "none", stats, dim=dim, dtype=dtype) for d in descriptions],
        axis=0,
    )
    centered = normalize_l2(vecs - np.mean(vecs, axis=0, keepdims=True))
    return centered.astype(np.float32), np.zeros(len(descriptions), np.float32)


def _fit_binary_from_matrix(
    q: BinaryExamplesQuestion, X: np.ndarray, n_pos: int, n_neg: int
) -> FittedLinearHead:
    y = np.concatenate([np.ones(n_pos, np.int64), np.zeros(n_neg, np.int64)])
    if len(q.reg_grid) > 1 and min(n_pos, n_neg) >= 2:
        folds = min(q.n_folds, n_pos, n_neg)
        hd, _ = fit_binary_head_cv(
            X, y, reg_grid=q.reg_grid, n_folds=folds,
            balanced=q.balanced, prompt_mode=q.prompt_mode,
        )
        return hd
    return fit_binary_head(
        X, y, reg=q.reg_grid[0], balanced=q.balanced, prompt_mode=q.prompt_mode
    )


def compile_binary_examples(
    q: BinaryExamplesQuestion, embedder: GemmaEmbedder | None,
    cache: SchemaCache | None, dim: int, use_int8: bool, stats: dict[str, Any],
    dtype: EmbeddingDtype | None = None,
) -> FittedLinearHead:
    """Embed (with cache) and fit a binary linear head from examples."""
    pos, neg = list(q.positive_examples), list(q.negative_examples)
    if not pos or not neg:
        raise ValueError("BinaryExamplesQuestion needs pos and neg examples.")
    X = embed_examples_cached(embedder, cache, pos + neg, q.prompt_mode, dim, use_int8, stats, dtype=dtype)
    t0 = time.perf_counter()
    hd = _fit_binary_from_matrix(q, X, len(pos), len(neg))
    stats["fit_ms"] += (time.perf_counter() - t0) * 1000.0
    return FittedLinearHead(
        hd.class_names, hd.weights, hd.biases, q.temperature, True, q.prompt_mode
    )


def _flatten_choice_examples(
    examples: Mapping[str, Sequence[ExampleInput]],
) -> tuple[tuple[str, ...], list[ExampleInput], np.ndarray]:
    names = tuple(examples.keys())
    if len(names) < 2:
        raise ValueError("ChoiceExamplesQuestion needs at least 2 classes.")
    items: list[ExampleInput] = []
    labels: list[int] = []
    for idx, cname in enumerate(names):
        exs = list(examples[cname])
        if not exs:
            raise ValueError(f"Choice class {cname!r} needs >= 1 example.")
        items.extend(exs)
        labels.extend([idx] * len(exs))
    return names, items, np.asarray(labels, dtype=np.int64)


def compile_choice_examples(
    q: ChoiceExamplesQuestion, embedder: GemmaEmbedder | None,
    cache: SchemaCache | None, dim: int, use_int8: bool, stats: dict[str, Any],
    dtype: EmbeddingDtype | None = None,
) -> FittedLinearHead:
    """Embed (with cache) and fit a K-way softmax head from examples."""
    names, items, y = _flatten_choice_examples(q.examples)
    X = embed_examples_cached(embedder, cache, items, q.prompt_mode, dim, use_int8, stats, dtype=dtype)
    t0 = time.perf_counter()
    hd = fit_multiclass_head(
        X, y, class_names=names, reg=q.reg,
        balanced=q.balanced, prompt_mode=q.prompt_mode,
    )
    stats["fit_ms"] += (time.perf_counter() - t0) * 1000.0
    return FittedLinearHead(
        hd.class_names, hd.weights, hd.biases, q.temperature, False, q.prompt_mode
    )


def _spec(
    name: str, kind: str, mode: str, W: np.ndarray, b: np.ndarray,
    classes: tuple[str, ...], temp: float, thresh: float, zs: bool,
) -> dict[str, Any]:
    return {
        "name": name, "kind": kind, "prompt_mode": mode, "W": W, "b": b,
        "class_names": classes, "temperature": temp, "threshold": thresh,
        "is_zeroshot": zs,
    }


def _fitted_spec(name: str, hd: FittedLinearHead, thresh: float = 0.5) -> dict[str, Any]:
    kind = "binary_sigmoid" if hd.is_binary_sigmoid else "choice"
    return _spec(name, kind, hd.prompt_mode, hd.weights, hd.biases, hd.class_names, hd.temperature, thresh, False)


def _compile_mp_choice(
    name: str, q: Any, embedder: GemmaEmbedder | None,
    cache: SchemaCache | None, stats: dict[str, Any], d_choice: float,
    dim: int = 768, dtype: EmbeddingDtype | None = None,
) -> dict[str, Any]:
    if q.fitted_head is not None:
        hd = parse_mediapipe_head(q.fitted_head)
        temp = q.temperature if q.temperature > 0 else hd.temperature
        return _spec(name, "choice", "cls", hd.weights, hd.biases, hd.class_names, temp, 0.5, False)
    keys = tuple(q.criteria.keys())
    W, b = compile_rubric_cached(embedder, cache, [q.criteria[k] for k in keys], stats, dim=dim, dtype=dtype)
    temp = q.temperature if q.temperature > 0 else d_choice
    return _spec(name, "choice", "qa", W, b, keys, temp, 0.5, True)


def _compile_mp_boolean(
    name: str, q: Any, embedder: GemmaEmbedder | None,
    cache: SchemaCache | None, stats: dict[str, Any], d_contrast: float,
    dim: int = 768, dtype: EmbeddingDtype | None = None,
) -> dict[str, Any]:
    if q.fitted_head is not None:
        hd = parse_mediapipe_head(q.fitted_head)
        temp = q.temperature if q.temperature > 0 else hd.temperature
        return _spec(name, "binary_softmax", "cls", hd.weights, hd.biases, hd.class_names, temp, q.threshold, False)
    W, b = compile_contrast_cached(embedder, cache, q.condition, f"Not: {q.condition}", "qa", dim, False, stats, dtype=dtype)
    temp = q.temperature if q.temperature > 0 else d_contrast
    return _spec(name, "binary_sigmoid", "qa", W, b, ("true",), temp, q.threshold, True)


def _compile_mediapipe_question(
    name: str, q: Any, embedder: GemmaEmbedder | None, cache: SchemaCache | None,
    stats: dict[str, Any], defaults: tuple[float, float, float], dim: int = 768,
    dtype: EmbeddingDtype | None = None,
) -> dict[str, Any]:
    from mediapipe.tasks.python.decision import BooleanQuestion, ChoiceQuestion, ScoreQuestion

    d_choice, d_score, d_contrast = defaults
    if isinstance(q, ChoiceQuestion):
        return _compile_mp_choice(name, q, embedder, cache, stats, d_choice, dim=dim, dtype=dtype)
    if isinstance(q, ScoreQuestion):
        keys = tuple(str(i + 1) for i in range(len(q.rubric)))
        W, b = compile_rubric_cached(embedder, cache, q.rubric, stats, dim=dim, dtype=dtype)
        temp = q.temperature if q.temperature > 0 else d_score
        return _spec(name, "score", "cls", W, b, keys, temp, 0.5, True)
    if isinstance(q, BooleanQuestion):
        return _compile_mp_boolean(name, q, embedder, cache, stats, d_contrast, dim=dim, dtype=dtype)
    raise TypeError(f"Unsupported question type for '{name}': {type(q)}")


def compile_question_spec(
    name: str, q: Any, contrast_cls: type, embedder: GemmaEmbedder | None,
    cache: SchemaCache | None, dim: int, use_int8: bool,
    stats: dict[str, Any], defaults: tuple[float, float, float],
    dtype: EmbeddingDtype | None = None,
) -> dict[str, Any]:
    """Compile any supported question into a plain weight-block spec dict."""
    if isinstance(q, FittedLinearHead):
        return _fitted_spec(name, q)
    if isinstance(q, BinaryExamplesQuestion):
        return _fitted_spec(name, compile_binary_examples(q, embedder, cache, dim, use_int8, stats, dtype=dtype), q.threshold)
    if isinstance(q, ChoiceExamplesQuestion):
        return _fitted_spec(name, compile_choice_examples(q, embedder, cache, dim, use_int8, stats, dtype=dtype))
    if isinstance(q, contrast_cls):
        W, b = compile_contrast_cached(embedder, cache, q.positive, q.negative, q.prompt_mode, dim, use_int8, stats, dtype=dtype)
        return _spec(name, "binary_sigmoid", q.prompt_mode, W, b, ("true",), q.temperature, 0.5, True)
    return _compile_mediapipe_question(name, q, embedder, cache, stats, defaults, dim=dim, dtype=dtype)
