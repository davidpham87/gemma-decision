"""gemma_decision: Fast cached EmbeddingGemma 2 + MediaPipe DecisionMaker inference library."""

from .cache import InputCache
from .cel import (
    ParamBound,
    ParameterizedCEL,
    optimize_thresholds,
    optimize_thresholds_cv,
    score_operating_point,
)
from .embedder import (
    GemmaEmbedder,
    MultimodalInput,
    compress_mrl,
    dequantize_int8,
    normalize_l2,
)
from .heads import (
    FittedLinearHead,
    fit_binary_head,
    fit_binary_head_cv,
    fit_mediapipe_choice_head,
    fit_multiclass_head,
    fit_sibling_contrast_heads,
    parse_mediapipe_head,
)
from .native_pipe import NativeCachedDecisionPipe
from .schema import BatchDecisionResult, CompiledSchema, ContrastQuestion

__all__ = [
    "GemmaEmbedder",
    "MultimodalInput",
    "InputCache",
    "CompiledSchema",
    "ContrastQuestion",
    "BatchDecisionResult",
    "FittedLinearHead",
    "parse_mediapipe_head",
    "fit_mediapipe_choice_head",
    "fit_binary_head",
    "fit_binary_head_cv",
    "fit_multiclass_head",
    "fit_sibling_contrast_heads",
    "NativeCachedDecisionPipe",
    "ParameterizedCEL",
    "ParamBound",
    "optimize_thresholds",
    "optimize_thresholds_cv",
    "score_operating_point",
    "compress_mrl",
    "dequantize_int8",
    "normalize_l2",
]
