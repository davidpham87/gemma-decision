"""gemma_decision: Fast cached EmbeddingGemma 2 + MediaPipe DecisionMaker inference library.

Pure NumPy + C99 CEL serving imports cleanly with zero MediaPipe runtime overhead;
MediaPipe runtimes (`GemmaEmbedder`, `NativeCachedDecisionPipe`) load lazily on use.
"""

from ._math import EmbeddingDtype, MultimodalInput, compress_mrl, dequantize_int8, normalize_l2
from .asset_types import DatasetBatch
from .assets import (
    AssetCache,
    ExampleInput,
    ExampleRef,
    MediaAsset,
    asset_content_key,
    hash_bytes,
    normalize_example_ref,
    option_content_key,
)
from .cache import InputCache
from .cel import (
    ParamBound,
    ParameterizedCEL,
    optimize_thresholds,
    optimize_thresholds_cv,
    score_operating_point,
    xgboost_to_cel,
)
from .embedder import GemmaEmbedder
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
from .policy import (
    VALID_AGG_OPS,
    VALID_KINDS,
    aggregate_matrix,
    apply_decision_mode,
    apply_policy_diff,
    canonical_judgment_key,
    compile_policy_to_schema_specs,
    diff_policies,
    evaluate_policy_soa,
    policy_summary_map,
    update_hard_sample_weights,
    validate_policy,
)
from .row_index import (
    DEFAULT_ROW_KEYS_NAME,
    RowKeyError,
    RowKeyMap,
    ensure_unique_native_ids,
    extract_native_id,
    hash_row_content,
    load_embeddings_with_keys,
)
from .schema import BatchDecisionResult, CompiledSchema, ContrastQuestion
from .schema_compile import BinaryExamplesQuestion, ChoiceExamplesQuestion
from .sqlite_cache import (
    DEFAULT_CACHE_DB,
    SqliteAssetCache,
    clear_managed_cache_pool,
    default_cache_db_path,
    open_managed_cache,
)

__all__ = [
    "GemmaEmbedder",
    "MultimodalInput",
    "InputCache",
    "AssetCache",
    "SqliteAssetCache",
    "DatasetBatch",
    "DEFAULT_CACHE_DB",
    "default_cache_db_path",
    "open_managed_cache",
    "clear_managed_cache_pool",
    "MediaAsset",
    "ExampleRef",
    "ExampleInput",
    "hash_bytes",
    "asset_content_key",
    "option_content_key",
    "normalize_example_ref",
    "CompiledSchema",
    "ContrastQuestion",
    "BinaryExamplesQuestion",
    "ChoiceExamplesQuestion",
    "BatchDecisionResult",
    "FittedLinearHead",
    "parse_mediapipe_head",
    "fit_mediapipe_choice_head",
    "fit_binary_head",
    "fit_binary_head_cv",
    "fit_multiclass_head",
    "fit_sibling_contrast_heads",
    "NativeCachedDecisionPipe",
    "VALID_AGG_OPS",
    "VALID_KINDS",
    "aggregate_matrix",
    "apply_decision_mode",
    "apply_policy_diff",
    "canonical_judgment_key",
    "compile_policy_to_schema_specs",
    "diff_policies",
    "evaluate_policy_soa",
    "policy_summary_map",
    "update_hard_sample_weights",
    "validate_policy",
    "ParameterizedCEL",
    "ParamBound",
    "optimize_thresholds",
    "optimize_thresholds_cv",
    "score_operating_point",
    "xgboost_to_cel",
    "EmbeddingDtype",
    "compress_mrl",
    "dequantize_int8",
    "normalize_l2",
    "DEFAULT_ROW_KEYS_NAME",
    "RowKeyError",
    "RowKeyMap",
    "ensure_unique_native_ids",
    "extract_native_id",
    "hash_row_content",
    "load_embeddings_with_keys",
]
