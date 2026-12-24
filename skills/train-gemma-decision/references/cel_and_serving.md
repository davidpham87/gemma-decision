# Parameterized CEL Templates, Stage-1 Caching & C99 Serving Reference

Dataset-agnostic reference for Stage-1 embedding hygiene, `ParameterizedCEL` rule authoring, operating-point optimization, XGBoost-to-CEL compilation, and zero-MediaPipe C99 production serving.

---

## 1. Stage-1 Embedding, Caching & Multimodal Rules

1. **Embed once, iterate in milliseconds**: Persist inputs in `SqliteAssetCache` or `InputCache` (`256d int8` default: `260 B/vector`, `11.8×` smaller than `768d fp32`, `1.7–2.9×` faster Stage-2 scoring). Avoid dropping below `256d` on nuanced text tasks.
2. **Model-family vector compatibility**: Text-only (`270M`), Text+Vision (`440M`), and Text+Vision+Audio (`740M`) EmbeddingGemma 2 variants share the same embedding space — run `270M` on text-only workers to save RAM and `440M`/`740M` strictly on vision/audio workers.
3. **Chunking below LiteRT-LM bucket edges**: LiteRT-LM prepends ~10 task-prefix tokens before bucketing to powers of 2 (`128`, `256`, `512`, `1024`). Size text chunks to **`235` or `480` tokens** (exact powers of 2 spill into the next bucket and run ~2× slower).
4. **Decouple long text from images**: Fuse `MultimodalInput(text=..., image_bytes=...)` only for short captions/titles. When text is long (`>200` tokens), embed image and text chunks separately to avoid latency spikes and signal dilution.
5. **Vision-token budgets & `fp16` precision caution**: Higher visual-token budgets (`280–560`) capture finer detail than `70`, but very large budgets (`1120`) can overflow `fp16` on older GPUs (e.g., Turing T4) — accumulate mean-pooling in `float32` and prefer `bf16` (L4/A100/TPU) or `fp32` at maximum visual token counts.
6. **Multi-process Stage-1 scaling**: Scale MediaPipe Stage-1 encoding with separate **processes** (1 process per 2–4 CPU cores), not threads.
7. **Bijective `native_id <-> vector` provenance**: Never rely on implicit row order alone. Persist `RowKeyMap` fields (`native_ids`, `configs`, `splits`, `split_idxs`, `global_idxs`, `source_keys`, `content_hashes`) inline or as a redacted-safe sibling `row_keys.npz` (`allow_pickle=False`), never dropping filtered coordinates (e.g., rows with missing images). Verify with `load_embeddings_with_keys(...)` or `scripts/build_row_keys.py --verify`.

---

## 2. Parameterized CEL (`op.*`) Templates

Write every threshold as `op.<param_name>` so the same compiled C99 binary hot-swaps operating points (`max_f1`, `high_precision`, `high_recall`) with zero recompilation.

### Supported CEL Grammar
Boolean `&&`, `||`, `!`; ternary `c ? a : b`; comparisons `>=`, `>`, `<=`, `<`, `==`, `!=`; arithmetic `+`, `-`, `*`, `/`, unary `-`; numeric/bool literals; feature identifiers (`scores_for_cel` keys); and `op.<param>`. *(For `ChoiceQuestion` or multiclass heads named `route`, reference `route_<class>` float probabilities.)*

### Template A: Low-DOF Shared OR + Pairwise Corroboration (`2` DOF — Strongest Generalizer)
```python
from gemma_decision import ParamBound

CEL_SHARED_2DOF = (
    "(f_a >= op.t_main || f_b >= op.t_main || f_c >= op.t_main) ? true : "
    "(f_a >= op.t_pair && f_b >= op.t_pair)"
)
BOUNDS_2DOF = {
    "t_main": ParamBound(0.10, 1.001, group="main"),
    "t_pair": ParamBound(0.05, 1.001, group="pair"),
}
```

### Template B: Per-Head Thresholds (`>=5` DOF — Always Pair with `optimize_thresholds_cv`)
Assign related thresholds the same `group=` so cross-validated dispersion shrinkage prevents `eval` overfitting:
```python
CEL_PER_HEAD = (
    "(f_a >= op.t_a || f_b >= op.t_b || f_c >= op.t_c || f_d >= op.t_d) ? true : "
    "(f_a >= op.t_pair && f_b >= op.t_pair)"
)
BOUNDS_CV = {
    "t_a": ParamBound(0.05, 1.001, group="main"),
    "t_b": ParamBound(0.05, 1.001, group="main"),
    "t_c": ParamBound(0.05, 1.001, group="main"),
    "t_d": ParamBound(0.05, 1.001, group="main"),
    "t_pair": ParamBound(0.05, 1.001, group="pair"),
}
```

### Template C: Hybrid Fitted Primary + Zero-Shot Fallback + Veto (`4` DOF)
```python
CEL_HYBRID_4DOF = (
    "(fit_a >= op.t_fit || fit_b >= op.t_fit) ? true : "
    "((fit_a >= op.t_pair && fit_b >= op.t_pair) || "
    "((zs_facet_1 >= op.t_zs || zs_facet_2 >= op.t_zs) && zs_veto < op.t_veto))"
)
BOUNDS_HYBRID = {
    "t_fit":  ParamBound(0.10, 0.99,  group="fit"),
    "t_pair": ParamBound(0.05, 0.99,  group="fit"),
    "t_zs":   ParamBound(0.50, 1.001, group="zs"),
    "t_veto": ParamBound(0.05, 0.99,  group="veto"),
}
```

### Template D: Zero-Shot 2-of-N Facet Corroboration + Sibling Vetoes (`4` DOF)
```python
CEL_CORROBORATE_VETO = (
    "((f1 >= op.t_hi || f2 >= op.t_hi || f3 >= op.t_hi) && veto_pos < op.t_pos) ? true : "
    "((((f1 >= op.t_cor ? 1 : 0) + (f2 >= op.t_cor ? 1 : 0) + (f3 >= op.t_cor ? 1 : 0)) >= 2) && "
    "sib_1 < op.t_sib && sib_2 < op.t_sib && veto_pos < op.t_pos)"
)
```

### Template E: Fitted Clean + Pairwise Sibling-Contrast Gate (`3` DOF)
```python
CEL_FIT_SIB_GATE = (
    "tgt_vs_clean >= op.t_clean && "
    "(tgt_vs_clean >= op.t_strong || "
    "(tgt_vs_sib_a >= op.t_sib && tgt_vs_sib_b >= op.t_sib))"
)
```

### Template F: Multiclass Routing Gate
```python
CEL_ROUTE = "route_urgent >= op.t_route && (fit_escalation >= op.t_esc || severity >= op.t_sev)"
```

---

## 3. Shallow XGBoost -> C99 CEL Rules (Bit-Exact Parity)

When combining `15–80` APO/fitted features with non-linear interactions:
- Fit **un-reweighted** shallow trees (`max_depth=2..3`, `16–24` rounds) using **`tree_method="exact"`** (avoids `hist` bin-edge float drift during transpilation).
- Transpile with `expr, base_margin = xgboost_to_cel(booster, feature_names)`.
- Tune `op.t_score` on **`val`** margins (`margins = booster.predict(dm, output_margin=True) - base_margin`) using midpoint thresholds (never raw discrete quantiles that land on exact leaf margins).
- Assert `0` mismatches against raw XGBoost predictions and verify bit-exact parity via `cel.verify_exact(...)`.

---

## 4. C99 Compilation, Bundling & Production Serving

Always call `cel.compile_c(use_openmp=False)` **before** `optimize_thresholds` / `optimize_thresholds_cv` (accelerates optimization by ~10×). Use `use_openmp=True` only for large production batches (`n >= 4096`).

Use [`scripts/bundle_and_verify_cel.py`](../scripts/bundle_and_verify_cel.py) to compile, tune `max_f1` / `high_precision` / `high_recall` on `val`, assert `0`-diff parity on `test`, and save `policy.json`.

### Zero-MediaPipe Production Serving Pattern
```python
import json
import numpy as np
from gemma_decision import CompiledSchema, ParameterizedCEL

schema = CompiledSchema.load("deploy/schema")     # <1 ms, zero MediaPipe imports
policy = json.loads(open("deploy/policy.json").read())
cel = ParameterizedCEL(policy["cel_expr"])
cel.compile_c(use_openmp=False)                   # ~0.5-1 ms cached .so load

op = policy["operating_points"]["high_precision"] # hot-swap without recompiling
scores = schema.evaluate_embeddings(X_cls=X_batch_256_f32).scores_for_cel
decisions = cel.eval_c(scores, op)                # >1.9M-5.4M+ docs/s Stage-2
```
