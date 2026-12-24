---
name: train-gemma-decision
description: Train, optimize, verify, and deploy ultra-fast EmbeddingGemma 2 + CEL decision models using the `gemma_decision` Python library. Use when building text or multimodal (text + image) classifiers, content moderation or routing policies, decomposing composite labels into strictly affirmative atomic sub-questions, auditing APO questionnaires, fitting cached or OOF stacked linear heads and sibling-contrast heads, optimizing parameterized CEL (`op.*`) operating-point thresholds (`max_f1`, `high_precision`, `high_recall`), or compiling CEL rules to native C99 for multi-million docs/s Stage-2 inference.
---

# Train & Deploy Decision Models with `gemma_decision`

Build auditable, sub-millisecond decision systems by decoupling neural encoding (**Stage 1**) from packed OpenBLAS matrix scoring + compiled C99 CEL policy evaluation (**Stage 2**).

This skill is **domain- and dataset-agnostic**. When the user asks for concrete examples or wants to instantiate a schema for their own domain, generate domain-matched, strictly positive-term examples using the blueprints in [`references/example_templates.md`](references/example_templates.md) and validate them with [`scripts/lint_positive_prompts.py`](scripts/lint_positive_prompts.py).

## Skill Map (`references/` & `scripts/`)

| Resource | Role |
| :--- | :--- |
| [`references/apo_questionnaire_design.md`](references/apo_questionnaire_design.md) | Atomic decomposition, strictly positive-terms prompting (0 negations), medoid/OOF FP mining, and the 8-point APO audit checklist. |
| [`references/heads_and_siblings.md`](references/heads_and_siblings.md) | Sample-efficient head fitting (`random_1to3` vs `full_pool`), sibling separation patterns, and 5-fold OOF fitted-head stacking on top of APO prompts. |
| [`references/cel_and_serving.md`](references/cel_and_serving.md) | Stage-1 caching/chunking/multimodal rules, low-DOF `ParameterizedCEL` templates, exact XGBoost-to-CEL, and zero-MediaPipe C99 serving. |
| [`references/example_templates.md`](references/example_templates.md) | Generic, dataset-independent worked examples (support triage, rare intent with siblings, multimodal incongruity, CLI workflow). |
| [`scripts/lint_positive_prompts.py`](scripts/lint_positive_prompts.py) | CLI/module: audits a JSON prompt bank for negation tokens, duplicates, and required taxonomy group coverage. |
| [`scripts/oof_stack_heads.py`](scripts/oof_stack_heads.py) | CLI/module: fits leak-free K-fold OOF binary, sub-label, and sibling-contrast linear heads on cached embeddings. |
| [`scripts/bundle_and_verify_cel.py`](scripts/bundle_and_verify_cel.py) | CLI/module: compiles `ParameterizedCEL` to C99, tunes `max_f1`/`high_precision`/`high_recall` on `val`, verifies 0-diff parity on `test`, writes `policy.json`. |

---

## Architecture: Two-Stage Split

```text
Raw Text / Image ──► Stage 1: GemmaEmbedder (embed ONCE; persist 256d int8 or 768d fp32)
                           │
                           ▼
                   SqliteAssetCache / InputCache (content-addressed)
                           │
       ┌───────────────────┴──────────────────────────────────────┐
       ▼ Offline (strict train / eval / test)                     ▼ Stage 2 Serving (ZERO MediaPipe)
  1. Author strictly positive-terms atomic prompts (+ lint)   CompiledSchema.load() + policy.json
  2. Optionally fit OOF linear / sibling heads on TRAIN            │
  3. Compile Packed Schema + C99 ParameterizedCEL                  ▼
  4. Tune op.* thresholds on EVAL ONLY                        OpenBLAS SGEMM (X @ W.T + b)
  5. Verify ONCE on locked TEST (cel.verify_exact == 0 diff)       │
                                                                   ▼
                                                              C99 CEL eval_c / eval_c_matrix
                                                              (hot-swappable op.* thresholds)
```

---

## Workflow (6 Steps)

### Step 1: Enforce Split Hygiene & Cache Stage-1 Embeddings
- Partition data into stratified **`train` (~80%) / `eval` (~10%) / `test` (~10%)** before touching prompts or weights.
  - **`train`**: fit linear heads, sibling-contrast heads, K-means medoids, and `μ_tr` prompt centering. Use **5-fold OOF** predictions on `train` whenever fitted heads feed into a Stage-2 combiner.
  - **`eval`**: iterate APO questionnaires, select `Q` and L2 `C`, and tune `op.*` operating-point thresholds.
  - **`test`**: locked holdout — evaluate once at the end with `cel.verify_exact(...)`.
- Embed inputs once into `SqliteAssetCache` or `InputCache` (`256d int8` is the compact default — `11.8×` smaller than `768d fp32`). Keep text chunks below LiteRT-LM bucket edges (`235` or `480` tokens) and decouple long text (`>200` tokens) from images. See [`references/cel_and_serving.md`](references/cel_and_serving.md).
- **Preserve `native_id <-> vector` provenance**: Every exported `.npz` embedding file or chunk must carry canonical `RowKeyMap` arrays (`native_ids`, `configs`, `splits`, `split_idxs`, `global_idxs`, `source_keys`, `content_hashes`) inline or in a redacted-safe sibling `row_keys.npz` (`allow_pickle=False`). Load with `load_embeddings_with_keys(...)` and backfill/verify via `scripts/build_row_keys.py`.

### Step 2: Decompose into Strictly Positive-Terms Atomic Sub-Questions
- **Never ask the composite label directly** — monolithic prompts collapse at strict operating points (`P >= 0.95`).
- Decompose into: (1) atomic target facets covering **every** sub-label, (2) affirmative confusable-sibling / counter-evidence anchors, and (3) orthogonal pragmatic axes (valence, arousal/urgency, target direction).
- **Strictly positive-terms-only**: zero negation words (`no`, `not`, `without`, `never`, `free of`, `n't`, `none`, `cannot`, etc.). Describe what IS present in corpus register, and lint every bank with [`scripts/lint_positive_prompts.py`](scripts/lint_positive_prompts.py).
- **Primitive choice**:
  - Single-pole centered affirmative prompts or `ContrastQuestion(..., prompt_mode="cls")` (default — shares `cls` cache with fitted heads).
  - `ChoiceQuestion` (`qa` mode) for mutually exclusive K-way routing.
  - `ScoreQuestion` (`cls` mode) for clean single-axis ordinal rubrics.
  - `FittedLinearHead` (`cls` mode) once labeled `train` data exists.

### Step 3: Run & Audit APO (`Q = 1 → 64+`)
- Pair domain-register prompts with **train-only K-means medoids** (`K = 4–8` per class) and **`train` OOF false-positive cluster medoids** (`4–6`).
- Sweep questionnaire breadth broadly (`Q = 1 → 64+`) without premature `patience = 2` early stopping.
- Whenever APO plateaus or underperforms a baseline, run the **8-point APO audit checklist** in [`references/apo_questionnaire_design.md`](references/apo_questionnaire_design.md).

### Step 4: Upgrade with Fitted Heads & Sibling Separation (When Labels Exist)
- **Labeling budget**: `20–40` positives + `3×` random diverse negatives (`random_1to3`) or full `fit_binary_head_cv(..., balanced=True)`. **Never** use `2:1` zero-shot hard-negative mining on overlapping sibling labels (causes severe calibration collapse).
- **Sibling confusers**: Pair facet corroboration with explicit sibling vetoes (zero-shot) or call `fit_sibling_contrast_heads` (`target_vs_clean` + pairwise `target_vs_<sibling>`).
- **Stacking on top of final APO prompts**: Generate leak-free OOF head scores via [`scripts/oof_stack_heads.py`](scripts/oof_stack_heads.py) and compare `S1` (APO prompts only), `S3` (compact atomic/modality/sibling fitted heads), and `S4` (Hybrid `APO + OOF fitted`).
  - Ship **`S4` Hybrid** on multimodal or balanced/moderate-prevalence tasks.
  - Ship **`S3` Compact Fitted + Sibling Heads** for C99 trees on ultra-rare (`<5%`) noisy targets to avoid validation threshold variance.
  - See [`references/heads_and_siblings.md`](references/heads_and_siblings.md).

### Step 5: Author Parameterized CEL (`op.*`), Compile C99 & Tune Operating Points
- Keep hand-authored CEL degrees of freedom low (`2–4` shared `op.*` params). When using `>=5` per-head params, use `optimize_thresholds_cv` with grouped `ParamBound(..., group=...)`.
- **Mandatory policy-tree & CEL auditability restrictions:**
  - The decision tree must explicitly answer the policy's named **aggregate questions/criteria** (do not bypass composite rubrics with disconnected raw proxies).
  - Every aggregate conclusion must be **auditable end-to-end** from leaf judgment decisions, aggregation rules (`chunk_agg` / `child_agg`), the decision-tree path, and the exact evaluated CEL expression + `op.*` thresholds.
- For tree-based Stage-2 combiners on imbalanced targets, **never** use `class_weight="balanced"` on decision-tree leaves; fit un-reweighted shallow XGBoost (`tree_method="exact"`) -> `xgboost_to_cel` and tune `op.t_score` on `val`.
- **Always call `cel.compile_c(use_openmp=False)` before threshold optimization** (~10× faster tuning), then verify `0`-diff parity against `cel-python` on locked `test` via [`scripts/bundle_and_verify_cel.py`](scripts/bundle_and_verify_cel.py).

### Step 6: Save & Serve with Zero MediaPipe Overhead
- Persist `schema.save(...)` (`.npz` + `.json`) and `policy.json` (containing `cel_expr` and tuned `operating_points`).
- At serve time, reload `CompiledSchema.load(...)` + `ParameterizedCEL.compile_c(...)` (`use_openmp=True` only for batches `>= 4,096`) and hot-swap `max_f1` / `high_precision` / `high_recall` thresholds with zero recompilation. See [`references/cel_and_serving.md`](references/cel_and_serving.md).

---

## Pre-Deployment Checklist

- [ ] **Zero split leakage**: Heads, medoids, and `μ_tr` fit on `train` only (K-fold OOF on `train` when stacked); prompts & `op.*` tuned on `eval` only; `test` touched once.
- [ ] **Complete atomic taxonomy**: Every sub-label in a composite target + major confusable siblings covered (no monolithic composite question).
- [ ] **Strictly positive-terms prompts (`0` negations)**: `scripts/lint_positive_prompts.py` passed with `ok: true`.
- [ ] **No anti-patterns**: No `2:1` zero-shot hard-negative pooling on sibling heads; no `class_weight="balanced"` on rare `tree_cel`; no premature APO early cutoff.
- [ ] **Geometry & runtime match**: Heads fit on the exact deployment dimension/quantization (`256d int8→fp32` or `768d fp32`) and embedding runtime.
- [ ] **Bijective `native_id <-> vector` provenance**: Embedding `.npz` files carry inline `RowKeyMap` fields or a verified redacted-safe `row_keys.npz` sidecar (`scripts/build_row_keys.py --verify` passes).
- [ ] **Single Stage-1 prompt mode where possible**: `ContrastQuestion` + `FittedLinearHead` stay in `cls` mode (1× embed instead of 2×).
- [ ] **Aggregate-criteria tree & decision-to-CEL audit**: Decision tree answers the policy's named aggregate questions/criteria, and every aggregate conclusion traces cleanly through leaf decisions, `chunk_agg`/`child_agg`, tree path, and evaluated CEL/`op.*` clauses.
- [ ] **C99 compiled & bit-exact verified**: `cel.verify_exact(test_scores, op_params)` passed with `0` mismatches against `cel-python`.
