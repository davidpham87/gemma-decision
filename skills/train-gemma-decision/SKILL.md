---
name: train-gemma-decision
description: Train, optimize, verify, and deploy ultra-fast EmbeddingGemma 2 + CEL decision models using the `gemma_decision` Python library. Use when building text or multimodal (text + image) classifiers, content moderation or routing policies, decomposing composite labels into atomic sub-questions, fitting cached linear heads or sibling-contrast heads, optimizing parameterized CEL (`op.*`) operating-point thresholds (`max_f1`, `high_precision`, `high_recall`), or compiling CEL rules to native C99 for >1.9M–5.4M docs/s Stage-2 inference.
---

# Train & Deploy Decision Models with `gemma_decision`

Build production-grade, auditable, sub-millisecond decision models by splitting expensive neural encoding (**Stage 1**) from packed OpenBLAS matrix scoring + compiled C99 CEL policy evaluation (**Stage 2**).

All API signatures, defaults, and empirical thresholds below are verified directly against `gemma_decision` and repository benchmarks (`Jigsaw 2,000`, `GoEmotions 2,000`, `the_cauldron` multimodal conversations, `AG News`, `Food-101`, `Flickr8k`).

For copy-paste CEL templates, prompt recipes, `ParamBound` presets, and full benchmark tables, read [references/cel_and_head_recipes.md](references/cel_and_head_recipes.md).

---

## End-to-End Architecture & Decision Flow

```mermaid
flowchart LR
    subgraph S1["Stage 1: Encode Once & Persist"]
        direction TB
        RAW["Raw Input<br/>str or MultimodalInput<br/>(text / image_bytes)"]
        EMB["GemmaEmbedder<br/>270M Text / 440M Vision / 740M Audio<br/>Exact cls / qa task prefixes"]
        CACHE["InputCache (.npz + .json)<br/>SHA-256 content-addressed<br/>768d fp32 (3,072 B) + 256d int8 (260 B, 11.8x smaller)"]
        RAW --> EMB --> CACHE
    end

    subgraph TR["Offline Training & Optimization (Strict Split Hygiene)"]
        direction TB
        FIT["TRAIN Split ONLY<br/>fit_binary_head_cv / fit_multiclass_head<br/>fit_sibling_contrast_heads / .head"]
        COMP["CompiledSchema.compile(...)<br/>Packed W_cls, b_cls & W_qa, b_qa<br/>Saved to .npz + .json"]
        OPT["EVAL Split ONLY<br/>ParameterizedCEL('... op.t_* ...')<br/>cel.compile_c() -> optimize_thresholds[_cv]<br/>max_f1 | high_precision | high_recall"]
        TEST["LOCKED TEST Split (Once)<br/>cel.verify_exact() (0-diff vs cel-python)<br/>Final unbiased metrics"]
        FIT --> COMP --> OPT --> TEST
    end

    subgraph S2["Stage 2: Production Inference (Zero MediaPipe Calls)"]
        direction TB
        MAT["Cached Embeddings [N, D]<br/>768d fp32 or 256d int8->fp32"]
        BLAS["CompiledSchema.evaluate_embeddings<br/>Single OpenBLAS SGEMM: X @ W.T + b<br/>-> scores_for_cel"]
        C99["ParameterizedCEL.eval_c / eval_c_matrix<br/>Native C99 (-O3 -march=native) .so<br/>Runtime op.* thresholds (zero recompile)"]
        DEC["Final Decision<br/>1.90M docs/s (768d) | 5.48M docs/s (256d i8)"]
        MAT --> BLAS --> C99 --> DEC
    end

    CACHE --> FIT
    CACHE --> MAT
    COMP -.-> BLAS
    OPT -.-> C99
```

**ASCII Pipeline Summary:**
```text
Raw Text/Image ──► GemmaEmbedder (Stage 1, ~240–725ms text / ~2.8s image)
                         │
                         ▼
                   InputCache (.npz + .json: 768d fp32 + 256d int8 [11.8x smaller])
                         │
      ┌──────────────────┴─────────────────────────────────────────┐
      ▼ (Offline: train/eval/test)                                 ▼ (Online/Batch: ZERO MediaPipe)
  1. Fit heads on TRAIN (20–40 pos + 3x rand neg / full CV)   CompiledSchema.load() + InputCache.load()
  2. Compile packed schema: CompiledSchema.compile(...)            │
  3. Compile C99 CEL: cel = ParameterizedCEL(...); cel.compile_c() ▼
  4. Tune op.* on EVAL: optimize_thresholds[_cv](...)         OpenBLAS SGEMM (X @ W.T + b -> probs)
  5. Verify ONCE on TEST: cel.verify_exact(...)                    │
                                                                   ▼
                                                              C99 CEL (eval_c / eval_c_matrix)
                                                                   │
                                                                   ▼
                                                              Final 0/1 Decision (1.90M–5.48M docs/s)
```

---

## Step 1: Strict Dataset Hygiene (`train / eval / test`) & Stage-1 Caching

Never tune prompts, heads, and CEL thresholds on the same split. Enforce a strict 3-way stratified partition from minute one:

| Split | Recommended Share | Allowed Operations | Forbidden Operations |
| :--- | :---: | :--- | :--- |
| **`train`** | ~80% (e.g., 1,600) | Fit `FittedLinearHead`s, inner K-fold L2 regularization CV (`fit_binary_head_cv`), fit MediaPipe `.head`s, fit sibling-contrast heads | Selecting CEL thresholds or reporting final score |
| **`eval`** | ~10% (e.g., 200) | Prompt iteration, CEL rule iteration, `optimize_thresholds` / `optimize_thresholds_cv`, operating-point selection | Fitting linear head weights (causes threshold optimism) |
| **`test`** | ~10% (e.g., 200) | **Locked holdout**: run once at the end for final unbiased Precision/Recall/F1 + `cel.verify_exact` | Any parameter, prompt, or rule change after peeking |

### Stage-1 Input Caching (`GemmaEmbedder` + `InputCache`)

Embed your dataset **once** and persist both `768d fp32` and `256d int8` (`11.8x` smaller: `3,072 B` → `260 B/vector`). All subsequent schema iterations, head fits, and threshold sweeps run in milliseconds with **zero MediaPipe calls**.

```python
from pathlib import Path
from gemma_decision import GemmaEmbedder, InputCache, MultimodalInput

MODEL_270M = Path("/home/antigravity/benchmark_embeddinggemma2/models/embeddinggemma-2-text-270m.litertlm")
MODEL_440M = Path("/home/antigravity/benchmark_embeddinggemma2/models/embeddinggemma-2-text-vision-440m.litertlm")

# Text inputs (or mix with MultimodalInput(text=..., image_bytes=..., item_id=...))
cache = InputCache(store_256_int8=True, model_id=MODEL_270M.name)

with GemmaEmbedder(MODEL_270M, l2_normalize=True) as emb:
    # Mode "cls" serves FittedLinearHead, ContrastQuestion, ScoreQuestion, and MediaPipe .head.
    # Only embed mode "qa" if your schema uses zero-shot ChoiceQuestion or zero-shot BooleanQuestion.
    X_train_768, st_tr = cache.get_or_embed(emb, train_items, mode="cls", dim=768, use_int8=False)
    X_eval_768, st_ev  = cache.get_or_embed(emb, eval_items,  mode="cls", dim=768, use_int8=False)
    X_test_768, st_te  = cache.get_or_embed(emb, test_items,  mode="cls", dim=768, use_int8=False)

cache.save("artifacts/dataset_cache")  # writes dataset_cache.npz + dataset_cache.json
```

**Stage-1 Operational Rules (Verified):**
1. **Model compatibility**: `270M` (Text), `440M` (Text+Vision), and `740M` (Text+Vision+Audio) share the **exact same 768-dim space (`max_diff = 0.0`)**. Run `270M` on text/decision workers (157 MiB, ~355–443 MiB less RAM) and `440M`/`740M` strictly on vision/audio workers.
2. **Multimodal inputs**: Construct `MultimodalInput(text=..., image_bytes=png_or_jpeg_bytes, item_id=...)` and embed with `440M`/`740M`. **Never fuse an image with 1,000+ tokens of unrelated text** (`17.9 s` fused, signal diluted); decouple into separate image (`~2.8 s`, resolution-invariant from `224x224` to `1920x1080`) and text-chunk embeddings (`2.8x` faster + cleaner accuracy).
3. **Chunking & LiteRT-LM bucket boundaries**: LiteRT-LM pads inputs to fixed signature buckets (`128`, `256`, `512`, `1024`) *after* prepending ~10 tokens of task prefix (`task: classification | query: `). Stay just below bucket edges — optimal chunk sizes are **`235` or `480` tokens** (`~318–324 tok/s`). Exact powers of 2 (`128`, `256`, `512`) spill into the next bucket and run **2× slower**.
4. **Matryoshka (`256d int8`) sweet spot**: `256d int8` cuts cache size **11.8×** and speeds Stage-2 scoring **1.7–2.9×** with negligible quality drop. Avoid dropping below `256d` (`128d`/`64d`) on nuanced text tasks (sharp quality elbow).
5. **Same-runtime rule**: Never evaluate heads trained on MediaPipe LiteRT-LM vectors against ONNX Q4 vectors (or vice versa) without refitting (`~39 ms` refit on cached vectors restores full accuracy).
6. **`compact_only=True` save**: `cache.save("prod_cache", compact_only=True)` omits `embs_768` for minimal disk footprint; when reloaded, always query with `dim=256, use_int8=True`.

---

## Step 2: Atomic Sub-Question Schema Decomposition

### Golden Rule: Never Ask the Overall Composite Label Directly

Do **not** write a single monolithic question like `"Is this comment toxic?"` or `"Is this review negative?"`. Monolithic zero-shot questions collapse under strict operating points (e.g., on Jigsaw `high_precision` `P >= 0.95`, direct zero-shot `RefCeiling_Direct_NonFit` crashes to **`0.0392` F1 / `2%` recall**, whereas decomposed `Hybrid_8Q_4DOF` achieves **`0.8315` F1 / `74%` recall at `94.9%` precision**).

Instead, decompose every composite decision into:
1. **Atomic positive facets** (3–7 concrete, observable behaviors: e.g., `profanity`, `personal_attack`, `violence_threat`, `identity_slur`).
2. **Explicit counter-evidence / veto facets** (e.g., `wiki_policy_notice`, `civil_editorial`, `emphatic_praise`, or sibling emotions) so borderline positives are gated deterministically in CEL.

### Choosing the Right Question / Head Type

| Primitive (`gemma_decision` / MediaPipe) | Prompt Mode | Exposed to CEL (`scores_for_cel`) | Best Use Case | Trade-offs |
| :--- | :---: | :--- | :--- | :--- |
| **`ContrastQuestion(positive, negative, temperature=0.05, prompt_mode="cls")`** | `cls` (default) | `<name>` (`float32` in `[0,1]`) | **Default zero-shot binary facet & veto.** Shares `X_cls` cache with fitted heads! | Write **positive feature-rich descriptions** (`P2_descriptive`: `0.815` F1 vs terse `0.367` F1). Avoid negated wording in `positive` (`P3`: `0.765` F1 — negated words leak into bi-encoder embeddings). |
| **`FittedLinearHead`** via `fit_binary_head_cv` / `fit_multiclass_head` / `fit_sibling_contrast_heads` | `cls` | `<name>` (binary) or `<name>_<class>` (multiclass) | **Highest precision & PR-AUC** once you have `>=5–20` positives/head. Fits in `<50 ms` on cached vectors. | Requires labeled `train` examples; if deploying at `256d int8`, fit directly on `256d int8->fp32` vectors. |
| **`ChoiceQuestion(instructions, criteria)`** (zero-shot) | `qa` | `<name>_<class>` per criterion key | Mutually exclusive K-way classification (within-question centroid whitening retains `80%` acc vs `40%` for 5× zero-shot `BooleanQuestion` under noise). | Requires `qa`-mode cached vectors; forced-choice (cannot abstain natively — pair with a binary/fitted gate). |
| **`ScoreQuestion(instructions, rubric)`** | `cls` | `<name>` (expected score in `[0,1]`) | Ordinal intensity/severity/depth rubrics (e.g., 5-point scale). | Zero-shot only; use 3–5 semantically distinct rubric levels (never bare numbers). |
| **`ChoiceQuestion(fitted_head=...)` / `BooleanQuestion(fitted_head=...)`** | `cls` | `<name>_<class>` / `<name>` | Drop-in compatibility with existing MediaPipe `.head` protobuf binaries (`parse_mediapipe_head`). | Identical `120/120` label parity (`max_prob_diff < 1e-5`) at `>200x` speed via `CompiledSchema`; use `NativeCachedDecisionPipe` only if strict `0.00e+00` C-API parity is legally/contractually required. |
| **`BooleanQuestion(condition=...)`** (zero-shot) | `qa` | `<name>` | Quick single-condition zero-shot check. | **Prefer `ContrastQuestion`** instead: explicit negative prototype + stays in `cls` mode (avoids embedding inputs twice for `cls` + `qa`). |

```python
from mediapipe.tasks.python.decision import ChoiceQuestion, ScoreQuestion
from gemma_decision import CompiledSchema, ContrastQuestion

# Pure zero-shot or hybrid (mix FittedLinearHead + ContrastQuestion + ChoiceQuestion + ScoreQuestion)
with GemmaEmbedder(MODEL_270M) as emb:
    schema = CompiledSchema.compile(
        {
            "fit_obscene": fitted_heads["obscene"],          # FittedLinearHead (cls)
            "fit_insult": fitted_heads["insult"],            # FittedLinearHead (cls)
            "zs_hostile": ContrastQuestion(                  # Zero-shot facet (cls)
                positive="Hostile personal attack calling someone an idiot, moron, or telling them to shut up.",
                negative="Polite, constructive, or neutral discussion without personal attacks.",
                temperature=0.05,
                prompt_mode="cls",
            ),
            "zs_wiki_veto": ContrastQuestion(                # Zero-shot veto (cls)
                positive="Calm Wikipedia editorial notice discussing policy, citations, sourcing, or vandalism revert.",
                negative="Angry personal rant, profanity, insult, or aggressive harassment.",
                temperature=0.05,
                prompt_mode="cls",
            ),
            "severity": ScoreQuestion(                       # Ordinal rubric (cls)
                instructions="Hostility severity",
                rubric=["Polite", "Mildly critical", "Sharp", "Hostile", "Severe abuse"],
            ),
        },
        embedder=emb,  # Omit embedder=None when schema contains ONLY FittedLinearHead / MediaPipe .head!
    )
```

---

## Step 3: Fitted-Head Example Selection & Sample-Efficiency Rules

### When Fitted Heads Beat Zero-Shot (Verified Crossover)

- **Clean/distinct sub-labels (Jigsaw 2,000, 5 atomic heads)**: Fitted heads beat zero-shot immediately at **`N_train = 50` (`3.2` pos/head)** (`mean PR-AUC 0.5249` vs `0.4929`, `Bal-F1 0.8531` vs `0.8142`, `HP-F1 0.7515` vs `0.6923`).
- **Overlapping nuanced sub-labels (GoEmotions 2,000, 7 negative emotions)**: Fitted heads surpass zero-shot at **`N_train = 200` (`7.5` pos/head)** (`mean PR-AUC 0.3197` vs `0.2651`, `Bal-F1 0.6619` vs `0.6306`).

### How to Select Training Examples Per Head

1. **Labeling budget / curated subset (`random_1to3`)**: Select **`20–40` positives + `3×` random diverse negatives** (~`73–142` examples/head).
   - Verified result: **`k = 20–40` with `random_1to3` recovers `96–102%` of full 1,600-row PR-AUC** (Jigsaw `k=40`: `0.7180` vs full `0.7211`; GoEmotions `k=40`: `0.4353` vs full `0.4261`!).
2. **Full cached training matrix (`full_pool_balanced`)**: When all `N_train` labels are already available, pass the full `train` split to `fit_binary_head_cv(..., balanced=True)`:
   ```python
   from gemma_decision import fit_binary_head_cv

   # Uses stratified 4-fold CV over reg_grid=(0.001, 0.005, 0.02, 0.08) with inverse-frequency weighting
   head, best_reg = fit_binary_head_cv(
       X_train_768,
       y_sublabel_train,
       reg_grid=(0.001, 0.005, 0.02, 0.08),
       n_folds=4,
       balanced=True,
       prompt_mode="cls",
   )
   ```
   *(If deploying on `256d int8`, fit directly on `X_train_256_i8 = cache.get_or_embed(None, train_items, mode="cls", dim=256, use_int8=True)[0]` so linear weights align with the 256d quantized geometry!)*

### CRITICAL ANTI-PATTERN: Avoid `2:1` Zero-Shot Hard-Negative Mining on Overlapping Sibling Labels

**Never** fill a per-head negative pool with `2k` top zero-shot false-positive negatives + `1k` random negatives (`zs_hard_neg_1to3`) when labels overlap semantically (like `anger` vs `annoyance`/`disapproval`):
- On **GoEmotions 2,000**, `zs_hard_neg_1to3` causes **catastrophic collapse**: at `k=20`, mean head PR-AUC plunges from **`0.4148` → `0.2563`**, Balanced Test F1 crashes from **`0.6831` → `0.3704`**, and High-Precision F1 collapses from **`0.3484` → `0.0489`**. Even at `k=all`, Balanced F1 stays stuck at `0.5182` vs `0.7103` for `random_1to3`.
- Even on cleaner **Jigsaw 2,000**, `zs_hard_neg_1to3` yields lower mean head PR-AUC than `random_1to3` at **every** `k` (`0.6345` vs `0.6918` at `k=20`; `0.6809` vs `0.7224` at `k=all`).
- **Why**: Top zero-shot negatives are disproportionately ambiguous siblings or borderline co-occurrences; concentrating 2/3 of negatives there starves the linear hyperplane of normal background diversity and warps global calibration. **To separate confounding siblings, use the Sibling Separation Pattern (Step 4) instead!**

---

## Step 4: Sibling Separation Pattern

When a target category (e.g., `anger`) suffers false positives from closely related sibling labels (`annoyance`, `disapproval`, `disgust`, or ironic/emphatic praise like `"fucking love this"`), use one of two verified patterns:

### Pattern A: Zero-Shot Facet Split + Explicit Sibling Vetoes (No Labels Needed)
Split the broad target into 3–4 observable facets (`ContrastQuestion`s) **and** add explicit sibling veto `ContrastQuestion`s, gated via 2-of-N corroboration + `< op.t_sib` vetoes in CEL.
- **Verified impact on GoEmotions `anger` (locked test)**:
  - `M1_Mono_ZS_Anger`: F1 = `0.40`, Prec = `0.385`, Sibling FP = `1/17` (`5.9%`), Non-sib FP = `7`
  - `M2_Split_ZS_4Facets` *(no vetoes)*: F1 = `0.25` *(splitting alone without vetoes hurts!)*
  - **`M3_Split_ZS_4Facets_4SibVetoes`**: **F1 = `0.60` (`+0.20`)**, **Prec = `0.750`**, **Sibling FP = `0/17` (`0.0%`)**, Non-sib FP = `2`.

### Pattern B: Fitted Clean + Pairwise Sibling-Contrast Heads (`fit_sibling_contrast_heads`)
When `train` labels exist for the target and its sibling confusers, call `fit_sibling_contrast_heads`:

```python
from gemma_decision import CompiledSchema, ParameterizedCEL, fit_sibling_contrast_heads

sib_heads = fit_sibling_contrast_heads(
    X_train_768,
    y_target=y_anger_train,
    sibling_labels={
        "annoyance": y_annoyance_train,
        "disapproval": y_disapproval_train,
        "disgust": y_disgust_train,
    },
    target_name="ang",
)
# Produces:
#   "ang_vs_clean"       -> anger vs NON-sibling negatives only (clean global boundary!)
#   "ang_vs_annoyance"   -> pure anger vs pure annoyance
#   "ang_vs_disapproval" -> pure anger vs pure disapproval
#   "ang_vs_disgust"     -> pure anger vs pure disgust

schema = CompiledSchema.compile(sib_heads)
cel = ParameterizedCEL(
    "ang_vs_clean >= op.t_clean && "
    "(ang_vs_clean >= op.t_strong || "
    "(ang_vs_annoyance >= op.t_sib && ang_vs_disapproval >= op.t_sib && ang_vs_disgust >= op.t_sib))"
)
```

- **Verified pairwise sibling separation AUC on locked test**:
  - `anger` vs `annoyance`: `0.7593` (Mono ZS) → `0.8148` (Mono Fit) → **`0.8796`** (Contrast Head)
  - `anger` vs `disapproval`: `0.7381` → `0.8571` → **`0.9048`**
  - `anger` vs `disgust`: `0.8485` → `0.8788` → **`1.0000`**
- **End-to-end locked test `anger` result**: `M4_Mono_Fit` F1 = `0.40` → **`M5a_Fit_Clean_SibShared_3DOF` F1 = `0.50` at `100%` precision (`0/17` sibling FPs, `0` total FPs)**.

---

## Step 5: Parameterized CEL (`op.*`), Operating-Point Optimization & C99 Compilation

### 1. Author Parameterized CEL with Low Degrees of Freedom (DOF)

Write every threshold as `op.<param_name>` — `ParameterizedCEL` automatically parses the `cel-python` AST, discovers `cel.op_params` and `cel.feature_names`, and keeps the same compiled binary across all operating points.

- **Keep DOF low (`2–4` shared params)**: On Jigsaw 2,000, a 2-DOF shared template (`op.t_main`, `op.t_pair`) beats an unregularized 6-DOF per-head template on locked test (`max_f1`: `0.8142` vs `0.8000`; `high_recall`: `0.8738` vs `0.8235`).
- **When using per-head thresholds (`>=5` DOF)**: Always use `optimize_thresholds_cv` with grouped `ParamBound(..., group=...)` so cross-validated dispersion shrinkage prevents eval overfitting (restores `NonFit_5Q_PerHead_6DOF` `high_recall` test F1 from `0.8235` → `0.8738`).
- **Supported CEL grammar**: boolean `&&`, `||`, `!`; ternary `c ? a : b`; comparisons `>=`, `>`, `<=`, `<`, `==`, `!=`; arithmetic `+`, `-`, `*`, `/`, unary `-`; numeric/bool literals; feature identifiers (`scores_for_cel` keys); and `op.<param>`. *(For `ChoiceQuestion`, reference `<name>_<class>` float probabilities rather than string comparisons.)*

### 2. Compile C99 **Before** Optimizing Thresholds

Always call `cel.compile_c()` before `optimize_thresholds` / `optimize_thresholds_cv`. The optimizer auto-detects `cel.is_c_compiled` and switches to the native C99 `cel_eval_confusion_rowmajor` kernel: **`10.8×` faster** single optimization (`802 ms → 74 ms`) and **`3.3×` faster** 5-fold CV (`14.3 s → 4.4 s`) with `100%` identical parameters.

```python
from gemma_decision import (
    ParamBound, ParameterizedCEL, optimize_thresholds, optimize_thresholds_cv,
)

cel = ParameterizedCEL(
    "(fit_severe_toxic >= op.t_fit || fit_obscene >= op.t_fit || fit_threat >= op.t_fit || "
    "fit_insult >= op.t_fit || fit_identity_hate >= op.t_fit) ? true : "
    "((fit_obscene >= op.t_pair && fit_insult >= op.t_pair) || "
    "((zs_hostile >= op.t_zs || zs_personal_attack >= op.t_zs) && zs_wiki_veto < op.t_veto))"
)

# 1. Compile C99 once (cached by SHA-256 in ~/.cache/gemma_decision/cel_so/; cold ~110–197ms, warm ~0.5–1.1ms)
#    Use use_openmp=False for tuning and batches < 4,096; use_openmp=True only for huge batch serving (>= 4,096).
cel.compile_c(use_openmp=False)

bounds = {
    "t_fit":  ParamBound(0.10, 0.99, group="fit"),
    "t_pair": ParamBound(0.05, 0.99, group="fit"),
    "t_zs":   ParamBound(0.50, 1.001, group="zs"),
    "t_veto": ParamBound(0.05, 0.99, group="veto"),
}

# 2. Optimize multiple operating points on EVAL ONLY (zero C recompilation!)
ev_scores = schema.evaluate_embeddings(X_cls=X_eval_768).scores_for_cel

op_balanced, _ = optimize_thresholds(
    cel, ev_scores, y_eval, bounds=bounds, objective="max_f1", n_restarts=8, max_passes=5, seed=42,
)
op_high_prec, _ = optimize_thresholds(
    cel, ev_scores, y_eval, bounds=bounds, objective="high_precision", target_p=0.95,
)
op_high_rec, _ = optimize_thresholds(
    cel, ev_scores, y_eval, bounds=bounds, objective="high_recall", target_r=0.90,
)
# For >=5 DOF per-head templates, use CV shrinkage instead:
# op_cv, best_sh, cv_score = optimize_thresholds_cv(
#     cel, ev_scores, y_eval, bounds=bounds, objective="high_precision",
#     target_p=0.95, shrinkage_grid=(0.0, 0.05, 0.2, 0.6), n_folds=5,
# )
```

### 3. Bit-Exact Parity Verification on Locked Test

Before shipping, run `cel.verify_exact(test_scores, op_params)` **once** on locked `test`. It asserts `0`-diff parity across `eval_celpy` (`cel-python` ground truth), `eval_fast`, `eval_numpy_compiled`, and `eval_c`:

```python
te_scores = schema.evaluate_embeddings(X_cls=X_test_768).scores_for_cel
te_preds, celpy_ms = cel.verify_exact(te_scores, op_balanced)

# Also verify zero-allocation matrix path if using eval_c_matrix in production
import numpy as np
te_mat = cel.pack_score_matrix(te_scores)
assert np.array_equal(te_preds, cel.eval_c_matrix(te_mat, op_balanced))
```

---

## Step 6: Save, Reload & Serve at `>1.9M–5.4M docs/s`

Persist three lightweight artifacts:
1. `schema.save("deploy/policy_schema")` (`policy_schema.npz` + `policy_schema.json`)
2. `cache.save("deploy/input_cache", compact_only=True)` *(optional pre-cached corpus; `256d int8` is `11.8x` smaller)*
3. `deploy/policy_cel.json` containing `cel_expr` and tuned `op_params` dicts (`max_f1`, `high_precision`, `high_recall`)

### Zero-MediaPipe Production Reload & Batch Serving

```python
import json
import numpy as np
from gemma_decision import CompiledSchema, InputCache, ParameterizedCEL

schema = CompiledSchema.load("deploy/policy_schema")   # <1 ms, ZERO MediaPipe calls
cache  = InputCache.load("deploy/input_cache")
policy = json.loads(open("deploy/policy_cel.json").read())

cel = ParameterizedCEL(policy["cel_expr"])
cel.compile_c(use_openmp=False)  # ~0.5–1.1 ms cached .so load; set use_openmp=True for batches >= 4,096
op_params = policy["operating_points"]["high_precision"]  # hot-swap operating points with ZERO recompile!

# Cached batch inference (10,000 docs -> 5.25 ms [1.90M docs/s] @ 768d fp32; 1.83 ms [5.48M docs/s] @ 256d int8!)
X_batch = cache.get_matrix_by_indices(batch_indices, dim=256, use_int8=True)
res = schema.evaluate_embeddings(X_cls=X_batch)

# Fast dict-column C99 path (zero matrix copy):
out_buf = np.empty(len(X_batch), dtype=np.int64)
decisions = cel.eval_c(res.scores_for_cel, op_params, out=out_buf)
```

### Verified Execution Tier Speeds (`benchmark_cel_compilers.json`, `B=10,000`)

| Stage / Tier | `768d fp32` (10k docs) | `256d int8→fp32` (10k docs) | Notes |
| :--- | :---: | :---: | :--- |
| **Stage 2 BLAS + `cel-python`** | `18,469.8 ms` | `19,018.9 ms` | Verification ground truth only (`verify_exact`) |
| **Stage 2 BLAS + NumPy Bytecode CEL** | `5.31 ms` (`1.88M docs/s`) | `2.88 ms` (`3.47M docs/s`) | Fallback when `gcc` is unavailable |
| **Stage 2 BLAS + C99 CEL (`eval_c`)** | **`5.25 ms` (`1.90M docs/s`, `3,517x`)** | **`1.83 ms` (`5.48M docs/s`, `10,420x`)** | **Production default** |
| **Pure CEL (Complex 9Q 2-of-5 + Veto)** | `cel-python`: `3,703 µs/doc` → `NumPy AST`: `22.6 ns` → `C99 1T`: `6.6 ns` → **`C99 OpenMP`: `4.7 ns` (`794,683x`)** | — | `use_openmp=True` activates at `n >= 4096` |

---

## Step 4.5: APO Questionnaire Audit Checklist & Upgrading APO with Fitted Heads

When Automatic Prompt Optimization (APO) plateaus or underperforms a monolithic prompt (as observed on legacy `goemotions_neg7` `0.5514 → 0.5330` and `goemotions_anger` `0.3631` F1 / `0.2345` `tree_cel`), audit the questionnaire against these **8 verified failure modes** before tuning combiners:

### APO Questionnaire Audit Checklist (Things to Check Every Run)

1. **Complete target-taxonomy coverage**: Verify every atomic sub-label in a composite target has dedicated sub-questions in the base bank (omitting `disapproval`, `disgust`, and `disappointment` from `goemotions_neg7` caused `S1_zs_subq` to drop below monolithic zero-shot).
2. **Strictly positive-terms-only (zero negation words)**: Lint every prompt against negation tokens (`no`, `not`, `without`, `zero`, `never`, `non-`, `unironic`, `lack`, `absent`, `free of`, `nothing`, `neither`, `nor`, `n't`, `none`, `nobody`, `cannot`). Bi-encoders embed `"without anger"` near `"anger"`; centering affirmative single-pole prompts on the `train` mean `μ_tr` beats negation-laden contrast pairs (`MMSD2.0`: `+1.97 pp` F1; `GoEmotions neg7`: `+3.29 pp` F1 / `+5.49 pp` PR-AUC).
3. **Explicit confusable-sibling anchors for rare targets (`<5%` prevalence)**: When `ROC-AUC` is high (`~0.90`) but `F1`/`PR-AUC` is low, the top score tail is flooded by lexically similar siblings (`annoyance`, `disapproval`, `disgust`, `snark/amusement`, `profanity-as-hype`, `third-person reported anger`, `self-remorse`). Add dedicated affirmative sub-questions for each confuser so the Stage-2 combiner subtracts them cleanly.
4. **Domain register over dictionary glosses**: Match the corpus register (e.g., short informal Reddit speech acts, `[NAME]` mentions, slang) rather than formal textbook definitions, and pair prompts with **train-only text/image medoids** (`K=4–8` per class) to capture slang/visual clusters with zero leakage.
5. **Sufficient questionnaire breadth (`45–75` terms) & avoid premature early stopping**: Complex multi-label or multimodal spaces (`28`-class GoEmotions, `MMSD2.0` sarcasm) continue improving well past `Q=10–20`. Sweep `Q = 1 → 64+` without aggressive `patience=2` early stopping (on `MMSD2.0` `vt=280`, `patience=2` stopped early at `Q=20` / `0.7348` F1 vs `0.7659` at `Q=75`).
6. **Orthogonal pragmatic axes (never conflate valence + arousal)**: Split mixed rubrics into separate affirmative axes: **valence** (positive/neutral/negative), **arousal** (calm vs heated/caps), and **target direction** (1st-person vs 2nd-person attack vs 3rd-person report).
7. **Mine OOF false-positive clusters into affirmative medoids (not 2:1 hard-neg head training)**: Cluster `train` out-of-fold false positives into `4–6` affirmative medoid features for the Stage-2 combiner, rather than distorting individual linear head negative pools with `2:1` hard negatives.
8. **Never use `class_weight="balanced"` on rare-prevalence `tree_cel` leaves**: On `3.6%`-prevalence `goemotions_anger`, `class_weight="balanced"` over-weighted positives ~27× (`0.137` precision, `0.2345` F1). Fit **un-reweighted** shallow XGBoost (`tree_method="exact"`) and tune `op.t_score` on `val` (`0.2345 → 0.3257` F1 on prompts, **`0.3871`** with fitted heads, `0`-diff C99 parity).

### Upgrading Final APO Prompts with OOF Fitted Heads (Verified Full-Corpus Impact)

Once positive-terms APO converges, adding **5-fold out-of-fold (OOF) `train`-fit linear heads** (`fit_direct`, per-sublabel / sibling-contrast heads, or modality heads `fit_txt`/`fit_img`/`fit_mm`) yields substantial gains in F1, PR-AUC, and C99 tree speed (`benchmark_apo_plus_fitted_heads.json`, locked `test`):

| Full-Corpus Task (`256d int8`) | `S1`: APO Prompts Only (LR / C99 XGB) | `S3`: OOF Atomic/Modality Fitted Heads (LR / C99 XGB) | `S4`: Hybrid `APO + Fitted` (LR / C99 XGB) | Best Gain vs APO Prompts |
| :--- | :---: | :---: | :---: | :--- |
| **`goemotions_neg7`** (`54,263` rows) | `0.6025` / `0.5852` (`5.8M/s`) | `0.5997` / **`0.6013`** (`17.5M/s`) | **`0.6121`** (`PR 0.6539`) / `0.6006` (`15.7M/s`) | **`+0.96 pp` F1**, **`+3.09 pp` PR-AUC**, **2.7× faster C99** |
| **`goemotions_anger`** (`54,263` rows, `3.6%`) | **`0.4050`** / `0.3220` (`6.7M/s`) | `0.3807` / **`0.3871`** (`12.6M/s`) | `0.3722` (`PR 0.3658`) / `0.3590` (`12.8M/s`) | **`+6.51 pp` C99 XGB F1** (`S3`), **`+1.79 pp` PR-AUC** (`S4`), **1.9× faster C99** |
| **`mmsd2_vt280`** (`24,635` rows, `vt=280`) | `0.7690` / `0.7409` (`4.8M/s`) | `0.7846` / **`0.7851`** (`21.0M/s`) | **`0.7918`** (`PR 0.8194`) / `0.7845` (`13.9M/s`) | **`+2.28 pp` LR F1**, **`+4.42 pp` C99 XGB F1**, **2.9–4.3× faster C99** |

**Decision Rule for Fitted Heads on Top of APO:**
- **Always use 5-fold OOF predictions on `train`** when feeding fitted heads into a Stage-2 combiner (LogReg or XGBoost CEL) so the combiner never overfits in-sample head scores.
- **Multimodal & balanced/moderate-prevalence tasks (`MMSD2.0`, `goemotions_neg7`)**: Use **`S4` Hybrid (`APO prompts + OOF fitted heads`)** — prompts add interpretable, complementary signal that beats fitted heads alone (`+0.72 pp` on `MMSD2.0`, `+1.24 pp` on `goemotions_neg7`).
- **Ultra-rare (`<5%`) noisy tasks (`goemotions_anger`)**: For ultra-fast C99 tree deployment, **`S3` compact atomic + sibling-contrast fitted heads** (`12–15` features) maximizes C99 XGB F1 (`0.3871` at `12.6M/s`, precision `0.435`) while avoiding high-dimensional threshold variance on small `val` positive counts.

---

## Pre-Deployment Checklist & Common Pitfalls

- [ ] **No split leakage**: Heads fit on `train` only (5-fold OOF on `train` when stacked into Stage-2 combiners); prompts & `op.*` tuned on `eval` only; `test` evaluated once.
- [ ] **No direct monolithic label question**: Composite policy decomposed into complete atomic facets covering every target sub-label + confusable-sibling anchors.
- [ ] **Strictly positive-terms prompts (`0` negations)**: Every prompt passes negation linting and matches corpus register (no `"without X"` / `"no X"` poles).
- [ ] **No premature APO early-stop & no `class_weight="balanced"` on rare `tree_cel`**: Sweep `Q = 1 → 64+` and tune `op.t_score` on un-reweighted `tree_method="exact"` margins.
- [ ] **No `2:1` hard-negative mining on sibling labels**: Used `20–40` pos + `3×` random diverse negatives or full `fit_binary_head_cv(..., balanced=True)` + `fit_sibling_contrast_heads` for confusers.
- [ ] **Same-dimension & same-runtime fit**: If serving at `256d int8`, fitted heads were trained on `256d int8→fp32` vectors from the same embedding runtime.
- [ ] **Prompt mode match**: Check `schema.needs_cls` and `schema.needs_qa`; using `ContrastQuestion` + `FittedLinearHead` keeps everything in `cls` mode (1× Stage-1 embed instead of 2×).
- [ ] **C99 compiled before optimization**: Called `cel.compile_c()` before `optimize_thresholds` / `optimize_thresholds_cv`.
- [ ] **Bit-exact parity verified**: `cel.verify_exact(test_scores, op_params)` passed with `0` mismatches against `cel-python`.
- [ ] **Chunking & concurrency**: Text chunks sized to `235` or `480` tokens (never `128`/`256`/`512`); scale Stage-1 MediaPipe across **multi-process** workers (1 process per 2–4 cores, not threads).
