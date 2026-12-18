# Fitted Heads, Sibling Separation & APO Stacking Reference

Dataset-agnostic rules for fitting linear heads on cached embeddings, separating confusable sibling classes, and stacking out-of-fold (OOF) fitted heads on top of a converged APO prompt bank.

---

## 1. When Fitted Heads Beat Zero-Shot & How to Sample Examples

### Crossover Guidance
- **Distinct, well-separated sub-labels**: Fitted L2 linear heads overtake zero-shot prompts very early — typically around `3–5` positives per head (`~50` total labeled rows).
- **Nuanced, overlapping sub-labels**: Fitted heads typically overtake zero-shot around `7–10` positives per head (`~200` total labeled rows).

### Example Selection Per Head
1. **Curated labeling budget (`random_1to3`)**: Select **`20–40` positives + `3×` randomly sampled diverse negatives** (`~80–160` examples per head). This compact budget typically recovers `95–100%` of full-pool PR-AUC while preserving global calibration.
2. **Full cached `train` pool (`fit_binary_head_cv`)**: When all `train` labels already exist, fit directly on the cached embedding matrix with inner stratified CV over L2 regularization:

```python
from gemma_decision import fit_binary_head_cv

head, best_reg = fit_binary_head_cv(
    X_train,           # Match deploy geometry (e.g., dequantized 256d int8)
    y_sublabel_train,
    reg_grid=(0.001, 0.005, 0.02, 0.08),
    n_folds=4,
    balanced=True,
    prompt_mode="cls",
)
```

### Critical Anti-Pattern: `2:1` Zero-Shot Hard-Negative Mining on Sibling Labels

**Never** build an individual head's negative set out of `2k` top zero-shot false positives + `1k` random negatives when labels overlap semantically:
- Top zero-shot negatives are disproportionately ambiguous siblings or borderline co-occurrences.
- Concentrating two-thirds of negatives in that narrow band starves the hyperplane of normal background diversity and causes severe PR-AUC and high-precision F1 collapse.
- Use **Sibling Separation** (Section 2) instead.

---

## 2. Sibling Separation Patterns

When a target class suffers heavy false positives from closely related sibling categories (e.g., *urgent outage* vs. *routine bug report*, *hostile attack* vs. *mild complaint*, *fraud* vs. *billing inquiry*), apply one of two patterns:

### Pattern A: Zero-Shot Facet Split + Explicit Sibling Vetoes (No Labels Required)
- Decompose the target into `3–5` atomic positive facets **and** add explicit affirmative veto questions for each confusable sibling.
- **Important**: Splitting into facets *without* sibling vetoes often hurts precision. Always pair facet corroboration (e.g., `>= 2` facets firing) with `< op.t_sib` veto gates in CEL.

### Pattern B: Fitted Clean + Pairwise Sibling-Contrast Heads (`fit_sibling_contrast_heads`)
When `train` labels exist for the target and its sibling confusers, separate the global boundary from each pairwise sibling boundary:

```python
from gemma_decision import CompiledSchema, ParameterizedCEL, fit_sibling_contrast_heads

sib_heads = fit_sibling_contrast_heads(
    X_train,
    y_target=y_target_train,
    sibling_labels={
        "sib_a": y_sib_a_train,
        "sib_b": y_sib_b_train,
        "sib_c": y_sib_c_train,
    },
    target_name="tgt",
)
# Produces:
#   "tgt_vs_clean" -> target vs non-sibling negatives (clean global boundary)
#   "tgt_vs_sib_a" -> pure target vs pure sib_a
#   "tgt_vs_sib_b" -> pure target vs pure sib_b
#   "tgt_vs_sib_c" -> pure target vs pure sib_c
```

---

## 3. Upgrading Final APO Prompts with OOF Fitted Heads

Once your positive-terms APO questionnaire converges, you can layer linear heads on top — **strictly via K-fold out-of-fold (OOF) predictions on `train`** so the Stage-2 combiner never overfits in-sample head probabilities. Use [`scripts/oof_stack_heads.py`](../scripts/oof_stack_heads.py) to generate leak-free OOF head matrices.

### 4-Stage Evaluation Ladder (Compare Every Stage on Locked `test`)
1. **`S1` APO Prompts Only**: Final affirmative prompt bank + train medoids (fully zero-shot / interpretable features).
2. **`S2` Direct Fitted Head**: Single L2 linear head on raw cached embeddings (or concatenated multimodal `[txt, img]` embeddings).
3. **`S3` Compact Atomic / Modality / Sibling Fitted Heads**: OOF heads per atomic sub-label, per sibling contrast, or per modality (`fit_txt`, `fit_img`, `fit_mm`, `fit_concat`).
4. **`S4` Hybrid (`APO Prompts + OOF Fitted Heads`)**: Concatenate `S1` and `S3` features into a val-tuned L2 LogReg or un-reweighted exact XGBoost-to-C99 CEL combiner.

### Decision Rules: Which Stage to Ship
- **Balanced / moderate-prevalence or multimodal tasks**: Ship **`S4` Hybrid (`APO + OOF Fitted`)** — prompt features provide complementary semantic structure that improves F1 and PR-AUC over fitted heads alone, while compact fitted heads shrink tree depth and speed up C99 CEL serving `2–4×`.
- **Ultra-rare (`<5%` prevalence) noisy tasks with small `eval` positive counts**: Prefer **`S3` Compact Atomic + Sibling Fitted Heads** (`10–15` features) for C99 tree deployment — keeping feature dimensionality compact avoids threshold variance on scarce validation positives while preserving high precision and `>10M docs/s` C99 speed.
- **Zero-label or rapidly changing policies**: Ship **`S1` Positive-Terms APO** (`ContrastQuestion` / centered affirmative bank + CEL) so policy rules can be edited by prompt text with zero retraining.
- **Same-dimension & same-runtime fit**: Always fit heads on the exact deployment embedding geometry (e.g., dequantized `256d int8`) and embedding runtime. Never mix embeddings across runtimes without refitting.

---

## 4. Multiclass Heads & MediaPipe `.head` Interop

```python
from mediapipe.tasks.python.decision import ChoiceQuestion
from gemma_decision import (
    CompiledSchema,
    NativeCachedDecisionPipe,
    fit_mediapipe_choice_head,
    fit_multiclass_head,
    parse_mediapipe_head,
)

# Fast cached-vector multiclass softmax head (<50 ms)
router_head = fit_multiclass_head(
    X_train,
    y_class_indices,
    class_names=["class_a", "class_b", "class_c", "class_d"],
    reg=0.005,
    balanced=True,
    steps=400,
    lr=0.15,
    prompt_mode="cls",
)

# Native MediaPipe .head binary interop (parsed into CompiledSchema at >200x speed)
mp_bytes = fit_mediapipe_choice_head(model_path=MODEL_PATH, examples=examples_dict)
schema = CompiledSchema.compile({"route": ChoiceQuestion(fitted_head=mp_bytes)})
# Use NativeCachedDecisionPipe only when bit-exact 0.00e+00 C-API parity is required.
```
