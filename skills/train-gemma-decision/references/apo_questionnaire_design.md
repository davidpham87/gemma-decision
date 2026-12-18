# APO Questionnaire Design & Audit Reference

Dataset-agnostic principles for decomposing composite classification policies into atomic, strictly affirmative sub-questions and iterating with Automatic Prompt Optimization (APO).

---

## 1. Core Decomposition Principle: Never Ask the Composite Label Directly

Do **not** ask a single monolithic question such as *"Is this item policy-violating?"* or *"Is this negative?"*. Monolithic zero-shot questions often appear acceptable at loose thresholds but collapse under strict operating points (for example, high-precision `P >= 0.95` recall can drop to near zero).

Instead, decompose every composite policy into three distinct families of atomic questions:

1. **Atomic Target Facets**: Concrete, observable behaviors or visual/textual phenomena that together define the positive class. Every sub-label inside a composite target must have dedicated facets.
2. **Confusable-Sibling & Counter-Evidence Anchors**: Affirmative descriptions of frequent look-alikes that trigger false positives (for example, mild irritation vs. severe hostility, third-person reporting vs. first-person action, routine policy notices vs. actual abuse, emphatic slang praise vs. genuine anger).
3. **Orthogonal Pragmatic Axes**: Separate axes for **valence** (positive / neutral / negative), **arousal or urgency** (calm / heated / urgent), and **target direction** (self-directed / second-person / third-person) rather than packing them onto a single mixed rubric.

---

## 2. Strictly Positive-Terms Prompting (Zero Negation Leakage)

Bi-encoder embedding models represent words by semantic presence, not logical negation. Writing *"calm remark with no hostility"* or *"without irritation"* places the embedding close to *"hostility"* and *"irritation"*, collapsing cosine margins.

**Rules:**
- Describe **what IS present** in vivid, observable terms (concrete behavioral cues, register, and speech acts).
- Never use negation words in prompts (`no`, `not`, `without`, `zero`, `never`, `non-`, `unironic`, `lack`, `absent`, `free of`, `nothing`, `neither`, `nor`, `n't`, `none`, `nobody`, `cannot`).
- Even for `ContrastQuestion(positive=..., negative=...)`, describe the `negative` pole affirmatively (e.g., `"Polite collaborative reply sharing helpful instructions"` instead of `"Reply without insults"`).
- Prefer **single-pole affirmative prompts centered on the `train` mean cosine (`μ_tr`)** for large APO banks (`45–75+` terms), passing `(x · v - μ_tr) / temperature` through a sigmoid.
- Validate every prompt bank automatically with [`scripts/lint_positive_prompts.py`](../scripts/lint_positive_prompts.py).

```bash
python3 scripts/lint_positive_prompts.py my_prompts.json \
  --require-groups facet_a facet_b sibling_anchor counter_signal
```

---

## 3. Domain Register & Train-Only Medoids

- **Match corpus register, not dictionary definitions**: Write prompts in the actual phrasing, tone, and length of the target domain (short informal messages, structured logs, support tickets, captions) rather than textbook glosses.
- **Pair text/image prompts with train-only medoids**: Run K-means (`K = 4–8` per class) on **`train` embeddings only**, pick the nearest real training vector to each centroid (medoid), and score cosine similarity against those medoids as additional affirmative features. Medoids capture domain slang, visual templates, and recurring layouts with zero leakage.
- **Mine OOF false-positive clusters into affirmative medoids**: Run 5-fold out-of-fold (OOF) scoring on `train`, take the highest-scoring negative rows (false positives), cluster them into `4–6` medoids on `train`, and add them as extra features for the Stage-2 combiner. *(Do this as combiner features — never as a 2:1 hard-negative training pool for an individual linear head.)*

---

## 4. The 8-Point APO Questionnaire Audit Checklist

Run this checklist whenever an APO pipeline plateaus, trails a monolithic prompt, or shows high `ROC-AUC` (`~0.85–0.90`) alongside weak `F1`/`PR-AUC`:

- [ ] **1. Complete taxonomy coverage**: Does every atomic sub-label inside a composite target have dedicated base sub-questions? (Missing sub-labels directly cap recall.)
- [ ] **2. Zero negation words**: Did [`scripts/lint_positive_prompts.py`](../scripts/lint_positive_prompts.py) pass with `0` violations across all prompts and contrast poles?
- [ ] **3. Confusable-sibling coverage (critical when prevalence `<5%`)**: Are the top false-positive look-alike categories represented as explicit affirmative sub-questions so the combiner can subtract them?
- [ ] **4. Corpus register + train-only medoids**: Do prompts describe concrete domain speech acts / visual cues instead of abstract dictionary definitions, supplemented with train-only medoids?
- [ ] **5. Sufficient breadth (`45–75` terms) & no premature early stopping**: Complex multi-label or multimodal spaces continue gaining well past `Q = 10–20`. Sweep `Q = 1 → 64+` without aggressive `patience = 2` early cutoffs.
- [ ] **6. Orthogonal pragmatic axes**: Are valence, arousal/urgency, and target direction separated into distinct questions rather than conflated in one rubric?
- [ ] **7. OOF FP medoid mining strictly on `train`**: Are error-driven candidates derived from `train` OOF errors only (never peeking at `eval` or `test`)?
- [ ] **8. Un-reweighted tree combiners on rare targets**: On imbalanced targets (`<10%` prevalence), avoid `class_weight="balanced"` on decision trees (it destroys precision). Fit un-reweighted shallow `tree_method="exact"` XGBoost and tune `op.t_score` on `eval` for the desired operating point.
