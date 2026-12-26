# First-Principles APO Policy Strategy

> **Core Thesis:** *Models are judgmental; the decision tree makes the calls.*
> Separate **observation**, **judgment**, **aggregation**, **decision**, and
> **confidence gating** into pure, composable data values. Evolve policies in
> small, auditable, diffable steps using Struct-of-Arrays (SoA) batch
> evaluation and pure-function memoization.

This document is the architectural companion to our prompt-formulation
strategy ([`docs/apo-strategy.html`](./apo-strategy.html)) and 10-round
empirical benchmark ([`docs/apo-10round-report.html`](./apo-10round-report.html)).
Those documents govern **how to formulate individual prompts** (zero-negation
positive choices, 5-gram leak hygiene, affirmative sibling contrasts, residual
alignment). This document governs **how to structure, compose, aggregate,
evolve, and replay an entire decision policy** from first principles.

---

## 1. Decomplected Architecture (Rich Hickey First Principles)

A decision system fails to scale or remain auditable when it braids five
distinct concerns into one opaque classifier. Following Rich Hickey's
*Simple Made Easy* and *Spec-ulation* principles, we unbraid them into five
pure layers:

```text
+----------------------------------------------------------------------------+
| 1. OBSERVATIONS  (immutable chunks: X_chunks [N, C, D] or X [N, D])        |
+----------------------------------------------------------------------------+
                                      |
                                      v  (1 subquestion x N chunks in SoA)
+----------------------------------------------------------------------------+
| 2. JUDGMENTS     (pure functions: leaf subquestions -> nested rubrics)     |
|    - Content-hashed memo cache: same (X, spec) => O(1) column reuse        |
|    - Partitioned semantic dimensions (MECE); contextual repetition allowed |
+----------------------------------------------------------------------------+
                                      |
                                      v  (chunk_agg -> child_agg)
+----------------------------------------------------------------------------+
| 3. AGGREGATION   (explicit chunk policy -> document/aggregate rubric)      |
|    - Per-chunk rubric score [N, C] -> aggregated document judgment [N]     |
+----------------------------------------------------------------------------+
                                      |
                                      v  (calibrated judgment matrix [N, F])
+----------------------------------------------------------------------------+
| 4. DECISIONS     (explicit decision paths / shallow calibrated tree)       |
|    - Transparent root-to-leaf path over named judgments                    |
+----------------------------------------------------------------------------+
                                      |
                                      v  (mode threshold + confidence gate)
+----------------------------------------------------------------------------+
| 5. DECISION MODES (threshold tau + confidence_threshold c_min)             |
|    - confidence >= c_min => ACCEPT_POS (p >= tau) or ACCEPT_NEG (p < tau)  |
|    - confidence <  c_min => ABSTAIN / ESCALATE (human or LLM fallback)     |
+----------------------------------------------------------------------------+
```

### Why This Partition Matters
1. **Values over places:** Every policy version `v0, v1, ..., v50` is an
   immutable JSON/EDN value. Evolution is a pure sequence of diffs
   `v_{t-1} -> v_t`, never in-place mutation of live weights.
2. **Partition of judgment (MECE design):** Sub-questions should form a
   clean semantic partition of the policy domain (e.g., *hostile outburst*,
   *profanity intensity*, *sibling disambiguation*, *positive counter-evidence*)
   so the decision tree splits on independent, human-auditable concepts rather
   than redundant proxies.
3. **Contextualized repetition is permitted:** A sub-question concept (e.g.,
   *"profane language"*) may appear under two rubrics **when contextualized**
   (e.g., `profanity_in_hostile_attack` vs `profanity_in_playful_banter`) —
   each gets its own `dimension` and `context` field so there is no ambiguity.
4. **Open accretion:** Every judgment and decision mode is an open map. New
   fields (`context`, `chunk_agg`, `cost`, `owner`, `evidence_span`) can be
   added without breaking existing compilers or replays.

---

## 2. Hierarchical Rubrics & Nested Sub-Questions

A policy's `judgments` section is a flat map `{id -> node}` whose nodes may
reference `children: [child_id, ...]`, forming a **DAG** (typically a tree)
of arbitrary depth:

```text
                       [ rubric_anger_policy ]
                       /          |          \
                      v           v           v
       [ rubric_hostility ] [ rubric_siblings ] [ rubric_counter ]
          /           \         /         \             |
         v             v       v           v            v
  q_fury_outburst  q_blame  ch_vs_annoy ch_vs_disg  q_warm_praise
```

- **Leaf judgments** (`positive_description` or `contrastive_head`):
  directly touch the embedding vectors via SoA matrix multiplication.
  - `positive_description`: zero-negation multi-choice softmax over `pos` vs
    `neg` descriptions at temperature `T` (see `docs/apo-strategy.html`).
  - `contrastive_head`: L2-normalized train-only boundary direction separating
    the target from a named confusable sibling (e.g. `anger` vs `annoyance`).
- **Composite rubrics** (`kind: "rubric"`): have `children` (which can be
  leaf sub-questions or other rubrics!) and combine them via `child_agg`.
- **Two-level chunk-to-document policy:**
  1. **Chunk Policy (Level 1):** Each leaf judgment evaluates every chunk
     independently (`[N, C]`) and reduces across chunks using its `chunk_agg`.
  2. **Aggregate Policy (Level 2):** Composite rubrics combine child judgments
     using `child_agg`, and the `decisions` section consumes the named rubric
     and sub-question judgments to produce the final decision path.

---

## 3. Chunk & Child Aggregation Taxonomy (`[help me here]`)

Choosing an aggregator is a **policy decision**, not a hyperparameter guess.
Different policy clauses have different logical semantics across chunks
$s_{i,1}, \dots, s_{i,C} \in [0, 1]$:

| Aggregator (`op`) | Formula | Policy Semantics | Best Used For | Failure Mode to Watch |
| :--- | :--- | :--- | :--- | :--- |
| **`max`** | $\max_c s_c$ | **Existential ("any chunk")**: one severe chunk triggers the rubric. | Toxicity, threats, explicit slurs, sudden furious outburst in a long thread. | Single noisy/quoted chunk can cause FPs unless paired with a counter-rubric. |
| **`noisy_or`** | $1 - \prod_{c=1}^C (1 - \alpha s_c)$ | **Soft existential accumulation**: multiple moderate chunks compound into high certainty. | Escalating frustration, repeated passive-aggression, multi-paragraph harassment. | Saturates toward `1.0` on very long documents (`C > 20`) unless scaled by $\alpha$ or length-normalized. |
| **`min`** | $\min_c s_c$ | **Universal ("every chunk")**: all chunks must satisfy the predicate. | Compliance checklists, *"entire document remains civil"*, safety-gate clearance. | One off-topic or neutral chunk drops the entire score to `0`. |
| **`mean`** | $\frac{1}{C}\sum_c s_c$ | **Density / overall tone**: sustained property across the full text. | Overall sentiment, calm analytical register, editorial neutrality. | Dilutes brief intense bursts inside long neutral documents. |
| **`top_k_mean`** | $\frac{1}{k}\sum_{j=1}^k s_{(j)}$ | **Sustained peak intensity**: average of the top-$k$ strongest chunks. | Long-form emotion/policy auditing where 2–3 chunks matter without 1-chunk noise. | Requires choosing $k$ (defaults to `min(k, C)`). |
| **`logsumexp`** | $\tau \log\!\left(\frac{1}{C}\sum_c e^{s_c/\tau}\right)$ | **Smooth interpolation** between `mean` ($\tau \to \infty$) and `max` ($\tau \to 0^+$). | Differentiable/calibrated pooling when neither pure `max` nor pure `mean` fits. | Output range shifts slightly with $\tau$; clip or center to `[0, 1]`. |
| **`linear`** | $\sigma\!\left(b + \sum_j w_j s_j\right)$ or $\text{clip}(\sum_j w_j s_j)$ | **Calibrated evidence weighting**: combines positive signals and counter-evidence (negative weights). | Parent rubrics combining heterogeneous child sub-questions (e.g. `+fury - banter - sympathy`). | Requires fitting `weights` strictly on `train` (or explicit domain weights). |
| **`rel_mean`** | $\frac{\sum_j r_j p_j + \varepsilon \cdot \text{prior}}{\sum_j r_j + \varepsilon}$ | **Relevance-weighted average**: on-topic children ($r_j > 0$) steer the rubric; off-topic children shrink smoothly toward `prior=0.5`. | Multi-aspect rubrics where individual sub-questions may be inapplicable or `insufficient` on a sample. | If all children are irrelevant ($\sum_j r_j \approx 0$), falls back to `prior`; pair with $r_{\text{rubric}} = \text{mean}(R)$. |
| **`rel_noisy_or`** | $1 - \prod_j (1 - \text{clip}(\alpha r_j p_j, 0, 1))$ | **Belief-mass existential accumulation** ($b_j = r_j p_j$): only relevant positive evidence compounds; irrelevant nodes ($b_j = 0$) are multiplicative identities. | Hazard/violation rubrics with optional domain or modality clauses that are frequently out-of-scope. | Saturates on many moderately relevant children unless scaled by $\alpha$; track $r_{\text{rubric}} = 1 - \prod_j (1 - r_j)$. |

### Rule of Thumb for Policy Authors
1. Start **chunk aggregation** (`chunk_agg`) with `max` for violation/burst
   signals, `top_k_mean` ($k=2$) for long threads, and `mean` for baseline
   tone/counter-evidence.
2. Start **child aggregation** (`child_agg`) inside a composite rubric with
   `mean` or `logsumexp` ($\tau = 0.25$) for homogeneous sub-questions, and
   `linear` when mixing positive evidence with counter-evidence.
3. Let APO test switching `child_agg` / `chunk_agg` as an explicit atomic
   mutation (`change_aggregator`) whenever validation log-loss stalls.

---

## 4. Decision Section & Confidence-Gated Modes

Judgments alone do not take action. The `decisions` section holds:
1. **Transparent Decision Path (`tree`)**: A shallow, calibrated decision tree
   (`max_depth <= 4`, leaf probabilities calibrated by unweighted empirical
   `n_pos / n_samples` on `train`, never distorted by class-weight priors)
   making explicit root-to-leaf calls over the named judgments.
2. **Decision Modes (`modes`)**: Policy-level operating points that separate
   **decision threshold** ($\tau$) from **confidence gate** ($c_{\min}$):

```text
  calibrated p = P(target | judgments)
  margin confidence c(p, tau) = |p - tau| / max(tau, 1 - tau)   in [0, 1]
    (or symmetric certainty c_sym(p) = 2 * |p - 0.5|)

  if c >= confidence_threshold:
      return ACCEPT_POS  if p >= tau  else  ACCEPT_NEG
  else:
      return ABSTAIN / ESCALATE  (route to human reviewer or LLM)
```

Every mode reports both **overall** and **accepted-slice** metrics:
`coverage` (fraction accepted), `abstain_rate`, `accepted_precision`,
`accepted_recall`, `accepted_f1`, and `accepted_error_rate`.

---

## 4.1 Reviewer-Ready Explainability Contract

The multi-dataset APO strategy fail-closes on interpretability artifacts. A run
is marked `reviewer_ready: true` only when every requirement below is verified:

1. **Explicit questions:** every judgment has a complete, human-readable
   question ending in `?`. Questions never contain their node ID, truncation
   markers, or opaque iteration/cluster prompts. Positive-description questions
   contain the full positive and negative choices.
2. **Semantic learned heads:** contrastive heads have explicit positive,
   negative, and semantic labels. Error-cluster heads also retain representative
   training-row references and supporting text.
3. **Complete fitted stack:** `decision_stack.json` contains the initial policy,
   logistic coefficients and intercept, prompt/head parameters, every residual
   tree, leaf delta, learning rate, quantile edge, train-median reference,
   modified column definition, and structural policy diff. The same stack is
   embedded in `checkpoint.json` for crash resume.
4. **Per-comment evidence:** `reviewer_bundle.json` contains deterministic
   available locked-test FP/FN/TP/TN examples, original comment text, the complete base
   and residual decision paths, additive logit contributions, fixed-model
   train-median judgment ablations, and supporting criterion text.

Base and residual-step contributions are additive in logit space. Judgment
ablations hold the fitted stack fixed and replace a judgment with its
train-median value at every occurrence; they are counterfactual sensitivities,
not Shapley values or causal effects. Replay must reproduce saved probabilities
within `5e-5`, and all sampled comments must have text and supporting evidence.

The CLI enforces this gate by default with `--require-reviewer-ready`. Use
`--reviewer-samples-per-category N` to change the number of examples per error
or success category. `--no-require-reviewer-ready` is available for legacy or
offline runs without a hard gate; such runs still write `reviewer_ready: false` with
specific errors rather than claiming interpretability.

Raw comments are read from an aligned `texts.jsonl` sidecar (`row_idx` and
`text` fields) or `texts.json`. If absent, strict mode loads the canonical
source dataset and verifies row count and labels before attaching evidence.

## 4.2 Aggregate-Criteria Trees & Decision-to-CEL Auditability

Every deployed or accepted APO policy must satisfy two hard structural
restrictions:

1. **The tree must answer the policy's aggregate questions/criteria:**
   The Stage-2 decision tree (or residual tree stack) must explicitly branch on
   and resolve the policy's named aggregate questions and composite rubric
   criteria — not bypass them with disconnected raw proxies or opaque shortcuts
   that leave the declared policy criteria unanswered.
2. **End-to-end decision-to-CEL auditability:**
   For every prediction, an auditor must be able to trace **how the aggregate
   conclusion was reached** step-by-step from the underlying decisions and the
   compiled CEL expression:

```text
  Leaf Judgments (scores + choice labels + prompts/heads)
        |
        v  chunk_agg (per-chunk -> doc) & child_agg (children -> rubric)
  Aggregate Questions / Criteria (named rubric scores + formula/op)
        |
        v  explicit tree path (branch conditions, leaf delta, depth)
  Compiled CEL Expression (exact op.* threshold & branch that fired)
        |
        v  threshold tau + confidence gate c_min
  Final Conclusion (ACCEPT_POS | ACCEPT_NEG | ABSTAIN / ESCALATE)
```

To enforce this contract, audit artifacts must record:
- Each **leaf decision** (question text, score, pole/choice, and supporting
  text/evidence) and its **aggregator rule** (`chunk_agg` / `child_agg`, params)
  producing every aggregate criterion value.
- The **decision tree path** showing which aggregate criteria were tested, the
  threshold at each split, and the resulting leaf score/delta.
- The **exact CEL expression and `op.*` map** evaluated for the sample, showing
  which sub-clauses evaluated `true`/`false` and verifying 0-diff parity against
  `cel-python`.

## 4.3 Web Auditor Inspection Contract (Mandatory Visual Audit Gate)

Every APO stage **must** be exported to and audited with web tools before it is
accepted or reported as complete. Static summary tables alone are insufficient:
a human reviewer must be able to inspect the complete policy artifact directly
in the browser.

```text
+----------------------------------------------------------------------------+
|                        WEB AUDITOR INSPECTION GATE                         |
+----------------------------------------------------------------------------+
|  1. Policy & Diffs    -> full v0..v_t JSON, rubric DAG, provenance, splits |
|  2. Node Computation  -> exact formula, modality, T/alpha/tau/weights, agg |
|  3. Question Impact   -> per-sample signed contributions & LOO ablations   |
|  4. Path & CEL Trace  -> active tree branches, leaf delta, fired CEL rules |
+----------------------------------------------------------------------------+
```

Each exported web audit bundle must expose:

1. **Readable Policies & Evolution Diffs:** Complete policy specification
   (`policy_id`, version history `v0..v_t`, structural diffs, split sizes,
   modality/dimension provenance, license, and redaction flags) plus dataset
   label distributions and locked-test metrics (`ROC-AUC`, `PR-AUC`, `Log-Loss`,
   `F1`, stability/preserved rate, and operating-point modes).
2. **Rubrics & How Every Node Is Computed:**
   - **Leaf `positive_description`:** full `pos`/`neg` choice texts, input
     channel (`img`, `txt`, or `mm`), exact formula
     (`softmax((x · v_pos - x · v_neg) / T)` or centered cosine), `T`, and
     `chunk_agg`.
   - **Leaf `contrastive_head`:** `pos_label`, `neg_label`, semantic rationale,
     input channel, linear scoring formula (`w · x + b` or `σ(w · x + b)`),
     training-only fit scope, regularization, and orthogonality metrics.
   - **Composite `rubric`:** explicit `children` links, `child_agg` operator
     (`mean`, `max`, `min`, `noisy_or`, `top_k_mean`, `logsumexp`, `linear`),
     and exact formula + parameters (`alpha`, `k`, `tau`, `weights`, `bias`).
   - **Decision Tree, Residual Steps & CEL:** root-to-leaf branch conditions,
     thresholds, empirical unweighted `n_pos / n_samples`, damped Newton leaf
     delta (`η · δ`), and compiled CEL expression with `op.*` values.
3. **Per-Decision Question Contribution Explanations:** For sampled locked-test
   `TP`, `TN`, `FP`, `FN`, and abstained rows (metrics-only with zero raw text
   for `REDACTED_IDS`), show:
   - Exact verdict (`ACCEPT_POS | ACCEPT_NEG | ABSTAIN/ESCALATE`), calibrated
     probability `p`, threshold `tau`, margin confidence `c`, and ground truth.
   - **Which questions contributed** to the decision, ranked by signed logit
     contribution (`coef_j * (score_j - train_median_j)`), residual tree path
     deltas, and fixed-model train-median ablation (`Δp`, `Δlogit`) indicating
     which questions pushed toward positive vs. negative.
   - Full active judgment values, rubric roll-ups, tree path, and fired CEL
     clauses.
4. **Live Web-Tool Verification:** Before completing a stage, serve or render
   the audit UI and verify with browser tools that policies, nested rubrics,
   node computation formulas, and per-decision question contributions load and
   render cleanly with zero console or runtime errors.

## 4.4 False-Prediction Review Protocol & Question-ID Abbreviation Glossary

Every APO refinement iteration **must** retrieve the **top-20 train False
Positives** (`y=0, pred=1`, highest confidence) and **top-20 train False
Negatives** (`y=1, pred=0`, lowest probability) strictly on `train` (`sp == 0`,
hash-verified via `RowKeyMap` and `retrieve_original_records(..., train_only=True,
verify_hash=True)`). The reviewer (human or `vibe-cli`) inspects those 40
original datapoints alongside the misfiring questions, `+`/`-` criteria, and
active tree paths, cites specific `native_id`s, and proposes strictly
affirmative policy, question, or rubric refinements.

**20×20 Vibe Review Round Gate (Stopping Rule):** When Vibe review is enabled,
training runs **20 Vibe review rounds** (`--vibe-rounds 20`), with **20 parallel
Vibe proposal reviews per round** (`--reviews-per-round 20`, totaling **400
distinct non-fallback Vibe reviews per dataset**). Within each round `r`:
1. All 20 slots share the exact invariant `--system-prompt-file`, canonical
   sorted policy prefix, and 40 SHA-256-verified train FP/FN records (`20 FP +
   20 FN`), differing only in a **volatile tail focus lens** (`slot 1..20`) so
   Layer 1 KV prefix caching stays hot (`>85–95%` cache hit after slot 0
   warms the prefix).
2. All 20 proposed edits are deduplicated and screened via vectorized SoA
   evaluation on `val`; the single best improving edit is applied before round
   `r + 1` (with damped Newton residual tree steps up to `MAX_TREES = 10`).
3. Failed/timeout slots are retried inside the round; every completed review is
   written atomically to the Layer 2 content-addressed local disk cache and
   checkpointed per round for zero-loss `--resume`. Rejected edits are appended
   to the volatile prompt tail so subsequent rounds propose distinct diagnoses.

To ensure every question and node ID in policies, decision trees, CLI outputs,
and the CLJS Diagnostic Studio is immediately human-understandable, all
abbreviations used in question/node IDs **must** conform to the glossary below
(and any newly introduced abbreviation must be added here and expanded in the
node's `semantic_label` and `question`):

| Abbreviation / Prefix | Expansion | Meaning / Role in Policy DAG |
| :--- | :--- | :--- |
| `pd_<ds>_<slug>` | **P**ositive **D**escription | Zero-shot affirmative contrary-choice prompt pair (`pos` vs `neg`, temperature `T`) |
| `h_<mod>_primary` | **H**ead (Primary) | Train-only linear head on primary modality (`img`, `txt`, or `mm`) |
| `h_img_txt_delta` | **H**ead (`img - txt` **Delta**) | Linear head on normalized cross-modal difference `norm(x_img - x_txt)` |
| `h_sub_<slug>` | **H**ead (**Sub**-label) | Train-only atomic sub-label head (e.g., `error_*`, `humanitarian_label`, `damage_label`) |
| `h_cat_<idx>_<slug>` | **H**ead (**Cat**egory) | Train-only product taxonomy sibling head (e.g., Shopify top-level branch) |
| `h_vibe_<mod>_it<N>` | **H**ead (**Vibe** iter `N`) | Vibe-diagnosed error-slice contrastive head proposed at iteration `N` |
| `ch_<fn\|fp>_r<N>_c<K>` | **C**luster **H**ead (`fn`/`fp`) | RowKeyMap-grounded error-cluster head at round `N`, cluster `K` |
| `ch_orth_<mod>_s<N>` | **C**andidate **H**ead (**Orth**ogonal) | Gram-Schmidt orthogonal residual head on modality `<mod>`, step `N` |
| `q_cross_modal_cos` | **Q**uery (**Cross-Modal Cos**ine) | Normalized cosine agreement `(cos(x_img, x_txt) + 1) / 2` |
| `rubric_<slug>` | **Rubric** (Composite Node) | Aggregator over child questions (`mean`, `max`, `logsumexp`, `top_k_mean`, `noisy_or`) |
| `tvl` / `cmd` / `shp` | **T**hru**V**is**L**ies / **C**risis**MM**D / **Sh**o**p**ify | Dataset domain codes in prompt-pair IDs (`pd_tvl_*`, `pd_cmd_*`, `pd_shp_*`) |
| `img` / `txt` / `mm` | **Im**a**g**e / **T**e**xt** / **M**ulti**m**odal | Input embedding channel (`X_img`, `X_txt`, joint `X_mm`) |
| `op.*` | **Op**erating-Point Parameter | Tuned threshold variable in compiled ParameterizedCEL (e.g., `op.t_top`, `op.t_a`) |

## 4.5 Evidential Scoring (p_j, r_j, u_j) & MediaPipe DecisionMaker Equivalence

A binary probability $p_j \in [0, 1]$ conflates two distinct epistemic states:
**balanced conflicting evidence** ($b_j = 0.5, d_j = 0.5, u_j = 0$) and
**absence of relevant evidence** ($b_j = 0, d_j = 0, u_j = 1$). Following
Jøsang's Subjective Logic and MediaPipe `DecisionMaker` 3-way verification,
every judgment $j$ can carry an explicit **evidential triplet** $(p_j, r_j, u_j)$
by open-map accretion, separating **conditional polarity** ($p_j$) from
**relevance** ($r_j$) and **epistemic uncertainty** ($u_j$).

### 1. Exact 3-Way Subjective Logic / Simplex Bijection

MediaPipe `DecisionMaker` 3-way verification outputs a probability triple on the
2-simplex $\Delta^2$:

$$b_j = P(\text{supported}), \quad d_j = P(\text{contradicted}), \quad u_j = P(\text{insufficient}), \quad b_j + d_j + u_j = 1$$

This simplex stands in **exact bijection** with our evidential tuple
$(p_j, r_j, u_j)$ (for $r_j > \varepsilon$, with $\varepsilon = 10^{-6}$):

- **Forward map** $(b_j, d_j, u_j) \mapsto (p_j, r_j, u_j, \hat{p}_j)$:
  - $u_j = P(\text{insufficient}) \in [0, 1]$ (irrelevance / uncertainty mass)
  - $r_j = 1 - u_j = b_j + d_j \in [0, 1]$ (relevance / total evidence mass)
  - $p_j = \begin{cases} b_j / r_j & \text{if } r_j > \varepsilon \\ 0.5 & \text{if } r_j \le \varepsilon \end{cases}$ (conditional polarity given relevance)
  - Projected probability (uniform base rate $0.5$):
    $$\hat{p}_j = b_j + 0.5 \cdot u_j = r_j \cdot p_j + 0.5 \cdot (1 - r_j)$$
- **Inverse map** $(p_j, r_j) \mapsto (b_j, d_j, u_j)$:
  - $b_j = r_j \cdot p_j$ (belief mass / `supported`)
  - $d_j = r_j \cdot (1 - p_j)$ (disbelief mass / `contradicted`)
  - $u_j = 1 - r_j$ (uncertainty mass / `insufficient`)
  - Conservation identity: $b_j + d_j + u_j = r_j p_j + r_j (1 - p_j) + (1 - r_j) = 1$.
- **Legacy 2-Way Collapse (100% Backward Compatible by Accretion):**
  When a judgment defines no `irrel` / `insufficient` prompts (and no paired
  `relevance_node`), the system sets $u_j = 0$ and $r_j = 1$, giving
  $b_j = p_j$, $d_j = 1 - p_j$, and $\hat{p}_j = p_j$. All existing 2-way
  policies, compiled CEL rules, and replay bundles remain bit-for-bit identical.

### 2. Equivalence Across All 3 MediaPipe `DecisionMaker` Uncertainty Mechanisms

Our evidential representation unifies all three MediaPipe `DecisionMaker`
uncertainty and abstention mechanisms into one canonical $(p_j, r_j, u_j)$
contract:

| Mechanism | MediaPipe `DecisionMaker` Pattern | Mapping to $(p_j, r_j, u_j)$ | Extra Embedding Cost |
| :--- | :--- | :--- | :--- |
| **(A) 3-Way Verification** | Compiler-recognized 3-way `ChoiceQuestion` (`supported` / `contradicted` / `insufficient`) with neutral centroid subtraction across the 3 poles. | Softmax outputs $(b_j, d_j, u_j)$ directly; apply forward bijection $r_j = 1 - u_j$, $p_j = b_j / r_j$. | `0` (reuses $X$) |
| **(B) Catch-All + Prior Norm** | Explicit catch-all option (`other_general`) + `normalize_prior=True` (`0 ms` null-context baseline subtraction computed at prewarm). | Catch-all probability gives $u_j$; remaining non-catch-all mass gives $r_j = 1 - u_j$ and conditional $p_j$. | `0` (prewarmed baseline) |
| **(C) 2-Way + Native Gate or Paired Relevance** | 2-way `ChoiceQuestion` / `BooleanQuestion` + native `confidence` (margin + entropy) / `prediction_set` (90% conformal set), **or** a paired relevance `BooleanQuestion` (`relevance_node`). | Native confidence/conformal set gates $r_j$ (abstain when $|\text{set}| \neq 1$), or paired `relevance_node` outputs $r_j$ directly with $u_j = 1 - r_j$. | `0` (reuses $X$ in SoA) |

Because Stage-1 embeddings $X \in \mathbb{R}^{N \times D}$ are computed once
and shared across all nodes in SoA layout (§5), all three mechanisms incur
**zero additional embedding cost** and compile to the same downstream
$(p_j, r_j, u_j)$ columns.

### 3. Relevance-Weighted Rubric Aggregators (`rel_mean` & `rel_noisy_or`)

Composite rubrics (`kind: "rubric"`) consume child polarity vector
$P = (p_1, \dots, p_m)$ and child relevance vector $R = (r_1, \dots, r_m)$,
producing both an aggregated rubric polarity $p_{\text{rubric}}$ and an
aggregated rubric relevance $r_{\text{rubric}}$ ($u_{\text{rubric}} = 1 - r_{\text{rubric}}$):

1. **`rel_mean`** (relevance-weighted posterior mean):
   $$\text{rel\_mean}(P, R;\; \text{prior}=0.5,\; \varepsilon=10^{-6}) = \frac{\sum_{j=1}^{m} r_j \cdot p_j + \varepsilon \cdot \text{prior}}{\sum_{j=1}^{m} r_j + \varepsilon}$$
   with rubric relevance:
   $$r_{\text{rubric}} = \text{mean}(R) = \frac{1}{m}\sum_{j=1}^{m} r_j$$
   Off-topic children ($r_j \approx 0$) have negligible weight; if every child
   is irrelevant ($\sum_j r_j \to 0$), the score shrinks cleanly to `prior=0.5`
   while $r_{\text{rubric}} \to 0$ signals downstream abstention.

2. **`rel_noisy_or`** (belief-mass noisy-OR):
   $$\text{rel\_noisy\_or}(P, R;\; \alpha=1.0) = 1 - \prod_{j=1}^{m} \left(1 - \text{clip}(\alpha \cdot r_j \cdot p_j,\; 0,\; 1)\right)$$
   noting that $r_j \cdot p_j = b_j$ is exact Subjective Logic **belief mass**,
   with rubric relevance:
   $$r_{\text{rubric}} = 1 - \prod_{j=1}^{m} (1 - r_j)$$
   An irrelevant child ($r_j = 0 \Rightarrow b_j = 0$) contributes a factor of
   $1 - 0 = 1$ (multiplicative identity) and cannot trigger false positives.
   When $R = \mathbf{1}$ (legacy 2-way), `rel_noisy_or` collapses identically
   to `noisy_or`, and `rel_mean` collapses to `mean` within $O(\varepsilon)$.

### 4. CLJS Diagnostic Inspector Wireframe (Evidential Bar)

In the CLJS Diagnostic Studio, each inspected judgment renders its stacked
$(b_j, u_j, d_j)$ simplex bar alongside numeric $(p, r, u, \hat{p})$ badges,
optional `irrel` prompt pills, and a `LOW RELEVANCE (u>=0.5)` alert when
uncertainty dominates:

```text
+----------------------------------------------------------------------------+
| CLJS DIAGNOSTIC INSPECTOR -- EVIDENTIAL (p_j, r_j, u_j) VIEW               |
+----------------------------------------------------------------------------+
| Node: pd_cmd_infra_damage   [p: 0.82] [r: 0.75] [u: 0.25] [p_hat: 0.74]    |
|                                                                            |
| Evidence Simplex (b_j + u_j + d_j = 1.00):                                 |
| +------------------------------------+--------------+-----------+          |
| | ######### Belief b=0.62 ########## | :: Unc 0.25::| -- d=0.13 |          |
| +------------------------------------+--------------+-----------+          |
|   [green: supported]                   [amber: u]     [red: contradicted]  |
|                                                                            |
| Irrel / Insufficient Criteria Pills:                                       |
|   [irrel: "General commentary unrelated to physical infrastructure."]      |
|   [irrel: "Unclear photo with no visible buildings, roads, or bridges."]   |
|                                                                            |
| Upstream Children (rubric_damage_severity, child_agg: rel_noisy_or):       |
|   1. pd_cmd_infra_damage   p=0.82  r=0.75  u=0.25  b=0.62  [ON-TOPIC]      |
|   2. pd_cmd_medical_aid    p=0.51  r=0.18  u=0.82  b=0.09  [LOW RELEVANCE] |
|                                                            (u >= 0.50)     |
+----------------------------------------------------------------------------+
```

## 5. Computational Efficiency: SoA Evaluation & Pure Memoization

During a 50-iteration APO search, naive AoS evaluation recomputes every
question for every observation on every candidate mutation. Instead:

```text
  AoS (slow):  for doc in 1..N: for q in 1..Q: eval(doc, q)
  SoA (fast):  for q in topological_order(policy.judgments):
                   key = sha256(canonical_json(q), child_keys, dataset_id)
                   if key in memo:
                       col[q] = memo[key]          # O(1) zero-compute hit!
                   else:
                       col[q] = batch_eval(X, q)   # 1 BLAS matmul [N, D] @ [D, K]
                       memo[key] = col[q]
```

Because `batch_eval(X, q)` is a **referentially transparent pure function**:
- Modifying 1 sub-question in a 15-judgment policy produces **14 cache hits
  and 1 cache miss** (~10×–15× faster Stage-1 evaluation per iteration).
- Child rubric columns hash their children's canonical keys recursively, so
  changing a leaf invalidates **only its ancestor rubrics**, never sibling
  branches.
- Every cached column is a contiguous `float32[N]` array — immediately ready
  for `np.column_stack`, decision tree training, and compiled C99 CEL.

---

## 6. Minimal, Extensible Policy Schema (Field Definition)

The smallest self-contained schema capable of compiling directly into a
`gemma_decision` `CompiledSchema` + decision tree + confidence-gated runner:

```json
{
  "policy_id": "goemotions_anger",
  "version": 0,
  "parent_version": null,
  "description": "Single-dimension anger judgments + calibrated decision tree.",
  "judgments": {
    "q_hostile_outburst": {
      "kind": "positive_description",
      "dimension": "hostile_outburst",
      "question": "Does this express furious personal rage or hostile attack?",
      "pos": ["Furious angry outburst expressing rage, hatred, or hostile resentment."],
      "neg": ["Warm supportive encouragement, friendly praise, or joyful excitement."],
      "temperature": 0.05,
      "chunk_agg": {"op": "max", "params": {}}
    },
    "ch_anger_vs_annoyance": {
      "kind": "contrastive_head",
      "dimension": "anger_vs_annoyance",
      "question": "Anger vs annoyance boundary (train-only linear head)?",
      "pos_label": "anger",
      "neg_label": "annoyance",
      "chunk_agg": {"op": "max", "params": {}}
    },
    "rubric_anger_intensity": {
      "kind": "rubric",
      "dimension": "anger_intensity",
      "question": "Overall intensity of hostile or profane anger?",
      "children": ["q_hostile_outburst", "ch_anger_vs_annoyance"],
      "child_agg": {"op": "logsumexp", "params": {"tau": 0.25}}
    }
  },
  "decisions": {
    "features": ["q_hostile_outburst", "ch_anger_vs_annoyance", "rubric_anger_intensity"],
    "tree": {
      "max_depth": 4,
      "min_samples_leaf": 25,
      "nodes": []
    },
    "modes": {
      "balanced": {"threshold": 0.25, "confidence_threshold": 0.20, "on_low_confidence": "abstain"},
      "high_precision": {"threshold": 0.50, "confidence_threshold": 0.55, "on_low_confidence": "escalate"}
    }
  }
}
```

### Extensibility Review (Why This Schema Grows Without Breaking)
1. **Flat map + ID references (`children`):** Supports arbitrary nesting depth
   (sub-questions inside sub-questions inside rubrics) without rigid JSON
   nesting or recursive classes.
2. **Closed core, open edges:** Required core keys are minimal (`policy_id`,
   `version`, `judgments`, `decisions`). New judgment kinds (e.g., `regex`,
   `multimodal_image`, `llm_escalate`) or new fields (`context`, `cost_ms`,
   `owner`) dispatch cleanly by `kind` / `op` without touching existing fields.
3. **1-to-1 compiler bridge:** `compile_policy_to_schema_specs(policy, ...)`
   translates every leaf judgment directly into `gemma_decision` `CompiledSchema`
   specs, keeping one single source of truth between policy authoring, APO
   evolution, and production inference.

---

## 7. APO Evolution Loop, Diffs, Flips, Hard-to-Flip Overweighting & Replay

Each iteration $t \in \{1, \dots, 50\}$ executes a deterministic, leakage-free
cycle:

1. **Overweight hard-to-flip training samples (train split ONLY):**
   Track each training sample's consecutive misclassification streak
   $\text{streak}_i^{(t)}$ and previous log-loss $\ell_i^{(t-1)}$:
   $$w_i^{(t)} = \text{clip}\!\left(1 + \alpha \cdot \min(\text{streak}_i^{(t)}, S_{\max}) \cdot \min(\ell_i^{(t-1)}, L_{\max}),\; 1.0,\; w_{\max}\right)$$
   Normalized to $\frac{1}{N_{\text{tr}}} \sum_i w_i^{(t)} = 1$. Bounded $w_{\max}$
   (e.g. `4.0`) focuses capacity on hard boundary examples without letting
   mislabeled annotator noise hijack calibration.
2. **Propose atomic policy mutations:**
   - `add_subquestion` (new single-dimension zero-negation prompt or train-only
     contrastive head)
   - `modify_subquestion` (swap/add positive or negative description choices, or
     adjust temperature $T$)
   - `add_rubric` (compose a new higher-order rubric over existing judgments)
   - `change_aggregator` (switch `child_agg` between `mean`, `max`, `noisy_or`,
     `logsumexp`, `top_k_mean`)
3. **Evaluate via SoA pure-function cache:**
   Reuse all unchanged columns in $O(1)$; compute only the mutated node and its
   ancestor rubrics. Fit the decision tree + linear head on `train` (using
   `sample_weight` for split discovery, followed by unweighted empirical leaf
   calibration so probabilities remain well-calibrated!), evaluate on `val`
   (log-likelihood loss + ROC-AUC).
4. **Accept or record rejected attempt:**
   - If the best candidate improves validation log-likelihood loss (or ties loss
     within tolerance while improving val ROC-AUC) **and** preserves
     aggregate-criteria tree coverage plus end-to-end decision-to-CEL
     auditability (§4.2), accept `v_t` and record `diff_policies(v_{t-1}, v_t)`.
   - Track exact **flips** (`FP->TN`, `FN->TP`, `TP->FN`, `TN->FP`) AND
     **unflipped / continuous-loss examples** (samples targeted by the mutation
     that still failed to flip, ranked by mean log-loss).
5. **Deterministic Replay:**
   Persist `v0` + every iteration's `diff`, `operation`, `metrics`, `flips`,
   `unflipped_examples`, and `timing_ms` (cold vs cached SoA) into a replay
   JSON. Any user can replay iteration `k` with `scripts/replay_policy_apo.py`
   and verify bit-for-bit identical judgments, tree paths, and metrics.
