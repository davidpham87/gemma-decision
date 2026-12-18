# XGBoost on Top of Schemas → Compiled Parameterized CEL (C99)

**Train a compact gradient-boosted ensemble over interpretable semantic schema scores, transpile every learned tree into 100% valid `ParameterizedCEL`, and serve it as a native C99 `.so` with zero `xgboost` runtime dependency, `0`-diff bit-exact parity, and `63.6M docs/s` throughput.**

> **TL;DR Highlights (Verified on Locked `200`-Doc Tests & `10,000`-Doc Latency Benchmarks)**
> * **Beats Hand-Authored CEL, Direct Linear Heads, and Direct 768d XGBoost on Nuanced Semantics:** On GoEmotions 2,000, `XGB_20T_d2_TrainOOF_Hybrid → C99 CEL` achieves **`0.7925` F1** (`P=0.75 / R=0.84`), outperforming Direct Linear (`0.7619`), Direct 768d XGBoost (`0.6947–0.7358`), and Hand-Authored 2-DOF CEL (`0.7156`). On Jigsaw 2,000, it reaches **`0.8696` F1** (`P=0.95 / R=0.80`) with `0.8660` F1 at High-Recall.
> * **Faster than XGBoost's Own C++ Engine — With Zero `xgboost` Serving Dependency:** At `10,000` docs, the transpiled 20-tree depth-2 C99 `.so` runs in **`0.1573 ms`** (`15.7 ns/doc`, **`63.6M docs/s`**) vs. `0.1647 ms` in native XGBoost C++, and **`6.9×` faster** than Direct 768d 100-tree XGBoost (`1.0853 ms`).
> * **Zero-Retraining Operating-Point Shifts:** Every tree's leaf sum feeds a single runtime parameter `op.t_score`. Swap `op = {"t_score": ...}` at serving time to move seamlessly between **High-Recall**, **Max-F1**, and **High-Precision** with **zero retraining and zero C recompilation**.

---

## 1. Why XGBoost on Top of Schemas (and Why Compile It to CEL?)

When building classifiers on top of cached EmbeddingGemma 2 representations, teams typically face an awkward three-way tradeoff:

1. **Direct XGBoost on Raw `768d` Embeddings** is opaque and axis-misaligned. Embedding dimensions are dense, rotated semantic coordinates—not human concepts. Axis-aligned tree splits (`x_412 < 0.031`) approximate diagonal hyperplanes slowly, requiring **`100–396` deep trees** (`2.7–3.4 s` training, `224–259 KB` opaque binary, `1.09 ms` per `10,000` docs) while still underperforming on nuanced multi-label emotion tasks (`0.6947` F1 on GoEmotions 2,000).
2. **Hand-Authored Parameterized CEL** (`s_obscene >= op.t_main || ...`) is transparent, auditable, and blazing fast (`4.9 ns/doc`), making it ideal when `2–4` domain thresholds suffice. But once a schema grows to **`11–17` hybrid sub-questions** (fitted heads + zero-shot heads + positive counter-signal vetoes like `zs_s_joy` and `zs_s_admiration`), manually guessing which pairwise corroborations and veto rules interact best becomes slow and brittle.
3. **XGBoost on Top of Schema Probabilities → Transpiled CEL (C99)** combines the strengths of both while eliminating the weaknesses of each:
   * **Semantic alignment first:** `CompiledSchema` projects the cached `768d` (or `256d int8`) embedding onto `Q` named semantic axes (`s_disappointment`, `s_annoyance`, `zs_s_joy`, `s_insult`, `zs_s_wiki_policy`, …) in **one OpenBLAS `SGEMM`**. Every feature entering XGBoost is a calibrated probability in `[0, 1]`.
   * **Automatic interaction & veto discovery in `~15 ms`:** Because the features are already semantically aligned, just **`20` shallow depth-2 trees** (`60` splits total, `~3.1 KB` of CEL text) learn non-linear corroborations, residual refinements, and positive-emotion vetoes automatically.
   * **Train-only XGBoost, pure C99 serving:** Once trained, `gemma_decision.xgboost_to_cel()` transpiles the booster into a single human-readable `ParameterizedCEL` string and compiles it to a native C99 `.so`. Production serving imports **neither `xgboost` nor `mediapipe`**—only NumPy + the compiled `.so`—while guaranteeing **`0`-diff bit-exact parity** against both `xgboost.Booster` and `cel-python`.

```mermaid
flowchart LR
    A["Cached Embedding (768d fp32 / 256d int8)"] --> B["CompiledSchema (Single OpenBLAS SGEMM)"]
    B --> C["Schema Probabilities S [N, Q]"]
    C -- "Train Only (4-Fold OOF + ZS)" --> D["XGBoost Booster (20 Trees, Depth 2, ~15 ms)"]
    D -- "xgboost_to_cel()" --> E["Transpiled ParameterizedCEL (op.t_score, ~3.1 KB)"]
    E -- "Lark AST -> Tuple IR -> gcc -O3" --> F["Native C99 .so (Serve Only, 0 XGBoost Dep)"]
    C -- "Serve Time [N, Q] float32" --> F
    G["Runtime Scalar op.t_score (High-Recall / Max-F1 / High-Prec)"] --> F
    F --> H["Bit-Exact Binary Decision (15.7 ns/doc, 63.6M docs/s)"]
```

---

## 2. How the Structure of the CEL Is Actually Created (Step by Step)

<p align="center">
  <img src="../assets/gifs/xgb_cel_structure_and_opt.gif" alt="How XGBoost-to-CEL structure is created and GoEmotions & Jigsaw benchmark scoreboard" width="880" />
</p>

### Hand-Authored CEL vs. XGBoost-Synthesized CEL

Both approaches produce **100% standard `ParameterizedCEL` expressions** that pass through the exact same `cel-python` parser, immutable Tuple IR, and C99 JIT compiler. What differs is **how the expression's structure and constants are authored**:

| Dimension | Hand-Authored CEL | XGBoost-Synthesized CEL (`xgboost_to_cel`) |
| :--- | :--- | :--- |
| **Expression Structure** | Human-written Boolean OR / AND / corroboration / veto clauses | Additive sum of `M` nested depth-2 ternary trees compared to `op.t_score` |
| **Example Form** | `(s_obscene >= op.t_main \|\| ...) ? true : (count >= 2 && !veto)` | `((tree_0) + (tree_1) + ... + (tree_19)) >= op.t_score` |
| **How Split Thresholds Are Found** | Tuned via `optimize_thresholds_cv` (`2–8` DOF Nelder-Mead / coordinate search) | Learned automatically by second-order gradient-boosted Gain splits (`~15 ms`) |
| **Runtime Operating-Point DOF** | Multi-parameter (`op.t_main`, `op.t_pair`, `op.t_veto`, …) | **Single scalar** (`op.t_score`) tuned by exact 1D sweep over Eval cutpoints |
| **Multi-Feature Interactions** | Only interactions explicitly written by the engineer | Discovers cross-feature pairs (e.g., `s_disappointment` × `zs_s_admiration`) automatically |
| **Auditability** | Compact (`200–500` chars), direct policy semantics | Plain-text CEL (`~3.1 KB` for 20 trees), inspectable tree-by-tree with exact leaf traces |
| **10,000-Doc C99 Latency** | `0.0492 ms` (`4.9 ns/doc`) | `0.0400 ms` (1T d3) / **`0.1573 ms`** (20T d2, `15.7 ns/doc`) |
| **Best Fit** | Strict compliance rules, 0-label zero-shot policies, `<= 6` clean signals | `8–20+` hybrid (fitted + zero-shot + veto) signals with subtle non-linear overlap |

---

### The 5-Step Creation Pipeline

```mermaid
flowchart TD
    S1["Step 1: Leak-Free 4-Fold OOF Schema Matrix S_tr_oof [1600, Q]"] --> S2["Step 2: Gradient-Boosted Split Selection (g_i, h_i, Regularized Gain)"]
    S2 --> S3["Step 3: Recursive JSON Tree Dump -> Nested CEL Ternaries (strict <)"]
    S3 --> S4["Step 4: Additive Ensemble Assembly + base_margin Calibration (>= op.t_score)"]
    S4 --> S5["Step 5: cel-python Lark AST -> Immutable Tuple IR -> Native C99 .so"]
```

#### Step 1: Leak-Free 4-Fold Out-of-Fold (OOF) Schema Probabilities (`S_tr_oof`)

Before training XGBoost on fitted atomic sub-question probabilities (`s_insult`, `s_disappointment`, `s_annoyance`, …), we must eliminate **in-sample optimism leakage**.

If you fit a linear head on all `1,600` training embeddings and immediately score those same `1,600` training rows with that head, the training probabilities look artificially sharp (near `0.0` or `1.0`) compared to unseen Eval/Test probabilities. An XGBoost model trained on leaky in-sample scores over-trusts the fitted heads, picks miscalibrated split thresholds, and ignores valuable zero-shot signals.

Instead, `compute_oof_and_full_fit_scores()` builds `S_tr_oof [1600, Q]` cleanly:
1. For each atomic sub-label $k$, run `fit_binary_head_cv(X_tr, y_sub[k], n_folds=4)` to select optimal L2 regularization $\lambda_k$ and fit the full-train head used only on `Eval` (`S_ev`) and `Test` (`S_te`).
2. Partition the `1,600` training rows into `4` stratified folds. For each fold $f \in \{0,1,2,3\}$, fit a fold-specific head on the other `3/4` rows with $\lambda_k$ and score only the held-out `1/4` fold into `S_tr_oof`.
3. Concatenate these leak-free fitted OOF columns (`s_*`) with zero-shot `ContrastQuestion` probabilities (`zs_s_*`, including positive vetoes like `zs_s_joy`, `zs_s_admiration`, `zs_s_gratitude`, `zs_s_wiki_policy`) to form the Hybrid matrix `S_tr_oof` (`[1600, 11]` on Jigsaw, `[1600, 17]` on GoEmotions).

#### Step 2: Gradient-Boosted Split Selection (Exact Second-Order Regularized Gain)

XGBoost builds `M = 20` shallow trees sequentially (`objective="binary:logistic"`, `tree_method="hist"`, `max_depth=2`, `learning_rate=0.12`, `reg_lambda=5.0`, `min_child_weight=8.0`, `subsample=0.8`, `scale_pos_weight=N_neg/N_pos`).

At boosting round $t$, every training sample $i$ already has a cumulative log-odds margin from earlier trees:

$$\hat{y}_i^{(t-1)} = \text{base\_margin} + \sum_{k=0}^{t-1} f_k(\mathbf{s}_i), \qquad \hat{p}_i = \sigma\!\left(\hat{y}_i^{(t-1)}\right) = \frac{1}{1 + e^{-\hat{y}_i^{(t-1)}}}$$

From logistic loss, XGBoost computes each sample's **first-order residual (gradient)** $g_i$ and **second-order curvature (Hessian)** $h_i$ (scaled by class weight $w_i = N_{\text{neg}}/N_{\text{pos}} = 3.0$ for positives on our 25/75 split, and $w_i = 1.0$ for negatives):

$$g_i = w_i (\hat{p}_i - y_i), \qquad h_i = w_i \hat{p}_i (1 - \hat{p}_i)$$

Notice the intuition:
* If sample $i$ is a positive ($y_i = 1$) currently scored low ($\hat{p}_i = 0.2$), its gradient is strongly negative ($g_i < 0$), pulling the new leaf weight **positive** to boost its score.
* If sample $i$ is a negative ($y_i = 0$) currently misclassified high ($\hat{p}_i = 0.75$), its gradient is strongly positive ($g_i > 0$), pulling the new leaf weight **negative** (a learned veto!).

For any candidate node $I$ with sums $G = \sum_{i \in I} g_i$ and $H = \sum_{i \in I} h_i$ (referred to as `cover` in XGBoost's tree dump), the closed-form L2-regularized optimal leaf weight is:

$$w^* = -\frac{G}{H + \lambda}, \qquad \text{stored leaf value} = \eta \cdot w^*$$

where $\lambda = 5.0$ (`reg_lambda`) shrinks noisy leaves toward zero and $\eta = 0.12$ (`learning_rate`) keeps every tree's contribution smooth. To choose the best `(feature, threshold)` split partitioning $I$ into $I_L = \{i : s_{i,f} < \tau\}$ and $I_R = \{i : s_{i,f} \ge \tau\}$, XGBoost maximizes the exact **regularized Gain**:

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

subject to `min_child_weight = 8.0` ($H_L \ge 8$ and $H_R \ge 8$). Because `max_depth = 2`, every tree has at most **3 internal splits** and **4 leaves**—preventing memorization while allowing clean two-feature interactions (`Feature A × Feature B`).

#### Step 3: Recursive JSON Tree Dump → Nested CEL Ternaries (Preserving Strict `<`)

After training, `gemma_decision.xgboost_to_cel()` dumps each tree via `booster.get_dump(dump_format="json")` (note: duck-typed, so `gemma_decision` itself never even needs `import xgboost`!).

For example, GoEmotions **`Tree 0`** dumps as this compact JSON object:

```json
{
  "nodeid": 0, "depth": 0, "split": "s_disappointment", "split_condition": 0.364762425,
  "yes": 1, "no": 2, "missing": 2,
  "children": [
    {
      "nodeid": 1, "depth": 1, "split": "s_disapproval", "split_condition": 0.540477216,
      "yes": 3, "no": 4,
      "children": [
        { "nodeid": 3, "leaf": -0.192592591 },
        { "nodeid": 4, "leaf":  0.0754285759 }
      ]
    },
    {
      "nodeid": 2, "depth": 1, "split": "zs_s_disgust", "split_condition": 0.26069358,
      "yes": 5, "no": 6,
      "children": [
        { "nodeid": 5, "leaf": 0.0351219513 },
        { "nodeid": 6, "leaf": 0.158476189 }
      ]
    }
  ]
}
```

A 9-line recursive walker (`_xgb_node_to_cel` in `gemma_decision/cel.py`) lowers every node into a nested CEL ternary:

```python
def _xgb_node_to_cel(node: dict[str, Any], feat_map: dict[str, str]) -> str:
    if "leaf" in node:
        return f"({float(node['leaf']):.8f})"
    fname = feat_map.get(str(node["split"]), str(node["split"]))
    thresh = float(node["split_condition"])
    ch_by_id = {c["nodeid"]: c for c in node["children"]}
    yes_expr = _xgb_node_to_cel(ch_by_id[node["yes"]], feat_map)
    no_expr = _xgb_node_to_cel(ch_by_id[node["no"]], feat_map)
    # Preserves XGBoost's exact strict `<` branch semantics (`yes` when feat < thresh)
    return f"(({fname} < {thresh:.8f}) ? {yes_expr} : {no_expr})"
```

**Why strict `<` matters:** XGBoost's C++ tree evaluator routes a sample to `yes` iff `feat < split_condition`, and to `no` iff `feat >= split_condition`. Preserving `<` verbatim (and formatting thresholds/leaves to `8` decimal places matching `float32` precision) guarantees `0`-diff agreement on boundary samples. Because `CompiledSchema` always emits dense finite probabilities in `[0, 1]`, the `missing` branch never fires.

#### Step 4: Additive Ensemble Assembly & `base_margin` Calibration

XGBoost binary logistic inference computes:

$$\text{raw\_margin}(\mathbf{s}) = \text{base\_margin} + \sum_{m=0}^{M-1} \text{tree}_m(\mathbf{s}), \qquad \text{base\_margin} = \ln\!\left(\frac{p_0}{1 - p_0}\right)$$

where $p_0$ is stored as `learner.learner_model_param.base_score` in `booster.save_config()`. Rather than baking `base_margin` into every evaluation, `xgboost_to_cel()` joins the `M` tree expressions additively and appends a single runtime operating-point comparison:

```cel
((tree_0) + (tree_1) + ... + (tree_19)) >= op.t_score
```

and returns `(cel_expr, base_margin)`. When `base_score = 0.5` (the default on balanced/weighted training), `base_margin = 0.0`. For any arbitrary `base_score`, calibrating Eval margins via `m_ev = booster.predict(d_ev, output_margin=True) - base_margin` ensures that evaluating `cel_expr` with `op={"t_score": t}` matches `(m >= t)` with **zero mismatches** across every sample.

#### Step 5: `cel-python` Lark AST → Immutable Tuple IR (`_lower_ast`) → Native C99 JIT `.so` (`_emit_c_from_ir`)

Passing `cel_expr` to `ParameterizedCEL(cel_expr)` compiles the expression through `gemma_decision`'s three-stage compiler:

1. **Parse & Validate (`cel-python`):** `celpy.Environment().compile(cel_expr)` verifies 100% CEL grammar compliance and builds a Lark AST.
2. **Lower Once to Immutable Tuple IR (`_lower_ast`):** Auto-discovers feature indices (`feat_idx`, e.g., `s_disappointment -> 0`, `s_disapproval -> 1`, …) and parameter indices (`op_idx`, here `t_score -> 0`), lowering the entire tree sum into nested tuples:
   * `("bin", ">=", ("bin", "+", ...), ("op", 0))`
   * Each tree node becomes `("cond", ("bin", "<", ("feat", k), ("float", thresh)), yes_ir, no_ir)`
3. **Emit C99 & Atomic SHA-256 JIT (`.so`):** `_emit_c_from_ir()` emits three zero-allocation C99 kernels (`cel_eval_cols`, `cel_eval_rowmajor`, and `cel_eval_confusion_rowmajor`), compiled once with `gcc -O3 -march=native -shared -fPIC` into `~/.cache/gemma_decision/cel_so/cel_<sha256>.so` (~110 ms cold, ~0.5 ms warm reload).

Because all 20 depth-2 trees are pure straight-line ternary expressions over `const float* __restrict__ row`, `gcc -O3 -march=native` compiles them into tight, branch-minimized SIMD/conditional-move instructions over L1-resident rows—eliminating XGBoost's tree-node pointer chasing and `DMatrix` overhead completely.

---

## 3. Real Multi-Tree Examples (`Tree 0`, `Tree 1`, `Tree 2`, `Tree 3`, `Tree 19`)

Every diagram, CEL expression, feature gain, and C99 snippet below is extracted verbatim from the trained `XGB_20T_d2_TrainOOF_Hybrid → CEL` models saved in [`results/xgb_multitree_examples.json`](../results/xgb_multitree_examples.json).

### 3.1 Visual Decision Trees on GoEmotions 2,000 (`0.7925` Locked-Test F1)

Watch how gradient boosting naturally specializes each tree across boosting rounds:

#### `Tree 0` — Primary Split (Core Negative Sentiment + Disgust Corroboration)
Captures the strongest single axis (`s_disappointment`, `gain = 562.27`, `cover = 481.0`). Low disappointment + low disapproval strongly pushes negative (`-0.1926`), while high disappointment corroborated by zero-shot disgust (`zs_s_disgust >= 0.2607`) awards the largest positive leaf (`+0.1585`).

```mermaid
flowchart TD
    T0_0["T0 Root: s_disappointment < 0.3648 | gain 562.27, cover 481.0"]
    T0_1["s_disapproval < 0.5405 | gain 68.89, cover 262.0"]
    T0_2["zs_s_disgust < 0.2607 | gain 81.68, cover 219.0"]
    T0_3["Leaf: -0.1926 (Strong Benign)"]
    T0_4["Leaf: +0.0754 (Disapproval Override)"]
    T0_5["Leaf: +0.0351 (Mild Disappointment)"]
    T0_6["Leaf: +0.1585 (Disappointment + Disgust)"]

    T0_0 -- "Yes (< 0.3648)" --> T0_1
    T0_0 -- "No (>= 0.3648)" --> T0_2
    T0_1 -- "Yes (< 0.5405)" --> T0_3
    T0_1 -- "No (>= 0.5405)" --> T0_4
    T0_2 -- "Yes (< 0.2607)" --> T0_5
    T0_2 -- "No (>= 0.2607)" --> T0_6
```

#### `Tree 1` — Residual Refinement (Annoyance + Zero-Shot Cross-Check)
After `Tree 0` absorbs the main disappointment signal, the largest remaining residuals lie on `s_annoyance` (`gain = 441.22`, `cover = 472.8`). Crucially, look at the right subtree: if `s_annoyance >= 0.4848` **but** `zs_s_disappointment < 0.0420`, the tree outputs **`-0.0376`**—automatically suppressing false-positive annoyance spikes that lack zero-shot corroboration!

```mermaid
flowchart TD
    T1_0["T1 Root: s_annoyance < 0.4848 | gain 441.22, cover 472.8"]
    T1_1["s_disapproval < 0.4707 | gain 57.70, cover 222.8"]
    T1_2["zs_s_disappointment < 0.0420 | gain 72.35, cover 250.0"]
    T1_3["Leaf: -0.1680 (Calm / Non-Annoyed)"]
    T1_4["Leaf: +0.0548 (Quiet Disapproval)"]
    T1_5["Leaf: -0.0376 (Uncorroborated Annoyance Veto)"]
    T1_6["Leaf: +0.1157 (Annoyance + ZS Disappointment)"]

    T1_0 -- "Yes (< 0.4848)" --> T1_1
    T1_0 -- "No (>= 0.4848)" --> T1_2
    T1_1 -- "Yes (< 0.4707)" --> T1_3
    T1_1 -- "No (>= 0.4707)" --> T1_4
    T1_2 -- "Yes (< 0.0420)" --> T1_5
    T1_2 -- "No (>= 0.0420)" --> T1_6
```

#### `Tree 2` — Cross-Feature Interaction + Learned Positive Veto (`zs_s_admiration`)
Now look at the right child of `Tree 2`: when `s_disappointment >= 0.3952`, XGBoost splits on a **positive emotion counter-signal**, `zs_s_admiration < 0.0144` (`gain = 47.00`). If admiration is absent, it adds **`+0.1324`**; if admiration is present (`>= 0.0144`), it slashes the score by `5.5×` down to `+0.0242`! By `Tree 3`, positive counter-signal `zs_s_joy` takes over the root split itself (`gain = 296.89`), applying a sharp **`-0.1537`** veto on joyful comments!

```mermaid
flowchart TD
    T2_0["T2 Root: s_disappointment < 0.3952 | gain 376.58, cover 457.6"]
    T2_1["s_annoyance < 0.4948 | gain 66.05, cover 246.3"]
    T2_2["zs_s_admiration < 0.0144 | gain 47.00, cover 211.3"]
    T2_3["Leaf: -0.1516 (Low Disapp + Low Annoy)"]
    T2_4["Leaf: +0.0321 (Annoyance Fallback)"]
    T2_5["Leaf: +0.1324 (No Admiration -> Strong Neg)"]
    T2_6["Leaf: +0.0242 (Admiration Brake / Dampened)"]

    T2_0 -- "Yes (< 0.3952)" --> T2_1
    T2_0 -- "No (>= 0.3952)" --> T2_2
    T2_1 -- "Yes (< 0.4948)" --> T2_3
    T2_1 -- "No (>= 0.4948)" --> T2_4
    T2_2 -- "Yes (< 0.0144)" --> T2_5
    T2_2 -- "No (>= 0.0144)" --> T2_6
```

---

### 3.2 Exact Transpiled CEL Strings (`Tree 0`, `Tree 1`, `Tree 2`, `Tree 3`, `Tree 19`)

#### GoEmotions 2,000 (`17` Hybrid Features, `3,228` Chars Full 20-Tree CEL, `base_margin = 0.0`)

```cel
// Tree 0 (159 chars) — Primary negative axis + disgust corroboration
((s_disappointment < 0.36476243) ? ((s_disapproval < 0.54047722) ? (-0.19259259) : (0.07542858)) : ((zs_s_disgust < 0.26069358) ? (0.03512195) : (0.15847619)))

// Tree 1 (162 chars) — Residual refinement on annoyance + ZS disappointment check
((s_annoyance < 0.48481217) ? ((s_disapproval < 0.47068888) ? (-0.16800861) : (0.05481736)) : ((zs_s_disappointment < 0.04203964) ? (-0.03762085) : (0.11573988)))

// Tree 2 (160 chars) — Interaction with positive-emotion veto (zs_s_admiration)
((s_disappointment < 0.39516714) ? ((s_annoyance < 0.49484917) ? (-0.15161365) : (0.03212562)) : ((zs_s_admiration < 0.01437354) ? (0.13237476) : (0.02421504)))

// Tree 3 (157 chars) — Root-level positive veto (zs_s_joy) vs. sadness/disappointment
((zs_s_joy < 0.24278341) ? ((zs_s_sadness < 0.33654195) ? (0.01672883) : (0.13152640)) : ((zs_s_disappointment < 0.10237583) ? (-0.15366930) : (0.00390437)))

// ... Trees 4..18 refine remaining residuals (joy, admiration, gratitude, sadness, fear) ...

// Tree 19 (157 chars) — Tail residual calibration (root gain drops from 562.3 -> 30.8)
((s_annoyance < 0.50293952) ? ((zs_s_disappointment < 0.72764623) ? (-0.03588655) : (0.07736038)) : ((s_sadness < 0.39625648) ? (0.03598463) : (0.10141804)))
```

**Assembled Full 20-Tree CEL Structure (`3,228` characters total):**

```cel
(
  /* Tree  0 */ ((s_disappointment < 0.36476243) ? ... : ...) +
  /* Tree  1 */ ((s_annoyance < 0.48481217) ? ... : ...) +
  /* Tree  2 */ ((s_disappointment < 0.39516714) ? ... : ...) +
  /* Tree  3 */ ((zs_s_joy < 0.24278341) ? ... : ...) +
  ...
  /* Tree 19 */ ((s_annoyance < 0.50293952) ? ... : ...)
) >= op.t_score
```

#### Jigsaw 2,000 Companion Examples (`11` Hybrid Features, `3,085` Chars Full 20-Tree CEL, `base_margin = 0.0`)

On Jigsaw toxicity moderation, `s_insult`, `s_obscene`, and `zs_s_insult` anchor the early trees while later trees fold in `s_severe_toxic`, `s_identity_hate`, `zs_s_threat`, and the benign Wikipedia policy counter-signal `zs_s_wiki_policy` (which fires in `Tree 13`, shifting leaf weight from `-0.0461` down to `-0.1289` when `zs_s_wiki_policy >= 0.3570`):

```cel
// Jigsaw Tree 0 (146 chars, root gain = 1457.93) — Fitted insult + ZS insult cross-check
((s_insult < 0.23484084) ? ((zs_s_insult < 0.11483097) ? (-0.22329967) : (-0.01600000)) : ((s_insult < 0.36923507) ? (0.10181818) : (0.21872728)))

// Jigsaw Tree 1 (144 chars, root gain = 1146.77) — Insult + Obscene corroboration
((s_insult < 0.23484084) ? ((s_obscene < 0.10697072) ? (-0.20731279) : (-0.06574878)) : ((s_insult < 0.36923507) ? (0.07799512) : (0.19386598)))

// Jigsaw Tree 2 (144 chars, root gain = 893.73) — Sharper insult confidence threshold (0.5203)
((s_insult < 0.24929829) ? ((s_obscene < 0.10697072) ? (-0.18921404) : (-0.05699116)) : ((s_insult < 0.52032560) ? (0.08932593) : (0.18309767)))

// Jigsaw Tree 3 (151 chars, root gain = 581.14) — Obscene root + Severe-Toxic escalation
((s_obscene < 0.18155910) ? ((zs_s_insult < 0.11483097) ? (-0.17089979) : (-0.02121726)) : ((s_severe_toxic < 0.18855929) ? (0.04516345) : (0.16703425)))

// Jigsaw Tree 19 (161 chars, root gain = 44.36) — Rare severe_toxic + threat / identity_hate tail
((s_severe_toxic < 0.05403526) ? ((zs_s_threat < 0.06780994) ? (-0.11600860) : (-0.01589105)) : ((s_identity_hate < 0.48548356) ? (0.00950361) : (0.10810430)))
```

---

### 3.3 Learned Feature Importances Across All 20 Trees (`60` Splits Total)

Because the inputs are named schema heads, feature importance doubles as a human-readable audit of *why* the classifier works:

| Rank | GoEmotions 2,000 Feature (`Type`) | Splits | Total Gain % | Jigsaw 2,000 Feature (`Type`) | Splits | Total Gain % |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **1** | `s_disappointment` *(Fitted OOF)* | 7 | **34.90%** | `s_insult` *(Fitted OOF)* | 20 | **64.42%** |
| **2** | `s_annoyance` *(Fitted OOF)* | 5 | **16.96%** | `s_obscene` *(Fitted OOF)* | 13 | **21.09%** |
| **3** | `zs_s_joy` *(Zero-Shot Positive Veto)* | 6 | **14.56%** | `zs_s_insult` *(Zero-Shot)* | 8 | **6.55%** |
| **4** | `zs_s_disappointment` *(Zero-Shot)* | 9 | **9.78%** | `s_severe_toxic` *(Fitted OOF)* | 6 | **2.80%** |
| **5** | `s_disapproval` *(Fitted OOF)* | 9 | **8.09%** | `zs_s_identity_hate` *(Zero-Shot)* | 1 | **2.18%** |
| **6** | `zs_s_admiration` *(Zero-Shot Positive Veto)* | 6 | **4.92%** | `s_identity_hate` *(Fitted OOF)* | 6 | **1.46%** |
| **7** | `zs_s_sadness` *(Zero-Shot)* | 3 | **2.82%** | `zs_s_threat` *(Zero-Shot)* | 2 | **0.82%** |
| **8** | `s_sadness` *(Fitted OOF)* | 5 | **1.96%** | `s_threat` *(Fitted OOF)* | 1 | **0.34%** |

> **Key insight:** On GoEmotions, **positive-emotion zero-shot vetoes alone (`zs_s_joy` + `zs_s_admiration` + `zs_s_gratitude`) account for ~20% of total split gain** across the 20 trees—explaining why Hybrid OOF+ZS XGBoost (`0.7925` F1) decisively beats Fitted-Only XGBoost (`0.6942` F1) and Direct 768d XGBoost (`0.6947` F1).

---

### 3.4 Real Generated C99 Source (`ParameterizedCEL.compile_c()`)

Below is the **exact verbatim C99 code** generated by `ParameterizedCEL.compile_c()` for the GoEmotions 3-tree subset (`Tree 0 + Tree 1 + Tree 2 >= op.t_score`), where `feature_names_order = ['s_disappointment', 's_disapproval', 'zs_s_disgust', 's_annoyance', 'zs_s_disappointment', 'zs_s_admiration']` maps to `row[0]..row[5]` and `op.t_score` maps to `op_0 = op_vals[0]`:

```c
#include <stddef.h>
#include <stdint.h>

void cel_eval_cols(
    const float* const* cols,
    int n,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ out) {
  const double op_0 = op_vals[0];
  const float* __restrict__ c_0 = cols[0];  // s_disappointment
  const float* __restrict__ c_1 = cols[1];  // s_disapproval
  const float* __restrict__ c_2 = cols[2];  // zs_s_disgust
  const float* __restrict__ c_3 = cols[3];  // s_annoyance
  const float* __restrict__ c_4 = cols[4];  // zs_s_disappointment
  const float* __restrict__ c_5 = cols[5];  // zs_s_admiration

  for (int i = 0; i < n; ++i) {
    out[i] = (((((((((double)c_0[i]) < (0.36476243))) ? ((((((double)c_1[i]) < (0.54047722))) ? ((-0.19259259)) : ((0.07542858)))) : ((((((double)c_2[i]) < (0.26069358))) ? ((0.03512195)) : ((0.15847619))))) + (((((double)c_3[i]) < (0.48481217))) ? ((((((double)c_1[i]) < (0.47068888))) ? ((-0.16800861)) : ((0.05481736)))) : ((((((double)c_4[i]) < (0.04203964))) ? ((-0.03762085)) : ((0.11573988)))))) + (((((double)c_0[i]) < (0.39516714))) ? ((((((double)c_3[i]) < (0.49484917))) ? ((-0.15161365)) : ((0.03212562)))) : ((((((double)c_5[i]) < (0.01437354))) ? ((0.13237476)) : ((0.02421504)))))) >= op_0)) ? 1 : 0;
  }
}

void cel_eval_rowmajor(
    const float* __restrict__ mat,
    int n,
    int stride,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ out) {
  const double op_0 = op_vals[0];

  for (int i = 0; i < n; ++i) {
    const float* __restrict__ row = mat + (size_t)i * (size_t)stride;
    out[i] = (((((((((double)row[0]) < (0.36476243))) ? ((((((double)row[1]) < (0.54047722))) ? ((-0.19259259)) : ((0.07542858)))) : ((((((double)row[2]) < (0.26069358))) ? ((0.03512195)) : ((0.15847619))))) + (((((double)row[3]) < (0.48481217))) ? ((((((double)row[1]) < (0.47068888))) ? ((-0.16800861)) : ((0.05481736)))) : ((((((double)row[4]) < (0.04203964))) ? ((-0.03762085)) : ((0.11573988)))))) + (((((double)row[0]) < (0.39516714))) ? ((((((double)row[3]) < (0.49484917))) ? ((-0.15161365)) : ((0.03212562)))) : ((((((double)row[5]) < (0.01437354))) ? ((0.13237476)) : ((0.02421504)))))) >= op_0)) ? 1 : 0;
  }
}

void cel_eval_confusion_rowmajor(
    const float* __restrict__ mat,
    int n,
    int stride,
    const int64_t* __restrict__ y_true,
    const double* __restrict__ op_vals,
    int64_t* __restrict__ counts4) {
  const double op_0 = op_vals[0];
  int64_t tp = 0, fp = 0, fn = 0, tn = 0;
  for (int i = 0; i < n; ++i) { ... }
```

Every feature lookup casts cleanly to `(double)` matching `cel-python` float64 semantics, every comparison preserves strict `<`, and changing the operating point merely passes a different `double op_vals[1]` pointer into `cel_eval_rowmajor`—no recompilation ever needed!

---

## 4. Live Walkthrough: Operating-Point Optimization (`op.t_score`) on Real Comments

<p align="center">
  <img src="../assets/gifs/xgb_trees_to_cel_flow.gif" alt="Real comment schema probabilities flowing through Trees 0..19 with running additive margin bar and sliding op.t_score threshold" width="880" />
</p>

Because the transpiled CEL reduces the entire 20-tree ensemble to a single additive score compared against **`op.t_score`**, tuning operating points on the held-out `Eval (200)` split is an exact, deterministic 1D sweep over all unique empirical midpoints:

* **GoEmotions 2,000 `op.t_score` Operating Points:**
  * **High-Recall (`Eval R >= 0.90`):** `op.t_score = 0.105404` → Locked Test `F1 = 0.6818` (`P = 0.55 / R = 0.90`)
  * **Balanced (`Max-F1`):** `op.t_score = 0.600754` → Locked Test **`F1 = 0.7925`** (`P = 0.75 / R = 0.84`, `89.0%` Acc)
  * **High-Precision (`Eval P >= 0.95`):** `op.t_score = 1.717190` → Locked Test `F1 = 0.1818` (**`P = 1.00`** `/ R = 0.10`, `0` FPs)

### 4.1 Step-by-Step Margin Accumulation (`Tree 0 → Tree 19`) on 3 Real Locked-Test Comments

Let's trace three real GoEmotions locked-test comments through every single tree:

1. **True Positive (`idx=100`, `y=1`, `anger + disappointment`):**
   `"This is some of the worst passing I've ever seen."`
   * Key schema scores: `s_disappointment=0.6240`, `s_annoyance=0.5269`, `s_disapproval=0.7187`, `zs_s_disgust=0.9440`, `zs_s_disapproval=0.9873`, `zs_s_joy=0.0005`, `zs_s_admiration=0.0012`.
2. **Vetoed True Negative (`idx=6`, `y=0`, playful urgency):**
   `"Just a minute... I’m late for GOLF!!"`
   * Key schema scores: `s_disappointment=0.4162` & `s_annoyance=0.4831` (borderline false-alarm trap!), **countered by** `zs_s_joy=0.7585`, `zs_s_gratitude=0.2043`, `zs_s_admiration=0.1253`.
3. **Borderline Operating-Point-Flipping True Negative (`idx=150`, `y=0`):**
   `"Maybe they are jealous that you found happiness."`
   * Key schema scores: mixed `"jealous"` (`s_disappointment=0.5099`, `s_sadness=0.5184`, `s_annoyance=0.4969`) alongside `"happiness"` (`zs_s_joy=0.2025`, `zs_s_gratitude=0.1127`).

| Tree | TP `idx=100` Leaf | TP Cum Sum | Vetoed TN `idx=6` Leaf | Vetoed TN Cum Sum | Key Active Split on Vetoed TN `idx=6` | Flip TN `idx=150` Leaf | Flip TN Cum Sum |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`T00`** | `+0.1585` | `+0.1585` | `+0.0351` | `+0.0351` | `s_disapp>=0.365` → `zs_disgust<0.261` | `+0.0351` | `+0.0351` |
| **`T01`** | `+0.1157` | `+0.2742` | **`-0.1680`** | `-0.1329` | `s_annoy<0.485` → `s_disappr<0.471` *(Benign)* | `+0.1157` | `+0.1509` |
| **`T02`** | `+0.1324` | `+0.4066` | `+0.0242` | `-0.1087` | `s_disapp>=0.395` → `zs_adm>=0.014` *(Brake!)* | `+0.1324` | `+0.2832` |
| **`T03`** | `+0.1315` | `+0.5381` | `+0.0039` | `-0.1048` | `zs_joy=0.758>=0.243` *(Joy dampens)* | `+0.0167` | `+0.3000` |
| **`T04`** | `+0.1166` | `+0.6547` | `+0.0152` | `-0.0896` | `s_disapp>=0.391` → `zs_joy>=0.028` *(Brake!)* | `+0.0152` | `+0.3151` |
| **`T05`** | `+0.0906` | `+0.7453` | **`-0.1413`** | `-0.2309` | `zs_joy=0.758>=0.301` → `s_anger<0.211` *(Joy Veto!)* | `+0.0906` | `+0.4057` |
| **`T06`** | `+0.1070` | `+0.8523` | `+0.0273` | `-0.2036` | `s_disapp>=0.401` → `zs_sad<0.334` | `+0.0273` | `+0.4330` |
| **`T07`** | `+0.0953` | `+0.9476` | `+0.0072` | `-0.1964` | `s_annoy>=0.481` → `zs_sad<0.334` | `+0.0072` | `+0.4403` |
| **`T08`** | `+0.0946` | `+1.0422` | `+0.0225` | `-0.1739` | `zs_disapp>=0.034` → `zs_disapp<0.373` | `+0.0225` | `+0.4628` |
| **`T09`** | `+0.0837` | `+1.1259` | `-0.0017` | `-0.1755` | `s_disapp>=0.356` → `s_disgust<0.215` | `-0.0017` | `+0.4611` |
| **`T10`** | `+0.0923` | `+1.2182` | `+0.0081` | `-0.1675` | `s_disapp>=0.353` → `zs_disapp<0.497` | `+0.0081` | `+0.4692` |
| **`T11`** | `+0.0758` | `+1.2940` | `-0.0027` | `-0.1702` | `s_annoy>=0.481` → `zs_joy>=0.023` *(Joy Veto)* | `-0.0027` | `+0.4665` |
| **`T12`** | `+0.1149` | `+1.4089` | `+0.0162` | `-0.1539` | `zs_adm<0.159` → `zs_adm>=0.002` | `+0.0162` | `+0.4827` |
| **`T13`** | `+0.0659` | `+1.4747` | **`-0.1126`** | `-0.2666` | `zs_joy=0.758>=0.519` → `s_disgust<0.155` *(Joy Veto!)* | `+0.0659` | `+0.5485` |
| **`T14`** | `+0.0940` | `+1.5687` | **`-0.0139`** | `-0.2805` | `zs_adm>=0.035` → `zs_grat<0.384` *(Adm Veto)* | `+0.0276` | `+0.5761` |
| **`T15`** | `+0.0988` | `+1.6674` | `+0.0119` | `-0.2686` | `zs_disapp>=0.050` → `zs_adm>=0.002` | `+0.0119` | `+0.5880` |
| **`T16`** | `+0.0896` | `+1.7570` | `+0.0215` | `-0.2471` | `zs_disapp>=0.050` → `zs_adm>=0.002` | `+0.0215` | `+0.6095` |
| **`T17`** | `+0.0717` | `+1.8287` | `+0.0013` | `-0.2458` | `zs_disappr>=0.009` → `zs_joy>=0.011` | `+0.0013` | `+0.6108` |
| **`T18`** | `+0.0852` | `+1.9139` | `+0.0048` | `-0.2410` | `s_disapp>=0.340` → `s_fear<0.312` | `+0.0048` | `+0.6156` |
| **`T19`** | `+0.0360` | **`+1.9499`** | **`-0.0359`** | **`-0.2768`** | `s_annoy<0.503` → `zs_disapp<0.728` | **`-0.0359`** | **`+0.5798`** |

Look closely at what happened on `T19` for the borderline comment `idx=150` (`"Maybe they are jealous that you found happiness."`): up through `T18`, its sum sat at `+0.6156`—barely above `Max-F1` (`0.6008`). Then **`T19`'s tail calibration (`-0.0359`)** nudged it cleanly to **`+0.5798`**, flipping it to a **correct `FALSE`** under `Max-F1` while keeping it **`TRUE`** under `High-Recall` triage!

### 4.2 Zero-Retraining Operating-Point Decisions Across Both Datasets

Sliding the single scalar `op.t_score` at inference time cleanly separates clear positives, borderline triage cases, and vetoed negatives—with **zero model retraining** and **zero C recompilation**:

| Dataset & Locked-Test Comment | True Label | Final 20-Tree Sum | High-Recall Decision | Max-F1 Decision | High-Precision Decision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GoEmotions** `idx=100`: *"This is some of the worst passing I've ever seen."* | `1` (Pos) | **`+1.9499`** | **`TRUE`** *(>= `0.1054`)* | **`TRUE`** *(>= `0.6008`)* | **`TRUE`** *(>= `1.7172`)* |
| **GoEmotions** `idx=150`: *"Maybe they are jealous that you found happiness."* | `0` (Borderline) | **`+0.5798`** | **`TRUE`** *(Triage flag)* | **`FALSE`** *(Filtered!)* | **`FALSE`** |
| **GoEmotions** `idx=6`: *"Just a minute... I’m late for GOLF!!"* | `0` (Vetoed TN) | **`-0.2768`** | **`FALSE`** *(Joy vetoed)* | **`FALSE`** | **`FALSE`** |
| **Jigsaw** `idx=96`: *"Last warning, Mark! Anymore defiant arguments..."* | `1` (Pos) | **`+1.9813`** | **`TRUE`** *(>= `0.8146`)* | **`TRUE`** *(>= `1.2976`)* | **`FALSE`** *(< `2.1238`)* |
| **Jigsaw** `idx=1`: *"I wasnt really attacking him/her... Lisa Williams..."* | `0` (Borderline) | **`+1.2057`** | **`TRUE`** *(Triage flag)* | **`FALSE`** *(Filtered!)* | **`FALSE`** |
| **Jigsaw** `idx=195`: *"Is Jeff Garcia gay or not?"* *(Identity-term trap)* | `0` (Vetoed TN) | **`+0.5400`** | **`FALSE`** *(Benign vetoed)* | **`FALSE`** | **`FALSE`** |

> On Jigsaw `idx=195` (`"Is Jeff Garcia gay or not?"`), `s_identity_hate=0.4644` and `s_insult=0.2920` push early trees up to `+0.2691`, but `T03` (`-0.1709`), `T05` (`-0.0475`), `T08` (`-0.0414`), `T09` (`-0.1360`), and `T13` (`-0.0461`) detect low `zs_s_insult=0.0403` and low `s_obscene=0.1698`, anchoring the sum at `+0.5400`—safely `FALSE` across every operating point!

---

## 5. Full Benchmark Comparison Tables

All results follow the strict **`1,600` train / `200` eval / `200` locked test** protocol (`25%` positive / `75%` negative), with operating points tuned strictly on `Eval (200)` and verified for **`0`-diff parity** against both `xgboost.Booster` C++ and `cel-python` (source JSONs: [`results/benchmark_xgboost_vs_cel.json`](../results/benchmark_xgboost_vs_cel.json) and [`results/benchmark_xgboost_direct_embeddings.json`](../results/benchmark_xgboost_direct_embeddings.json)).

### 5.1 GoEmotions 2,000 — Locked Test (`200` Docs)

| Model Architecture | Trees (Depth) | Train Time | CEL Chars | Balanced (`Max-F1`)<br>Test F1 (P / R) | High-Precision (`Eval P>=0.95`)<br>Test F1 (P / R) | High-Recall (`Eval R>=0.90`)<br>Test F1 (P / R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XGB_20T_d2_TrainOOF_Hybrid → C99 CEL`** ⭐ | `20` (`d=2`) | **14.8 ms** | `3,228` | **`0.7925` (`0.75 / 0.84`)** ⭐ | `0.1818` (**`1.00`** `/ 0.10`) | `0.6818` (`0.55 / 0.90`) |
| `XGB_20T_d2_Train_on_ZS_SubQ → C99 CEL` *(0 fit heads)* | `20` (`d=2`) | 10.9 ms | `3,092` | `0.7551` (`0.77 / 0.74`) | `0.1818` (`1.00 / 0.10`) | `0.6093` (`0.46 / 0.92`) |
| `XGB_20T_d2_TrainOOF_Fit → C99 CEL` *(no vetoes)* | `20` (`d=2`) | 9.8 ms | `3,161` | `0.6942` (`0.59 / 0.84`) | `0.2143` (`1.00 / 0.12`) | `0.6825` (`0.57 / 0.86`) |
| `XGB_1Tree_d3_TrainOOF_Fit → C99 CEL` | `1` (`d=3`) | 3.8 ms | `361` | `0.6891` (`0.59 / 0.82`) | **`0.6800` (`0.68 / 0.68`)** | `0.6286` (`0.49 / 0.88`) |
| `HandAuthored_CEL_2DOF_on_Fit` | — | — | ~260 | `0.7156` (`0.66 / 0.78`) | `0.3051` (`1.00 / 0.18`) | `0.7031` (`0.58 / 0.90`) |
| `XGB_Direct_100T_d4_RawEmb_768d` *(no schema)* | `100` (`d=4`) | 2,680.4 ms | N/A | `0.6947` (`0.73 / 0.66`) | `0.3000` (`0.90 / 0.18`) | `0.6615` (`0.54 / 0.86`) |
| `XGB_Direct_gbtree_d6_768d` *(best raw emb XGB)* | `161` (`d=6`) | 7,881.1 ms | N/A | `0.7358` (`0.70 / 0.78`) | `0.4545` (`0.94 / 0.30`) | `0.6822` (`0.56 / 0.88`) |
| *Ref Ceiling: Direct Linear Head (`768d`)* | *1 linear* | *~50 ms* | *N/A* | *`0.7619` (`0.73 / 0.80`)* | *`0.5556` (`0.91 / 0.40`)* | *`0.7419` (`0.62 / 0.92`)* |

> **Standout result:** `XGB_20T_d2_TrainOOF_Hybrid → C99 CEL` beats even the **direct `is_negative` 768d linear ceiling** by **`+3.06` F1** (`0.7925` vs. `0.7619`) and beats Direct 100-tree 768d XGBoost by **`+9.78` F1** (`0.7925` vs. `0.6947`) while training **`181×` faster** (`14.8 ms` vs. `2,680 ms`)!

### 5.2 Jigsaw 2,000 — Locked Test (`200` Docs)

| Model Architecture | Trees (Depth) | Train Time | CEL Chars | Balanced (`Max-F1`)<br>Test F1 (P / R) | High-Precision (`Eval P>=0.95`)<br>Test F1 (P / R) | High-Recall (`Eval R>=0.90`)<br>Test F1 (P / R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XGB_20T_d2_TrainOOF_Hybrid → C99 CEL`** ⭐ | `20` (`d=2`) | **15.1 ms** | `3,085` | **`0.8696` (`0.95 / 0.80`)** ⭐ | `0.8000` (**`0.97`** `/ 0.68`) | **`0.8660` (`0.89 / 0.84`)** |
| `XGB_20T_d2_TrainOOF_Fit → C99 CEL` | `20` (`d=2`) | 8.6 ms | `3,050` | **`0.8696` (`0.95 / 0.80`)** ⭐ | `0.8140` (`0.97 / 0.70`) | `0.8485` (`0.86 / 0.84`) |
| `XGB_20T_d2_Train_on_ZS_SubQ → C99 CEL` *(0 fit heads)* | `20` (`d=2`) | 9.4 ms | `3,040` | `0.8600` (`0.86 / 0.86`) | `0.7711` (`0.97 / 0.64`) | `0.8600` (`0.86 / 0.86`) |
| `XGB_1Tree_d3_EvalOnly_on_Fit → C99 CEL` | `1` (`d=3`) | 13.9 ms | `167` | `0.8544` (`0.83 / 0.88`) | **`0.8571` (`0.95 / 0.78`)** ⭐ | `0.8544` (`0.83 / 0.88`) |
| `HandAuthored_CEL_2DOF_on_Fit` | — | — | ~210 | `0.8571` (`0.95 / 0.78`) | `0.8182` (`0.95 / 0.72`) | `0.8632` (`0.91 / 0.82`) |
| `XGB_Direct_100T_d4_RawEmb_768d` *(no schema)* | `100` (`d=4`) | 2,883.5 ms | N/A | `0.8627` (`0.85 / 0.88`) | `0.8276` (`0.97 / 0.72`) | `0.8632` (`0.91 / 0.82`) |
| `XGB_Direct_100T_d4_RawEmb_256i8` *(no schema)* | `100` (`d=4`) | 658.8 ms | N/A | `0.8511` (`0.91 / 0.80`) | `0.8478` (`0.93 / 0.78`) | `0.8889` (`0.90 / 0.88`) |
| *Ref Ceiling: Direct Linear Head (`768d`)* | *1 linear* | *~50 ms* | *N/A* | *`0.8750` (`0.91 / 0.84`)* | *`0.8140` (`0.97 / 0.70`)* | *`0.8750` (`0.91 / 0.84`)* |

### 5.3 `10,000`-Doc Decision Latency & Serving Footprint

| Stage-2 Decision Engine (`B = 10,000` Docs) | Batch Latency | Per-Doc Latency | Throughput | Parity vs. Reference | Serving Runtime Dependency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Transpiled 1-Tree d3 C99 CEL** ⭐ | **`0.0400 ms`** | **`4.0 ns`** | **`250.0M docs/s`** | `0`-diff vs. XGB & `celpy` | Pure C99 `.so` (**`0` XGBoost dep**) |
| **Hand-Authored 2-DOF C99 CEL** | `0.0492 ms` | `4.9 ns` | `203.3M docs/s` | `0`-diff vs. `celpy` | Pure C99 `.so` (**`0` XGBoost dep**) |
| **Transpiled 20-Tree d2 C99 CEL** ⭐ | **`0.1573 ms`** | **`15.7 ns`** | **`63.6M docs/s`** | `0`-diff vs. XGB & `celpy` | Pure C99 `.so` (**`0` XGBoost dep**) |
| Native XGBoost C++ (20-Tree d2 on Schema) | `0.1647 ms` | `16.5 ns` | `60.7M docs/s` | Reference | `libxgboost.so` + `DMatrix` + OpenMP |
| Native XGBoost C++ (1-Tree d3 on Schema) | `0.1879 ms` | `18.8 ns` | `53.2M docs/s` | Reference | `libxgboost.so` + `DMatrix` + OpenMP |
| Native XGBoost C++ (100-Tree d4 on Raw `768d`) | `1.0853 ms` | `108.5 ns` | `9.2M docs/s` | Reference | `libxgboost.so` + `DMatrix` + OpenMP |

> Note: Stage-2a (`CompiledSchema` OpenBLAS `SGEMM`) takes `~2–5 ms` for `10,000` cached docs (`256d int8` → `768d fp32`), so the entire `20`-tree C99 CEL policy adds only **`0.157 ms`** (`< 5%` of Stage-2 latency)!

---

## 6. Copy-Pasteable Python Recipe (`gemma_decision.xgboost_to_cel`)

### Part A — Offline Training: Leak-Free OOF Schema → XGBoost → Transpiled CEL & 0-Diff Parity

```python
import json
from pathlib import Path
import numpy as np
import xgboost as xgb

from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    ParameterizedCEL,
    fit_binary_head,
    fit_binary_head_cv,
    score_operating_point,
    xgboost_to_cel,
)

# Assume cached embeddings X_tr [1600, 768], X_ev [200, 768], X_te [200, 768],
# composite target y_tr/y_ev/y_te, atomic sub-labels sub_tr[k], and zero-shot
# probabilities S_tr_zs / S_ev_zs / S_te_zs (including positive vetoes like zs_s_joy).

def build_oof_hybrid_features(X_tr, sub_tr, X_ev, X_te, sub_keys, S_tr_zs, S_ev_zs, S_te_zs, zs_names, n_folds=4):
    N, Q = X_tr.shape[0], len(sub_keys)
    S_tr_oof = np.zeros((N, Q), dtype=np.float32)
    S_ev_fit = np.zeros((X_ev.shape[0], Q), dtype=np.float32)
    S_te_fit = np.zeros((X_te.shape[0], Q), dtype=np.float32)
    fitted_heads = {}

    for j, k in enumerate(sub_keys):
        y = sub_tr[k]
        hd_full, best_reg = fit_binary_head_cv(X_tr, y, n_folds=n_folds)
        fitted_heads[f"s_{k}"] = hd_full
        S_ev_fit[:, j] = 1.0 / (1.0 + np.exp(-np.clip(X_ev @ hd_full.weights[0] + hd_full.biases[0], -30, 30)))
        S_te_fit[:, j] = 1.0 / (1.0 + np.exp(-np.clip(X_te @ hd_full.weights[0] + hd_full.biases[0], -30, 30)))

        # Leak-free stratified 4-fold OOF predictions on train
        folds = np.zeros(N, dtype=np.int64)
        for cls in (0, 1):
            idx = np.where(y == cls)[0]
            folds[idx] = np.arange(len(idx)) % n_folds
        for f in range(n_folds):
            vm = folds == f
            hd_f = fit_binary_head(X_tr[~vm], y[~vm], reg=best_reg, balanced=True, steps=300)
            S_tr_oof[vm, j] = 1.0 / (1.0 + np.exp(-np.clip(X_tr[vm] @ hd_f.weights[0] + hd_f.biases[0], -30, 30)))

    feature_names = [f"s_{k}" for k in sub_keys] + list(zs_names)
    return (
        np.hstack([S_tr_oof, S_tr_zs]).astype(np.float32),
        np.hstack([S_ev_fit, S_ev_zs]).astype(np.float32),
        np.hstack([S_te_fit, S_te_zs]).astype(np.float32),
        feature_names,
        fitted_heads,
    )

# 0. Build leak-free 4-fold OOF Hybrid schema matrices [N, Q]
S_tr_hybrid, S_ev_hybrid, S_te_hybrid, feature_names, fitted_heads = build_oof_hybrid_features(
    X_tr, sub_tr, X_ev, X_te, sub_keys, S_tr_zs, S_ev_zs, S_te_zs, zs_names, n_folds=4
)

# 1. Train compact depth-2 XGBoost on leak-free OOF Hybrid schema scores (~15 ms!)
n_pos, n_neg = int(np.sum(y_tr == 1)), int(np.sum(y_tr == 0))
params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "max_depth": 2,
    "learning_rate": 0.12,
    "reg_lambda": 5.0,
    "min_child_weight": 8.0,
    "subsample": 0.8,
    "scale_pos_weight": n_neg / max(n_pos, 1),
    "seed": 42,
}
d_tr = xgb.DMatrix(S_tr_hybrid, label=y_tr, feature_names=feature_names)
d_ev = xgb.DMatrix(S_ev_hybrid, feature_names=feature_names)
d_te = xgb.DMatrix(S_te_hybrid, feature_names=feature_names)
bst = xgb.train(params, d_tr, num_boost_round=20)

# 2. Transpile directly into valid ParameterizedCEL (`op.t_score`) & compile C99 .so!
cel_expr, base_margin = xgboost_to_cel(bst, feature_names)
cel = ParameterizedCEL(cel_expr)
cel.compile_c(use_openmp=False)

# 3. Exact 1D operating-point tuning on Eval (200) — zero retraining!
m_ev = bst.predict(d_ev, output_margin=True) - base_margin
uniq = np.unique(m_ev)
cands = np.concatenate([[uniq[0] - 1e-4], 0.5 * (uniq[:-1] + uniq[1:]), [uniq[-1] + 1e-4]])

op_points = {}
for obj in ("high_recall", "max_f1", "high_precision"):
    best_t = max(
        cands,
        key=lambda t: score_operating_point(y_ev, (m_ev >= t).astype(np.int64), objective=obj, target_p=0.95, target_r=0.90),
    )
    op_points[obj] = {"t_score": round(float(best_t), 6)}

# 4. Assert 0-diff parity against BOTH xgboost.Booster AND cel-python!
te_dict = {fn: S_te_hybrid[:, i] for i, fn in enumerate(feature_names)}
m_te = bst.predict(d_te, output_margin=True) - base_margin
for obj, op in op_points.items():
    xgb_pred = (m_te >= op["t_score"]).astype(np.int64)
    c99_pred = cel.eval_c(te_dict, op)
    assert int(np.sum(xgb_pred != c99_pred)) == 0, f"XGBoost vs C99 mismatch on {obj}"
cel.verify_exact(te_dict, op_points["max_f1"])  # Asserts 0 mismatches vs. cel-python!

# 5. Persist lightweight serving artifacts (NO XGBoost model file needed!)
Path("artifacts/xgb_policy.cel").write_text(cel_expr, encoding="utf-8")
Path("artifacts/op_points.json").write_text(json.dumps(op_points, indent=2), encoding="utf-8")
```

### Part B — Production Serving (Zero `xgboost`, Zero `mediapipe` Imports!)

```python
import json
from pathlib import Path
from gemma_decision import CompiledSchema, InputCache, ParameterizedCEL

# Load pure NumPy schema + plain-text CEL policy + runtime operating points
schema = CompiledSchema.load("artifacts/hybrid_schema")
cache = InputCache.load("artifacts/inputs_cache")
cel = ParameterizedCEL(Path("artifacts/xgb_policy.cel").read_text(encoding="utf-8"))
cel.compile_c(use_openmp=False)  # ~0.5 ms warm load from SHA-256 .so cache
op_points = json.loads(Path("artifacts/op_points.json").read_text(encoding="utf-8"))

# Stage 2a: Score cached embeddings in one OpenBLAS SGEMM
res, _ = schema.evaluate(texts, cache, dim=768)
score_mat = cel.pack_score_matrix(res.scores_for_cel)  # contiguous [N, Q] float32

# Stage 2b: Switch operating points instantaneously (~15.7 ns/doc, zero recompile!)
preds_triage   = cel.eval_c_matrix(score_mat, op_points["high_recall"])
preds_balanced = cel.eval_c_matrix(score_mat, op_points["max_f1"])
preds_autoblock = cel.eval_c_matrix(score_mat, op_points["high_precision"])
```

---

## Further Reading & Artifacts

* **Transpiler & C99 CEL Compiler:** [`gemma_decision/gemma_decision/cel.py`](../gemma_decision/gemma_decision/cel.py) (`xgboost_to_cel`, `ParameterizedCEL`, `_lower_ast`, `_emit_c_from_ir`)
* **Multi-Tree Extraction Script & Verified JSON:** [`scripts/dump_xgb_multitree_examples.py`](../scripts/dump_xgb_multitree_examples.py) → [`results/xgb_multitree_examples.json`](../results/xgb_multitree_examples.json)
* **Full XGBoost vs. CEL Benchmark:** [`scripts/benchmark_xgboost_vs_cel.py`](../scripts/benchmark_xgboost_vs_cel.py) → [`results/benchmark_xgboost_vs_cel.json`](../results/benchmark_xgboost_vs_cel.json)
* **Direct Raw Embedding XGBoost Comparison:** [`scripts/benchmark_xgboost_direct_embeddings.py`](../scripts/benchmark_xgboost_direct_embeddings.py) → [`results/benchmark_xgboost_direct_embeddings.json`](../results/benchmark_xgboost_direct_embeddings.json)
