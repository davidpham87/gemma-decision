# `gemma-decision`

**Fast cached EmbeddingGemma 2 + MediaPipe DecisionMaker inference with compiled OpenBLAS NumPy schemas, C99 JIT-compiled parameterized CEL (`op.*`) decision trees, and few-shot sibling-contrast linear heads.**

**[Live Site & Engineering Blog (GitHub Pages)](https://davidpham87.github.io/gemma-decision/)** · [CLJS Diagnostic Tool](https://davidpham87.github.io/gemma-decision/webapp/) · [APO Strategy](https://davidpham87.github.io/gemma-decision/apo-strategy.html) · [10-Round APO Report](https://davidpham87.github.io/gemma-decision/apo-10round-report.html) · [AoS vs. SoA Batching](https://davidpham87.github.io/gemma-decision/aos-vs-soa.html) · [90s Video Script](https://davidpham87.github.io/gemma-decision/video-script.html)

<p align="center">
  <img src="assets/gifs/pipeline_speedup.gif" alt="gemma-decision 2-stage pipeline and C99 CEL speedup" width="880" />
</p>

* **6,619× faster** warm inference vs. cold MediaPipe (`2,151 ms → 0.325 ms`) via content-addressed `InputCache` + disk-cached `CompiledSchema`.
* **1.90M – 5.48M docs/s** Stage-2 + CEL throughput (`5.25 ms` on `768d fp32`, `1.83 ms` on `11.8×` smaller `256d int8` for `10,000` cached docs) with **`0`-diff bit-exact parity** vs. `cel-python` and **`5.96e-08`** max diff vs. native MediaPipe `.head`.
* **Zero-MediaPipe serving at inference time:** `import gemma_decision`, `InputCache.load`, `CompiledSchema.load`, `fit_*`, and `ParameterizedCEL` run in pure NumPy + C99 with zero MediaPipe/LiteRT runtime import overhead.
* **Reusable Agent Skill included:** [`skills/train-gemma-decision/SKILL.md`](skills/train-gemma-decision/SKILL.md) teaches coding agents how to train, cache, optimize, and verify decision models end-to-end.

---

## 1. Architecture & Decision Logic

Instead of asking a single vague question (*"Is this toxic?"* or *"Is this negative?"*) and re-running the transformer on every schema edit, `gemma-decision` separates **perception** (Stage 1: slow, cached once), **atomic scoring** (Stage 2a: 1–2 OpenBLAS `SGEMM` calls), and **deterministic decision policy** (Stage 2b: C99-compiled parameterized CEL over `op.*` operating thresholds):

```mermaid
flowchart LR
    A["Raw Input<br/>(Text / Image / Multimodal)"] --> B{"SHA-256<br/>InputCache"}
    B -- "Cache Miss (once)" --> C["Stage 1: MediaPipe<br/>EmbeddingGemma 2<br/>(270M / 440M / 740M)"]
    C --> D["Store 768d fp32<br/>+ 256d int8 (11.8x smaller)"]
    D --> B
    B -- "Cache Hit (~µs)" --> E["Stage 2a: CompiledSchema<br/>Single OpenBLAS SGEMM<br/>logits = (X @ W.T + b) / T"]
    E --> F["Atomic Sub-Question<br/>Probabilities [N, Q]"]
    F --> G["Stage 2b: ParameterizedCEL<br/>AST → Tuple IR → C99 .so<br/>(runtime op.* thresholds)"]
    H["Operating Point Map op.*<br/>(Max-F1 / P≥0.95 / R≥0.90)"] --> G
    G --> I["Final Deterministic Label<br/>(0-diff vs. cel-python)"]
```

### Why Atomic Sub-Questions + Parameterized CEL (`op.*`)?
1. **No monolithic prompt collapse:** Zero-shot prompts on coarse labels collapse at high precision (`0.02` recall on Jigsaw `is_toxic` at `P ≥ 0.95`). Decomposing into atomic behavioral/sub-label questions + benign counter-signal vetoes yields interpretable, auditable decisions.
2. **Instant operating-point shifts without retraining or recompiling:** Thresholds live in the CEL map `op.*` (e.g., `s_obscene >= op.t_obscene || ...`). Swap `op` at runtime to move between **Balanced (`Max-F1`)**, **Auto-Block (`P ≥ 0.95`)**, and **Triage (`R ≥ 0.90`)** with zero model retraining and zero C recompilation.
3. **Sibling separation:** Broad categories (like `anger`) bleed into close siblings (`annoyance`, `disapproval`, `disgust`). Splitting into atomic facets + explicit sibling-contrast heads (`fit_sibling_contrast_heads`) eliminates sibling false positives.

---

## 2. Installation

```bash
git clone https://github.com/davidpham87/gemma-decision.git
cd gemma-decision
pip install -e ./gemma_decision --no-deps
```

> **Requirements:** Python `>=3.10`, `numpy>=1.24`, `cel-python>=0.5.0`, `gcc` (optional, for C99 CEL JIT), and `mediapipe>=1.3.0` (only required when embedding new uncached inputs or calling `NativeCachedDecisionPipe`).

---

## 3. Quickstart & Library Usage

### A. Stage 1 (Embed & Cache Once) → Stage 2 (Zero-MediaPipe NumPy Inference)

```python
from mediapipe.tasks.python.decision import ChoiceQuestion, ScoreQuestion
from gemma_decision import CompiledSchema, ContrastQuestion, GemmaEmbedder, InputCache

MODEL = "models/embeddinggemma-2-text-270m.litertlm"
texts = [
    "NASA launched a new Mars rover to collect geological samples.",
    "Central banks raised interest rates after quarterly inflation beat forecasts.",
]

# --- Stage 1: Embed misses once & persist both input cache and compiled schema ---
cache = InputCache(store_256_int8=True)
with GemmaEmbedder(MODEL) as emb:
    schema = CompiledSchema.compile(
        {
            "topic": ChoiceQuestion(
                instructions="What is the topic?",
                criteria={
                    "space": "Space exploration, NASA, Mars, and astronomy",
                    "finance": "Central banks, interest rates, inflation, and markets",
                },
            ),
            "is_finance": ContrastQuestion(
                positive="Discusses central banks, interest rates, inflation, or markets.",
                negative="Discusses sports, space missions, or general topics.",
            ),
            "depth": ScoreQuestion(
                instructions="Technical depth",
                rubric=["Casual", "Mild", "Moderate", "Technical", "Research"],
            ),
        },
        embedder=emb,
    )
    res, stats = schema.evaluate(texts, cache, embedder=emb)
    schema.save("artifacts/my_schema")
    cache.save("artifacts/my_inputs")

# --- Stage 2: Reload & serve with ZERO MediaPipe calls (pure OpenBLAS NumPy!) ---
schema2 = CompiledSchema.load("artifacts/my_schema")
cache2 = InputCache.load("artifacts/my_inputs")
res2, stats2 = schema2.evaluate(texts, cache2, dim=256, use_int8=True)
# stats2 -> {"cls": {"hits": 2, "misses": 0}, "qa": {"hits": 2, "misses": 0}}
print(res2.for_sample(0))
```

### B. Multimodal (Text + Image) Caching with EmbeddingGemma 2 440M

```python
from pathlib import Path
from gemma_decision import CompiledSchema, ContrastQuestion, GemmaEmbedder, InputCache, MultimodalInput

item = MultimodalInput(
    text="Alert: critical server CPU temperature spike!",
    image_bytes=Path("alert_card.png").read_bytes(),
)
cache = InputCache(store_256_int8=True)
with GemmaEmbedder("models/embeddinggemma-2-text-vision-440m.litertlm") as emb:
    schema = CompiledSchema.compile(
        {"is_urgent": ContrastQuestion("Urgent critical red alert.", "Routine healthy status.")},
        embedder=emb,
    )
    res, _ = schema.evaluate([item], cache, embedder=emb)
```

### C. Fitted Atomic Heads + Sibling-Contrast Heads + C99-Compiled Parameterized CEL

```python
from gemma_decision import (
    CompiledSchema,
    ParamBound,
    ParameterizedCEL,
    fit_binary_head_cv,
    fit_sibling_contrast_heads,
    optimize_thresholds_cv,
)

# 1. Fit atomic sub-label heads directly on cached train embeddings (<50 ms/head)
#    Recommended budget: 20-40 positives + 3x random diverse negatives (or full balanced pool)
heads = {
    f"fit_{k}": fit_binary_head_cv(X_train, y_train_sub[k])[0]
    for k in ("severe_toxic", "obscene", "threat", "insult", "identity_hate")
}
# Optional: separate overlapping siblings cleanly (e.g., anger vs annoyance/disapproval/disgust)
anger_heads = fit_sibling_contrast_heads(
    X_train, y_anger, {"annoyance": y_ann, "disapproval": y_disapp, "disgust": y_disg}, target_name="anger"
)

schema = CompiledSchema.compile(heads)
ev_scores = schema.evaluate_embeddings(X_cls=X_eval).scores_for_cel
te_scores = schema.evaluate_embeddings(X_cls=X_test).scores_for_cel

# 2. Define parameterized CEL with runtime operating thresholds (`op.*`) and compile to C99!
cel = ParameterizedCEL(
    "(fit_severe_toxic >= op.t_main || fit_obscene >= op.t_main || fit_threat >= op.t_main || "
    "fit_insult >= op.t_main || fit_identity_hate >= op.t_main) ? true : "
    "(fit_obscene >= op.t_pair && fit_insult >= op.t_pair)"
)
cel.compile_c()  # JIT-compiled once to ~/.cache/gemma_decision/cel_so/ (~110 ms cold, 0.5 ms reload)

# 3. Optimize operating points strictly on Eval (auto-accelerated 10.8x by fused C confusion kernel!)
op_f1, _, _ = optimize_thresholds_cv(cel, ev_scores, y_eval, objective="max_f1")
op_hp, _, _ = optimize_thresholds_cv(cel, ev_scores, y_eval, objective="high_precision", target_p=0.95)
op_hr, _, _ = optimize_thresholds_cv(cel, ev_scores, y_eval, objective="high_recall", target_r=0.90)

# 4. Run ultra-fast C99 inference & assert 0-diff parity vs. cel-python
te_mat = cel.pack_score_matrix(te_scores)
preds_hp = cel.eval_c_matrix(te_mat, op_hp)   # ~4.7 ns/sample at B=10,000!
cel.verify_exact(te_scores, op_hp)            # Asserts 0 mismatches vs. cel-python
```

---

## 4. Benchmarks

All numbers below are measured directly on this environment and saved as reproducible JSON reports under [`results/`](results/).

### 4.1 CEL Compiler Tiers & End-to-End Cached Throughput (`0`-diff vs. `cel-python`)

#### Complex 9-Subquestion CEL (`V3`: 5 ORs + 2-of-5 corroboration sum + 2 vetoes) — Per-Sample Latency
| Batch `B` | `cel-python` | NumPy AST | NumPy Bytecode | C99 (`dict`) | C99 (`matrix 1T`) | C99 (`OpenMP`) | Speedup vs. `celpy` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 4,216.2 µs | 55.59 µs | 50.40 µs | 77.22 µs | **18.69 µs** | 20.44 µs | **226×** |
| **16** | 3,834.5 µs | 3.49 µs | 3.19 µs | 4.69 µs | **1.19 µs** | 1.29 µs | **3,231×** |
| **200** | 3,618.7 µs | 0.340 µs | 0.306 µs | 0.387 µs | **0.099 µs** | 0.108 µs | **36,743×** |
| **10,000** | 3,703.2 µs | 0.0226 µs | 0.0215 µs | 0.0128 µs | 0.0066 µs | **0.0047 µs** *(4.7 ns)* | **794,683×** |

#### End-to-End Stage 2 (`CompiledSchema` NumPy BLAS + CEL) on `10,000` Cached Jigsaw Docs
| Cache Format | Stage-2 BLAS Only | BLAS + `cel-python` | BLAS + NumPy CEL | BLAS + C99 CEL | End-to-End Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`768d fp32`** | 5.11 ms | 18,469.8 ms | 5.31 ms | **5.25 ms** | **1.90M docs/s** (**3,517×**) |
| **`256d int8 → f32`** *(11.8× smaller)* | 2.97 ms | 19,018.9 ms | 2.88 ms | **1.83 ms** | **5.48M docs/s** (**10,420×**) |

* **Operating-Point Optimizer Speedup (`6-DOF` on `200` Eval samples):** Single 10-restart optimization drops from `802.1 ms → 74.0 ms` (**`10.8×` faster**); 5-fold Eval CV drops from `14.26 s → 4.37 s` (**`3.3×` faster**) with identical optimal parameters.
* **Native MediaPipe Parity (`120` real AG News docs × `agnews_fitted.head`):** `120/120` exact label parity, `max_prob_diff = 5.96e-08`, **`0.559 ms`** NumPy BLAS vs. `29.33 ms` MediaPipe C API pipe (**`52×` faster**).

---

### 4.2 Operating-Point Optimization & Few-Shot Sample Efficiency (Jigsaw 2,000 & GoEmotions 2,000)

<p align="center">
  <img src="assets/gifs/operating_points_and_efficiency.gif" alt="Operating points and few-shot learning curve" width="880" />
</p>

Both datasets enforce strict **`1,600` train / `200` eval / `200` locked test** (`25%` positive / `75%` negative), using **only atomic sub-questions** (never asking or training on `is_toxic` or `is_negative`):

#### Jigsaw 2,000 (`5` Atomic Sub-Labels) — Locked Test (`200`)
| Configuration (`DOF`) | Balanced (`Max-F1`)<br>Test F1 (P / R) | High-Precision (`Eval P≥0.95`)<br>Test F1 (P / R) | High-Recall (`Eval R≥0.90`)<br>Test F1 (P / R) |
| :--- | :---: | :---: | :---: |
| **Non-Fitted 5Q Shared** (`2-DOF`, `768d`) | 0.8142 (0.73 / 0.92) | 0.6923 (0.96 / 0.54) | **0.8738 (0.85 / 0.90)** ⭐ |
| **Non-Fitted 5Q Per-Head CV** (`6-DOF`, `768d`) | 0.8000 (0.71 / 0.92) | 0.7955 (0.92 / 0.70) | **0.8738 (0.85 / 0.90)** ⭐ |
| **Fitted 5Q Shared** (`2-DOF`, `768d`) | 0.8478 (0.93 / 0.78) | 0.8046 (0.95 / 0.70) | 0.8454 (0.87 / 0.82) |
| **Fitted 5Q Per-Head CV** (`6-DOF`, `768d`) | 0.8478 (0.93 / 0.78) | **0.8182 (0.95 / 0.72)** | 0.8421 (0.89 / 0.80) |
| **Hybrid 8Q** (`4-DOF`, `768d`) | **0.8571 (0.95 / 0.78)** ⭐ | **0.8315 (0.95 / 0.74)** ⭐ | 0.8511 (0.91 / 0.80) |
| **Hybrid 8Q** (`4-DOF`, `256d int8`) | **0.8571 (0.95 / 0.78)** ⭐ | 0.8095 (**1.00** / 0.68) | 0.8571 (0.95 / 0.78) |
| *Ref Ceiling: Direct `is_toxic` Non-Fitted* | *0.8462 (0.81 / 0.88)* | *0.0392 (1.00 / 0.02)* | *0.8713 (0.86 / 0.88)* |

#### GoEmotions 2,000 (`7` Negative Emotions + `3` Positive Vetoes) — Locked Test (`200`)
| Configuration (`DOF`) | Balanced (`Max-F1`)<br>Test F1 (P / R) | High-Precision (`Eval P≥0.95`)<br>Test F1 (P / R) | High-Recall (`Eval R≥0.90`)<br>Test F1 (P / R) |
| :--- | :---: | :---: | :---: |
| **Non-Fitted 7Q Shared** (`2-DOF`, `768d`) | 0.6306 (0.57 / 0.70) | 0.2456 (1.00 / 0.14) | 0.5079 (0.35 / 0.96) |
| **Non-Fitted 7Q Per-Head CV** (`8-DOF`, `768d`) | 0.6491 (0.58 / 0.74) | 0.4706 (0.89 / 0.32) | 0.5696 (0.42 / 0.90) |
| **Fitted 7Q Shared** (`2-DOF`, `768d`) | **0.7475 (0.76 / 0.74)** ⭐ *(87.5% Acc)* | 0.4000 (0.87 / 0.26) | 0.6818 (0.55 / 0.90) |
| **Fitted 7Q Per-Head CV** (`8-DOF`, `768d`) | 0.7071 (0.71 / 0.70) | **0.5897 (0.82 / 0.46)** ⭐ | 0.6719 (0.55 / 0.86) |
| **Fitted 10Q + PosVeto** (`3-DOF`, `768d`) | 0.6800 (0.68 / 0.68) | 0.2373 (0.78 / 0.14) | **0.6929 (0.57 / 0.88)** ⭐ *(80.5% Acc)* |
| *Ref Ceiling: Direct `is_negative` Fitted* | *0.7619 (0.73 / 0.80)* | *0.5556 (0.91 / 0.40)* | *0.7302 (0.61 / 0.92)* |

#### How Many Labeled Examples Are Needed per Fitted Head?
* **Crossover vs. Zero-Shot:** Just **`5–10` positives/head** (`N_train = 50–200` total rows) beats Zero-Shot on both datasets.
* **Sweet Spot (`98–102%` of full `1,600`-row PR-AUC):** **`20–40` positives + `3×` random diverse negatives (`~75–140` examples/head)** achieves `0.718` vs. `0.721` Head AP on Jigsaw and `0.435` vs. `0.426` Head AP on GoEmotions.
* **Warning on Zero-Shot Hard-Negative Mining:** Mining `2:1` highest-scoring zero-shot negatives hurts overlapping multi-label concepts severely (GoEmotions Head AP collapses `0.435 → 0.330`, F1 `0.683 → 0.370`) because the "hardest" negatives are sibling emotions (`annoyance`/`disapproval`). Prefer `1:3` random diverse negatives or the full class-balanced pool.

---

### 4.3 Splitting Broad Concepts & Separating Siblings (`anger` on GoEmotions 2,000)

<p align="center">
  <img src="assets/gifs/split_anger_siblings.gif" alt="Split anger sub-questions and sibling separation" width="880" />
</p>

Splitting `anger` into 4 atomic facets (`profane_rage`, `hostile_attack`, `outrage_condemn`, `furious_venting`) + 4 sibling vetoes (`mild_annoyance`, `calm_disapproval`, `visceral_disgust`, `emphatic_praise`), or training clean + pairwise sibling-contrast heads (`fit_sibling_contrast_heads`), eliminates 100% of close-sibling false positives on locked Test (`200`):

| Architecture | Locked Test `anger` F1 (P / R) | Close-Sibling FPs (`/19`) | Pairwise Separation ROC-AUC (`Ann / Disapp / Disg`) |
| :--- | :---: | :---: | :---: |
| `M1_Mono_ZS_Anger` *(1 monolithic ZS)* | 0.4000 (0.38 / 0.42) | 1/19 (5.9%) | `0.759 / 0.738 / 0.849` |
| `M2_Split_ZS_4Facets` *(no vetoes)* | 0.2500 (0.50 / 0.17) | 1/19 (5.9%) | — |
| **`M3_Split_ZS_4Facets_4SibVetoes`** ⭐ | **0.6000 (0.75 / 0.50)** *(+20 F1)* | **0/19 (0.0%)** | — |
| `M4_Mono_Fit_Anger` *(vs. all 1,529 neg)* | 0.4000 (1.00 / 0.25) | 0/19 (0.0%) | `0.815 / 0.857 / 0.879` |
| **`M5a_Fit_Clean_SibShared_3DOF`** ⭐ | **0.5000 (1.00 / 0.33)** *(+10 F1)* | **0/19 (0.0%)** | **`0.880 / 0.905 / 1.000`** |

---

### 4.4 XGBoost on Schemas → C99-Compiled CEL (`xgboost_to_cel`)

Instead of hand-writing every interaction & veto rule, you can train a shallow regularized XGBoost ensemble (`1–20` depth-2 trees) on leak-free 4-fold OOF schema probabilities and transpile it via `gemma_decision.xgboost_to_cel(booster, feature_names)` into a single `ParameterizedCEL` expression (`((tree_0) + ... + (tree_19)) >= op.t_score`) compiled to C99 — **zero XGBoost dependency at serving time**, **`0`-diff vs. both XGBoost C++ and `cel-python`**, and **`63.6M–250M docs/s`**:

<p align="center">
  <img src="assets/gifs/xgb_trees_to_cel_flow.gif" alt="XGBoost multi-tree accumulation to CEL operating point" width="880" />
</p>

* **GoEmotions 2,000:** `XGB_20T_d2_TrainOOF_Hybrid → C99 CEL` reaches **`0.7925` Test F1** (`+7.7 F1` over hand-authored CEL, `+3.1 F1` over direct linear ceiling, `+9.8 F1` over raw-embedding XGBoost).
* **Jigsaw 2,000:** Reaches **`0.8696` Test F1** (`0.95 P / 0.80 R`) at **`0.157 ms`** per `10,000` docs (`63.6M docs/s`).
* **Full Illustrated Walkthrough (Mermaid trees, gain/transpilation math, real `tree_0..19` CEL + C99 dumps, & GIFs):** [`docs/XGBOOST_ON_SCHEMAS_TO_CEL.md`](docs/XGBOOST_ON_SCHEMAS_TO_CEL.md)
* **Multimodal Caching & Decision Trees ([`docs/MULTIMODAL_CACHE_DECISION_TREES.md`](docs/MULTIMODAL_CACHE_DECISION_TREES.md)):**
  * `SqliteAssetCache` defaults to `256d int8` (`6.8×` smaller DB). It runs `132` XGBoost-to-CEL sweeps in `1.85 s` (`2.0×` faster than `768d` cache, `116,358×` vs. uncached re-embedding).
  * On `MMSD2.0` sarcasm, depth-1 `joint_mm` C99 stumps hit `80.0%` Acc (`0.794` HP-F1 vs. `5.6%` mono ZS). In `256d`, `joint_mm` leads `text_only` by `+21.4 pp` (nominal `p = 0.008`, Holm-Bonferroni retains vs. `mono_zs`).
  * Cached training images also help pure-text classifiers with zero test images. Scarce-text/abundant-image `256d` ZS `the_cauldron` rises from `87.5%` to `93.8%`, and `k = 80` `MMSD2.0` lifts directionally (`71.4% → 80.0%`, `p = 0.24`).
* **90-Second Multimodal Script ([`docs/video-script-multimodal.txt`](docs/video-script-multimodal.txt)):** Word-timed STE and dry late-night teleprompter script (`315` words, `210 WPM`) with verified fact card.

---

### 4.5 Array of Maps (AoS) vs. Map of Arrays (SoA) Batch Scoring

Flipping batch evaluation from row-major **Array of Maps** (`list[dict]`) to column-major **Map of Arrays** (`dict[str, np.ndarray]`) via `CompiledSchema.evaluate_embeddings(X, return_str_labels=False)` eliminates `N × Q` Python dictionary and string allocations while packing all questions into a single OpenBLAS `SGEMM`:

<p align="center">
  <img src="assets/gifs/aos_vs_soa_memory_flow.gif" alt="Array of Maps (AoS) vs. Map of Arrays (SoA) memory and compute flow" width="880" />
</p>

<p align="center">
  <img src="assets/gifs/aos_vs_soa_speedup_waterfall.gif" alt="Step-by-step speedup waterfall from AoS to pure-array SoA and columnar CEL" width="880" />
</p>

* **Stage-2a Schema Scoring (`N=10,000, D=768`):** Mixed `Q=20` climbs from `21.8k docs/s` (`458.5 ms`, `Batch>AoS`) → `167.1k docs/s` (`SoA-PerQ`) → `262.8k docs/s` (`SoA-Pack`) → **`345.4k docs/s`** (`29.0 ms`, **`15.8×`** faster) with `return_str_labels=False`; `Q=40, K=4` reaches **`121.0k docs/s`** (**`15.8×`**).
* **Stage-2b CEL Decision Rules (`N=10,000, D=768`):** Evaluating `ParameterizedCEL.eval_fast` directly on SoA arrays reaches **`135.8M docs/s`** (`Q=5`) and **`85.4M docs/s`** (`Q=40`, 8 active features), over `235,000×–300,000×` faster than AoS `cel-python`.
* **100% Backward Compatible by Default (opt-in `return_str_labels=False`):**
  ```python
  res = schema.evaluate_embeddings(X, return_str_labels=False)  # int32 choice indices, 15.8x faster
  row = res.for_sample(0)  # lazily resolves exact string labels identical to default mode
  ```
* **Full Illustrated Engineering Essay & All 4 Verified Benchmark Tables:** [Rows vs. Columns: AoS vs. SoA Batching](https://davidpham87.github.io/gemma-decision/aos-vs-soa.html) (`results/benchmark_aos_vs_soa.json`).

---

## 5. Agent Skill: Training Decision Models with `gemma-decision`

This repository includes a ready-to-use agent skill in [`skills/train-gemma-decision/`](skills/train-gemma-decision/):

* [`skills/train-gemma-decision/SKILL.md`](skills/train-gemma-decision/SKILL.md) — Step-by-step workflow for dataset hygiene, Stage-1 caching, atomic sub-question design, example selection (`20–40` pos + `3×` random negs), sibling separation, parameterized CEL (`op.*`), C99 compilation, and `0`-diff parity gates.
* [`skills/train-gemma-decision/references/cel_and_head_recipes.md`](skills/train-gemma-decision/references/cel_and_head_recipes.md) — Copy-pasteable CEL policy templates (`V6a`, `Hybrid 8Q`, `PosVeto`, `Sibling Gate`), head-fitting recipes, and operating-point diagnostics.

---

## 6. Rich Hickey Architecture Audit & Decomplecting Refactor

We audited `gemma_decision/` with two dedicated Rich Hickey review agents (**Simplicity & State/Time** + **Abstraction & Design in Practice**) and applied every high-leverage decomplecting fix (verified with all 6 end-to-end tests + zero-MediaPipe import test + `0`-diff `cel-python` parity):

| Finding (Hickey Lens) | Root Complection | Refactor Applied |
| :--- | :--- | :--- |
| **MediaPipe poisoned pure modules** *(Abstraction & Design)* | Top-level `mediapipe` imports in `embedder.py`, `heads.py`, `schema.py`, and `__init__.py` prevented zero-MediaPipe cached serving. | Extracted pure math & `MultimodalInput` into [`_math.py`](gemma_decision/gemma_decision/_math.py); made all MediaPipe imports lazy. Verified `"mediapipe" not in sys.modules` on `import gemma_decision`. |
| **3× duplicated Lark AST walkers** *(Abstraction)* | `_compile_node`, `_emit_numpy_expr`, and `_emit_c_expr` re-traversed the same grammar (~243 lines). | Lowered AST **once** into a plain immutable tuple IR (`_lower_ast`) feeding two compact emitters (`_emit_numpy_from_ir`, `_emit_c_from_ir`). |
| **Leaky C-FFI seam in optimizer** *(Simplicity / Design)* | `optimize_thresholds` accessed private `cel._c_lib` ctypes pointers directly and duplicated shrinkage math. | Sealed behind [`ParameterizedCEL.make_confusion_counter()`](gemma_decision/gemma_decision/cel.py) and pure `_apply_shrinkage()`. |
| **`InputCache` state-split & reload bugs** *(State & Time)* | `compact_only=True` reload corrupted `put_vector` indices; empty `indices=[]` crashed `np.stack`; mid-batch misses left half-state; non-atomic writes; passive `model_id`. | Added explicit `has_768` guard, atomic batch commit (`put_vectors_batch`), empty-slice handling, `verify_model_id()` provenance checks, and temp-file + `os.replace` writes. |
| **Mutable containers & `.so` races** *(Values / Concurrency)* | Writable weight arrays, mutable `ParamBound`/`_QuestionSlot`, `.so` hash missing `param_map_name`, unguarded closed handles. | Froze dataclasses, marked weight arrays read-only (`write=False`), bundled `_CompiledCKernel` with `threading.Lock` + PID-temp atomic `gcc` build, and added `_check_open()` guards. |

---

## 7. Repository Structure

```text
├── gemma_decision/                  # Installable Python library (pyproject.toml)
│   ├── gemma_decision/
│   │   ├── _math.py                 # Zero-MediaPipe value types, MRL & int8 math
│   │   ├── embedder.py              # MediaPipe UniversalEmbedder (270M/440M/740M)
│   │   ├── cache.py                 # Content-addressed disk-backed InputCache
│   │   ├── heads.py                 # MediaPipe .head parser + fast CV & sibling head fitters
│   │   ├── schema.py                # Disk-cacheable CompiledSchema (OpenBLAS SGEMM)
│   │   ├── native_pipe.py           # Exact MediaPipe C API cached-embedding pipe
│   │   └── cel.py                   # AST→IR→NumPy/C99 CEL compiler + op.* optimizer
│   └── tests/test_gemma_decision.py # 6-part end-to-end test & throughput suite
├── skills/train-gemma-decision/     # Reusable agent skill (SKILL.md + recipes)
├── assets/gifs/                     # Animated benchmark & architecture GIFs
├── scripts/                         # Full benchmark & GIF generation suite
├── results/                         # Verified JSON benchmark artifacts
└── BENCHMARK_FINDINGS_AND_HANDOFF.md
```
