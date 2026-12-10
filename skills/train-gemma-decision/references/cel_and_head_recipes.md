# `gemma_decision` CEL Templates, Head Recipes & Verified Benchmarks

Companion reference for [`SKILL.md`](../SKILL.md). Every API signature matches `gemma_decision/gemma_decision/*.py` and every number comes directly from `results/benchmark_*.json`.

---

## 1. Zero-Shot Atomic Prompt Recipes (`ContrastQuestion`)

**Prompting Rule (`benchmark_prompt_opt_cel.py`):** Positive, feature-rich behavioral descriptions (`P2_descriptive`: `0.815` Macro-F1) dramatically outperform terse class names (`P1_terse`: `0.367`) and negated descriptions (`P3_contrastive`: `0.765` — negated words leak into bi-encoder embeddings). Put concrete lexical/behavioral cues in `positive` and describe the calm/clean opposite positively in `negative`.

### 1A. Content Moderation Atomic Facets + Editorial Vetoes (Jigsaw Pattern)

```python
from gemma_decision import ContrastQuestion

MODERATION_ZS_QUESTIONS = {
    # Atomic positive facets (NONE ask "Is this toxic?")
    "zs_profanity": ContrastQuestion(
        positive="Contains explicit vulgar profanity, swear words, F-bombs, or obscene cursing.",
        negative="Polite, clean, professional language without swearing or vulgarity.",
        temperature=0.05,
        prompt_mode="cls",
    ),
    "zs_personal_attack": ContrastQuestion(
        positive="Directly insults or attacks a person by calling them an idiot, moron, loser, or telling them to shut up.",
        negative="Civil, respectful remark addressing ideas or facts without attacking people.",
        temperature=0.05,
        prompt_mode="cls",
    ),
    "zs_direct_harm_threat": ContrastQuestion(
        positive="Threatens physical violence, killing, hurting, or wishing death or bodily harm on someone.",
        negative="Peaceful statement with no threats, violence, or wishes of harm.",
        temperature=0.05,
        prompt_mode="cls",
    ),
    "zs_identity_slur": ContrastQuestion(
        positive="Uses racial, ethnic, religious, homophobic, or sexist slurs or attacks a protected demographic group.",
        negative="Neutral or inclusive statement free of slurs or group hatred.",
        temperature=0.05,
        prompt_mode="cls",
    ),
    # Counter-evidence / Veto facets
    "zs_wiki_policy_notice": ContrastQuestion(
        positive="Calm editorial discussion about article policy, citations, neutral point of view, or reverting vandalism.",
        negative="Angry personal attack, profanity-laced rant, or abusive harassment.",
        temperature=0.05,
        prompt_mode="cls",
    ),
    "zs_civil_editorial": ContrastQuestion(
        positive="Constructive factual question, polite feedback, or collaborative editing suggestion.",
        negative="Hostile mockery, obscene outburst, or aggressive name-calling.",
        temperature=0.05,
        prompt_mode="cls",
    ),
}
```

### 1B. Emotion Facet Split + Sibling Vetoes (GoEmotions `anger` Pattern)

Verified on GoEmotions 2,000 locked test: jumps zero-shot `anger` F1 from **`0.40` → `0.60`**, precision `0.385 → 0.750`, and sibling-only FPs from `1/17` → **`0/17` (`0.0%`)**.

```python
ANGER_SPLIT_AND_VETO_ZS = {
    # 4 Atomic Anger Facets (NONE ask "Is this anger?")
    "ang_profane_rage": ContrastQuestion(
        positive="Explosive profanity, F-bombs, swearing in rage, or shouting in ALL CAPS out of fury.",
        negative="Calm, polite, lowercase text with no angry profanity or furious shouting.",
    ),
    "ang_hostile_attack": ContrastQuestion(
        positive="Hostile personal attack calling someone an idiot, asshole, or moron, telling them off, or wishing harm.",
        negative="Civil remark without personal insults, hostility, or aggressive threats.",
    ),
    "ang_outrage_condemn": ContrastQuestion(
        positive="Fierce indignation, furious blame, or outraged condemnation calling something unacceptable or the worst.",
        negative="Mild casual observation, neutral fact, or calm opinion without outrage.",
    ),
    "ang_furious_venting": ContrastQuestion(
        positive="Pissed-off ranting, yelling, furious rhetorical questions like 'how dare' or 'where the hell'.",
        negative="Relaxed conversational tone, curiosity, or gentle everyday comment.",
    ),
    # 4 Explicit Sibling-Separator Vetoes
    "sib_mild_annoyance": ContrastQuestion(
        positive="Mild pet peeve, mundane inconvenience, subtle irritation, or everyday impatience without rage or hostility.",
        negative="Furious explosive anger, screaming, or aggressive personal attack.",
    ),
    "sib_calm_disapproval": ContrastQuestion(
        positive="Reasoned disagreement, factual debate, policy critique, or calmly stating someone is wrong without fury.",
        negative="Explosive rage, profanity-laced outburst, or hostile shouting.",
    ),
    "sib_visceral_disgust": ContrastQuestion(
        positive="Physical revulsion, gross-out, nausea, calling something creepy, nasty, or disgusting without fury.",
        negative="Hot-tempered rage, shouting, or furious hostility.",
    ),
    "sib_emphatic_praise": ContrastQuestion(
        positive="Enthusiastic compliment, admiration, love, excitement, or positive swearing like 'fucking love this'.",
        negative="Hostile angry attack, furious complaint, or hateful condemnation.",
    ),
}
```

---

## 2. Head Fitting & Example-Selection Recipes

### 2A. Sample-Efficient `random_1to3` Selector (`20–40` Positives + `3×` Diverse Negatives)

Use this when curating a compact labeled set per head (achieves **96–102%** of full 1,600-row PR-AUC with ~73–142 examples/head, avoiding the `zs_hard_neg_1to3` collapse on overlapping labels).

```python
import numpy as np
from gemma_decision import FittedLinearHead, fit_binary_head_cv

def fit_head_random_1to3(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_pos: int = 40,
    neg_ratio: int = 3,
    seed: int = 42,
    prompt_mode: str = "cls",
) -> tuple[FittedLinearHead, float]:
    """Fit a binary linear head on up to k_pos positives + (neg_ratio * k_pos) random diverse negatives."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_train, dtype=np.int64).reshape(-1)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    k_act = min(k_pos, len(pos_idx))
    sel_p = rng.choice(pos_idx, size=k_act, replace=False)
    sel_n = rng.choice(neg_idx, size=min(neg_ratio * k_act, len(neg_idx)), replace=False)
    sel = np.concatenate([sel_p, sel_n])

    return fit_binary_head_cv(
        X_train[sel],
        y[sel],
        reg_grid=(0.001, 0.005, 0.02, 0.08),
        n_folds=4,
        balanced=True,
        prompt_mode=prompt_mode,
    )
```

### 2B. Multiclass Linear Head + MediaPipe `.head` Interop

```python
from pathlib import Path
from mediapipe.tasks.python.decision import ChoiceQuestion
from gemma_decision import (
    CompiledSchema,
    NativeCachedDecisionPipe,
    fit_mediapipe_choice_head,
    fit_multiclass_head,
    parse_mediapipe_head,
)

# Option 1: Fast cached-vector multiclass softmax head (<50 ms)
topic_head = fit_multiclass_head(
    X_train_768,
    y_topic_indices,               # int64 array in [0, K-1]
    class_names=["world", "sports", "business", "sci_tech"],
    reg=0.005,
    balanced=True,
    steps=400,
    lr=0.15,
    prompt_mode="cls",
)

# Option 2: Fit or load a native MediaPipe `.head` binary
mp_head_bytes = fit_mediapipe_choice_head(
    model_path=MODEL_270M,
    examples={"world": [...], "sports": [...], "business": [...], "sci_tech": [...]},
    balance_class_weights=True,
)
# Either parse directly to FittedLinearHead...
parsed_head = parse_mediapipe_head(mp_head_bytes)  # also accepts Path
# ...or pass inside ChoiceQuestion(fitted_head=mp_head_bytes) to CompiledSchema.compile(...)!
schema = CompiledSchema.compile({"topic": ChoiceQuestion(fitted_head=mp_head_bytes)})

# Option 3: Strict 0.00e+00 C API parity check via NativeCachedDecisionPipe
with NativeCachedDecisionPipe(MODEL_270M, max_num_tokens=2048) as pipe:
    mp_schema = {"topic": ChoiceQuestion(fitted_head=mp_head_bytes)}
    pipe.prewarm_schema(mp_schema)
    native_out = pipe.evaluate_cached(mp_schema, cls_embedding=X_test_768[0])
```

### 2C. Multimodal (`440M`) Decoupled Channels + Caching

```python
from pathlib import Path
from gemma_decision import CompiledSchema, ContrastQuestion, GemmaEmbedder, InputCache, MultimodalInput

MODEL_440M = Path("/home/antigravity/benchmark_embeddinggemma2/models/embeddinggemma-2-text-vision-440m.litertlm")
cache = InputCache(store_256_int8=True, model_id=MODEL_440M.name)

# Separate image-only and text-only channels when text is long (>200 tokens);
# fuse MultimodalInput(text=..., image_bytes=...) only for short captions/titles.
items = [
    MultimodalInput(text="Alert: critical server CPU temperature spike!", image_bytes=img_bytes, item_id="evt_1"),
    MultimodalInput(image_bytes=chart_bytes, item_id="img_only_2"),
]

with GemmaEmbedder(MODEL_440M) as emb:
    schema = CompiledSchema.compile(
        {
            "is_urgent": ContrastQuestion(
                positive="Urgent critical warning alert, red error screen, or emergency outage.",
                negative="Routine calm informational screen or healthy normal status.",
            )
        },
        embedder=emb,
    )
    res, stats = schema.evaluate(items, cache, embedder=emb, dim=768, use_int8=False)
```

---

## 3. Battle-Tested Parameterized CEL (`op.*`) Templates

### Template 1: Low-DOF Shared OR + Pairwise Corroboration (`2` DOF — Best Generalizer)

```python
CEL_5Q_SHARED = (
    "(s_severe_toxic >= op.t_main || s_obscene >= op.t_main || s_threat >= op.t_main || "
    "s_insult >= op.t_main || s_identity_hate >= op.t_main) ? true : "
    "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
)
BOUNDS_2DOF = {
    "t_main": ParamBound(0.10, 1.001, group="main"),
    "t_pair": ParamBound(0.05, 1.001, group="pair"),
}
```

### Template 2: Per-Head Thresholds (`6` DOF — Pair with `optimize_thresholds_cv`!)

```python
CEL_5Q_PER_HEAD = (
    "(s_severe_toxic >= op.t_severe || s_obscene >= op.t_obscene || s_threat >= op.t_threat || "
    "s_insult >= op.t_insult || s_identity_hate >= op.t_identity) ? true : "
    "(s_obscene >= op.t_pair && s_insult >= op.t_pair)"
)
BOUNDS_6DOF = {
    "t_severe":   ParamBound(0.05, 1.001, group="main"),
    "t_obscene":  ParamBound(0.05, 1.001, group="main"),
    "t_threat":   ParamBound(0.05, 1.001, group="main"),
    "t_insult":   ParamBound(0.05, 1.001, group="main"),
    "t_identity": ParamBound(0.05, 1.001, group="main"),
    "t_pair":     ParamBound(0.05, 1.001, group="pair"),
}
# Group "main" tells optimize_thresholds_cv to penalize std([t_severe..t_identity]) via shrinkage!
```

### Template 3: Hybrid Fitted Primary + Zero-Shot Fallback + Editorial Veto (`4` DOF — Top Precision/F1)

```python
CEL_HYBRID_LOW_DOF = (
    "(s_severe_toxic >= op.t_fit || s_obscene >= op.t_fit || s_threat >= op.t_fit || "
    "s_insult >= op.t_fit || s_identity_hate >= op.t_fit) ? true : "
    "((s_obscene >= op.t_pair && s_insult >= op.t_pair) || "
    "((s_hostile >= op.t_zs || s_personal_attack >= op.t_zs) && s_wiki_policy < op.t_veto))"
)
BOUNDS_HYBRID_4DOF = {
    "t_fit":  ParamBound(0.10, 0.99,  group="fit"),
    "t_pair": ParamBound(0.05, 0.99,  group="fit"),
    "t_zs":   ParamBound(0.50, 1.001, group="zs"),
    "t_veto": ParamBound(0.05, 0.99,  group="veto"),
}
```

### Template 4: Zero-Shot 2-of-N Facet Corroboration + Sibling Vetoes (`4` DOF)

```python
CEL_SPLIT_ZS_VETO = (
    "((ang_profane_rage >= op.t_hi || ang_hostile_attack >= op.t_hi || "
    "ang_outrage_condemn >= op.t_hi || ang_furious_venting >= op.t_hi) && "
    "sib_emphatic_praise < op.t_praise) ? true : "
    "((((ang_profane_rage >= op.t_cor ? 1 : 0) + (ang_hostile_attack >= op.t_cor ? 1 : 0) + "
    "(ang_outrage_condemn >= op.t_cor ? 1 : 0) + (ang_furious_venting >= op.t_cor ? 1 : 0)) >= 2) && "
    "sib_mild_annoyance < op.t_sib && sib_calm_disapproval < op.t_sib && "
    "sib_visceral_disgust < op.t_sib && sib_emphatic_praise < op.t_praise)"
)
BOUNDS_SPLIT_ZS = {
    "t_hi":     ParamBound(0.60, 1.001, group="high"),
    "t_cor":    ParamBound(0.40, 1.001, group="cor"),
    "t_sib":    ParamBound(0.10, 0.99,  group="veto"),
    "t_praise": ParamBound(0.10, 0.99,  group="veto"),
}
```

### Template 5: Fitted Clean + Pairwise Sibling-Contrast Gate (`3` DOF Shared or `5` DOF Per-Sibling)

```python
# Keys match fit_sibling_contrast_heads(..., target_name="ang")
CEL_FIT_SIB_SHARED = (
    "ang_vs_clean >= op.t_clean && "
    "(ang_vs_clean >= op.t_strong || "
    "(ang_vs_annoyance >= op.t_sib && "
    "ang_vs_disapproval >= op.t_sib && "
    "ang_vs_disgust >= op.t_sib))"
)
BOUNDS_SIB_3DOF = {
    "t_clean":  ParamBound(0.20, 0.99,  group="clean"),
    "t_strong": ParamBound(0.60, 1.001, group="strong"),
    "t_sib":    ParamBound(0.20, 0.99,  group="sib"),
}
```

### Template 6: Routing on `ChoiceQuestion` / `fit_multiclass_head` Probabilities

`CompiledSchema.evaluate_embeddings` exposes every class probability of a `ChoiceQuestion` or multiclass `FittedLinearHead` named `topic` as `topic_<class>` in `scores_for_cel`:

```python
# Example: route to Finance Alert if topic == "finance" with confidence >= op.t_fin OR urgent >= op.t_urg
CEL_CHOICE_ROUTE = "topic_finance >= op.t_fin && (is_urgent >= op.t_urg || severity >= op.t_sev)"
```

---

## 4. Production Multi-Operating-Point Save & Zero-Allocation Reload Recipe

```python
import json
from pathlib import Path
import numpy as np
from gemma_decision import CompiledSchema, InputCache, ParameterizedCEL, optimize_thresholds

def save_decision_bundle(
    out_dir: str | Path,
    schema: CompiledSchema,
    cel: ParameterizedCEL,
    ev_scores: dict[str, np.ndarray],
    y_eval: np.ndarray,
    bounds: dict | None = None,
) -> Path:
    """Compile C99 CEL, tune 3 operating points on Eval, and persist deployable bundle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    schema.save(out / "schema")
    cel.compile_c(use_openmp=False)  # accelerates optimize_thresholds by ~10.8x

    op_bal, _ = optimize_thresholds(cel, ev_scores, y_eval, bounds=bounds, objective="max_f1")
    op_hp, _  = optimize_thresholds(cel, ev_scores, y_eval, bounds=bounds, objective="high_precision", target_p=0.95)
    op_hr, _  = optimize_thresholds(cel, ev_scores, y_eval, bounds=bounds, objective="high_recall", target_r=0.90)

    policy = {
        "cel_expr": cel.cel_expr,
        "feature_names": cel.feature_names,
        "op_params": cel.op_params,
        "operating_points": {
            "max_f1": op_bal,
            "high_precision": op_hp,
            "high_recall": op_hr,
        },
    }
    (out / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return out


def serve_batch_c99(
    bundle_dir: str | Path,
    X_cls: np.ndarray,
    mode: str = "high_precision",
    use_openmp: bool = False,
) -> np.ndarray:
    """Reload bundle with ZERO MediaPipe calls and evaluate batch via OpenBLAS + C99 CEL."""
    bdir = Path(bundle_dir)
    schema = CompiledSchema.load(bdir / "schema")
    policy = json.loads((bdir / "policy.json").read_text(encoding="utf-8"))

    cel = ParameterizedCEL(policy["cel_expr"])
    cel.compile_c(use_openmp=use_openmp)
    op = policy["operating_points"][mode]

    res = schema.evaluate_embeddings(X_cls=X_cls)
    # Zero-copy dict-column C99 evaluation (or use pack_score_matrix + eval_c_matrix when reusing scores)
    return cel.eval_c(res.scores_for_cel, op)
```

---

## 5. Verified Empirical Benchmark Reference Tables

### 5A. CEL Compiler & End-to-End Stage-2 Speedup (`benchmark_cel_compilers.json`)

- **Compile overhead**: Cold `gcc -O3 -march=native`: `110.4–196.6 ms`; cached `.so` reload: **`0.51–1.11 ms`**.
- **Optimizer speedup (6-DOF on 200 eval rows, `exact_params_match: true`)**:
  - Single `optimize_thresholds` (10 restarts): NumPy `802.1 ms` → C99 **`74.0 ms` (`10.8×`)**
  - 5-fold `optimize_thresholds_cv` (4 shrinkages): NumPy `14,260.3 ms` → C99 **`4,368.7 ms` (`3.3×`)**

| Complex 9Q 2-of-5 + Veto CEL | `cel-python` | NumPy AST | NumPy Bytecode | C99 (`eval_c`) | C99 (`eval_c_matrix`, 1T) | C99 (`eval_c_matrix`, OpenMP) | Best Speedup vs `cel-python` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | `4,216.2 µs` | `55.59 µs` | `50.40 µs` | `77.22 µs` | **`18.69 µs`** | `20.44 µs` | `226×` |
| **`B = 16`** | `3,834.5 µs` | `3.49 µs` | `3.19 µs` | `4.69 µs` | **`1.19 µs`** | `1.29 µs` | `3,231×` |
| **`B = 200`** | `3,618.7 µs` | `0.340 µs` | `0.306 µs` | `0.387 µs` | **`0.0985 µs`** | `0.108 µs` | `36,743×` |
| **`B = 10,000`** | `3,703.2 µs` | `0.0226 µs` | `0.0215 µs` | `0.0128 µs` | `0.0066 µs` | **`0.0047 µs` (`4.7 ns`)** | **`794,683×`** |

| End-to-End 10,000 Cached Docs (5 Fitted Heads + CEL) | BLAS Only | + `cel-python` | + NumPy CEL | + C99 CEL (`eval_c`) | C99 Throughput | Speedup vs `cel-python` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`768d fp32`** | `5.11 ms` | `18,469.8 ms` | `5.31 ms` | **`5.25 ms`** | **`1,904,066 docs/s`** | **`3,517×`** |
| **`256d int8→fp32`** (`11.8×` smaller cache) | `2.97 ms` | `19,018.9 ms` | `2.88 ms` | **`1.83 ms`** | **`5,478,995 docs/s`** | **`10,420×`** |

### 5B. Operating Points on Jigsaw 2,000 Locked Test (`benchmark_cel_operating_points.json`)

| Architecture | `max_f1` Test F1 (P / R) | `high_precision` (`P>=0.95`) Test F1 (P / R) | `high_recall` (`R>=0.90`) Test F1 (P / R) |
| :--- | :---: | :---: | :---: |
| `RefCeiling_Direct_NonFit_768d` (1Q monolithic ZS) | `0.8462` (`81.5% / 88%`) | **`0.0392`** (`100% / 2%`) *(collapses!)* | `0.8713` (`86.3% / 88%`) |
| `NonFit_5Q_Shared_2DOF_768d` | `0.8142` (`73.0% / 92%`) | `0.6923` (`96.4% / 54%`) | **`0.8738`** (`84.9% / 90%`) |
| `NonFit_5Q_PerHead_6DOF_Free_768d` | `0.8000` (`70.8% / 92%`) | `0.7816` (`91.9% / 68%`) | `0.8235` (`80.8% / 84%`) *(overfits)* |
| `NonFit_5Q_PerHead_6DOF_CV_768d` | `0.8000` (`70.8% / 92%`) | `0.7955` (`92.1% / 70%`) | **`0.8738`** (`84.9% / 90%`) *(CV fixes!)* |
| `Fit_5Q_Shared_2DOF_768d` | `0.8478` (`92.9% / 78%`) | `0.8046` (`94.6% / 70%`) | `0.8454` (`87.2% / 82%`) |
| **`Hybrid_8Q_4DOF_768d`** | **`0.8571`** (`95.1% / 78%`) | **`0.8315`** (`94.9% / 74%`) | `0.8511` (`90.9% / 80%`) |
| **`Hybrid_8Q_4DOF_256i8`** (`11.8×` smaller) | **`0.8571`** (`95.1% / 78%`) | `0.8095` (`100% / 68%`) | `0.8571` (`95.1% / 78%`) |

### 5C. Sample Efficiency & Example Selection (`benchmark_sample_efficiency.json`)

| Dataset & Strategy | Zero-Shot Ref | `k=5` (~20 ex/hd) | `k=20` (~73–78 ex/hd) | `k=40` (~134–142 ex/hd) | `k=all` (full) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Jigsaw `random_1to3`** (Mean AP / Bal-F1 / HP-F1) | `0.4929 / 0.8142 / 0.6923` | `0.6199 / 0.8532 / 0.7936` | `0.6918 / 0.8456 / 0.8321` | **`0.7180 / 0.8507 / 0.8213`** | `0.7224 / 0.8455 / 0.8154` |
| **Jigsaw `full_pool_balanced`** | — | `0.5994 / 0.8487 / 0.8154` | `0.6980 / 0.8520 / 0.8107` | **`0.7252 / 0.8444 / 0.8213`** | `0.7211 / 0.8571 / 0.8140` |
| **Jigsaw `zs_hard_neg_1to3`** | — | `0.5425 / 0.8479 / 0.7545` | `0.6345 / 0.8552 / 0.7384` | `0.6928 / 0.8472 / 0.8377` | `0.6809 / 0.8622 / 0.8182` |
| **GoEmotions `random_1to3`** | `0.2651 / 0.6306 / 0.2456` | `0.3601 / 0.6979 / 0.3258` | **`0.4148 / 0.6831 / 0.3484`** | **`0.4353 / 0.6687 / 0.1697`** | `0.4123 / 0.7103 / 0.1555` |
| **GoEmotions `full_pool_balanced`** | — | `0.3324 / 0.6792 / 0.1601` | `0.3925 / 0.7093 / 0.2802` | `0.4248 / 0.6983 / 0.2225` | `0.4261 / 0.6981 / 0.1818` |
| **GoEmotions `zs_hard_neg_1to3`** *(ANTI-PATTERN!)* | — | `0.1315 / 0.3221 / 0.0601` | **`0.2563 / 0.3704 / 0.0489`** | `0.3297 / 0.3717 / 0.0840` | `0.3674 / 0.5182 / 0.1386` |

### 5D. Sibling Separation on GoEmotions `anger` (`benchmark_split_anger_siblings.json`)

| Architecture | DOF | Locked Test `anger` F1 | Precision / Recall | Sibling-Only FP (`n=17`) | Non-Sibling FP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1_Mono_ZS_Anger` | 1 | `0.40` | `38.5% / 41.7%` | `1/17` (`5.9%`) | `7` |
| `M2_Split_ZS_4Facets` *(no vetoes)* | 2 | `0.25` | `50.0% / 16.7%` | `1/17` (`5.9%`) | `1` |
| **`M3_Split_ZS_4Facets_4SibVetoes`** | 4 | **`0.60`** | **`75.0% / 50.0%`** | **`0/17` (`0.0%`)** | `2` |
| `M4_Mono_Fit_Anger` | 1 | `0.40` | `100.0% / 25.0%` | `0/17` (`0.0%`) | `0` |
| **`M5a_Fit_Clean_SibShared_3DOF`** | 3 | **`0.50`** | **`100.0% / 33.3%`** | **`0/17` (`0.0%`)** | `0` |
| **`M5b_Fit_Clean_3SibPerHead_CV`** | 5 (`sh=0.3`) | **`0.50`** | **`100.0% / 33.3%`** | **`0/17` (`0.0%`)** | `0` |
| **`M6_Hybrid_SplitAnger_CEL`** | 5 | **`0.50`** | **`100.0% / 33.3%`** | **`0/17` (`0.0%`)** | `0` |
