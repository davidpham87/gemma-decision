# Multimodal Caching, Decision Trees, and Why Cached Images Help Pure-Text Classifiers

**Embed text, images, and joint text+image pairs once into `SqliteAssetCache` (default `256d int8`), sweep 132 XGBoost-to-CEL architectures in `1.85 seconds` (`116,358x` faster than naive uncached re-embedding; `2.0x` faster than cached `768d fp32`), and serve bit-exact C99 decision rules at up to `222.0M docs/s` — plus an honest look at when cached training images help a *pure-text* classifier with zero images at test time.**

> **TL;DR Highlights (Verified on `428` Real Multimodal Items: `300` `MMSD2.0` Tweets + `128` `the_cauldron` Conversations)**
> * **Monolithic Zero-Shot Collapses on Hard Multimodal Sarcasm:** Asking a single zero-shot prompt (`mono_zs`) on `MMSD2.0` (`N_test = 70`) scores `51.43%` accuracy (`1.000` recall, `0.507` precision) at Max-F1 and collapses to **`0.0556` F1 (`2.86%` recall)** at High-Precision. A depth-1 `joint_mm` stump compiled to C99 CEL reaches **`80.00%` Acc / `0.7941` F1** in `768d fp32` (`p = 0.00119` vs. `mono_zs`; `+10.0 pp` Acc over `text_only`, `p = 0.248`; `-1.1 pp` val-to-test F1 gap; HP test `P = 0.818` vs. `0.900` for `late_fusion` and `1.000` for `mm_tree_hybrid`) and **`75.71%` Acc / `0.7792` F1** in `256d int8` (**`+21.42 pp` Acc over `text_only`**, nominal exact McNemar `p = 0.00813`, Bonferroni `0.114` across 14 tests; Holm-Bonferroni retains `joint_mm` vs. `mono_zs` `p < 0.005` in both dims).
> * **`116,358x` Faster vs. Uncached Re-Embedding & `6.8x` Smaller SQLite Cache:** Re-embedding `300` items across `3` modalities on every one of `132` XGBoost iterations takes **`59.65 hours`** (`28.29 hours` joint-only). From `SqliteAssetCache`, the entire `132`-config sweep runs in **`3.76 s`** (`768d fp32`) and **`1.85 s`** (`256d int8` default — **`2.0x` faster** than `768d` cache, **`116,358x`** vs. uncached re-embedding), shrinking a standalone `900`-embedding SQLite DB from `3,808.0 KB` to **`560.0 KB`** (**`6.8x`**; the dual-column benchmark DB storing both + 30 option vectors + slabs is `4.47 MB`).
> * **Bit-Exact C99 Serving Faster Than XGBoost C++:** Every transpiled model passes `0`-diff parity vs. `cel-python` and `xgboost.Booster`, running `10,000` docs in **`0.0450 ms` (`222.0M docs/s`)** for `joint_mm (256d)` and **`0.4295 ms` (`23.3M docs/s`)** for 20-tree `mm_tree_hybrid (768d)`.
> * **Plot Twist — Cached Images Help *Pure-Text* Classifiers (Zero Test Images):** Bridging the EmbeddingGemma 2 modality gap (`centroid_l2_gap = 0.23–0.37`) with a 3-line train-only mean shift in the **abundant-image-labels / scarce-text-labels** regime (full cached training images + `k` text labels/class; `32` val texts select L2 `reg`) lifts `256d int8` raw `image_only -> text` on `the_cauldron` from **`87.5%` (`28/32`) to `93.75%` (`30/32`)** (in `768d`, raw already hits `93.75%`; `k=0` `text_only` `25%` is the `1/K` random baseline) and lifts `MMSD2.0` scarce-text F1 by **`+16.1 pp` at `k=4`** (`0.5409 -> 0.7023`). At matched full-train label budget (`k=80`), `768d` moves `70.0% -> 75.7%` naive / `71.4%` centered (`p = 1.0`), while `256d int8` shows a **directional, single-seed lift** from `71.43% -> 80.00%` (`0.7122 -> 0.7993` F1, `p = 0.24`, 95% CI `[-4.3, +20.0 pp]` on `N_test = 70`).

---

## 1. The Multimodal Iteration Tax (and Why `256d int8` SQLite Caching Kills It)

If you have ever built a multimodal classifier — say, detecting sarcasm when a cheerful tweet (*"happy new year, everyone! xoxo"*) is paired with a bleak nihilist meme — you already know the two ways teams waste their week:

1. **Re-running the vision-language encoder during hyperparameter search.** On a 2-vCPU Xeon box, EmbeddingGemma 2 `440M` takes **`316.88 ms/item`** for text, **`2,534.25 ms/item`** for images (`vt=70`), and **`2,571.78 ms/item`** for joint text+image (**`5,422.91 ms/item`** combined, averaged over `5` items). Projecting that to `300` items means **one** uncached pass takes `27.115 minutes`. Sweeping `132` XGBoost tree configurations (`depth x rounds x reg_lambda x feature_set`) would take **`59.652 hours`** across 3 modes (`28.29 hours` joint-only) if you re-embedded on every iteration.
2. **Storing bloated `fp32` vectors everywhere.** A standalone `900`-embedding SQLite store in `768d fp32` takes `3,808.0 KB` (our dual-column benchmark DB storing **both** `768d fp32` + `256d int8` + 30 option vectors + cached slabs is `4.47 MB` / `4,468.0 KB`). Matryoshka truncation + symmetric int8 quantization (`256d int8`) packs the same `900` embeddings into **`560.0 KB`** (**`6.8x` smaller** than `768d fp32`-only), loads a `70`-row test slab in **`0.828 ms`** (`70.0 KB` vs. `210.0 KB`), and cuts the full `132`-iteration sweep to **`1.85 seconds` (`1,845.57 ms`)** — **`2.0x` faster** than cached `768d fp32` (`3.76 s`) and **`116,358.2x` faster** than naive uncached re-embedding.

```text
+------------------------------------------------------------------------------+
|              MULTIMODAL CACHE -> TREE -> C99 CEL ARCHITECTURE                |
+------------------------------------------------------------------------------+
|                                                                              |
|  [Raw Text / Image / Joint] --(once)--> [EmbeddingGemma 2 440M (vt=70)]      |
|                                                |                             |
|                                                v                             |
|  +------------------------------------------------------------------------+  |
|  | SqliteAssetCache (default: 256d int8, 560 KB / 900 vecs, 6.8x smaller) |  |
|  +------------------------------------------------------------------------+  |
|         |                                             |                      |
|         | Path A: Multimodal Trees                    | Path B: Pure-Text    |
|         v                                             v                      |
|  [DatasetBatch] -> [CompiledSchema]         [Train Images: X_img - mu_i+mu_t]|
|   (txt, img, joint + cos_txt_img)            (3-line train-only mean shift)  |
|         |                                             |                      |
|         v                                             v                      |
|  [XGBoost Sweep: 132 configs in 1.85s]      [FittedLinearHead: Text + Imgs]  |
|         |                                             |                      |
|         v                                             v                      |
|  [xgboost_to_cel() -> ParameterizedCEL]     [Pure-Text Test (ZERO images!)]  |
|   -> C99 .so (0-diff, up to 222M docs/s)     (256d ZS: 87.5->93.8%, k=4+16pp)|
+------------------------------------------------------------------------------+
```

![132-Iteration Cache Speedup and Stage-2 C99 vs XGBoost Latency](figures/fig-mm-2-cache-tree-iteration-speedup.png)

| Mode / Storage | `900`-Vec SQLite Size | `132`-Iter Sweep Time | Speedup vs. Uncached 3-Mode (`59.65h`) | Speedup vs. Uncached Joint (`28.29h`) | `70`-Row Slab Load |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uncached 3-Mode (proj.)** | — | `59.652 h` (`27.1m`/pass) | `1x` | — | — |
| **Uncached Joint MM (proj.)** | — | `28.290 h` | — | `1x` | — |
| **`SqliteAssetCache` (`768d fp32`)** | `3,808.0 KB` | **`3.757 s`** (`28.47 ms/iter`) | **`57,151.8x`** | **`27,103.9x`** | `1.006 ms` (`210.0 KB`) |
| **`SqliteAssetCache` (`256d int8`, default)** | **`560.0 KB`** (**`6.8x`**) | **`1.846 s`** (`13.98 ms/iter`) | **`116,358.2x`** | **`55,182.1x`** | **`0.828 ms`** (**`70.0 KB`**) |

---

## 2. Hard Multimodal Sarcasm (`MMSD2.0`, `N = 300`): What Actually Wins?

`MMSD2.0` (`160` train / `70` val / `70` locked test, 50/50 balanced) is deliberately nasty: text alone is often literal (*"amazing. everything about this is amazing."*), and images alone can look completely benign unless juxtaposed with the caption.

We benchmarked `7` tree/schema architectures plus the monolithic zero-shot baseline (`mono_zs`) across both `768d fp32` and `256d int8` on the exact same locked `70`-item test split (`results/benchmark_hard_multimodal_trees.json`):

![MMSD2.0 Locked Test Max-F1, Accuracy, and High-Precision Rescue](figures/fig-mm-1-sarcasm-modalities-and-trees.png)

### 2.1 Complete Locked-Test Scoreboard (`N_test = 70`, `768d fp32` & `256d int8`)

| Model (`dim / dtype`) | Params (`d / T / L2`) | Val Max-F1 (Acc) | Test Max-F1 | Test Acc | Test Prec / Rec | Test High-Prec F1 (P / R) | C99 `10k` ms (`M docs/s`) | XGB `10k` ms (`M docs/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mono_zs` (`768d fp32`) | Zero-shot 1-Q | 0.6731 (51.4%) | 0.6731 | 51.43% | 0.507 / 1.000 | **0.0556** (1.00 / 0.03) | — | — |
| `text_only` (`768d fp32`) | `d=3, T=20, L2=2` | 0.7500 (74.3%) | 0.7123 | 70.00% | 0.684 / 0.743 | **0.0541** (0.50 / 0.03) | `0.3405` (`29.4M`) | `0.4840` (`20.7M`) |
| `image_only` (`768d fp32`) | `d=3, T=20, L2=2` | 0.7945 (78.6%) | 0.6571 | 65.71% | 0.657 / 0.657 | 0.2500 (0.46 / 0.17) | `0.3372` (`29.7M`) | `0.4547` (`22.0M`) |
| `mm_tree_zs` (`768d fp32`) | `d=2, T=5, L2=15` | 0.7317 (68.6%) | 0.6286 | 62.86% | 0.629 / 0.629 | 0.6061 (0.65 / 0.57) | `0.0991` (`100.9M`) | `0.3425` (`29.2M`) |
| `late_fusion_linear` (`768d fp32`) | `d=3, T=20, L2=15` | **0.8500** (82.9%) | 0.7500 | 71.43% | 0.667 / 0.857 | 0.6545 (0.90 / 0.51) | `0.1113` (`89.8M`) | `0.4705` (`21.3M`) |
| `mm_tree_hybrid` (`768d fp32`) | `d=2, T=20, L2=5` | **0.8500** (82.9%) | 0.7529 | 70.00% | 0.640 / 0.914 | 0.3721 (**1.00** / 0.23) | `0.4295` (`23.3M`) | `0.6534` (`15.3M`) |
| `raw_emb_xgb` (`768d fp32`) | `d=3, T=20, L2=2` | 0.7945 (78.6%) | 0.7397 | 72.86% | 0.711 / 0.771 | 0.6182 (0.85 / 0.49) | `1.9871` (`5.0M`) | `4.2685` (`2.3M`) |
| **`joint_mm` (`768d fp32`)** | `d=1, T=20, L2=2` | 0.8056 (80.0%) | **0.7941** | **80.00%** | **0.818** / 0.771 | **0.7941** (0.82 / 0.77) | **`0.0504` (`198.2M`)** | `0.3461` (`28.9M`) |
| `mono_zs` (`256d int8`) | Zero-shot 1-Q | 0.6931 (55.7%) | 0.6600 | 51.43% | 0.508 / 0.943 | **0.0556** (1.00 / 0.03) | — | — |
| `text_only` (`256d int8`) | `d=3, T=20, L2=2` | 0.7045 (62.9%) | 0.6279 | 54.29% | 0.529 / 0.771 | **0.0541** (0.50 / 0.03) | `0.3495` (`28.6M`) | `0.5216` (`19.2M`) |
| `image_only` (`256d int8`) | `d=2, T=20, L2=15` | 0.8108 (80.0%) | 0.7714 | 77.14% | 0.771 / 0.771 | 0.5283 (0.78 / 0.40) | `0.2469` (`40.5M`) | `0.6181` (`16.2M`) |
| `mm_tree_zs` (`256d int8`) | `d=3, T=5, L2=15` | 0.7391 (65.7%) | 0.6047 | 51.43% | 0.510 / 0.743 | 0.4444 (0.63 / 0.34) | `0.1556` (`64.3M`) | `0.3602` (`27.8M`) |
| `late_fusion_linear` (`256d int8`) | `d=1, T=20, L2=2` | 0.7674 (71.4%) | 0.7229 | 67.14% | 0.625 / 0.857 | **0.6667** (0.80 / 0.57) | `0.1707` (`58.6M`) | `0.3410` (`29.3M`) |
| `mm_tree_hybrid` (`256d int8`) | `d=4, T=30, L2=2` | **0.8205** (80.0%) | 0.6571 | 65.71% | 0.657 / 0.657 | 0.5185 (0.74 / 0.40) | `0.8174` (`12.2M`) | `0.8865` (`11.3M`) |
| `raw_emb_xgb` (`256d int8`) | `d=2, T=5, L2=2` | 0.7692 (74.3%) | 0.7568 | 74.29% | 0.718 / 0.800 | 0.5769 (0.88 / 0.43) | `0.1769` (`56.5M`) | `1.5223` (`6.6M`) |
| **`joint_mm` (`256d int8`)** | `d=1, T=20, L2=2` | 0.7901 (75.7%) | **0.7792** | **75.71%** | 0.714 / **0.857** | 0.5769 (**0.88** / 0.43) | **`0.0450` (`222.0M`)** | `0.3587` (`27.9M`) |

Every single C99 CEL model above has **`parity_ok: true` (`0` mismatches out of `70` test items)** against both `cel-python` and `xgboost.Booster`.

### 2.2 Paired Bootstrap 95% CIs & Exact McNemar Significance

With `N_test = 70`, reporting point estimates without confidence intervals is how teams fool themselves. Here is the full paired significance table:

| Comparison (`dim / dtype`) | `delta_f1` `[95% CI]` | `delta_acc` `[95% CI]` | `P_boot(delta_F1 > 0)` | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| `joint_mm` vs. `mono_zs` (`768d fp32`) | `+0.1210` `[-0.0043, +0.2420]` | **`+0.2857`** `[+0.1286, +0.4286]` | `0.9690` | **`0.001193`** |
| `joint_mm` vs. `image_only` (`768d fp32`) | **`+0.1370`** `[+0.0297, +0.2551]` | **`+0.1429`** `[+0.0429, +0.2571]` | `0.9945` | **`0.021271`** |
| `joint_mm` vs. `text_only` (`768d fp32`) | `+0.0818` `[-0.0649, +0.2249]` | `+0.1000` `[-0.0429, +0.2429]` | `0.8615` | `0.247789` |
| `mm_tree_hybrid` vs. `mono_zs` (`768d fp32`) | **`+0.0798`** `[+0.0039, +0.1511]` | **`+0.1857`** `[+0.0714, +0.2857]` | `0.9820` | **`0.004425`** |
| `joint_mm` vs. `text_only` (`256d int8`) | **`+0.1513`** `[+0.0352, +0.2781]` | **`+0.2142`** `[+0.0714, +0.3571]` | `0.9940` | **`0.008130`** |
| `joint_mm` vs. `mono_zs` (`256d int8`) | **`+0.1192`** `[+0.0142, +0.2202]` | **`+0.2428`** `[+0.1000, +0.3714]` | `0.9840` | **`0.001514`** |
| `mm_tree_hybrid` vs. `image_only` (`256d int8`) | `-0.1143` `[-0.2353, -0.0138]` | `-0.1143` `[-0.2143, -0.0286]` | `0.0110` | `0.057373` |

*Multiple-testing & target-precision note:* Across all `14` McNemar comparisons in `results/benchmark_hard_multimodal_trees.json`, Holm-Bonferroni retains `joint_mm` vs. `mono_zs` (`p < 0.005` in both `768d` and `256d`), whereas `256d` `joint_mm` vs. `text_only` is nominal `p = 0.00813` (Bonferroni `0.114`) and `768d` `joint_mm` vs. `text_only` is `p = 0.248`. At High-Precision (`P >= 0.85` val target), `joint_mm` (`768d`) reaches `P = 0.818` on test (just shy of `0.85`), while `late_fusion_linear` hits `P = 0.900` (`0.6545` F1) and `mm_tree_hybrid` hits `P = 1.000` (`0.3721` F1).

### 2.3 Real Error Analysis: Where Joint Multimodal Wins (and Where Both Still Fail)

Inspecting the locked `MMSD2.0` test predictions (`fp32_768d`) shows *why* text-only fails and why depth-1 `joint_mm` stumps beat 19-feature trees:

* **Text-only false alarms rescued by `joint_mm` (`txt_fail_joint_win`, 6 items):**
  * `mmsd_test_0_14` (`y=0`, non-sarcastic): `"amazing . everything about this is amazing ."` — Text-only sees pure hyperbole and flags sarcasm (`pred=1`); `joint_mm` sees the genuine photo and clears it (`pred=0`).
  * `mmsd_test_0_15` (`y=0`): `"i couldn 't resist ! ! ! # loadsoffun <user> ..."` — Text-only flags exclamation spam (`pred=1`); `joint_mm` clears it (`pred=0`).
  * `mmsd_test_0_08` (`y=0`): `"ehehehehe yeeees riding bull machine mccreed color sketches . i am sooo not sorry * runs away *"` — Text-only triggers (`pred=1`); `joint_mm` clears it (`pred=0`).
* **Sarcasm rescued by `mm_tree_hybrid` (`txt_fail_hybrid_win`, 6 items):**
  * `mmsd_test_1_00` (`y=1`, sarcastic): `"happy new year , everyone ! xoxo # year2016 # partyhard # nihilistmemes"` — Text-only misses it (`pred=0`); `mm_tree_hybrid` catches the nihilist meme incongruity (`pred=1`).
  * `mmsd_test_1_02` (`y=1`): `"so sorry sorry # tomhiddleston # judgementaltom # hateusbecausetheyaintus # stupidity"` — Text-only misses (`pred=0`); `mm_tree_hybrid` catches (`pred=1`).
* **Where BOTH `text_only` and `joint_mm` fail (`both_fail`, 4 items):**
  * `mmsd_test_1_09` (`y=1`): `"i went to the eiffel tower and all i got was a crummy case of ptsd # heights # paris2016"` — Dry deadpan humor where both miss (`pred=0`).
  * `mmsd_test_0_01` (`y=0`): `"will smith is the cause of all traffic in this city . # celebrityciting"` — Playful exaggeration about a movie shoot/billboard that both models misread as sarcasm (`pred=1`).

> **Why did `mm_tree_hybrid` overfit while `joint_mm` generalized cleanly (F1-to-F1)?**
> `mm_tree_hybrid` feeds `19` features (`oof_txt`, `oof_img`, `oof_joint_mm`, `cos_txt_img`, `exag_x_incongruity`, plus `14` zero-shot sub-questions) into depth-2..4 trees tuned on only `70` validation rows. Comparing strictly **F1-to-F1**, `mm_tree_hybrid` climbs to `0.8500` val F1 (`768d`) and `0.8205` (`256d`) — then drops **`-9.7 pp`** (`0.8500 -> 0.7529` in `768d`) and **`-16.3 pp`** (`0.8205 -> 0.6571` in `256d`) on locked test (even depth-1 `late_fusion_linear` in `256d` dropped `-4.5 pp` F1, `0.7674 -> 0.7229`). Meanwhile, `joint_mm` (`max_depth=1`, `20` stumps on `oof_joint_mm`) loses only **`-1.1 pp` F1** (`0.8056 -> 0.7941` in `768d`, `0.7901 -> 0.7792` in `256d`, `0.0 pp` Acc gap) and runs at **`198.2M – 222.0M docs/s`**. Lesson: when `N_val < 150`, keep both tree depth (`1`) and feature count small!

---

## 3. Wait — Can Cached Images Actually Improve a *Pure-Text* Classifier (Zero Images at Test Time)?

Suppose you have paired `(text, image)` data in your **training cache** (product photos + listings, memes + captions, support screenshots + tickets), but at **test time** you only receive raw text — **zero images**. Can those cached training images still make your pure-text linear head smarter?

**Yes — if you fix the modality gap first.**

### 3.1 The Modality Gap Geometry (Measured on Train Only)

Even in a shared 768-dim (or 256-dim) contrastive space, text and image embeddings live in two slightly offset cones (`results/benchmark_images_help_text.json`):

| Dataset (`dim`) | `centroid_l2_gap` `||mu_txt - mu_img||_2` | `matched_cos_mean` | `unmatched_cos_mean` | Separation Margin |
| :--- | :---: | :---: | :---: | :---: |
| `the_cauldron` (`768d fp32`) | `0.3653` | `0.7767` | `0.7003` | `+0.0764` |
| `the_cauldron` (`256d int8`) | `0.3556` | `0.7927` | `0.7137` | `+0.0790` |
| `MMSD2.0` (`768d fp32`) | `0.2404` | `0.7486` | `0.6972` | `+0.0514` |
| `MMSD2.0` (`256d int8`) | `0.2325` | `0.7626` | `0.7101` | `+0.0525` |

Because `centroid_l2_gap` is `0.23–0.37`, naively dumping image vectors into a text classifier's training set shifts the bias term and confuses low-shot decision boundaries.

### 3.2 The 3-Line Train-Only Modality Mean-Centering Fix

Using **only** the training split centroids `mu_img_tr` and `mu_txt_tr` (zero test-set leakage):

```python
mu_txt_tr = np.mean(X_txt_tr, axis=0)
mu_img_tr = np.mean(X_img_tr, axis=0)
X_img_aligned = normalize_l2(X_img_tr - mu_img_tr + mu_txt_tr)
```

We also compared **LUPI Teacher-Student Distillation** (`lupi_distilled_text_student`), where a multimodal teacher trained on `(text + image)` generates soft probability targets for a pure-text student.

![Cached Training Images Improve Pure-Text Classifiers](figures/fig-mm-3-images-for-text-classifiers.png)

### 3.3 Empirical Results: Pure-Text Test Queries (Zero Images at Test Time)

In all `k < full` curves below, we model the **abundant-image-labels / scarce-text-labels** regime: the pooled heads train on the full cached training image bank (`64` on `the_cauldron`, `160` on `MMSD2.0`) plus `k` labeled texts per class, while `32` (`the_cauldron`) or `70` (`MMSD2.0`) validation texts select L2 `reg` and `w_img`. At `k = 0`, `text_only` reports the theoretical `1/K` random baseline (`25.00%` / `0.5000`).

#### Regime B1: `the_cauldron` (`N = 128`, 4-Class: `chartqa` / `docvqa` / `ai2d` / `aokvqa`)

| `k_text` / class | `text_only` (`768d` Acc) | `image_only -> text` (`768d` Raw / Centered) | `centered_text + images` (`768d` Acc) | `text_only` (`256d` Acc) | `centered_text + images` (`256d` Acc) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0` (Zero text!)** | `25.00%` | **`93.75%` / `93.75%`** | **`93.75%`** | `25.00%` | **`93.75%`** *(raw `87.50%`)* |
| `1` | `80.62%` | `93.75%` / `93.75%` | **`96.88%`** (`+16.3 pp`) | `83.12%` | **`94.38%`** (`+11.3 pp`) |
| `2` | `88.75%` | `93.75%` / `93.75%` | **`97.50%`** (`+8.8 pp`) | `89.38%` | **`94.38%`** (`+5.0 pp`) |
| `4` | `95.00%` | `93.75%` / `93.75%` | **`97.50%`** (`+2.5 pp`) | `93.13%` | **`94.38%`** (`+1.3 pp`) |
| `8` | `98.13%` | `93.75%` / `93.75%` | **`98.75%`** | `96.88%` | **`98.75%`** |
| `16` | `100.00%` | `93.75%` / `93.75%` | `100.00%` | `96.88%` | `96.88%` |

Notice the `768d` vs. `256d int8` contrast at `k = 0`: in `768d`, raw `image_only -> text` already scores **`93.75%` (`30/32`)** so centering adds `0` there; in `256d int8`, raw `image_only -> text` drops to `87.50%` (`28/32`), and 3-line train-only mean-centering lifts it back to **`93.75%` (`30/32`, `+2` items)**.

#### Regime B2: `MMSD2.0` (`N = 300`, Binary Sarcasm, Pure-Text Test)

| `k_text` / class | `text_only` (`768d` F1) | `centered_text + images` (`768d` F1) | `naive_text + images` (`768d` F1) | `text_only` (`256d` Acc / F1) | `centered_text + images` (`256d` Acc / F1) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0`** | `0.5000` | **`0.6847`** (`+18.5 pp`) | `0.6681` | `50.0% / 0.5000` | **`71.43% / 0.7133`** |
| **`4`** | `0.5409` | **`0.7023`** (**`+16.1 pp`**) | `0.6732` | `56.9% / 0.5491` | **`70.29% / 0.7021`** |
| `8` | `0.5754` | **`0.6884`** (`+11.3 pp`) | `0.6639` | `60.6% / 0.6011` | **`68.29% / 0.6817`** |
| `16` | `0.7021` | **`0.7248`** (`+2.3 pp`) | `0.6962` | `70.3% / 0.7020` | **`72.86% / 0.7282`** |
| `40` | `0.7356` | **`0.7566`** (`+2.1 pp`) | `0.7708` | `70.9% / 0.7071` | **`77.43% / 0.7723`** |
| **`80`** | `0.6999` | `0.7143` (`+1.4 pp`) | **`0.7571`** (`+5.7 pp`) | `71.43% / 0.7122` | **`80.00% / 0.7993`** |

### 3.4 Honest Boundaries (Don't Oversell This)

1. **Wide confidence intervals & directional `k = 80` lifts at `N_test = 70`:** At the matched full-train label budget (`k = 80` on `MMSD2.0`), `768d` moves `70.0% -> 75.7%` naive (`delta_f1 = +0.0564` `[-0.0166, +0.1369]`, `mcnemar p = 0.21875`) and `71.4%` centered (`p = 1.0`). In `256d int8`, `centered_text_plus_images vs. text_only` (`71.43% -> 80.00%` Acc, `0.7122 -> 0.7993` F1) is a **directional, single-seed lift** (`delta_acc = +0.0857`, 95% CI `[-4.3, +20.0 pp]`, `mcnemar p = 0.237885`; `delta_f1 = +0.1004` `[-0.0460, +0.2496]`, `p_boot = 0.9135`). The scarce-text / abundant-image regime (`k = 0..8`) is where cached images provide the largest directional F1 gains.
2. **If sarcasm lives *only* in the unseen photo, pure text still hits a ceiling.** On `the_cauldron`, `text_only` reaches `100%` by `k = 16` because the text questions alone encode domain vocabulary; on `MMSD2.0`, some test tweets are genuinely literal without their photo.
3. **LUPI distillation (`lupi_distilled_text_student`) trails direct mixing** (`0.7285` vs. `0.7571` naive mixing in `768d` at `k = 80`; `0.5530` vs. `0.7023` centered in `768d` at `k = 4`; and `0.7122` vs. `0.7993` centered in `256d` at `k = 80`) because the teacher's soft targets still only project onto what the linear text student can represent. Direct mean-centered embedding mixing is simpler and stronger.

---

## 4. Reproducible Library Snippets & CLI Commands

### 4.1 Cache Once (`256d int8` Default) -> Train Trees -> Serve C99 CEL

```python
from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    ParameterizedCEL,
    SqliteAssetCache,
    xgboost_to_cel,
)

# 1. Embed & cache once into SQLite (default: embedding_dim=256, embedding_dtype="int8")
with SqliteAssetCache("data/mmsd2_300/mmsd2_cache.sqlite") as cache:
    with GemmaEmbedder("models/embeddinggemma-2-text-vision-440m.litertlm") as emb:
        schema = CompiledSchema.compile(
            {
                "exaggeration": ContrastQuestion("Over-the-top hyperbolic praise.", "Calm literal statement."),
                "img_celebration": ContrastQuestion("Happy smiling celebration photo.", "Neutral or broken scene."),
            },
            embedder=emb,
        )
        res_tr, _ = schema.evaluate(train_items, cache, embedder=emb, dim=256, use_int8=True)

# 2. Train shallow XGBoost on schema scores (13.98 ms/iter in 256d int8) & transpile to C99
cel_expr, base_margin = xgboost_to_cel(booster, feature_names=feat_names)
cel = ParameterizedCEL(cel_expr, param_map_name="op")
cel.compile_c()
mat = cel.pack_score_matrix(test_features_dict)
preds = cel.eval_c_matrix(mat, {"t_score": best_t})  # 0-diff C99 .so, up to 222M docs/s
```

### 4.2 Reproduce All Benchmarks & Blog Figures

```bash
# Run the full MMSD2.0 + the_cauldron benchmark suite (reads cached SQLite DBs)
python3 scripts/benchmark_hard_multimodal_trees.py

# Regenerate all 3 publication figures in docs/figures/
python3 scripts/plot_multimodal_blog_figures.py
```
