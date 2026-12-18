# Multimodal Caching, Decision Trees, and Why Cached Images Help Text Classifiers

**Cache each text, image, and joint pair once in `SqliteAssetCache` (default `256d int8`). Sweep 132 XGBoost-to-CEL trees in `1.85 seconds` — `116,358x` faster than uncached re-embedding and `2.0x` faster than cached `768d fp32`. Serve bit-exact C99 rules at up to `222.0M docs/s`, and learn when cached images even help a pure-text classifier.**

> **TL;DR Highlights (Verified on `428` Real Items: `300` `MMSD2.0` Tweets + `128` `the_cauldron` Items)**
> * **Monolithic Zero-Shot Stumbles on Multimodal Sarcasm:** One zero-shot prompt (`mono_zs`) scores `51.43%` accuracy (`1.000` recall, `0.507` precision) on `MMSD2.0` (`N_test = 70`). At High-Precision, it drops to **`0.0556` F1 (`2.86%` recall)**. A depth-1 `joint_mm` stump reaches **`80.00%` Acc (`0.7941` F1)** in `768d fp32`, beating `mono_zs` (`p = 0.00119`) and topping `text_only` by `+10.0 pp` Acc (`p = 0.248`). Its val-to-test F1 gap is `-1.1 pp`, and High-Precision reaches `P = 0.818` (`late_fusion` hits `0.900`, `mm_tree_hybrid` hits `1.000`). In `256d int8`, `joint_mm` hits **`75.71%` Acc (`0.7792` F1)** — **`+21.42 pp`** over `text_only` (nominal `p = 0.00813`, Bonferroni `0.114` across 14 tests). Holm-Bonferroni keeps `joint_mm` vs. `mono_zs` (`p < 0.005`) in both precisions.
> * **`116,358x` Faster Sweeps and a `6.8x` Smaller Cache:** Re-embedding `300` items across `3` modes for `132` tree runs takes **`59.65 hours`** (`28.29 hours` joint-only). Reading from `SqliteAssetCache` finishes all `132` runs in **`3.76 s`** (`768d fp32`) and **`1.85 s`** (default `256d int8`). That makes `256d int8` **`2.0x` faster** than `768d` cache and **`116,358x`** faster than uncached sweeps. It shrinks a `900`-embedding DB from `3,808.0 KB` to **`560.0 KB`** (`6.8x`). Our dual-column DB holds both specs, 30 option vectors, and slabs (`4.47 MB`).
> * **Bit-Exact C99 Serving Beats XGBoost C++:** Every transpiled model passes `0`-diff parity vs. `cel-python` and `xgboost.Booster`. C99 scores `10,000` docs in **`0.0450 ms` (`222.0M docs/s`)** for `joint_mm (256d)` and **`0.4295 ms` (`23.3M docs/s`)** for `mm_tree_hybrid (768d)`.
> * **Plot Twist — Cached Images Help Pure-Text Classifiers:** A 3-line train-only mean shift bridges the modality gap (`centroid_l2_gap = 0.23–0.37`). We test the **abundant-image-labels / scarce-text-labels** setup: full cached training images plus `k` labeled texts per class, with `32` val texts picking `reg`. On `the_cauldron`, `256d` `image_only -> text` rises from **`87.5%` (`28/32`) to `93.75%` (`30/32`)**. In `768d`, raw already scores `93.75%`, and `k = 0` `text_only` (`25%`) is the `1/K` baseline. On `MMSD2.0`, scarce-text F1 rises **`+16.1 pp` at `k = 4`** (`0.5409 -> 0.7023`). At full `k = 80` text labels, `768d` shifts `70.0% -> 75.7%` naive / `71.4%` centered (`p = 1.0`). In `256d int8`, we see a directional single-seed lift from `71.43% -> 80.00%` (`0.7122 -> 0.7993` F1, `p = 0.24`, 95% CI `[-4.3, +20.0 pp]` on `N_test = 70`).

---

## 1. The 60-Hour Tax (And How `256d int8` SQLite Kills It)

Picture trying to spot sarcasm in a cheerful tweet (*"happy new year, everyone! xoxo"*) pasted under a bleak nihilist meme. Read the text alone and you miss the joke. Most multimodal teams lose their week to two avoidable traps:

1. **Re-running the vision-language encoder on every tree tweak.** On 2 Xeon vCPUs, EmbeddingGemma 2 `440M` takes **`316.88 ms/item`** for text and **`2,534.25 ms/item`** for images (`vt=70`). Joint text+image takes **`2,571.78 ms/item`**, averaging **`5,422.91 ms/item`** combined across `5` items. One cold pass over `300` items takes `27.115 minutes`. Sweeping `132` XGBoost configs (`depth × rounds × reg_lambda × feature_set`) would burn **`59.652 hours`** across 3 modes (`28.29 hours` joint-only). That is two and a half days of fan noise just to learn your tree depth was wrong.
2. **Storing bloated `fp32` vectors everywhere.** A standalone `900`-embedding SQLite store in `768d fp32` takes `3,808.0 KB`. Our dual-column DB holds both specs, 30 option vectors, and slabs (`4.47 MB` / `4,468.0 KB`). Quantizing to `256d int8` packs those `900` vectors into **`560.0 KB`** (**`6.8x` smaller**). It loads a `70`-row slab in **`0.828 ms`** (`70.0 KB` vs. `210.0 KB`). It finishes all `132` tree sweeps in **`1.85 seconds`** (`1,845.57 ms`). That beats cached `768d fp32` (`3.76 s`) by **`2.0x`**, and beats uncached sweeps by **`116,358.2x`**. Your laptop stops acting like a space heater with an opinion on irony.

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

## 2. Hard Multimodal Sarcasm (`MMSD2.0`, `N = 300`): Why Boring Stumps Win

`MMSD2.0` (`160` train, `70` val, `70` locked test, 50/50 split) strips `#sarcasm` tags and hides irony in image-caption clashes. Literal lines like *"amazing. everything about this is amazing."* look sarcastic only next to the photo.

Ask a monolithic zero-shot prompt (`mono_zs`) for sarcasm, and it scores `51.43%` accuracy at Max-F1 and `0.0556` F1 (`1/35` recall) at High-Precision. A coin flip hits roughly the same accuracy, without 440M weights or an XNNPACK cache.

We tested `7` cached models plus `mono_zs` across both `768d fp32` and `256d int8` on the exact same `70`-item test split (`results/benchmark_hard_multimodal_trees.json`):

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

Every C99 CEL model above passes `parity_ok: true` (`0` mismatches out of `70` test items) against `cel-python` and `xgboost.Booster`.

### 2.2 Paired Bootstrap 95% CIs & Exact McNemar Significance

Point scores on `N_test = 70` can fool you fast. Check the full paired uncertainty table below:

| Comparison (`dim / dtype`) | `delta_f1` `[95% CI]` | `delta_acc` `[95% CI]` | `P_boot(delta_F1 > 0)` | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| `joint_mm` vs. `mono_zs` (`768d fp32`) | `+0.1210` `[-0.0043, +0.2420]` | **`+0.2857`** `[+0.1286, +0.4286]` | `0.9690` | **`0.001193`** |
| `joint_mm` vs. `image_only` (`768d fp32`) | **`+0.1370`** `[+0.0297, +0.2551]` | **`+0.1429`** `[+0.0429, +0.2571]` | `0.9945` | **`0.021271`** |
| `joint_mm` vs. `text_only` (`768d fp32`) | `+0.0818` `[-0.0649, +0.2249]` | `+0.1000` `[-0.0429, +0.2429]` | `0.8615` | `0.247789` |
| `mm_tree_hybrid` vs. `mono_zs` (`768d fp32`) | **`+0.0798`** `[+0.0039, +0.1511]` | **`+0.1857`** `[+0.0714, +0.2857]` | `0.9820` | **`0.004425`** |
| `joint_mm` vs. `text_only` (`256d int8`) | **`+0.1513`** `[+0.0352, +0.2781]` | **`+0.2142`** `[+0.0714, +0.3571]` | `0.9940` | **`0.008130`** |
| `joint_mm` vs. `mono_zs` (`256d int8`) | **`+0.1192`** `[+0.0142, +0.2202]` | **`+0.2428`** `[+0.1000, +0.3714]` | `0.9840` | **`0.001514`** |
| `mm_tree_hybrid` vs. `image_only` (`256d int8`) | `-0.1143` `[-0.2353, -0.0138]` | `-0.1143` `[-0.2143, -0.0286]` | `0.0110` | `0.057373` |

*Multiple-testing and target-precision note:* Across all `14` McNemar tests in `results/benchmark_hard_multimodal_trees.json`, Holm-Bonferroni keeps `joint_mm` vs. `mono_zs` (`p < 0.005` in both `768d` and `256d`). By contrast, `256d` `joint_mm` vs. `text_only` is nominal `p = 0.00813` (Bonferroni `0.114`). In `768d`, `joint_mm` vs. `text_only` sits at `p = 0.248`. At High-Precision (`P >= 0.85` val target), `joint_mm` (`768d`) scores `P = 0.818` on test (`late_fusion_linear` hits `0.900` / `0.6545` F1; `mm_tree_hybrid` hits `1.000` / `0.3721` F1).

### 2.3 Real Error Analysis: Where Joint Inputs Win (and Where Both Miss)

Real predictions on locked `MMSD2.0` test tweets (`fp32_768d`) show why `text_only` fails and why simple stumps hold up:

* **Text-only false alarms fixed by `joint_mm` (`txt_fail_joint_win`, 6 items):**
  * `mmsd_test_0_14` (`y=0`): `"amazing . everything about this is amazing ."` — `text_only` flags pure praise as sarcastic (`pred=1`). `joint_mm` checks the genuine photo and clears it (`pred=0`).
  * `mmsd_test_0_15` (`y=0`): `"i couldn 't resist ! ! ! # loadsoffun <user> ..."` — `text_only` trips on exclamation spam (`pred=1`). `joint_mm` clears it (`pred=0`).
  * `mmsd_test_0_08` (`y=0`): `"ehehehehe yeeees riding bull machine mccreed color sketches . i am sooo not sorry * runs away *"` — `text_only` fires (`pred=1`). `joint_mm` clears it (`pred=0`).
* **Sarcasm caught by `mm_tree_hybrid` (`txt_fail_hybrid_win`, 6 items):**
  * `mmsd_test_1_00` (`y=1`): `"happy new year , everyone ! xoxo # year2016 # partyhard # nihilistmemes"` — `text_only` misses the irony (`pred=0`). `mm_tree_hybrid` spots the nihilist meme clash (`pred=1`).
  * `mmsd_test_1_02` (`y=1`): `"so sorry sorry # tomhiddleston # judgementaltom # hateusbecausetheyaintus # stupidity"` — `text_only` misses (`pred=0`). `mm_tree_hybrid` catches (`pred=1`).
* **Where both `text_only` and `joint_mm` fail (`both_fail`, 4 items):**
  * `mmsd_test_1_09` (`y=1`): `"i went to the eiffel tower and all i got was a crummy case of ptsd # heights # paris2016"` — Deadpan humor fools both models (`pred=0`).
  * `mmsd_test_0_01` (`y=0`): `"will smith is the cause of all traffic in this city . # celebrityciting"` — Both models read playful exaggeration as sarcasm (`pred=1`).

> **Why did `mm_tree_hybrid` overfit while `joint_mm` held steady (F1-to-F1)?**
> `mm_tree_hybrid` feeds `19` features (`oof_txt`, `oof_img`, `oof_joint_mm`, `cos_txt_img`, `exag_x_incongruity`, plus `14` zero-shot checks) into depth-2..4 trees tuned on `70` val rows. On val, it hits `0.8500` F1 (`768d`) and `0.8205` (`256d`). On test, it drops **`-9.7 pp`** (`0.8500 -> 0.7529`) in `768d` and **`-16.3 pp`** (`0.8205 -> 0.6571`) in `256d`. It aced the practice quiz and bombed the final. Even depth-1 `late_fusion_linear` (`256d`) dropped `-4.5 pp` (`0.7674 -> 0.7229`). Meanwhile, `joint_mm` (`max_depth=1` stumps on `oof_joint_mm`) loses just **`-1.1 pp` F1** (`0.8056 -> 0.7941` in `768d`, `0.7901 -> 0.7792` in `256d`) at `198.2M – 222.0M docs/s`. When `N_val < 150`, keep both tree depth (`1`) and feature count small.

---

## 3. Plot Twist: Can Cached Images Help a *Pure-Text* Classifier?

Suppose your training cache holds paired `(text, image)` rows: product shots with listings, or support screenshots with tickets. At test time, however, your API receives **zero images** — only raw text. Can cached training images still help your pure-text linear head?

**Yes — once you introduce the two sides of the room.**

### 3.1 The Modality Gap Geometry (Measured on Train Only)

Even in one shared embedding space, text and image vectors stand in separate corners (`results/benchmark_images_help_text.json`):

| Dataset (`dim`) | `centroid_l2_gap` `||mu_txt - mu_img||_2` | `matched_cos_mean` | `unmatched_cos_mean` | Separation Margin |
| :--- | :---: | :---: | :---: | :---: |
| `the_cauldron` (`768d fp32`) | `0.3653` | `0.7767` | `0.7003` | `+0.0764` |
| `the_cauldron` (`256d int8`) | `0.3556` | `0.7927` | `0.7137` | `+0.0790` |
| `MMSD2.0` (`768d fp32`) | `0.2404` | `0.7486` | `0.6972` | `+0.0514` |
| `MMSD2.0` (`256d int8`) | `0.2325` | `0.7626` | `0.7101` | `+0.0525` |

That `0.23–0.37` gap shifts the bias term when you mix raw images into text training data. Low-shot boundaries absorb the offset and drift.

### 3.2 Three Lines to Fix the Modality Gap

Compute both centroids on the training split only (`mu_img_tr` and `mu_txt_tr`) so test data never leaks:

```python
mu_txt_tr = np.mean(X_txt_tr, axis=0)
mu_img_tr = np.mean(X_img_tr, axis=0)
X_img_aligned = normalize_l2(X_img_tr - mu_img_tr + mu_txt_tr)
```

We also tested **LUPI Teacher-Student Distillation** (`lupi_distilled_text_student`). A multimodal teacher fits `(text + image)` and writes soft targets for a pure-text student.

![Cached Training Images Improve Pure-Text Classifiers](figures/fig-mm-3-images-for-text-classifiers.png)

### 3.3 Empirical Results: Pure-Text Test Queries (Zero Images at Test Time)

All `k < full` curves below test the **abundant-image-labels / scarce-text-labels** setup. Each pooled head trains on all cached training images (`64` on `the_cauldron`, `160` on `MMSD2.0`) plus `k` labeled texts per class. Then `32` (`the_cauldron`) or `70` (`MMSD2.0`) val texts pick L2 `reg` and `w_img`. At `k = 0`, `text_only` reports the theoretical `1/K` random baseline (`25.00%` / `0.5000`).

#### Regime B1: `the_cauldron` (`N = 128`, 4-Class: `chartqa` / `docvqa` / `ai2d` / `aokvqa`)

| `k_text` / class | `text_only` (`768d` Acc) | `image_only -> text` (`768d` Raw / Centered) | `centered_text + images` (`768d` Acc) | `text_only` (`256d` Acc) | `centered_text + images` (`256d` Acc) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0` (Zero text!)** | `25.00%` | **`93.75%` / `93.75%`** | **`93.75%`** | `25.00%` | **`93.75%`** *(raw `87.50%`)* |
| `1` | `80.62%` | `93.75%` / `93.75%` | **`96.88%`** (`+16.3 pp`) | `83.12%` | **`94.38%`** (`+11.3 pp`) |
| `2` | `88.75%` | `93.75%` / `93.75%` | **`97.50%`** (`+8.8 pp`) | `89.38%` | **`94.38%`** (`+5.0 pp`) |
| `4` | `95.00%` | `93.75%` / `93.75%` | **`97.50%`** (`+2.5 pp`) | `93.13%` | **`94.38%`** (`+1.3 pp`) |
| `8` | `98.13%` | `93.75%` / `93.75%` | **`98.75%`** | `96.88%` | **`98.75%`** |
| `16` | `100.00%` | `93.75%` / `93.75%` | `100.00%` | `96.88%` | `96.88%` |

Notice what happens at `k = 0`. In `768d`, raw `image_only -> text` already scores **`93.75%` (`30/32`)**, so mean-centering adds `0`. In `256d int8`, raw `image_only -> text` drops to `87.50%` (`28/32`), and our 3-line shift lifts it back to **`93.75%` (`30/32`, `+2` items)**.

#### Regime B2: `MMSD2.0` (`N = 300`, Binary Sarcasm, Pure-Text Test)

| `k_text` / class | `text_only` (`768d` F1) | `centered_text + images` (`768d` F1) | `naive_text + images` (`768d` F1) | `text_only` (`256d` Acc / F1) | `centered_text + images` (`256d` Acc / F1) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0`** | `0.5000` | **`0.6847`** (`+18.5 pp`) | `0.6681` | `50.0% / 0.5000` | **`71.43% / 0.7133`** |
| **`4`** | `0.5409` | **`0.7023`** (**`+16.1 pp`**) | `0.6732` | `56.9% / 0.5491` | **`70.29% / 0.7021`** |
| `8` | `0.5754` | **`0.6884`** (`+11.3 pp`) | `0.6639` | `60.6% / 0.6011` | **`68.29% / 0.6817`** |
| `16` | `0.7021` | **`0.7248`** (`+2.3 pp`) | `0.6962` | `70.3% / 0.7020` | **`72.86% / 0.7282`** |
| `40` | `0.7356` | **`0.7566`** (`+2.1 pp`) | `0.7708` | `70.9% / 0.7071` | **`77.43% / 0.7723`** |
| **`80`** | `0.6999` | `0.7143` (`+1.4 pp`) | **`0.7571`** (`+5.7 pp`) | `71.43% / 0.7122` | **`80.00% / 0.7993`** |

### 3.4 Honest Boundaries (Keep Expectations Grounded)

1. **Wide confidence intervals at `N_test = 70`.** At `k = 80` on `MMSD2.0`, `768d` moves `70.0% -> 75.7%` naive (`delta_f1 = +0.0564`, `[-0.0166, +0.1369]`, `mcnemar p = 0.21875`). Centered `768d` hits `71.4%` (`p = 1.0`). In `256d int8`, `centered_text_plus_images` moves Acc `71.43% -> 80.00%` and F1 `0.7122 -> 0.7993`. That single-seed lift is directional (`delta_acc = +0.0857`, 95% CI `[-4.3, +20.0 pp]`, `mcnemar p = 0.237885`). Its F1 gain sits at `delta_f1 = +0.1004` (`[-0.0460, +0.2496]`, `p_boot = 0.9135`). Scarce text with abundant images (`k = 0..8`) drives the largest gains.
2. **Visual-only jokes still beat pure text.** On `the_cauldron`, `text_only` hits `100%` by `k = 16` because the questions carry clear domain words. On `MMSD2.0`, literal tweets whose irony lives only inside the photo keep `joint_mm` ahead.
3. **Direct mixing beats LUPI distillation here.** On `MMSD2.0`, `lupi_distilled_text_student` trails direct mixing: `0.7285` vs. `0.7571` (`768d`, `k = 80`), `0.5530` vs. `0.7023` (`768d`, `k = 4`), and `0.7122` vs. `0.7993` (`256d`, `k = 80`). When two workers share one vector space, just walk across the room instead of passing notes through a teacher.

---

## 4. Run It Yourself (Code and CLI)

Follow three steps: cache embeddings once, fit shallow trees, and compile to C99.

```python
from gemma_decision import (
    CompiledSchema,
    ContrastQuestion,
    GemmaEmbedder,
    ParameterizedCEL,
    SqliteAssetCache,
    xgboost_to_cel,
)

# 1. Embed and cache once into SQLite (default: embedding_dim=256, embedding_dtype="int8")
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

# 2. Fit shallow XGBoost on schema scores (13.98 ms/iter in 256d int8) and transpile to C99
cel_expr, base_margin = xgboost_to_cel(booster, feature_names=feat_names)
cel = ParameterizedCEL(cel_expr, param_map_name="op")
cel.compile_c()
mat = cel.pack_score_matrix(test_features_dict)
preds = cel.eval_c_matrix(mat, {"t_score": best_t})  # 0-diff C99 .so, up to 222M docs/s
```

Run these commands to regenerate every benchmark JSON and all three figures:

```bash
# Run the full MMSD2.0 + the_cauldron benchmark suite (reads cached SQLite DBs)
python3 scripts/benchmark_hard_multimodal_trees.py

# Regenerate all 3 publication figures in docs/figures/
python3 scripts/plot_multimodal_blog_figures.py
```
