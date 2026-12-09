# EmbeddingGemma 2 & MediaPipe Decision Maker — Benchmark Findings & Session Handoff

> **Workspace root:** `/home/antigravity/benchmark_embeddinggemma2`  
> **Date:** 2026-12-09  
> **Hardware:** Linux x86_64 (`2` vCPUs, Intel Xeon @ 2.30 GHz, CPU XNNPACK, no GPU)  
> **Toolchain:** Python `3.12.16`, `mediapipe==1.3.0`, `tiktoken==0.14.0`, `onnxruntime`, `tokenizers`, `cel-python==0.5.0`, `Pillow==13.0.0`, `gcc`, OpenJDK `21`

---

## 1. Executive Summary & Architectural Recommendations

1. **Always split Stage 1 (Embedding) from Stage 2 (Schema Scoring + CEL Decision Tree)**:
   - Stage 1 embedding dominates >99% of latency (`~300–725 ms` per text chunk, `~2.5–2.8 s` per image on 2 Xeon cores).
   - Stage 2 scoring against cached vectors runs in **`0.026–0.21 ms`** (**1,100×–13,000× faster**).
2. **Use Fitted Heads (`.head` or cached-vector linear heads) + Descriptive Prompts + Deterministic CEL Tree**:
   - On 40 held-out real multimodal conversations (`HuggingFaceM4/the_cauldron`: `chartqa`, `docvqa`, `ai2d`, `aokvqa`), **Hybrid (`F1b` multimodal fitted subquestions + `P2_descriptive` zero-shot Main fallback + CEL-1Level tree)** achieved **`97.5%` accuracy / `0.9749` Macro-F1 / `0.9773` Precision / `0.9750` Recall**, with **100% (37/37)** precision on subquestion-resolved branches.
   - For zero-shot prompts, **positive feature-rich descriptions (`P2`: `0.815` F1)** strongly outperform terse labels (`P1`: `0.367` F1) and contrastive/negated prompts (`P3`: `0.765` F1 — negated words leak into bi-encoder embeddings).
3. **One Unified Schema Across All Modalities & Models (`270M` / `440M` / `740M`)**:
   - `270M` (Text), `440M` (Text+Vision), and `740M` (Text+Vision+Audio) share the **exact same 768-dim space (`max_diff = 0.0`)** and identical text latency.
   - Run `270M` (157 MiB, ~355–443 MiB less RAM) on text/decision workers and `440M`/`740M` strictly on vision/audio workers.
4. **Decouple Images from Long Text & Respect Bucket Boundaries**:
   - **Text chunking**: Stay just below LiteRT-LM's fixed signature buckets (`128`, `256`, `512`, `1024`) to leave ~10 tokens for the task prefix. Optimal chunk sizes are **`235` or `480` tokens** (`~318–324 tok/s`, `~244 words/s` on 2 cores). Exact powers of 2 (`128`, `256`, `512`) spill into the next bucket and run **2× slower**.
   - **Images**: Set **`vision_tokens_per_image=70`** (`max_num_patches: 630`) for **2.07× faster** encoding (`~2.78 s`, `0.36 img/s` vs. `5.78 s`, `0.17 img/s` at default `140`). Input resolution (`224×224` → `1920×1080`) has ~0 latency impact.
   - Never fuse an image with 1,000+ tokens of unrelated text (`17.9 s` fused, signal diluted); decouple into separate image (`~2.8 s`) + text-chunk (`~3.5 s`) channels (**2.8× faster** + cleaner accuracy).
5. **Batch Stage 2 with OpenBLAS `SGEMM` (`B = 256–1,024`) + Matryoshka `256d int8`**:
   - Parse exact `(W, b)` directly from MediaPipe `.head` protobuf files (`parse_linear_head`) and score with NumPy `X @ W.T + b` (**100.0000% exact label parity**, `max_diff = 5.96e-08`, up to **238× faster** than per-item C FFI, **15–32× faster** than hand-written `-O3 -march=native -fopenmp` C loops).
   - **`256d int8`** (260 B/vec) cuts cache size **11.8×** vs. `768d fp32` (3,072 B/vec) and runs **30–41% faster** (`15–20 ms` for 10,000 docs × 40Q = `20–26M Q/s`) with minimal accuracy drop.
6. **Bypassing `UniversalEmbedder` with `ONNX Runtime Q4` (`onnx-community/embeddinggemma-2-ONNX`)**:
   - Solves the `1,024`-token hard cap (runs up to `2,048` tokens natively), removes bucket cliffs (`1.9–2.3×` faster on unaligned `128`/`256`/`512` chunks), loads **3.2× faster**, and unlocks CUDA/TensorRT/GPU batching.
   - Always train Stage 2 linear heads on embeddings from the **same runtime** (`39.2 ms` refit on 40 cached vectors recovers full `81.67%` AG News accuracy vs. `76.67%` under cross-runtime quantization mismatch).

---

## 2. Detailed Verified Benchmark Tables

### 2.1 Question Scaling & Concurrency (`270M`, SQuAD v2.0)

| Benchmark | Questions | Q Tokens (`cl100k`) | `prewarm_schema` | Warm `evaluate_schema` (~150t ctx) | Latency / Q | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmark.py` (40Q) | 40 | 15,064 | 230.5 s | 2,206.6 ms | 55.16 ms/Q | 18.1 Q/s |
| `benchmark_scaling.py` (80Q) | 80 | 20,047 | 272.4 s | 2,291.7 ms | 28.65 ms/Q | 34.9 Q/s |
| `benchmark_240q.py` (240Q) | 240 | 17,733 | 346.6 s | **2,233.9 ms** | **9.31 ms/Q** | **107.4 Q/s** |

- **Question length does NOT eat into the input context window**: Each option/condition is embedded independently during `prewarm_schema` into a 768-dim vector. Warm latency is $O(1)$ in question count and scales strictly with **input context length** (`150t → 2.23 s`, `400t → 4.98 s`, `800t → 11.43 s`, `1200t → 31.59 s`, `1800t → 27.44 s`).
- **Concurrency**: `asyncio` + `ThreadPoolExecutor` (2T/4T) on a single `DecisionMaker` gave **`0.94–1.01×` throughput** and multiplied per-call latency by concurrency. Scale with **multi-process workers (1 process per 2–4 CPU cores)**.
- **Java/JVM**: `com.google.mediapipe:tasks-decision` is an Android AAR (no Linux desktop JVM artifact), and both Python & Android wrap the identical native C++ LiteRT-LM/XNNPACK engine.

---

### 2.2 Native C API Split Pipe (`MpDecisionMakerEvaluateContextSchema`)

MediaPipe's `libmediapipe.so` already exports `MpDecisionMakerEvaluateContextSchema` taking `struct MpDecisionContext { const char* text; ...; const float* embedding; int embedding_length; }` (not yet exposed in `mediapipe.tasks.python.decision`).

| Question Type | Required `UniversalEmbedder` Input Prompt | Parity via `MpDecisionContext.embedding` |
| :--- | :--- | :--- |
| Zero-shot `ChoiceQuestion` | `task: question answering \| query: <text>` | **`0.00e+00`** (bit-for-bit exact) |
| Zero-shot `ScoreQuestion` | `task: classification \| query: <text>` | **`0.00e+00`** (bit-for-bit exact) |
| Fitted `.head` (`Boolean` & `Choice`) | `task: classification \| query: <text>` (`InputPrompt.CLASSIFICATION`) | **`0.00e+00`** (bit-for-bit exact) |
| Zero-shot `BooleanQuestion` | *(Internally runs 2 context forward passes + text boost)* | Labels match; probabilities differ because C struct has only 1 `embedding` slot |

- **25Q verification (`split_decision_pipe.py`)**: Monolithic `1,750.9 ms` → Stage 2 cached **`1.52 ms`** (**1,149× faster**, `25/25` exact, `max_diff = 0.00e+00`).
- **Native C dimension constraint**: `embedding_length != 768` errors directly; zero-padding `[vec_d, 0...0]` to `768` works in Python `ctypes` (`~150–175 µs/doc` fixed FFI overhead across all dims).

---

### 2.3 Signal Dilution ("Needle in a Haystack"), Choice vs. Binary, & Chunk + Gate

- **Age class vs. direct numeric age (`benchmark_age_text.py`, `benchmark_age_multimodal.py`)**:
  - Semantic age classes (`Child` → `Senior`) hit **100%** clean accuracy vs. bare numeric age bins (`10..80`), which suffer mean-regression (`11.7–14.3 y` MAE clean → `21.1–22.5 y` under noise).
  - Clear **"Lost in the Middle"** effect at 800 tokens (`start`/`end`: `80–100%` vs. `middle`: `60–80%`).
  - **Chunking (~200t) on 1,500-tok noisy docs** is **35–60% faster** (`5.4–6.5 s` vs. `10.0–13.9 s`) and boosts accuracy (`60% → 80–100%`).
- **1× 5-Way `ChoiceQuestion` vs. 5× One-vs-Rest `BooleanQuestion` (`benchmark_choice_vs_binary.py`)**:
  - Under 300–1,500 tokens of noise, 1× 5-way `ChoiceQuestion` retains **80%** accuracy (due to within-question centroid whitening) and runs **~2× faster** than 5× zero-shot `BooleanQuestion` (**40%** acc).
  - **Where binary wins**: Abstention on no-age documents (`ChoiceQuestion` is forced to pick; booleans abstain cleanly with `max_p = 0.037`).
- **Per-Modality Chunk + Gate (`benchmark_chunk_gate_modalities.py`, `benchmark_fitted_gate_modalities.py`)**:
  - **Image (`440M`, `vt=70`)**: High SNR; both Zero-Shot 2-Way Choice Gate (`0.70–0.91` pos vs. `0.38–0.45` neg) and text-trained Fitted Boolean Gate (`0.58–0.61` vs. `0.40–0.41`) achieve `1.00` AUC.
  - **Long Text (`270M`, 1,500t → 8×200t chunks)**: Zero-Shot Choice Gate false-triggers on Wikipedia distractors (`0.80`); **Fitted Boolean Gate** localizes the exact needle chunk **5/5 (100%)** with `1.00` AUC (`0.472–0.495` vs. `0.443–0.449`, optimal threshold `~0.46` for 200t chunks, or use ~60–80t chunks).

---

### 2.4 Real-World Datasets, Matryoshka (`768d → 64d`, `int8`), & Model Variants

- **Same Schema Across `270M` vs. `440M` vs. `740M` (`benchmark_same_schema_models.py`)**:
  - Disk: `157 MiB` / `370 MiB` / `462 MiB`; Peak RSS: `1,317` / `1,672` / `1,761 MiB`.
  - Text eval (`50t/200t/800t`): `667/1222/7175 ms` (`270M`) ≈ `656/1255/7264 ms` (`440M`) ≈ `653/1300/7313 ms` (`740M`). Cross-model diff: **`0.0`**.
- **Food-101 (`35` real JPEGs) + Flickr8k (`20` real photo+caption pairs)** (`440M` images + `270M` captions → **1× `270M` `DecisionMaker`**):
  - Food-101: **35/35 (`100.0%`)**, Stage 2 = `0.214 ms` (**11,948× faster** than Stage 1).
  - Flickr8k: **95% I2T R@1**, **100% T2I R@1**, **100% R@5**, matched cosine `0.795`.
- **Matryoshka Sweet Spot (`benchmark_agnews_mrl.py`, `benchmark_multimodal_real_mrl.py`)**:
  - **`256d int8`** (`260 B/vec`, **11.8× smaller** than `768d fp32`): AG News `71.7%` ZS / `77.5–78.3%` linear, Food-101 `100%`, Flickr8k `95% I2T / 100% T2I R@1`, **30–41% faster** batched scoring than `768d fp32` (`15–20 ms` for 10k docs × 40Q).
  - Sharp quality elbow below `256d` (`128d`/`64d`) on nuanced text tasks.
- **Batching & C Wrapper (`benchmark_batch_throughput_stability.py`, `benchmark_c_batch_wrapper.py`)**:
  - Native `evaluate_choice_batch` on raw text: **`0.97×`** (no CPU speedup, `100%` label stable).
  - Per-item Python `ctypes` → MediaPipe C: `168.8 µs/doc`; C loop → MediaPipe C: `37.3 µs/doc` (`4.5×`); `-O3 -march=native -fopenmp` C loop: `5.1 µs/doc` (`33×`); **NumPy OpenBLAS `SGEMM` (`B=120–1024`)**: **`0.82 µs/doc` (`207×`)**, **`13.5–28.0M Q/s`** on 400k Q-evals with **`100.0000%` label stability** across all batch sizes.

---

### 2.5 Multimodal Conversations: Prompt Optimization vs. Fitted Heads + CEL Tree (`benchmark_prompt_opt_cel.py`)

Dataset: **64 real multimodal multi-turn conversations** (`24` train / `40` held-out test, **262 text turns** + **64 RGB JPEGs**) from `HuggingFaceM4/the_cauldron` (`chartqa`, `docvqa`, `ai2d`, `aokvqa`). Stage 1 cached uncached mean = `4,192 ms/conv` (`2,749 ms` image + `1,444 ms` turns).

| Strategy (40 Held-Out Test Convs) | Acc | Macro-F1 | Prec | Rec | SubQ Resolved % (Acc) | S2 + CEL (BLAS) | Cached conv/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_terse` [Main-Only / CEL-1L] | 50.0% / 42.5% | 0.367 / 0.412 | 0.493 / 0.524 | 0.500 / 0.425 | 72.5% | 0.029 / 2.51 ms | 34.5k / 398 |
| `P2_descriptive` [Main-Only / CEL-1L] | 82.5% / 82.5% | 0.815 / 0.815 | 0.897 / 0.897 | 0.825 / 0.825 | 60.0% (100%) | 0.031 / 2.68 ms | 32.6k / 373 |
| `P3_contrastive` [Main-Only / CEL-1L] | 77.5% / 77.5% | 0.765 / 0.731 | 0.866 / 0.842 | 0.775 / 0.775 | 85.0% | 0.030 / 2.50 ms | 33.4k / 401 |
| `F1a_mp_text_fitted_head` [CEL-1L] | 87.5% | 0.8602 | 0.8969 | 0.8750 | 7.5% (100%) | 2.98 ms | 336 |
| `F1b_multimodal_fitted_head` [CEL-1L] | 95.0% | 0.9495 | 0.9583 | 0.9500 | 92.5% (100%) | 2.08 ms | 482 |
| **`Hybrid` (`F1b` SubQ + `P2` Main + CEL-1L)** ⭐ | **97.5%** | **0.9749** | **0.9773** | **0.9750** | **92.5% (37/37=100%)** | **2.22 ms** | **450** |

*Note: Pure-Python `cel-python` accounts for ~2.1 ms/conv (99% of Stage 2 latency); moving CEL evaluation to Go (`cel-go`) or C++ (`cel-cpp`) drops it to `<5 µs/conv`.*

---

### 2.6 Stage 1 Encoding Throughput & ONNX Q4 Bypass (`benchmark_encoding_throughput.py`, `benchmark_onnx_bypass.py`, `verify_onnx_head_refit.py`)

- **Text (`270M` LiteRT-LM, 2 Xeon cores)**: Peak **`~318–324 tok/s` (`~244 words/s`)** at `235` or `480` token chunks (`8,000` tokens in `25.2 s`; `8,000` words in `32.8 s`). Hard single-call cap = `1,024` tokens.
- **Image (`440M` LiteRT-LM, 2 Xeon cores)**: **`0.359 img/s` (`2,789 ms`)** at `vt=70` (vs. `0.173 img/s` at `vt=140`; `vt=280` unsupported). Resolution-invariant from `224×224` to `1920×1080`.
- **ONNX Runtime Q4 (`model_q4.onnx`, 166 MiB)**: Supports up to **`2,048` tokens**, eliminates bucket cliffs (`1.9–2.3×` faster on unaligned `128`/`256`/`512` chunks), loads in `786 ms`, `330.8 tok/s` on 8k doc (`B=8`, CPU-FLOP-bound at `B=1`), cosine `0.9745` vs. MP `270M`.
- **Same-runtime head refit verification (`verify_onnx_head_refit.py`)**: MP `.head` on ONNX test = `76.67%` → refitting NumPy head on 40 cached ONNX train vectors takes **`39.2 ms`** and restores **`81.67%` (`0.8137` Macro-F1)**, matching MP→MP (`81.67%` / `0.8144`).

---

## 3. Workspace File Inventory

### Models (`/home/antigravity/benchmark_embeddinggemma2/models/`)
- `embeddinggemma-2-text-270m.litertlm` (157 MiB, ungated HF `litert-community/embeddinggemma-2-text-270m-litert-lm`)
- `embeddinggemma-2-text-vision-440m.litertlm` (370 MiB, ungated HF `litert-community/embeddinggemma-2-text-vision-440m-litert-lm`)
- `embeddinggemma-2-740m.litertlm` (462 MiB, ungated HF `litert-community/embeddinggemma-2-740m-litert-lm`)
- `onnx_q4/{model_q4.onnx, model_q4.onnx_data, tokenizer.json}` (198 MiB total, ungated HF `onnx-community/embeddinggemma-2-ONNX`)

### Datasets & Caches (`/home/antigravity/benchmark_embeddinggemma2/data/`)
- `squad_dev_v2.0.json`, `benchmark_40q.json`, `benchmark_80q.json`, `benchmark_240q.json`
- `ag_news_real.json` (40 train / 120 test) + `ag_news_270m_embs.npz` (cached `qa` & `cls` 768d vectors)
- `food101_real/` (35 real JPEGs), `flickr8k_real/` (20 real photo+caption pairs)
- `multimodal_convs/{dataset.json, cached_embeddings.npz, embed_timings.json, images/}` (64 real multi-turn conversations, 262 turns, 64 images)
- `images/`, `age_images/` (synthetic support/ID PNGs)

### Exported Fitted Heads (`heads/` & `heads_440m/`)
- `heads/agnews_fitted.head`, `heads/needs_escalation.head`, `heads/department.head`, `heads_440m/dept_440m.head`
- `heads/multimodal_convs_f1a/{main_domain,sub_chart,sub_doc,sub_diag,sub_photo}.head`

### Key Reusable Modules & Scripts (`/home/antigravity/benchmark_embeddinggemma2/scripts/`)
- `split_decision_pipe.py` — Production 2-stage pipe (`embed_context` → `evaluate_schema_cached` via native `MpDecisionMakerEvaluateContextSchema`)
- `benchmark_batch_throughput_stability.py` — Includes `parse_linear_head()` to extract exact `(classes, W, b)` from any MediaPipe `.head` binary for OpenBLAS `SGEMM`
- `benchmark_prompt_opt_cel.py` — End-to-end prompt optimization (`P1`/`P2`/`P3`) vs. fitted heads (`F1a`/`F1b`/Hybrid) + real `celpy` deterministic trees (supports `--selftest`)
- `download_multimodal_convs.py` — Staged downloader/embedder for `HuggingFaceM4/the_cauldron` (`--stage {all,download,images,turns,finalize,verify}`)
- `benchmark_onnx_bypass.py` & `verify_onnx_head_refit.py` — ONNX Q4 bypass & same-runtime refit verification
- `benchmark_encoding_throughput.py` — Text bucket-edge / 8k-doc & Image `vt`/resolution throughput sweeps
- `batch_decision.c` / `libbatch_decision.so` — Compiled C wrapper benchmarks (Option 1 C loop vs. Option 2 OpenMP fixed-schema kernel)

### Saved JSON Results (`/home/antigravity/benchmark_embeddinggemma2/results/`)
All 17 experiment JSONs are saved under `results/` (matching each script name).

---

## 4. Quick Resume Commands & Suggested Next Steps

```bash
cd /home/antigravity/benchmark_embeddinggemma2/scripts

# Re-run multimodal conversation prompt optimization + CEL tree on cached embeddings (~15s without F1a export, ~3m full)
python3 -u benchmark_prompt_opt_cel.py

# Re-run batched BLAS throughput + label stability on cached AG News embeddings (~12s)
python3 -u benchmark_batch_throughput_stability.py

# Re-run Stage 1 text/image encoding throughput sweeps (~3m)
python3 -u benchmark_encoding_throughput.py
```

### Natural Next Directions for a Follow-Up Session
1. **Multimodal ONNX Vision Bypass**: Download `onnx/vision_encoder_q4.onnx` from `onnx-community/embeddinggemma-2-ONNX` and benchmark ONNX Q4 image encoding vs. `440M` LiteRT-LM (`2.78 s`, `0.36 img/s`).
2. **GPU / `llama.cpp` GGUF Benchmark**: Test `ggml-org/embeddinggemma-2-GGUF` (`embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf`) or `ONNX CUDA` / `vLLM` on a GPU host to measure real Stage 1 throughput beyond the 2-core CPU ceiling.
3. **High-Throughput CEL in Go (`cel-go`)**: Replace `cel-python` (`~2.1 ms/conv`) with a tiny `cel-go` shared library or service to push cached Stage 2 + CEL throughput from `~450 conv/s` to `>20,000 conv/s`.
4. **Scale Multimodal Conversations + Matryoshka `256d int8` + CEL**: Evaluate `Hybrid CEL` accuracy on `256d int8` cached turn/image embeddings across a larger 200–500 conversation test set.
