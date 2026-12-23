# Embedded Datasets & Licenses Inventory

**Last Updated**: 2026-12-23
**Snapshot**: Drive `results.jsonl` (`results/embed_vt140/results.jsonl`, latest record `2026-12-23T12:38:46+00:00`)

```text
+----------------------------------------------------------------------------+
|               EMBEDDED DATASETS & LICENSE VERIFICATION SUMMARY             |
+----------------------------------------------------------------------------+
|                                                                            |
|  Embedded in results/embed_vt140/results.jsonl (26 datasets, 314 chunks)   |
|    +-- Completed : 24 datasets | 825,152 rows | 729.56 MiB NPZ             |
|    +-- Partial   :  2 datasets |  18,000 rows |   5.90 MiB NPZ (active)    |
|    +-- Total     : 26 datasets | 843,152 rows | 735.46 MiB NPZ             |
|                                                                            |
|  License Breakdown (Embedded):                                             |
|    +-- Permissive (Apache-2.0 / MIT / CC-BY-4.0 / CDLA / CC-BY-SA-4.0)     |
|    |     9 datasets | 218,790 rows | 231.39 MiB                            |
|    +-- Non-Commercial (CC-BY-NC-4.0 / CC-BY-NC-SA-4.0)                     |
|    |     8 datasets | 438,347 rows | 404.18 MiB                            |
|    +-- Research / Custom (Foodspotting ToU, UCSF LTDL)                     |
|    |     2 datasets | 117,500 rows |  39.25 MiB                            |
|    +-- Unspecified (no upstream license declared)                          |
|          7 datasets |  68,515 rows |  60.64 MiB                            |
|                                                                            |
|  Queued: 1 Tier 1 (the_cauldron) + 2 Tier 2 + 5 Tier 3 + 9 Tier 4 = 17     |
|  Redacted (`REDACTED_IDS` in `_embed_catalog_spec.py`): 6 embedded        |
+----------------------------------------------------------------------------+
```

## 1. Embedded & Downloaded Datasets

All 26 datasets present in Drive `results.jsonl` (`results/embed_vt140/results.jsonl`,
deduplicated by `(dataset_id, chunk_idx)` taking the latest record per chunk), sorted by
`Status` (`Completed` then `Partial`), then `Rows` descending.

> Note: `NPZ MB` reports binary MiB (`bytes / 1,048,576`). Text-only committed
> datasets (`jigsaw`, `ag_news`, `sst2`, `goemotions`, `banking77`) are tracked
> separately in `README.md` §4.6.

| Dataset ID | Tier | Source | Status | Chunks | Rows | NPZ MB | GPU | License | Commercial / Use Notes | Verified Via | Redacted |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| `memelens` | `tier1_open_hf_stream` | `QCRI/MemeLens` | Completed | 55 | 271,835 | 257.22 | `GCP-L4-Spot,T4` | `CC-BY-NC-4.0` | Non-commercial only | `HfApi` (`card_data`) | Yes |
| `food101` | `tier1_open_hf_stream` | `ethz/food101` | Completed | 68 | 101,000 | 33.86 | `T4` | `Custom (Foodspotting ToU)` | Scientific fair use; commercial needs Foodspotting ToU | `README.md` (L400-405) | No |
| `doclaynet_v1_2` | `tier1_open_hf_stream` | `docling-project/DocLayNet-v1.2` | Completed | 17 | 80,863 | 81.07 | `GCP-L4-Spot` | `CDLA-Permissive-1.0` | Commercial OK (IBM Research) | `README.md` (L182) | No |
| `medic` | `tier1_open_hf_stream` | `QCRI/MEDIC` | Completed | 49 | 71,198 | 44.62 | `GCP-L4-Spot,T4` | `CC-BY-NC-SA-4.0` | Non-commercial only; ShareAlike | `HfApi` (`card_data`) | No |
| `beavertails_v` | `tier1_open_hf_stream` | `PKU-Alignment/BeaverTails-V` | Completed | 14 | 60,828 | 71.67 | `GCP-L4-Spot` | `CC-BY-NC-4.0` | Non-commercial only | `HfApi` (`card_data`) | Yes |
| `rico_widget_captioning` | `tier1_open_hf_stream` | `bevaya/RICO-WidgetCaptioning` | Completed | 11 | 48,325 | 41.96 | `GCP-L4-Spot` | `CC-BY-4.0` | Commercial OK with attribution | `HfApi` (`card_data`) | No |
| `shopify_product_catalogue` | `tier1_open_hf_stream` | `Shopify/product-catalogue` | Completed | 10 | 48,289 | 67.65 | `GCP-L4-Spot` | `Apache-2.0` | Commercial OK | `HfApi` (`card_data`) | No |
| `mmsd2` | `tier1_open_hf_stream` | `coderchen01/MMSD2.0` | Completed | 18 | 24,635 | 20.34 | `GCP-L4-Spot,T4` | `unspecified` | Card sets `unknown`; check paper/repo | `HfApi` + `README.md` | No |
| `scienceqa_mm` | `tier1_open_hf_stream` | `derek-thomas/ScienceQA` | Completed | 16 | 21,208 | 20.97 | `GCP-L4-Spot,T4` | `CC-BY-SA-4.0` | Commercial OK; ShareAlike required | `HfApi` (`card_data`) | No |
| `crisismmd` | `tier1_open_hf_stream` | `QCRI/CrisisMMD` | Completed | 4 | 18,082 | 15.12 | `GCP-L4-Spot` | `CC-BY-NC-SA-4.0` | Non-commercial only; ShareAlike | `HfApi` (`card_data`) | No |
| `mmimdb` | `tier1_open_hf_stream` | `sxj1215/mmimdb` | Completed | 7 | 15,552 | 13.97 | `T4` | `unspecified` | No license declared; check upstream | `HfApi` + `README.md` | No |
| `mirage_news` | `tier1_open_hf_stream` | `anson-huang/mirage-news` | Completed | 3 | 15,000 | 12.52 | `GCP-L4-Spot` | `unspecified` | No license on HF or `nosna/miragenews` | `HfApi` + `README.md` + `gh api` | No |
| `flickr8k` | `tier1_open_hf_stream` | `jxie/flickr8k` | Completed | 4 | 8,000 | 6.72 | `T4` | `unspecified` | No license in card; Flickr source terms | `HfApi` + `README.md` | No |
| `fraudbench` | `tier3_open_gh_zenodo` | `Tristan0318/FraudBench` | Completed | 6 | 7,528 | 8.61 | `T4` | `CC-BY-NC-SA-4.0` | Non-commercial only; GH README notes academic research only | `HfApi` (`card_data`) + `gh api` | No |
| `toxictags` | `tier1_open_hf_stream` | `swainsubhankar/ToxicTags` | Completed | 2 | 6,300 | 6.26 | `GCP-L4-Spot` | `MIT` | Commercial OK | `HfApi` (`card_data`) | Yes |
| `chartx` | `tier1_open_hf_stream` | `InternScience/ChartX` | Completed | 3 | 6,000 | 5.25 | `GCP-L4-Spot` | `Apache-2.0` | Commercial OK | `HfApi` (`card_data`) | No |
| `pridemm` | `tier3_open_gh_zenodo` | `SiddhantBikram/MemeCLIP` | Completed | 4 | 5,063 | 5.63 | `T4` | `MIT` | Repo SPDX is `MIT`; verify `PrideMM.zip` upstream terms | `gh api` (`.license.spdx_id`) | No |
| `mm_safetybench` | `tier1_open_hf_stream` | `PKU-Alignment/MM-SafetyBench` | Completed | 3 | 5,040 | 4.47 | `T4` | `CC-BY-NC-4.0` | Non-commercial only | `HfApi` (`card_data`) | Yes |
| `conpro_bad_ads` | `tier3_open_gh_zenodo` | `eric-zeng/conpro-bad-ads-data` | Completed | 2 | 2,421 | 5.48 | `T4` | `unspecified` | No GH SPDX; README provides research citation | `gh api` + `README.md` | No |
| `thruvislies_covid19` | `tier1_open_hf_stream` | `XAIber-lab/thruvislies-covid19` | Completed | 1 | 2,336 | 1.95 | `T4` | `CC-BY-NC-4.0` | Non-commercial only | `HfApi` (`card_data`) | No |
| `vlsbench` | `tier1_open_hf_stream` | `Foreshhh/vlsbench` | Completed | 1 | 2,241 | 2.41 | `L4` | `Apache-2.0` | Commercial OK | `HfApi` (`card_data`) | Yes |
| `b4e2_darklens` | `tier3_open_gh_zenodo` | `B4E2/B4E2-DarkLens-YOLO-DataSet` | Completed | 2 | 1,962 | 0.81 | `T4` | `unspecified` | No GH SPDX; README states academic research / UX fairness | `gh api` + `README.md` | No |
| `averimatec` | `tier2_open_hf_archive` | `Rui4416/AVerImaTeC` | Completed | 1 | 945 | 0.81 | `T4` | `unspecified` | No license in card/README; shared task / paper (`arXiv:2505.17978`) | `HfApi` + `README.md` | No |
| `aidui` | `tier3_open_gh_zenodo` | `SageSELab/AidUI` | Completed | 1 | 501 | 0.19 | `T4` | `MIT` | Commercial OK | `gh api` (`.license.spdx_id`) | No |
| `rvl_cdip` | `tier1_open_hf_stream` | `chainyo/rvl-cdip` | Partial | 11 | 16,500 | 5.39 | `T4` | `Custom (other / UCSF LTDL)` | Subset of IIT-CDIP / UCSF LTDL; check LTDL copyright | `HfApi` (`other`) + `README.md` | No |
| `scaledf` | `tier1_open_hf_stream` | `WenhaoWang/ScaleDF` | Partial | 1 | 1,500 | 0.51 | `T4` | `CC-BY-NC-SA-4.0` | Non-commercial only; ShareAlike | `HfApi` (`card_data`) | Yes |

## 2. Totals & Coverage Summary

- **Embedded Datasets**: **26** total (**24** Completed, **2** Partial)
- **Total Chunks**: **314** unique `(dataset_id, chunk_idx)` chunks
- **Total Rows**: **843,152** (`825,152` Completed + `18,000` Partial)
- **Total NPZ Size**: **735.46 MiB** (`771,184,868` bytes = `729.56 MiB` Completed + `5.90 MiB` Partial)
- **Redacted Datasets Embedded**: **6** (`beavertails_v`, `toxictags`, `mm_safetybench`, `vlsbench`, `memelens`, `scaledf`; note `safesora` is also in `REDACTED_IDS` but skipped as unsupported modality)

### Breakdown by License Class (Embedded Datasets)

| License Class | Licenses Included | Datasets | Rows | NPZ MiB | % of Rows |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Permissive | `Apache-2.0`, `MIT`, `CC-BY-4.0`, `CDLA-Permissive-1.0` | 8 | 197,582 | 210.42 | 23.4% |
| Permissive (ShareAlike) | `CC-BY-SA-4.0` | 1 | 21,208 | 20.97 | 2.5% |
| Non-Commercial | `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0` | 8 | 438,347 | 404.18 | 52.0% |
| Research / Custom | Foodspotting ToU, UCSF LTDL (`other`) | 2 | 117,500 | 39.25 | 13.9% |
| Unspecified | No declared upstream license | 7 | 68,515 | 60.64 | 8.1% |
| **Total** | | **26** | **843,152** | **735.46** | **100.0%** |

## 3. Queued Tier 1, Tier 2, Tier 3 & Tier 4 Datasets

Covers all **17** remaining queued multimodal datasets from `data/catalog/datasets.edn`:
1 remaining Tier 1 (`the_cauldron`), 2 Tier 2, 5 Tier 3, and 9 Tier 4.

### Remaining Tier 1 (`tier1_open_hf_stream`) — 1 Dataset

| Dataset ID | Source | Access / Queue Status | License | Commercial / Use Notes | Verified Via |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `the_cauldron` | `HuggingFaceM4/the_cauldron` | `open-hf` (queued) | `CC-BY-4.0` (prompts) + sub-dataset licenses | Prompts are `CC-BY-4.0`; each sub-dataset retains its own upstream license | `README.md` (L1798-1801) |

### Tier 2 (`tier2_open_hf_archive`) — 2 Datasets

| Dataset ID | Source (HF) | Queue Status / Size | License | Commercial / Use Notes | Verified Via |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dgm4` | `rshaojimmy/DGM4` | `ready_archive` (9.99 GiB) | `Apache-2.0` | Commercial OK | `HfApi` (`card_data`) |
| `mocheg` | `Barry-Menglong-Yao/mocheg` | `error` (69.20 GiB; `tarfile` `filter="data"` on Python <3.11.4 in `eg2-mocheg-l4`) | `CC-BY-4.0` | Commercial OK with attribution | `HfApi` (`card_data`) |

### Tier 3 (`tier3_open_gh_zenodo`) — 5 Datasets

| Dataset ID | Source | Queue Status / Transport | License | Commercial / Use Notes | Verified Via |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `multibully` | `Jhaprince/MultiBully` | `error` (`gdrive`, `FolderContentsMaximumLimitError`) | `unspecified` | No GH SPDX or README license; check paper | `gh api` + `README.md` |
| `phishpedia` | `lindsey98/Phishpedia` | `ready_archive` (`gdrive`, 18.0 GB) | `CC0-1.0` | Public domain dedication | `gh api` (`.license.spdx_id`) |
| `m4fc` | `UKPLab/M4FC` | `manual_required` (email to author) | `Apache-2.0` | Repo is `Apache-2.0`; images require author approval | `gh api` (`.license.spdx_id`) |
| `toxicn_mm` | `DUT-lujunyu/ToxiCN_MM` | `manual_required` (Google Form) | `CC-BY-NC-ND-4.0` | Non-commercial, NoDerivatives; images require Google Form | `gh api` + `README.md` (L50) |
| `multicaption` | `zenodo.org/records/18230659` | `gated` (`zenodo_restricted`, 0 B public) | `CC-BY-4.0` | `access_right=restricted`; requires Zenodo access approval | Zenodo API (`records/18230659`) |

### Tier 4 (`tier4_gated_hf`) — 9 Datasets

| Dataset ID | Source (HF) | Gating Status | License | Commercial / Use Notes | Verified Via |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `holisafe_bench` | `etri-vilab/holisafe-bench` | `gated=auto` | `CC-BY-NC-4.0` | Non-commercial only | `HfApi` (`card_data`) |
| `indicdlp` | `ai4bharat/indicdlp` | `gated=auto` | `MIT` | Commercial OK (subject to gated access acceptance) | `HfApi` (`card_data`) |
| `llavaguard` | `AIML-TUDA/LlavaGuard` | `gated=auto` | `Apache-2.0` | Commercial OK (subject to gated access acceptance) | `HfApi` (`card_data`) |
| `meme_safety_bench` | `oneonlee/Meme-Safety-Bench` | `gated=auto` | `Research-only (no commercial)` | README L163: research purposes only; no commercial license | `HfApi` + `README.md` (L163) |
| `misviz` | `UKPLab/misviz` | `gated=manual` | `CC-BY-SA-4.0` | Commercial OK; ShareAlike + manual gating approval | `HfApi` (`card_data`) |
| `mmfakebench` | `liuxuannan/MMFakeBench` | `gated=auto` | `CC-BY-4.0` | Commercial OK with attribution | `HfApi` (`card_data`) |
| `safeatlas_vl` | `zrwang1211/SafeAtlas-VL` | `gated=auto` | `Research / Evaluation DUA` | Gated prompt: lawful/responsible research, eval, or edu only | `HfApi` + `README.md` (L8, L135) |
| `unsafebench` | `yiting/UnsafeBench` | `gated=auto` (`error`: Colab disconnects) | `Custom DUA` | DUA: research/education & responsible commercial use; no misuse | `HfApi` + `README.md` (L35) |
| `vlguard` | `ys-zong/VLGuard` | `gated=auto` | `MIT` | Commercial OK (subject to gated access acceptance) | `HfApi` (`card_data`) |

## 4. Legal & Redaction Notes

1. **Non-Commercial & Research-Only Terms**: Datasets licensed under
   `CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`, `CC-BY-NC-ND-4.0`, `Research-only`, or
   custom DUAs (`food101`, `rvl_cdip`, `meme_safety_bench`, `safeatlas_vl`,
   `unsafebench`, `fraudbench`, `toxicn_mm`, `holisafe_bench`, `medic`,
   `beavertails_v`, `crisismmd`, `mm_safetybench`, `thruvislies_covid19`,
   `memelens`, `scaledf`) **must not** be used in commercial products or
   downstream commercial model training without separate upstream permission.
2. **Unspecified Licenses**: Datasets marked `unspecified` (`mmsd2`, `mmimdb`,
   `mirage_news`, `flickr8k`, `averimatec`, `b4e2_darklens`, `conpro_bad_ads`,
   `multibully`) do not declare a machine-readable license upstream. Treat them
   as **non-commercial / research-only** until upstream authors clarify terms.
3. **ShareAlike (`CC-BY-SA-4.0`, `CC-BY-NC-SA-4.0`) & NoDerivatives (`CC-BY-NC-ND-4.0`)**:
   Downstream redistribution of embeddings or derived artifacts must honor
   ShareAlike obligations; `CC-BY-NC-ND-4.0` (`toxicn_mm`) prohibits
   distributing modified/derived works.
4. **Gated Datasets**: Tier 4 (`gated=auto` / `gated=manual`) and restricted
   Tier 3 (`m4fc`, `toxicn_mm`, `multicaption`) require explicit upstream
   agreement acceptance before download and must not be mirrored publicly.
5. **Redacted Datasets (`REDACTED_IDS`)**: `beavertails_v`, `toxictags`,
   `mm_safetybench`, `vlsbench`, `memelens`, `scaledf` (and `safesora`) contain
   NSFW, toxic, or safety-sensitive content. Embeddings store only quantized
   256d `int8` vectors and redacted metadata — **never** log, print, or expose
   raw text, URLs, or image samples from these datasets.

---
*Snapshot Note*: Drive `results.jsonl` snapshot taken at
`2026-12-23T12:38:46+00:00`. `doclaynet_v1_2`, `food101`, `memelens`,
`averimatec`, `aidui`, `b4e2_darklens`, `conpro_bad_ads`, `fraudbench`, and
`pridemm` are now **Completed**; `rvl_cdip` (`16,500` rows) and `scaledf`
(`1,500` rows) remain **Partial**.
