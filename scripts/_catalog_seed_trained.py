"""Seed entries for the 13 trained or benchmarked datasets from repo audit #7."""

from __future__ import annotations

from typing import Any


def src(kind: str, label: str, url: str) -> dict[str, str]:
    return {"kind": kind, "label": label, "url": url}


def cmt(cid: str, body: str, tags: list[str], author: str = "catalog-curator") -> dict[str, Any]:
    return {
        "id": cid,
        "author": author,
        "created_at": "2026-12-19",
        "body": body,
        "tags": tags,
    }


def make_entry(**kwargs: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "aliases": [],
        "n_images_per_row": 0,
        "caveats": [],
        "comments": [],
        "_diagram_images": False,
        "_example_spec": None,
    }
    return {**defaults, **kwargs}


_TRAINED_CORE: list[dict[str, Any]] = [
        make_entry(
            id="jigsaw", name="Jigsaw Toxic Comment Classification",
            aliases=["jigsaw", "jigsaw_2000", "thesofakillers/jigsaw-toxic-comment-classification-challenge"],
            status="trained-embedded", domain="trust-safety", modality="text-only",
            task_schema="6-label multi-label + binary is_toxic",
            n_rows=159571, size_label="159,571 rows", text_length_tier="long",
            sources=[src("hf", "thesofakillers/jigsaw-toxic-comment-classification-challenge",
                         "https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge")],
            access="local", license="CC0 / Kaggle",
            caveats=["Class imbalance (~10% toxic); committed 256d int8 embeddings."],
            comments=[cmt("jigsaw-base", "Long-text T4 baseline (77.1 items/s) measured from metadata.json.", ["baseline", "measured"])],
        ),
        make_entry(
            id="goemotions", name="GoEmotions (simplified)",
            aliases=["goemotions", "goemotions_2000", "goemotions_neg7", "goemotions_anger", "google-research-datasets/go_emotions"],
            status="trained-embedded", domain="trust-safety", modality="text-only",
            task_schema="28-label multi-label + composite is_negative_7 + anger",
            n_rows=54263, size_label="54,263 rows", text_length_tier="short",
            sources=[src("hf", "google-research-datasets/go_emotions",
                         "https://huggingface.co/datasets/google-research-datasets/go_emotions")],
            access="local", license="Apache-2.0",
            caveats=["Subtle Reddit emotion overlap (anger vs annoyance/disapproval)."],
            comments=[cmt("goemo-audit", "Used for interactive APO audit & sibling-contrast evaluation.", ["trained", "audit"])],
        ),
        make_entry(
            id="sst2", name="SST-2 (GLUE)",
            aliases=["sst2", "stanfordnlp/sst2"],
            status="trained-embedded", domain="text-baseline", modality="text-only",
            task_schema="Binary sentiment (positive / negative)",
            n_rows=68221, size_label="68,221 rows (train+val)", text_length_tier="short",
            sources=[src("hf", "stanfordnlp/sst2",
                         "https://huggingface.co/datasets/stanfordnlp/sst2")],
            access="local", license="Unknown (GLUE academic benchmark)",
            caveats=["Short single-sentence reviews; near-ceiling linear baseline."],
            _example_spec={"hf": "stanfordnlp/sst2", "config": "default", "split": "train", "redact": False},
        ),
        make_entry(
            id="ag_news", name="AG News",
            aliases=["ag_news", "ag_news_4way", "fancyzhx/ag_news"],
            status="trained-embedded", domain="text-baseline", modality="text-only",
            task_schema="4-way topic multiclass (+ binary sci_tech)",
            n_rows=127600, size_label="127,600 rows", text_length_tier="medium",
            sources=[src("hf", "fancyzhx/ag_news",
                         "https://huggingface.co/datasets/fancyzhx/ag_news")],
            access="local", license="Unknown (non-commercial research archive)",
            caveats=["Medium-text T4 baseline (140.6 items/s) measured from metadata.json."],
            _example_spec={"hf": "fancyzhx/ag_news", "config": "default", "split": "train", "redact": False},
        ),
]

_TRAINED_MORE: list[dict[str, Any]] = [
        make_entry(
            id="banking77", name="Banking77",
            aliases=["banking77", "banking77_77way", "banking77_10", "B77-10", "mteb/banking77"],
            status="trained-embedded", domain="text-baseline", modality="text-only",
            task_schema="77-way intent multiclass, 10-way subset, binary top10_intents",
            n_rows=13069, size_label="13,069 rows", text_length_tier="short",
            sources=[src("hf", "mteb/banking77",
                         "https://huggingface.co/datasets/mteb/banking77")],
            access="local", license="CC-BY-4.0",
            caveats=["Fine-grained sibling intents test multiclass separability."],
            _example_spec={"hf": "mteb/banking77", "config": "default", "split": "train", "redact": False},
        ),
        make_entry(
            id="scienceqa_mm", name="ScienceQA (image subset)",
            aliases=["scienceqa_mm", "scienceqa_mm_3way", "scienceqa_180", "derek-thomas/ScienceQA"],
            status="trained-embedded", domain="general-mm", modality="image+text",
            task_schema="3-way subject (10,332 rows) + 6-topic subset (180 rows)",
            n_rows=10332, size_label="10,332 rows (image subset)", text_length_tier="medium",
            n_images_per_row=1, _diagram_images=True,
            sources=[src("hf", "derek-thomas/ScienceQA",
                         "https://huggingface.co/datasets/derek-thomas/ScienceQA")],
            access="local", license="CC-BY-NC-SA-4.0",
            caveats=["Diagram T4 baseline (25.71 img/s at vt=70) measured from metadata.json."],
            _example_spec={"hf": "derek-thomas/ScienceQA", "config": "default", "split": "train", "redact": False},
        ),
        make_entry(
            id="mmsd2", name="MMSD2.0",
            aliases=["mmsd2", "mmsd2_300", "mmsd2_vt_2k", "mmsd2_vt280", "coderchen01/MMSD2.0"],
            status="trained-embedded", domain="misinfo-fraud", modality="image+text",
            task_schema="Binary multimodal sarcasm (mmsd-v2)",
            n_rows=24635, size_label="24,635 rows (19,816/2,410/2,409)", text_length_tier="short",
            n_images_per_row=1,
            sources=[src("hf", "coderchen01/MMSD2.0",
                         "https://huggingface.co/datasets/coderchen01/MMSD2.0")],
            access="local", license="MIT (code) / Twitter research data",
            caveats=["Already trained & vt-swept (70..1120); EXCLUDED from unseen pool."],
            comments=[cmt("mmsd2-trained", "Already trained (256d int8) and used for vt=70..1120 runtime baseline (19.79 img/s at vt=70).", ["trained", "baseline", "excluded-unseen"])],
            _example_spec={"hf": "coderchen01/MMSD2.0", "config": "mmsd-v2", "split": "train", "redact": False},
        ),
]

_BENCHMARKED_EXTERNAL: list[dict[str, Any]] = [
        make_entry(
            id="the_cauldron", name="The Cauldron (chartqa/docvqa/ai2d/aokvqa)",
            aliases=["the_cauldron", "cauldron_128", "cauldron_48", "HuggingFaceM4/the_cauldron", "ChartQA", "DocVQA", "AI2D", "A-OKVQA"],
            status="benchmarked-external", domain="general-mm", modality="image+text",
            task_schema="4-way multiclass (chart_data, document_ocr, science_diagram, natural_photo)",
            n_rows=128, size_label="128-item subset (64 convs / 262 turns)", text_length_tier="medium",
            n_images_per_row=1, _diagram_images=True,
            sources=[src("hf", "HuggingFaceM4/the_cauldron",
                         "https://huggingface.co/datasets/HuggingFaceM4/the_cauldron")],
            access="open-hf", license="Mixed upstream (per sub-config)",
            caveats=["Excludes standalone ChartQA, DocVQA, AI2D, and A-OKVQA from unseen claims."],
        ),
        make_entry(
            id="food101", name="Food-101 (5-class subset)",
            aliases=["food101", "food101_real", "ethz/food101"],
            status="benchmarked-external", domain="general-mm", modality="image-only",
            task_schema="5-way multiclass (ramen, bruschetta, sashimi, guacamole, carrot_cake)",
            n_rows=35, size_label="35 val JPEGs (5 classes)", text_length_tier="none",
            n_images_per_row=1,
            sources=[src("hf", "ethz/food101",
                         "https://huggingface.co/datasets/ethz/food101")],
            access="open-hf", license="Unknown (ETH Zurich research dataset)",
            caveats=["Benchmarked 3-shot externally; UPMC Food-101 shares same 101 classes."],
        ),
        make_entry(
            id="flickr8k", name="Flickr8k (20-pair subset)",
            aliases=["flickr8k", "flickr8k_real", "jxie/flickr8k"],
            status="benchmarked-external", domain="general-mm", modality="image+text",
            task_schema="5-way scene classification + I2T/T2I retrieval",
            n_rows=20, size_label="20 test photo+caption pairs", text_length_tier="short",
            n_images_per_row=1,
            sources=[src("hf", "jxie/flickr8k",
                         "https://huggingface.co/datasets/jxie/flickr8k")],
            access="open-hf", license="Unknown (Flickr academic release)",
            caveats=["Zero-shot & cross-modal retrieval check only."],
        ),
        make_entry(
            id="squad_v2", name="SQuAD v2.0 (dev distractors)",
            aliases=["squad_v2", "squad_dev_v2.0", "benchmark_240q"],
            status="benchmarked-external", domain="text-baseline", modality="text-only",
            task_schema="Boolean/Choice/Score latency scaling & needle-in-haystack distractors",
            n_rows=240, size_label="240q / 80q / 40q dev subsets", text_length_tier="long",
            sources=[src("web", "rajpurkar/SQuAD-v2.0",
                         "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json")],
            access="local", license="CC-BY-SA-4.0",
            caveats=["Used for context-length latency scaling (150-800+ tokens)."],
        ),
        make_entry(
            id="synthetic_age", name="Synthetic Age Detection (Text & ID-Card PNGs)",
            aliases=["synthetic_age", "age_text", "age_multimodal"],
            status="benchmarked-external", domain="synthetic", modality="image+text",
            task_schema="5-way age class, 8-decade score, binary has_age gate",
            n_rows=385, size_label="385 SQuAD distractor pool + ID-card PNGs", text_length_tier="medium",
            n_images_per_row=1, _diagram_images=True,
            sources=[src("repo", "scripts/benchmark_age_text.py",
                         "https://github.com/davidpham87/gemma-decision/blob/main/scripts/benchmark_age_text.py")],
            access="local", license="MIT (repo synthetic)",
            caveats=["Synthetic needle-in-haystack & rendered ID-card PNG benchmark."],
        ),
        make_entry(
            id="synthetic_tickets", name="Synthetic Support Ticket Cards",
            aliases=["synthetic_tickets", "apo_asset_cache"],
            status="benchmarked-external", domain="synthetic", modality="image+text",
            task_schema="3-way routing (billing, technical, shipping) + binary needs_escalation",
            n_rows=18, size_label="18 rendered PNG cards (12 train / 6 test)", text_length_tier="short",
            n_images_per_row=1, _diagram_images=True,
            sources=[src("repo", "scripts/benchmark_apo_asset_cache.py",
                         "https://github.com/davidpham87/gemma-decision/blob/main/scripts/benchmark_apo_asset_cache.py")],
            access="local", license="MIT (repo synthetic)",
            caveats=["Synthetic rendered PNG cards used to benchmark AssetCache dedup."],
        ),
]

TRAINED_DATASETS: list[dict[str, Any]] = _TRAINED_CORE + _TRAINED_MORE + _BENCHMARKED_EXTERNAL
