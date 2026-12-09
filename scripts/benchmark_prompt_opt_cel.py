#!/usr/bin/env python3
"""Prompt Optimization + Fitted Heads + Deterministic `cel-python` (CEL) Decision Tree
Benchmark on Real Multimodal Multi-Turn Conversations (EmbeddingGemma 2).

Compares head-to-head on 64 balanced real multimodal conversations
(24 train / 40 held-out test across 4 domains: `chart_data`, `document_ocr`,
`science_diagram`, `natural_photo`) using pre-cached 768-d embeddings:
  - Image channel (`440M` vision tower, `vt=70`): `img_qa [N, 768]`, `img_cls [N, 768]`
  - Text turns channel (`270M` text tower):       `turn_qa [T, 768]`, `turn_cls [T, 768]`

Classification Architecture:
  - Main Question (`main_domain`): 4-way `ChoiceQuestion` over the 4 domains.
  - 4 High-Priority Subquestions (`sub_chart`, `sub_doc`, `sub_diag`, `sub_photo`):
      * Zero-shot (`P1`, `P2`, `P3`): 2-way `ChoiceQuestion` `{yes, no}` so all 5
        questions share a single `qa` embedding with zero extra forward passes.
      * Fitted (`F1a`, `F1b`): 4 OvR binary heads (`BooleanQuestion` `.head` / linear
        logistic `W, b`) sharing a single `cls` embedding.

Strategies Benchmarked (Main-Only vs. CEL-1Level vs. CEL-2Level Modality-Priority):
  1. `P1_terse`:                     Minimal short labels (270M native DM + BLAS timing)
  2. `P2_descriptive`:               Rich visual + conversational descriptions
  3. `P3_contrastive`:               Disambiguated prompts explicitly contrasting confusable pairs
  4. `F1a_mp_text_fitted_head`:      True MediaPipe `dm.export_fitted_heads(...)` trained on the
                                     24 train conversations' text turns (`cls` space), evaluated on
                                     BOTH `img_cls` + `turn_cls` via native `_eval_native_with_embedding`
                                     AND parsed `(W, b)` batched NumPy BLAS matmul.
  5. `F1b_multimodal_fitted_head`:   L2-regularized linear classifiers (`W, b`) trained directly on
                                     the 24 train conversations' combined `img_cls` + `turn_cls`
                                     embeddings (6-fold grouped CV for reg + OOF CEL threshold tuning).
  6. `Hybrid_best_prompt_fitted_subq`: Best zero-shot prompt (selected strictly on train Macro-F1)
                                     for Main Question + `F1b` multimodal fitted subquestions.

All fusion weights (`w_img`) and CEL thresholds (`t_chart`, `t_doc`, `t_diag`, `t_photo`,
`t_strong`) are tuned strictly on the 24 train conversations (zero test leakage!), then
evaluated on the 40 held-out test conversations with real compiled `celpy.Environment`
programs.

Usage:
  # Run synthetic unit test & pipeline verification (no heavy model/dataset needed):
  python3 scripts/benchmark_prompt_opt_cel.py --selftest

  # Run full benchmark against real cached multimodal conversations:
  python3 scripts/benchmark_prompt_opt_cel.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import celpy
from celpy import celtypes
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    InputPrompt,
)
from mediapipe.tasks.python.retrieval import UniversalEmbedder, UniversalEmbedderOptions

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_batch_throughput_stability import parse_linear_head
from split_decision_pipe import _eval_native_with_embedding

BASE_DIR = SCRIPT_DIR.parent
MODEL_270M = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DEFAULT_DATA_DIR = BASE_DIR / "data" / "multimodal_convs"
DEFAULT_HEADS_DIR = BASE_DIR / "heads" / "multimodal_convs_f1a"
DEFAULT_OUT_JSON = BASE_DIR / "results" / "benchmark_prompt_opt_cel.json"

CLASSES: list[str] = [
    "chart_data",
    "document_ocr",
    "science_diagram",
    "natural_photo",
]
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
SUB_KEYS: list[str] = ["sub_chart", "sub_doc", "sub_diag", "sub_photo"]
SUB_KEY_TO_CLASS: dict[str, str] = dict(zip(SUB_KEYS, CLASSES))

# ---------------------------------------------------------------------------
# 1. Prompt Definitions (P1_terse, P2_descriptive, P3_contrastive)
# ---------------------------------------------------------------------------

PROMPT_STRATEGIES: dict[str, dict[str, Any]] = {
    "P1_terse": {
        "description": "Minimal short labels for Main 4-way + 4 binary {yes, no} Subquestions.",
        "main_instructions": "Classify the domain.",
        "main_criteria": {
            "chart_data": "Chart or graph",
            "document_ocr": "Scanned document",
            "science_diagram": "Science diagram",
            "natural_photo": "Natural photograph",
        },
        "subquestions": {
            "sub_chart": {
                "instructions": "Is this a chart?",
                "criteria": {"yes": "Chart or graph", "no": "Not a chart"},
            },
            "sub_doc": {
                "instructions": "Is this a document?",
                "criteria": {"yes": "Scanned document", "no": "Not a document"},
            },
            "sub_diag": {
                "instructions": "Is this a science diagram?",
                "criteria": {"yes": "Science diagram", "no": "Not a science diagram"},
            },
            "sub_photo": {
                "instructions": "Is this a natural photo?",
                "criteria": {"yes": "Natural photograph", "no": "Not a natural photograph"},
            },
        },
    },
    "P2_descriptive": {
        "description": "Rich visual + conversational feature descriptions for Main + 4 Subquestions.",
        "main_instructions": (
            "Identify the visual and conversational domain of this multimodal input based on "
            "its visual layout, graphical elements, and question style."
        ),
        "main_criteria": {
            "chart_data": (
                "Data visualization chart or statistical plot such as a bar chart, line graph, "
                "pie chart, or scatter plot with numeric axes, percentages, legends, plotted "
                "trends, and questions asking to read, compare, sum, or compute numerical values."
            ),
            "document_ocr": (
                "Scanned or printed text document such as an invoice, form, letter, memo, "
                "receipt, financial report, fax, or archival page with typed or handwritten "
                "fields, headers, dates, addresses, and OCR questions asking to extract verbatim "
                "text or numbers."
            ),
            "science_diagram": (
                "Educational science textbook illustration or schematic diagram such as a food "
                "web, life cycle, anatomy drawing, rock cycle, circuit, solar system, or process "
                "flowchart with arrows, lettered parts, labels, and science comprehension questions."
            ),
            "natural_photo": (
                "Real-world camera photograph of everyday scenes, people, animals, vehicles, "
                "streets, indoor rooms, or outdoor landscapes captured by a camera, with "
                "commonsense visual reasoning questions about objects, actions, locations, or context."
            ),
        },
        "subquestions": {
            "sub_chart": {
                "instructions": (
                    "Determine whether this input shows or asks about a quantitative data chart "
                    "or statistical graph."
                ),
                "criteria": {
                    "yes": (
                        "A bar chart, line graph, pie chart, histogram, or statistical data plot "
                        "showing numeric axes, bars, lines, percentages, series legends, or "
                        "questions comparing plotted numeric data values."
                    ),
                    "no": (
                        "A scanned text document, business form, science textbook illustration, "
                        "or real-world camera photograph without statistical data charts or "
                        "plotted numeric graphs."
                    ),
                },
            },
            "sub_doc": {
                "instructions": (
                    "Determine whether this input shows or asks about a scanned or printed text "
                    "document requiring OCR reading."
                ),
                "criteria": {
                    "yes": (
                        "A scanned paper document, form, letter, memo, invoice, receipt, report, "
                        "directory, or printed page containing typed or handwritten text, dates, "
                        "signatures, headers, or questions asking to read printed fields."
                    ),
                    "no": (
                        "A statistical chart, educational science illustration, or real-world "
                        "camera photograph rather than a scanned text document."
                    ),
                },
            },
            "sub_diag": {
                "instructions": (
                    "Determine whether this input shows or asks about an educational science "
                    "diagram or labeled textbook schematic."
                ),
                "criteria": {
                    "yes": (
                        "An educational science diagram, textbook illustration, biological food "
                        "web, life cycle, anatomy schematic, physical process flowchart, or "
                        "labeled figure with directional arrows, part labels, and science questions."
                    ),
                    "no": (
                        "A statistical bar or line chart, a business or archival text document, "
                        "or an unannotated real-world camera photograph."
                    ),
                },
            },
            "sub_photo": {
                "instructions": (
                    "Determine whether this input shows or asks about a real-world camera "
                    "photograph of everyday scenes."
                ),
                "criteria": {
                    "yes": (
                        "A natural real-world camera photograph depicting people, animals, "
                        "everyday objects, street scenes, sports, buildings, or nature, with "
                        "commonsense visual questions about what is happening in the photo."
                    ),
                    "no": (
                        "A computer-generated statistical chart, a scanned paper document or "
                        "form, or a drawn textbook science diagram with arrows and labels."
                    ),
                },
            },
        },
    },
    "P3_contrastive": {
        "description": (
            "Disambiguated contrastive prompts explicitly separating confusable classes "
            "(charts vs. document tables/letters; labeled science diagrams vs. natural camera photos)."
        ),
        "main_instructions": (
            "Classify the exact source domain by distinguishing plotted statistical charts from "
            "scanned OCR text documents, and drawn labeled science diagrams from real-world "
            "camera photographs."
        ),
        "main_criteria": {
            "chart_data": (
                "Plotted statistical data visualization (bar chart, column chart, line graph, "
                "pie chart, or plotted percentages with x/y axes, data bars, lines, and numeric "
                "comparison questions). NOT a scanned paper letter, form, invoice, or plain "
                "typed document, and NOT a biology or physics textbook diagram."
            ),
            "document_ocr": (
                "Scanned or photographed paper document (business letter, archival memo, filled "
                "form, invoice, receipt, directory, or typed tabular page with letterhead, dates, "
                "addresses, signatures, and verbatim OCR text extraction questions). NOT a "
                "plotted bar/line/pie chart with graphical axes, and NOT a science illustration."
            ),
            "science_diagram": (
                "Drawn educational science schematic or textbook diagram (food web, animal or "
                "plant anatomy, life cycle, weather/rock/water cycle, circuit, or labeled parts "
                "A/B/C/D with arrows and school science questions). NOT a real-world camera "
                "photograph and NOT a statistical bar or pie chart."
            ),
            "natural_photo": (
                "Real-world photographic image taken with a camera showing real people, animals, "
                "food, vehicles, indoor rooms, or outdoor scenes with everyday commonsense "
                "visual questions. NOT a drawn illustration, NOT a labeled textbook diagram, "
                "NOT a plotted chart, and NOT a scanned paper document."
            ),
        },
        "subquestions": {
            "sub_chart": {
                "instructions": (
                    "Distinguish plotted statistical data charts (bars, lines, pie slices, "
                    "numeric axes) from scanned paper documents, science diagrams, and camera photos."
                ),
                "criteria": {
                    "yes": (
                        "Plotted quantitative chart or graph (bar chart, line plot, pie chart, "
                        "stacked bars, numeric axis ticks, legend, percentage labels, questions "
                        "asking for max, min, average, sum, or difference of plotted values)."
                    ),
                    "no": (
                        "Scanned paper document, memo, form, invoice, plain text table without "
                        "plotted bars or lines, drawn science textbook diagram with arrows, or "
                        "real-world camera photograph."
                    ),
                },
            },
            "sub_doc": {
                "instructions": (
                    "Distinguish scanned OCR paper documents (forms, letters, invoices, typed "
                    "pages) from plotted charts, science diagrams, and camera photographs."
                ),
                "criteria": {
                    "yes": (
                        "Scanned or typed paper document, business letter, archival report, form, "
                        "receipt, header or footer, date, address, signature, or verbatim text "
                        "extraction OCR question — even if it contains typed numbers or columns."
                    ),
                    "no": (
                        "Graphical bar, line, or pie chart with plotted axes, drawn educational "
                        "science diagram with biological or physical arrows, or real-world "
                        "natural camera photograph of people, objects, or scenes."
                    ),
                },
            },
            "sub_diag": {
                "instructions": (
                    "Distinguish drawn labeled science diagrams (textbook schematics, cycles, "
                    "anatomy, arrows) from real-world camera photographs, charts, and documents."
                ),
                "criteria": {
                    "yes": (
                        "Drawn or illustrated educational science diagram from a textbook (food "
                        "web, life cycle, plant or human anatomy, planet orbits, rock or water "
                        "cycle, electrical circuit, arrows pointing to labeled parts A/B/C/D, "
                        "school science question)."
                    ),
                    "no": (
                        "Real-world camera photograph of people, animals, or places, statistical "
                        "bar, line, or pie chart with numeric axes, or scanned typed paper "
                        "document, form, or letter."
                    ),
                },
            },
            "sub_photo": {
                "instructions": (
                    "Distinguish real-world camera photographs of everyday scenes from drawn "
                    "science illustrations, plotted charts, and scanned paper documents."
                ),
                "criteria": {
                    "yes": (
                        "Authentic real-world camera photograph of physical scenes, people, "
                        "animals, streets, rooms, sports, or outdoor landscapes with natural "
                        "lighting and commonsense visual QA about objects or actions."
                    ),
                    "no": (
                        "Drawn educational illustration or labeled textbook diagram, "
                        "computer-plotted bar, line, or pie chart, or scanned paper document, "
                        "form, or memo."
                    ),
                },
            },
        },
    },
}


def build_zero_shot_schema(strategy_name: str) -> dict[str, ChoiceQuestion]:
    """Construct the 5-question MediaPipe DecisionMaker schema (Main + 4 {yes, no} Subquestions)."""
    spec = PROMPT_STRATEGIES[strategy_name]
    schema: dict[str, ChoiceQuestion] = {
        "main_domain": ChoiceQuestion(
            instructions=spec["main_instructions"],
            criteria=dict(spec["main_criteria"]),
        )
    }
    for sub_key in SUB_KEYS:
        sub_spec = spec["subquestions"][sub_key]
        schema[sub_key] = ChoiceQuestion(
            instructions=sub_spec["instructions"],
            criteria=dict(sub_spec["criteria"]),
        )
    return schema


# ---------------------------------------------------------------------------
# 2. Real `cel-python` (CEL) Decision Tree Engine
# ---------------------------------------------------------------------------

# Canonical 1-level Subquestion-Priority CEL Tree (exact specification)
CEL_TREE_1LEVEL_EXPR = """
(sub_chart >= t_chart && sub_chart >= sub_doc && sub_chart >= sub_diag && sub_chart >= sub_photo) ? "chart_data"
: (sub_doc >= t_doc && sub_doc >= sub_diag && sub_doc >= sub_photo) ? "document_ocr"
: (sub_diag >= t_diag && sub_diag >= sub_photo) ? "science_diagram"
: (sub_photo >= t_photo) ? "natural_photo"
: (img_main_conf >= txt_main_conf ? img_main_pred : txt_main_pred)
""".strip()

CEL_TREE_1LEVEL_BRANCH_EXPR = """
(sub_chart >= t_chart && sub_chart >= sub_doc && sub_chart >= sub_diag && sub_chart >= sub_photo) ? "sub_chart"
: (sub_doc >= t_doc && sub_doc >= sub_diag && sub_doc >= sub_photo) ? "sub_doc"
: (sub_diag >= t_diag && sub_diag >= sub_photo) ? "sub_diag"
: (sub_photo >= t_photo) ? "sub_photo"
: (img_main_conf >= txt_main_conf ? "main_img_fallback" : "main_txt_fallback")
""".strip()

# Canonical 2-level Modality-Priority CEL Tree:
#   Level 1: Strong visual subquestion (`img_sub_* >= t_strong`) short-circuits immediately
#   Level 2: Combined (image + max text turn) subquestions decide
#   Level 3: Highest-confidence modality Main Question fallback
CEL_TREE_2LEVEL_EXPR = """
(img_sub_chart >= t_strong && img_sub_chart >= img_sub_doc && img_sub_chart >= img_sub_diag && img_sub_chart >= img_sub_photo) ? "chart_data"
: (img_sub_doc >= t_strong && img_sub_doc >= img_sub_diag && img_sub_doc >= img_sub_photo) ? "document_ocr"
: (img_sub_diag >= t_strong && img_sub_diag >= img_sub_photo) ? "science_diagram"
: (img_sub_photo >= t_strong) ? "natural_photo"
: (sub_chart >= t_chart && sub_chart >= sub_doc && sub_chart >= sub_diag && sub_chart >= sub_photo) ? "chart_data"
: (sub_doc >= t_doc && sub_doc >= sub_diag && sub_doc >= sub_photo) ? "document_ocr"
: (sub_diag >= t_diag && sub_diag >= sub_photo) ? "science_diagram"
: (sub_photo >= t_photo) ? "natural_photo"
: (img_main_conf >= txt_main_conf ? img_main_pred : txt_main_pred)
""".strip()

CEL_TREE_2LEVEL_BRANCH_EXPR = """
(img_sub_chart >= t_strong && img_sub_chart >= img_sub_doc && img_sub_chart >= img_sub_diag && img_sub_chart >= img_sub_photo) ? "img_strong_chart"
: (img_sub_doc >= t_strong && img_sub_doc >= img_sub_diag && img_sub_doc >= img_sub_photo) ? "img_strong_doc"
: (img_sub_diag >= t_strong && img_sub_diag >= img_sub_photo) ? "img_strong_diag"
: (img_sub_photo >= t_strong) ? "img_strong_photo"
: (sub_chart >= t_chart && sub_chart >= sub_doc && sub_chart >= sub_diag && sub_chart >= sub_photo) ? "sub_chart"
: (sub_doc >= t_doc && sub_doc >= sub_diag && sub_doc >= sub_photo) ? "sub_doc"
: (sub_diag >= t_diag && sub_diag >= sub_photo) ? "sub_diag"
: (sub_photo >= t_photo) ? "sub_photo"
: (img_main_conf >= txt_main_conf ? "main_img_fallback" : "main_txt_fallback")
""".strip()


class CelDecisionEngine:
    """Compiled `celpy` engine for 1-level and 2-level modality-priority CEL decision trees."""

    def __init__(self) -> None:
        self.env = celpy.Environment()
        self.prog_1level = self.env.program(self.env.compile(CEL_TREE_1LEVEL_EXPR))
        self.prog_1level_branch = self.env.program(self.env.compile(CEL_TREE_1LEVEL_BRANCH_EXPR))
        self.prog_2level = self.env.program(self.env.compile(CEL_TREE_2LEVEL_EXPR))
        self.prog_2level_branch = self.env.program(self.env.compile(CEL_TREE_2LEVEL_BRANCH_EXPR))

    @staticmethod
    def build_activations(
        agg: "AggregatedSignals",
        indices: np.ndarray,
        w_img: float,
        thresholds: tuple[float, float, float, float],
        t_strong: float | None = None,
    ) -> list[dict[str, Any]]:
        """Build `celpy` activation dicts (float64 DoubleType & StringType) for selected convs."""
        t_chart, t_doc, t_diag, t_photo = thresholds
        sub = w_img * agg.img_sub[indices] + (1.0 - w_img) * agg.txt_sub[indices]
        img_sub = agg.img_sub[indices]
        img_conf = agg.img_main_conf[indices]
        txt_conf = agg.txt_main_conf[indices]
        img_pred_idx = agg.img_main_pred_idx[indices]
        txt_pred_idx = agg.txt_main_pred_idx[indices]

        tc = celtypes.DoubleType(float(t_chart))
        td = celtypes.DoubleType(float(t_doc))
        tg = celtypes.DoubleType(float(t_diag))
        tp = celtypes.DoubleType(float(t_photo))
        ts = celtypes.DoubleType(float(t_strong)) if t_strong is not None else None
        cls_cel = [celtypes.StringType(c) for c in CLASSES]

        acts: list[dict[str, Any]] = []
        for k in range(len(indices)):
            act: dict[str, Any] = {
                "sub_chart": celtypes.DoubleType(float(sub[k, 0])),
                "sub_doc": celtypes.DoubleType(float(sub[k, 1])),
                "sub_diag": celtypes.DoubleType(float(sub[k, 2])),
                "sub_photo": celtypes.DoubleType(float(sub[k, 3])),
                "t_chart": tc,
                "t_doc": td,
                "t_diag": tg,
                "t_photo": tp,
                "img_main_conf": celtypes.DoubleType(float(img_conf[k])),
                "txt_main_conf": celtypes.DoubleType(float(txt_conf[k])),
                "img_main_pred": cls_cel[int(img_pred_idx[k])],
                "txt_main_pred": cls_cel[int(txt_pred_idx[k])],
            }
            if ts is not None:
                act["img_sub_chart"] = celtypes.DoubleType(float(img_sub[k, 0]))
                act["img_sub_doc"] = celtypes.DoubleType(float(img_sub[k, 1]))
                act["img_sub_diag"] = celtypes.DoubleType(float(img_sub[k, 2]))
                act["img_sub_photo"] = celtypes.DoubleType(float(img_sub[k, 3]))
                act["t_strong"] = ts
            acts.append(act)
        return acts

    def evaluate_batch(
        self,
        activations: list[dict[str, Any]],
        level: int = 1,
        timing_repeats: int = 5,
    ) -> tuple[np.ndarray, list[str], dict[str, float]]:
        """Run the real compiled `celpy` program on `activations`, timing pure CEL eval."""
        prog = self.prog_1level if level == 1 else self.prog_2level
        branch_prog = self.prog_1level_branch if level == 1 else self.prog_2level_branch
        n = len(activations)

        # Warmup once
        _ = [prog.evaluate(a) for a in activations]

        # Timed repeats of the exact pure classification CEL expression
        run_ms: list[float] = []
        raw_preds: list[str] = []
        for _ in range(timing_repeats):
            t0 = time.perf_counter()
            raw_preds = [str(prog.evaluate(a)) for a in activations]
            run_ms.append((time.perf_counter() - t0) * 1000.0)

        branches = [str(branch_prog.evaluate(a)) for a in activations]
        pred_idx = np.array([CLASS_TO_IDX[p] for p in raw_preds], dtype=np.int64)

        med_batch_ms = float(np.median(run_ms))
        mean_batch_ms = float(np.mean(run_ms))
        cel_timing = {
            "batch_median_ms": round(med_batch_ms, 4),
            "batch_mean_ms": round(mean_batch_ms, 4),
            "per_conv_median_ms": round(med_batch_ms / max(n, 1), 4),
            "per_conv_mean_ms": round(mean_batch_ms / max(n, 1), 4),
            "cel_only_conv_per_sec": round((n / (med_batch_ms / 1000.0)) if med_batch_ms > 0 else 0.0, 2),
        }
        return pred_idx, branches, cel_timing


# ---------------------------------------------------------------------------
# 3. Per-Turn & Per-Modality Aggregation + Exact Float64 Mirror for Tuning
# ---------------------------------------------------------------------------

@dataclass
class AggregatedSignals:
    """Conversation-level aggregated image + multi-turn text probabilities (float64)."""

    img_main_probs: np.ndarray      # [N, 4]
    img_main_pred_idx: np.ndarray   # [N]
    img_main_conf: np.ndarray       # [N]
    img_sub: np.ndarray             # [N, 4]

    txt_main_probs: np.ndarray      # [N, 4] (highest-confidence turn)
    txt_main_pred_idx: np.ndarray   # [N]
    txt_main_conf: np.ndarray       # [N]
    txt_sub: np.ndarray             # [N, 4] (max across turns)
    txt_best_turn_rel: np.ndarray   # [N] relative index of winning turn


def aggregate_conversation_signals(
    img_main_probs: np.ndarray,
    img_sub: np.ndarray,
    turn_main_probs: np.ndarray,
    turn_sub: np.ndarray,
    turn_offsets: np.ndarray,
) -> AggregatedSignals:
    """Aggregate per-image and per-turn probabilities into conversation-level signals.

    - `img_main_probs[i]` -> `img_main_pred_idx[i]`, `img_main_conf[i] = max(probs)`
    - `turn_main_probs[s:e]` -> highest-confidence turn (`argmax_t max(probs_t)`)
    - `turn_sub[s:e]` -> elementwise `max` across all turns for each of the 4 subquestions
    """
    n_conv = img_main_probs.shape[0]
    img_mp = np.asarray(img_main_probs, dtype=np.float64)
    img_sp = np.asarray(img_sub, dtype=np.float64)
    trn_mp = np.asarray(turn_main_probs, dtype=np.float64)
    trn_sp = np.asarray(turn_sub, dtype=np.float64)

    img_pred_idx = np.argmax(img_mp, axis=1).astype(np.int64)
    img_conf = np.max(img_mp, axis=1)

    txt_mp = np.full((n_conv, 4), 0.25, dtype=np.float64)
    txt_pred_idx = np.zeros(n_conv, dtype=np.int64)
    txt_conf = np.zeros(n_conv, dtype=np.float64)
    txt_sp = np.zeros((n_conv, 4), dtype=np.float64)
    txt_best_rel = np.zeros(n_conv, dtype=np.int64)

    for i in range(n_conv):
        s, e = int(turn_offsets[i]), int(turn_offsets[i + 1])
        if e <= s:
            continue
        t_mp = trn_mp[s:e]  # [k, 4]
        t_sp = trn_sp[s:e]  # [k, 4]
        t_confs = np.max(t_mp, axis=1)
        best_rel = int(np.argmax(t_confs))
        txt_mp[i] = t_mp[best_rel]
        txt_pred_idx[i] = int(np.argmax(t_mp[best_rel]))
        txt_conf[i] = float(t_confs[best_rel])
        txt_sp[i] = np.max(t_sp, axis=0)
        txt_best_rel[i] = best_rel

    return AggregatedSignals(
        img_main_probs=img_mp,
        img_main_pred_idx=img_pred_idx,
        img_main_conf=img_conf,
        img_sub=img_sp,
        txt_main_probs=txt_mp,
        txt_main_pred_idx=txt_pred_idx,
        txt_main_conf=txt_conf,
        txt_sub=txt_sp,
        txt_best_turn_rel=txt_best_rel,
    )


def main_only_predict(agg: AggregatedSignals, indices: np.ndarray) -> np.ndarray:
    """Main-Only prediction using the exact CEL fallback rule: higher-confidence modality wins."""
    use_img = agg.img_main_conf[indices] >= agg.txt_main_conf[indices]
    return np.where(use_img, agg.img_main_pred_idx[indices], agg.txt_main_pred_idx[indices])


def mirror_cel_1level(
    agg: AggregatedSignals,
    indices: np.ndarray,
    w_img: float,
    thresholds: tuple[float, float, float, float],
) -> np.ndarray:
    """Exact float64 NumPy mirror of `CEL_TREE_1LEVEL_EXPR` for fast train grid search."""
    t0, t1, t2, t3 = thresholds
    sub = w_img * agg.img_sub[indices] + (1.0 - w_img) * agg.txt_sub[indices]
    s0, s1, s2, s3 = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]

    c0 = (s0 >= t0) & (s0 >= s1) & (s0 >= s2) & (s0 >= s3)
    c1 = (~c0) & (s1 >= t1) & (s1 >= s2) & (s1 >= s3)
    c2 = (~c0) & (~c1) & (s2 >= t2) & (s2 >= s3)
    c3 = (~c0) & (~c1) & (~c2) & (s3 >= t3)

    fallback = main_only_predict(agg, indices)
    preds = fallback.copy()
    preds[c3] = 3
    preds[c2] = 2
    preds[c1] = 1
    preds[c0] = 0
    return preds


def mirror_cel_2level(
    agg: AggregatedSignals,
    indices: np.ndarray,
    w_img: float,
    thresholds: tuple[float, float, float, float],
    t_strong: float,
) -> np.ndarray:
    """Exact float64 NumPy mirror of `CEL_TREE_2LEVEL_EXPR` for fast train grid search."""
    im = agg.img_sub[indices]
    i0, i1, i2, i3 = im[:, 0], im[:, 1], im[:, 2], im[:, 3]

    v0 = (i0 >= t_strong) & (i0 >= i1) & (i0 >= i2) & (i0 >= i3)
    v1 = (~v0) & (i1 >= t_strong) & (i1 >= i2) & (i1 >= i3)
    v2 = (~v0) & (~v1) & (i2 >= t_strong) & (i2 >= i3)
    v3 = (~v0) & (~v1) & (~v2) & (i3 >= t_strong)

    lvl2_preds = mirror_cel_1level(agg, indices, w_img, thresholds)
    preds = lvl2_preds.copy()
    preds[v3] = 3
    preds[v2] = 2
    preds[v1] = 1
    preds[v0] = 0
    return preds


# ---------------------------------------------------------------------------
# 4. Metrics & Branch Breakdown
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute Macro-F1, Macro-Precision, Macro-Recall, Accuracy, and per-class metrics."""
    n = int(len(y_true))
    correct = int(np.sum(y_true == y_pred))
    acc = correct / n if n > 0 else 0.0

    per_class: dict[str, Any] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []

    for c_idx, cls in enumerate(CLASSES):
        tp = int(np.sum((y_true == c_idx) & (y_pred == c_idx)))
        fp = int(np.sum((y_true != c_idx) & (y_pred == c_idx)))
        fn = int(np.sum((y_true == c_idx) & (y_pred != c_idx)))
        support = int(np.sum(y_true == c_idx))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        per_class[cls] = {
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }

    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "accuracy": round(acc, 4),
        "correct": correct,
        "total": n,
        "per_class": per_class,
    }


def _fast_macro_f1_and_acc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Fast scalar (macro_f1, accuracy) for inner grid search loops."""
    acc = float(np.mean(y_true == y_pred))
    f1_sum = 0.0
    for c in range(4):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
    return f1_sum * 0.25, acc


def summarize_cel_branches(
    branches: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Summarize Subquestion-resolved vs. Main-fallback resolution counts and branch accuracy."""
    n = len(branches)
    counts: dict[str, int] = {}
    correct_by_branch: dict[str, int] = {}

    for i, br in enumerate(branches):
        counts[br] = counts.get(br, 0) + 1
        if int(y_true[i]) == int(y_pred[i]):
            correct_by_branch[br] = correct_by_branch.get(br, 0) + 1

    main_keys = ("main_img_fallback", "main_txt_fallback")
    img_strong_keys = ("img_strong_chart", "img_strong_doc", "img_strong_diag", "img_strong_photo")
    sub_combined_keys = ("sub_chart", "sub_doc", "sub_diag", "sub_photo")

    n_main = sum(counts.get(k, 0) for k in main_keys)
    n_img_strong = sum(counts.get(k, 0) for k in img_strong_keys)
    n_sub_comb = sum(counts.get(k, 0) for k in sub_combined_keys)
    n_sub_total = n_img_strong + n_sub_comb

    c_main = sum(correct_by_branch.get(k, 0) for k in main_keys)
    c_sub = sum(correct_by_branch.get(k, 0) for k in img_strong_keys + sub_combined_keys)

    per_branch = {}
    for br in sorted(counts.keys()):
        cnt = counts[br]
        cor = correct_by_branch.get(br, 0)
        per_branch[br] = {
            "count": cnt,
            "pct": round(100.0 * cnt / max(n, 1), 2),
            "correct": cor,
            "accuracy": round(cor / cnt, 4) if cnt > 0 else 0.0,
        }

    return {
        "total_conversations": n,
        "subquestion_resolved": n_sub_total,
        "subquestion_resolved_pct": round(100.0 * n_sub_total / max(n, 1), 2),
        "subquestion_resolved_acc": round(c_sub / n_sub_total, 4) if n_sub_total > 0 else None,
        "img_strong_shortcircuit": n_img_strong,
        "combined_subquestion_resolved": n_sub_comb,
        "main_fallback": n_main,
        "main_fallback_pct": round(100.0 * n_main / max(n, 1), 2),
        "main_fallback_acc": round(c_main / n_main, 4) if n_main > 0 else None,
        "per_branch": per_branch,
    }


# ---------------------------------------------------------------------------
# 5. Strictly Zero-Leakage Train-Only CEL Threshold Tuning
# ---------------------------------------------------------------------------

W_IMG_GRID = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
SHARED_T_GRID = [round(0.25 + 0.05 * k, 2) for k in range(15)]  # 0.25 .. 0.95
COARSE_4D_GRID = [0.35, 0.50, 0.65, 0.80]
COORD_T_GRID = [round(0.20 + 0.05 * k, 2) for k in range(17)]   # 0.20 .. 1.00
T_STRONG_GRID = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]


def _tie_break_score(
    f1: float,
    acc: float,
    w_img: float,
    thresholds: tuple[float, float, float, float],
    t_strong: float | None = None,
) -> tuple[float, float, float]:
    """Maximize train Macro-F1, then train Accuracy, then prefer central calibrated thresholds."""
    t_penalty = sum((t - 0.55) ** 2 for t in thresholds)
    w_penalty = 0.25 * ((w_img - 0.5) ** 2)
    s_penalty = 0.0 if t_strong is None else 0.1 * ((min(t_strong, 1.0) - 0.80) ** 2)
    return (round(f1, 6), round(acc, 6), -(t_penalty + w_penalty + s_penalty))


def tune_cel_1level_on_train(
    agg: AggregatedSignals,
    train_idx: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """Grid search + coordinate refinement for 1-level CEL tree strictly on `train_idx`."""
    best_key = (-1.0, -1.0, -1e9)
    best_w = 0.5
    best_t = (0.55, 0.55, 0.55, 0.55)
    best_f1 = 0.0
    best_acc = 0.0

    # Stage A: Shared threshold sweep + coarse 4D threshold sweep across all w_img
    for w_img in W_IMG_GRID:
        for t in SHARED_T_GRID:
            th = (t, t, t, t)
            preds = mirror_cel_1level(agg, train_idx, w_img, th)
            f1, acc = _fast_macro_f1_and_acc(y_train, preds)
            key = _tie_break_score(f1, acc, w_img, th)
            if key > best_key:
                best_key, best_w, best_t, best_f1, best_acc = key, w_img, th, f1, acc

        for t0 in COARSE_4D_GRID:
            for t1 in COARSE_4D_GRID:
                for t2 in COARSE_4D_GRID:
                    for t3 in COARSE_4D_GRID:
                        th = (t0, t1, t2, t3)
                        preds = mirror_cel_1level(agg, train_idx, w_img, th)
                        f1, acc = _fast_macro_f1_and_acc(y_train, preds)
                        key = _tie_break_score(f1, acc, w_img, th)
                        if key > best_key:
                            best_key, best_w, best_t, best_f1, best_acc = key, w_img, th, f1, acc

    # Stage B: 2 passes of per-class coordinate refinement around best seed
    cur_t = list(best_t)
    for _ in range(2):
        improved = False
        for c in range(4):
            for cand in COORD_T_GRID:
                trial = list(cur_t)
                trial[c] = cand
                th = (trial[0], trial[1], trial[2], trial[3])
                preds = mirror_cel_1level(agg, train_idx, best_w, th)
                f1, acc = _fast_macro_f1_and_acc(y_train, preds)
                key = _tie_break_score(f1, acc, best_w, th)
                if key > best_key:
                    best_key, best_t, best_f1, best_acc = key, th, f1, acc
                    cur_t = list(th)
                    improved = True
        if not improved:
            break

    return {
        "w_img": best_w,
        "t_chart": best_t[0],
        "t_doc": best_t[1],
        "t_diag": best_t[2],
        "t_photo": best_t[3],
        "train_macro_f1": round(best_f1, 4),
        "train_accuracy": round(best_acc, 4),
    }


def tune_cel_2level_on_train(
    agg: AggregatedSignals,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    seed_1level: dict[str, Any],
) -> dict[str, Any]:
    """Tune 2-level Modality-Priority CEL tree (`t_strong` + Level 2 params) strictly on train."""
    seed_w = float(seed_1level["w_img"])
    seed_t = (
        float(seed_1level["t_chart"]),
        float(seed_1level["t_doc"]),
        float(seed_1level["t_diag"]),
        float(seed_1level["t_photo"]),
    )

    best_key = (-1.0, -1.0, -1e9)
    best_w = seed_w
    best_t = seed_t
    best_ts = 0.80
    best_f1 = 0.0
    best_acc = 0.0

    # Stage A: Sweep t_strong with 1-level optimum AND with shared thresholds x w_img
    for ts in T_STRONG_GRID:
        preds = mirror_cel_2level(agg, train_idx, seed_w, seed_t, ts)
        f1, acc = _fast_macro_f1_and_acc(y_train, preds)
        key = _tie_break_score(f1, acc, seed_w, seed_t, ts)
        if key > best_key:
            best_key, best_w, best_t, best_ts, best_f1, best_acc = key, seed_w, seed_t, ts, f1, acc

        for w_img in W_IMG_GRID:
            for t in SHARED_T_GRID:
                th = (t, t, t, t)
                preds = mirror_cel_2level(agg, train_idx, w_img, th, ts)
                f1, acc = _fast_macro_f1_and_acc(y_train, preds)
                key = _tie_break_score(f1, acc, w_img, th, ts)
                if key > best_key:
                    best_key, best_w, best_t, best_ts, best_f1, best_acc = key, w_img, th, ts, f1, acc

    # Stage B: Coordinate refinement on (t_strong, t_chart, t_doc, t_diag, t_photo)
    cur_t = list(best_t)
    cur_ts = best_ts
    for _ in range(2):
        improved = False
        for ts in T_STRONG_GRID:
            th = (cur_t[0], cur_t[1], cur_t[2], cur_t[3])
            preds = mirror_cel_2level(agg, train_idx, best_w, th, ts)
            f1, acc = _fast_macro_f1_and_acc(y_train, preds)
            key = _tie_break_score(f1, acc, best_w, th, ts)
            if key > best_key:
                best_key, best_t, best_ts, best_f1, best_acc = key, th, ts, f1, acc
                cur_ts = ts
                improved = True
        for c in range(4):
            for cand in COORD_T_GRID:
                trial = list(cur_t)
                trial[c] = cand
                th = (trial[0], trial[1], trial[2], trial[3])
                preds = mirror_cel_2level(agg, train_idx, best_w, th, cur_ts)
                f1, acc = _fast_macro_f1_and_acc(y_train, preds)
                key = _tie_break_score(f1, acc, best_w, th, cur_ts)
                if key > best_key:
                    best_key, best_t, best_f1, best_acc = key, th, f1, acc
                    cur_t = list(th)
                    improved = True
        if not improved:
            break

    return {
        "w_img": best_w,
        "t_strong": best_ts,
        "t_chart": best_t[0],
        "t_doc": best_t[1],
        "t_diag": best_t[2],
        "t_photo": best_t[3],
        "train_macro_f1": round(best_f1, 4),
        "train_accuracy": round(best_acc, 4),
    }


# ---------------------------------------------------------------------------
# 6. Pure-NumPy Exact Linear Head Trainers (for F1b Multimodal Fitted Heads)
# ---------------------------------------------------------------------------

def softmax_2d(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_binary_l2_logistic_exact(
    X: np.ndarray,
    y_bin: np.ndarray,
    sample_weight: np.ndarray,
    reg: float = 0.05,
    balance_classes: bool = True,
    max_iter: int = 30,
) -> tuple[np.ndarray, float]:
    """Exact Newton-Raphson L2-regularized binary logistic regression via SVD subspace reduction.

    Because `n_samples <= ~200 < d = 768`, projecting `X = U S Vt` onto the orthonormal
    row basis `Vt` (dim `r <= n`) preserves `||w||_2^2 = ||u||_2^2` exactly and solves
    the strictly convex objective to machine precision in <2 ms.
    """
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y_bin, dtype=np.float64)
    sw = np.asarray(sample_weight, dtype=np.float64).copy()

    if balance_classes:
        pos_w = float(np.sum(sw[y64 > 0.5]))
        neg_w = float(np.sum(sw[y64 <= 0.5]))
        if pos_w > 0 and neg_w > 0:
            sw[y64 > 0.5] *= 0.5 / pos_w
            sw[y64 <= 0.5] *= 0.5 / neg_w
    else:
        sw /= max(float(np.sum(sw)), 1e-12)

    U, S, Vt = np.linalg.svd(X64, full_matrices=False)
    keep = S > 1e-12
    Z = U[:, keep] * S[keep]        # [N, r]
    Vt_k = Vt[keep]                 # [r, D]
    r = Z.shape[1]

    # Augmented feature matrix [Z, 1] for unregularized bias b
    Z_aug = np.concatenate([Z, np.ones((Z.shape[0], 1), dtype=np.float64)], axis=1)
    theta = np.zeros(r + 1, dtype=np.float64)
    reg_diag = np.full(r + 1, reg, dtype=np.float64)
    reg_diag[-1] = 1e-8  # tiny numerical stabilizer on bias

    for _ in range(max_iter):
        logits = Z_aug @ theta
        p = sigmoid(logits)
        grad = Z_aug.T @ (sw * (p - y64)) + reg_diag * theta
        if float(np.linalg.norm(grad)) < 1e-9:
            break
        w_diag = sw * np.maximum(p * (1.0 - p), 1e-8)
        H = (Z_aug.T * w_diag) @ Z_aug + np.diag(reg_diag)
        step = np.linalg.solve(H, grad)

        # Backtracking line search to guarantee strict descent
        def _loss(th: np.ndarray) -> float:
            lg = Z_aug @ th
            # Stable binary cross-entropy: log(1 + exp(lg)) - y * lg
            bce = np.logaddexp(0.0, lg) - y64 * lg
            return float(np.sum(sw * bce) + 0.5 * np.sum(reg_diag * th * th))

        cur_loss = _loss(theta)
        alpha = 1.0
        while alpha > 1e-4:
            cand = theta - alpha * step
            if _loss(cand) <= cur_loss + 1e-12:
                theta = cand
                break
            alpha *= 0.5
        else:
            break

    w = (Vt_k.T @ theta[:r]).astype(np.float32)
    b = float(theta[r])
    return w, b


def fit_multinomial_l2_logistic_exact(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    num_classes: int = 4,
    reg: float = 0.05,
    max_iter: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Newton-Raphson L2-regularized multinomial logistic regression in SVD subspace."""
    X64 = np.asarray(X, dtype=np.float64)
    y_int = np.asarray(y, dtype=np.int64)
    sw = np.asarray(sample_weight, dtype=np.float64).copy()
    sw /= max(float(np.sum(sw)), 1e-12)

    Y = np.zeros((len(y_int), num_classes), dtype=np.float64)
    Y[np.arange(len(y_int)), y_int] = 1.0

    U, S, Vt = np.linalg.svd(X64, full_matrices=False)
    keep = S > 1e-12
    Z = U[:, keep] * S[keep]  # [N, r]
    Vt_k = Vt[keep]           # [r, D]
    r = Z.shape[1]
    p_dim = r + 1

    Z_aug = np.concatenate([Z, np.ones((Z.shape[0], 1), dtype=np.float64)], axis=1)  # [N, p_dim]
    Theta = np.zeros((num_classes, p_dim), dtype=np.float64)
    reg_vec = np.full(p_dim, reg, dtype=np.float64)
    reg_vec[-1] = 1e-8

    def _loss(Th: np.ndarray) -> float:
        lg = Z_aug @ Th.T
        lg_max = np.max(lg, axis=1, keepdims=True)
        lse = lg_max.ravel() + np.log(np.sum(np.exp(lg - lg_max), axis=1))
        nll = lse - lg[np.arange(len(y_int)), y_int]
        return float(np.sum(sw * nll) + 0.5 * np.sum(reg_vec[None, :] * Th * Th))

    # Block-diagonal Newton + exact coupled Hessian (size C*p_dim <= ~500, very fast!)
    for _ in range(max_iter):
        lg = Z_aug @ Theta.T
        probs = softmax_2d(lg)
        diff = (probs - Y) * sw[:, None]  # [N, C]
        G = diff.T @ Z_aug + reg_vec[None, :] * Theta  # [C, p_dim]
        if float(np.linalg.norm(G)) < 1e-8:
            break

        # Build exact coupled Hessian [C*p_dim, C*p_dim]
        H = np.zeros((num_classes * p_dim, num_classes * p_dim), dtype=np.float64)
        for c1 in range(num_classes):
            r1 = slice(c1 * p_dim, (c1 + 1) * p_dim)
            for c2 in range(c1, num_classes):
                r2 = slice(c2 * p_dim, (c2 + 1) * p_dim)
                if c1 == c2:
                    w_c = sw * np.maximum(probs[:, c1] * (1.0 - probs[:, c1]), 1e-8)
                    blk = (Z_aug.T * w_c) @ Z_aug + np.diag(reg_vec)
                    H[r1, r2] = blk
                else:
                    w_c = -sw * probs[:, c1] * probs[:, c2]
                    blk = (Z_aug.T * w_c) @ Z_aug
                    H[r1, r2] = blk
                    H[r2, r1] = blk

        step = np.linalg.solve(H, G.ravel()).reshape(num_classes, p_dim)
        cur_loss = _loss(Theta)
        alpha = 1.0
        while alpha > 1e-4:
            cand = Theta - alpha * step
            if _loss(cand) <= cur_loss + 1e-12:
                Theta = cand
                break
            alpha *= 0.5
        else:
            break

    W = (Theta[:, :r] @ Vt_k).astype(np.float32)  # [C, D]
    b = Theta[:, r].astype(np.float32)            # [C]
    return W, b


def _gather_multimodal_train_samples(
    conv_indices: np.ndarray,
    img_cls: np.ndarray,
    turn_cls: np.ndarray,
    turn_offsets: np.ndarray,
    convs: list[dict[str, Any]],
    labels_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced multimodal training set from `img_cls` + informative `turn_cls`.

    Each conversation contributes total weight 1.0 from its image vector and total weight 1.0
    distributed across its informative text turns (user turns or turns >= 12 chars, falling
    back to all turns if none meet length criteria).
    """
    xs: list[np.ndarray] = []
    ys: list[int] = []
    ws: list[float] = []

    for ci in conv_indices:
        i = int(ci)
        lbl = int(labels_idx[i])
        xs.append(img_cls[i])
        ys.append(lbl)
        ws.append(1.0)

        s, e = int(turn_offsets[i]), int(turn_offsets[i + 1])
        if e > s:
            turns = convs[i]["turns"]
            keep_rel = [
                k for k in range(e - s)
                if turns[k].get("role") == "user" or len(turns[k].get("text", "").strip()) >= 12
            ]
            if not keep_rel:
                keep_rel = list(range(e - s))
            w_turn = 1.0 / len(keep_rel)
            for k in keep_rel:
                xs.append(turn_cls[s + k])
                ys.append(lbl)
                ws.append(w_turn)

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(ws, dtype=np.float64),
    )


def train_f1b_multimodal_heads_with_oof(
    train_idx: np.ndarray,
    img_cls: np.ndarray,
    turn_cls: np.ndarray,
    turn_offsets: np.ndarray,
    convs: list[dict[str, Any]],
    labels_idx: np.ndarray,
    reg_grid: tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
) -> dict[str, Any]:
    """Train `F1b_multimodal_fitted_head` strictly on `train_idx` with 6-fold grouped CV.

    Returns:
      - Final `(W_main [4, 768], b_main [4])` and `(W_sub [4, 768], b_sub [4])` refit on all 24 train convs.
      - Strictly out-of-fold (OOF) train signals `oof_agg` for unbiased CEL threshold tuning!
      - Selected regularization hyperparameters and CV diagnostics.
    """
    n_conv = img_cls.shape[0]
    n_turns = turn_cls.shape[0]

    # Build stratified grouped folds on train_idx (1 conv per class per fold -> 6 folds for 24 train)
    by_class: dict[int, list[int]] = {c: [] for c in range(4)}
    for ci in train_idx:
        by_class[int(labels_idx[int(ci)])].append(int(ci))
    n_folds = min(len(v) for v in by_class.values())
    n_folds = max(2, min(n_folds, 6))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for c in range(4):
        for j, ci in enumerate(by_class[c]):
            folds[j % n_folds].append(ci)

    # Tune reg for Main 4-way and for OvR Subquestions strictly via grouped OOF CV
    best_reg_main = 0.05
    best_main_cv_f1 = -1.0
    best_oof_img_main = np.zeros((n_conv, 4), dtype=np.float64)
    best_oof_trn_main = np.zeros((n_turns, 4), dtype=np.float64)

    for reg in reg_grid:
        oof_im = np.zeros((n_conv, 4), dtype=np.float64)
        oof_tm = np.zeros((n_turns, 4), dtype=np.float64)
        for f in range(n_folds):
            val_convs = np.array(folds[f], dtype=np.int64)
            tr_convs = np.array([ci for k in range(n_folds) if k != f for ci in folds[k]], dtype=np.int64)
            X_tr, y_tr, w_tr = _gather_multimodal_train_samples(
                tr_convs, img_cls, turn_cls, turn_offsets, convs, labels_idx
            )
            Wm, bm = fit_multinomial_l2_logistic_exact(X_tr, y_tr, w_tr, num_classes=4, reg=reg)
            oof_im[val_convs] = softmax_2d(img_cls[val_convs].astype(np.float64) @ Wm.T + bm)
            for vc in val_convs:
                s, e = int(turn_offsets[vc]), int(turn_offsets[vc + 1])
                if e > s:
                    oof_tm[s:e] = softmax_2d(turn_cls[s:e].astype(np.float64) @ Wm.T + bm)

        tmp_agg = aggregate_conversation_signals(
            oof_im, np.zeros((n_conv, 4)), oof_tm, np.zeros((n_turns, 4)), turn_offsets
        )
        preds = main_only_predict(tmp_agg, train_idx)
        f1, _ = _fast_macro_f1_and_acc(labels_idx[train_idx], preds)
        if f1 > best_main_cv_f1:
            best_main_cv_f1 = f1
            best_reg_main = reg
            best_oof_img_main = oof_im
            best_oof_trn_main = oof_tm

    best_reg_sub = 0.05
    best_sub_cv_f1 = -1.0
    best_oof_img_sub = np.zeros((n_conv, 4), dtype=np.float64)
    best_oof_trn_sub = np.zeros((n_turns, 4), dtype=np.float64)

    for reg in reg_grid:
        oof_is = np.zeros((n_conv, 4), dtype=np.float64)
        oof_ts = np.zeros((n_turns, 4), dtype=np.float64)
        for f in range(n_folds):
            val_convs = np.array(folds[f], dtype=np.int64)
            tr_convs = np.array([ci for k in range(n_folds) if k != f for ci in folds[k]], dtype=np.int64)
            X_tr, y_tr, w_tr = _gather_multimodal_train_samples(
                tr_convs, img_cls, turn_cls, turn_offsets, convs, labels_idx
            )
            Ws = np.zeros((4, img_cls.shape[1]), dtype=np.float32)
            bs = np.zeros(4, dtype=np.float32)
            for c in range(4):
                wc, bc = fit_binary_l2_logistic_exact(
                    X_tr, (y_tr == c).astype(np.float64), w_tr, reg=reg, balance_classes=True
                )
                Ws[c] = wc
                bs[c] = bc
            oof_is[val_convs] = sigmoid(img_cls[val_convs].astype(np.float64) @ Ws.T + bs)
            for vc in val_convs:
                s, e = int(turn_offsets[vc]), int(turn_offsets[vc + 1])
                if e > s:
                    oof_ts[s:e] = sigmoid(turn_cls[s:e].astype(np.float64) @ Ws.T + bs)

        # Evaluate OvR argmax on 0.5*img + 0.5*max_turn to select reg_sub cleanly
        tmp_agg = aggregate_conversation_signals(
            best_oof_img_main, oof_is, best_oof_trn_main, oof_ts, turn_offsets
        )
        comb = 0.5 * tmp_agg.img_sub[train_idx] + 0.5 * tmp_agg.txt_sub[train_idx]
        preds = np.argmax(comb, axis=1)
        f1, _ = _fast_macro_f1_and_acc(labels_idx[train_idx], preds)
        if f1 > best_sub_cv_f1:
            best_sub_cv_f1 = f1
            best_reg_sub = reg
            best_oof_img_sub = oof_is
            best_oof_trn_sub = oof_ts

    # Refit final heads on ALL 24 train conversations using CV-selected regularizers
    t0 = time.perf_counter()
    X_all, y_all, w_all = _gather_multimodal_train_samples(
        train_idx, img_cls, turn_cls, turn_offsets, convs, labels_idx
    )
    W_main, b_main = fit_multinomial_l2_logistic_exact(
        X_all, y_all, w_all, num_classes=4, reg=best_reg_main
    )
    W_sub = np.zeros((4, img_cls.shape[1]), dtype=np.float32)
    b_sub = np.zeros(4, dtype=np.float32)
    for c in range(4):
        wc, bc = fit_binary_l2_logistic_exact(
            X_all, (y_all == c).astype(np.float64), w_all, reg=best_reg_sub, balance_classes=True
        )
        W_sub[c] = wc
        b_sub[c] = bc
    fit_ms = (time.perf_counter() - t0) * 1000.0

    oof_agg = aggregate_conversation_signals(
        best_oof_img_main, best_oof_img_sub, best_oof_trn_main, best_oof_trn_sub, turn_offsets
    )

    return {
        "W_main": W_main,
        "b_main": b_main,
        "W_sub": W_sub,
        "b_sub": b_sub,
        "oof_agg": oof_agg,
        "n_train_samples": int(len(X_all)),
        "n_folds": n_folds,
        "best_reg_main": best_reg_main,
        "best_reg_sub": best_reg_sub,
        "oof_main_cv_f1": round(best_main_cv_f1, 4),
        "oof_sub_cv_f1": round(best_sub_cv_f1, 4),
        "refit_ms": round(fit_ms, 3),
    }


# ---------------------------------------------------------------------------
# 7. Batched NumPy BLAS Scoring & Timing
# ---------------------------------------------------------------------------

def score_linear_heads_batched(
    img_vecs: np.ndarray,
    turn_vecs: np.ndarray,
    W_main: np.ndarray,
    b_main: np.ndarray,
    W_sub: np.ndarray,
    b_sub: np.ndarray,
    turn_offsets: np.ndarray,
    test_idx: np.ndarray,
    timing_repeats: int = 25,
) -> tuple[AggregatedSignals, dict[str, float]]:
    """Score Main 4-way (softmax) + 4 OvR Subquestions (sigmoid) via batched NumPy BLAS."""
    W_all_T = np.ascontiguousarray(np.vstack([W_main, W_sub]).T, dtype=np.float32)  # [D, 8]
    b_all = np.ascontiguousarray(np.concatenate([b_main, b_sub]), dtype=np.float32)  # [8]

    # Full dataset scoring (train + test)
    img_logits = img_vecs @ W_all_T + b_all
    trn_logits = turn_vecs @ W_all_T + b_all

    img_mp = softmax_2d(img_logits[:, :4])
    img_sp = sigmoid(img_logits[:, 4:])
    trn_mp = softmax_2d(trn_logits[:, :4])
    trn_sp = sigmoid(trn_logits[:, 4:])
    agg = aggregate_conversation_signals(img_mp, img_sp, trn_mp, trn_sp, turn_offsets)

    # Benchmark Stage 2 BLAS scoring + aggregation strictly on the 40 test conversations
    test_img = np.ascontiguousarray(img_vecs[test_idx], dtype=np.float32)
    test_turn_slices = [turn_vecs[int(turn_offsets[i]):int(turn_offsets[i + 1])] for i in test_idx]
    test_trn = np.ascontiguousarray(np.vstack(test_turn_slices), dtype=np.float32)
    test_offsets = np.zeros(len(test_idx) + 1, dtype=np.int32)
    for k, sl in enumerate(test_turn_slices):
        test_offsets[k + 1] = test_offsets[k] + sl.shape[0]

    def _run_test_blas() -> AggregatedSignals:
        il = test_img @ W_all_T + b_all
        tl = test_trn @ W_all_T + b_all
        return aggregate_conversation_signals(
            softmax_2d(il[:, :4]),
            sigmoid(il[:, 4:]),
            softmax_2d(tl[:, :4]),
            sigmoid(tl[:, 4:]),
            test_offsets,
        )

    # Warmup
    for _ in range(3):
        _ = _run_test_blas()

    times_ms: list[float] = []
    for _ in range(timing_repeats):
        t0 = time.perf_counter()
        _ = _run_test_blas()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    n_test = len(test_idx)
    med_batch_ms = float(np.median(times_ms))
    mean_batch_ms = float(np.mean(times_ms))
    timing = {
        "batch_median_ms": round(med_batch_ms, 4),
        "batch_mean_ms": round(mean_batch_ms, 4),
        "per_conv_median_ms": round(med_batch_ms / max(n_test, 1), 4),
        "per_conv_mean_ms": round(mean_batch_ms / max(n_test, 1), 4),
        "n_test_convs": n_test,
        "n_test_turns": int(test_trn.shape[0]),
    }
    return agg, timing


def benchmark_zero_shot_blas_equivalent(
    img_qa: np.ndarray,
    turn_qa: np.ndarray,
    turn_offsets: np.ndarray,
    test_idx: np.ndarray,
    opt_matrix_12xD: np.ndarray,
    timing_repeats: int = 25,
) -> dict[str, float]:
    """Benchmark batched NumPy BLAS equivalent for 1 Main (4-way) + 4 Subquestions (2-way each).

    Total options = 4 + 4*2 = 12 option vectors -> single SGEMM `[N_vecs, D] @ [D, 12]`,
    followed by per-question softmax (4-way + four 2-way) and conversation aggregation.
    """
    W_T = np.ascontiguousarray(opt_matrix_12xD.T, dtype=np.float32)  # [D, 12]
    test_img = np.ascontiguousarray(img_qa[test_idx], dtype=np.float32)
    test_turn_slices = [turn_qa[int(turn_offsets[i]):int(turn_offsets[i + 1])] for i in test_idx]
    test_trn = np.ascontiguousarray(np.vstack(test_turn_slices), dtype=np.float32)
    test_offsets = np.zeros(len(test_idx) + 1, dtype=np.int32)
    for k, sl in enumerate(test_turn_slices):
        test_offsets[k + 1] = test_offsets[k] + sl.shape[0]

    def _scores_to_probs(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        main_p = softmax_2d(raw[:, :4] * 10.0)
        sub_logits = raw[:, 4:].reshape(-1, 4, 2) * 10.0
        sub_yes = sigmoid(sub_logits[:, :, 0] - sub_logits[:, :, 1])
        return main_p, sub_yes

    def _run_once() -> AggregatedSignals:
        imp, isp = _scores_to_probs(test_img @ W_T)
        tmp, tsp = _scores_to_probs(test_trn @ W_T)
        return aggregate_conversation_signals(imp, isp, tmp, tsp, test_offsets)

    for _ in range(3):
        _ = _run_once()

    times_ms: list[float] = []
    for _ in range(timing_repeats):
        t0 = time.perf_counter()
        _ = _run_once()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    n_test = len(test_idx)
    med_batch_ms = float(np.median(times_ms))
    mean_batch_ms = float(np.mean(times_ms))
    return {
        "batch_median_ms": round(med_batch_ms, 4),
        "batch_mean_ms": round(mean_batch_ms, 4),
        "per_conv_median_ms": round(med_batch_ms / max(n_test, 1), 4),
        "per_conv_mean_ms": round(mean_batch_ms / max(n_test, 1), 4),
        "n_test_convs": n_test,
        "n_test_turns": int(test_trn.shape[0]),
    }


# ---------------------------------------------------------------------------
# 8. Native MediaPipe 270M DecisionMaker Evaluation & F1a Fitted Head Export
# ---------------------------------------------------------------------------

def eval_native_dm_schema(
    dm: DecisionMaker,
    schema: dict[str, Any],
    img_vecs: np.ndarray,
    turn_vecs: np.ndarray,
    turn_offsets: np.ndarray,
    test_idx: np.ndarray,
    sub_is_boolean: bool = False,
) -> tuple[AggregatedSignals, dict[str, float]]:
    """Prewarm `schema` on `270M` DecisionMaker and score ALL images + turns via cached embeddings."""
    t_pw0 = time.perf_counter()
    dm.prewarm_schema(schema)
    prewarm_ms = (time.perf_counter() - t_pw0) * 1000.0

    # Warmup 1 call
    _ = _eval_native_with_embedding(dm, img_vecs[0], schema)

    n_conv = img_vecs.shape[0]
    n_turns = turn_vecs.shape[0]
    img_mp = np.zeros((n_conv, 4), dtype=np.float64)
    img_sp = np.zeros((n_conv, 4), dtype=np.float64)
    trn_mp = np.zeros((n_turns, 4), dtype=np.float64)
    trn_sp = np.zeros((n_turns, 4), dtype=np.float64)

    img_times_ms = np.zeros(n_conv, dtype=np.float64)
    trn_times_ms = np.zeros(n_turns, dtype=np.float64)

    for i in range(n_conv):
        t0 = time.perf_counter()
        res = _eval_native_with_embedding(dm, img_vecs[i], schema)
        img_times_ms[i] = (time.perf_counter() - t0) * 1000.0

        main_probs = res["main_domain"].probabilities
        for c_idx, cls in enumerate(CLASSES):
            img_mp[i, c_idx] = float(main_probs[cls])
        for c_idx, sk in enumerate(SUB_KEYS):
            if sub_is_boolean:
                img_sp[i, c_idx] = float(res[sk].probability_true)
            else:
                img_sp[i, c_idx] = float(res[sk].probabilities["yes"])

    for t in range(n_turns):
        t0 = time.perf_counter()
        res = _eval_native_with_embedding(dm, turn_vecs[t], schema)
        trn_times_ms[t] = (time.perf_counter() - t0) * 1000.0

        main_probs = res["main_domain"].probabilities
        for c_idx, cls in enumerate(CLASSES):
            trn_mp[t, c_idx] = float(main_probs[cls])
        for c_idx, sk in enumerate(SUB_KEYS):
            if sub_is_boolean:
                trn_sp[t, c_idx] = float(res[sk].probability_true)
            else:
                trn_sp[t, c_idx] = float(res[sk].probabilities["yes"])

    # Compute exact per-conversation Stage 2 latency strictly on test_idx
    test_conv_ms: list[float] = []
    for ci in test_idx:
        i = int(ci)
        s, e = int(turn_offsets[i]), int(turn_offsets[i + 1])
        test_conv_ms.append(float(img_times_ms[i] + np.sum(trn_times_ms[s:e])))

    agg = aggregate_conversation_signals(img_mp, img_sp, trn_mp, trn_sp, turn_offsets)
    arr_ms = np.asarray(test_conv_ms, dtype=np.float64)
    timing = {
        "prewarm_ms": round(prewarm_ms, 2),
        "per_conv_mean_ms": round(float(np.mean(arr_ms)), 4),
        "per_conv_median_ms": round(float(np.median(arr_ms)), 4),
        "per_conv_p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
        "batch_total_ms": round(float(np.sum(arr_ms)), 4),
    }
    return agg, timing


def build_f1a_train_text_examples(
    convs: list[dict[str, Any]],
    train_idx: np.ndarray,
) -> dict[str, list[str]]:
    """Extract clean text training examples per class strictly from the 24 train conversations."""
    by_cls: dict[str, list[str]] = {c: [] for c in CLASSES}
    seen_by_cls: dict[str, set[str]] = {c: set() for c in CLASSES}

    for ci in train_idx:
        conv = convs[int(ci)]
        cls = conv["label"]
        turns = conv["turns"]

        # Include informative turns (user questions + substantive assistant responses)
        added_any = False
        for t in turns:
            txt = t.get("text", "").strip()
            if not txt:
                continue
            if t.get("role") == "user" or len(txt) >= 20:
                if txt not in seen_by_cls[cls]:
                    by_cls[cls].append(txt)
                    seen_by_cls[cls].add(txt)
                    added_any = True

        # Also include full conversation transcript (capped for speed) for cross-turn context
        joined = " ".join(t.get("text", "").strip() for t in turns if t.get("text", "").strip()).strip()
        if joined and (not added_any or joined not in seen_by_cls[cls]):
            by_cls[cls].append(joined)
            seen_by_cls[cls].add(joined)

    return by_cls


def export_and_parse_f1a_heads(
    dm_options: DecisionMakerOptions,
    convs: list[dict[str, Any]],
    train_idx: np.ndarray,
    heads_dir: Path,
) -> dict[str, Any]:
    """Train & export MediaPipe `.head` binaries (1 Main Choice + 4 OvR Boolean) on train text turns."""
    heads_dir.mkdir(parents=True, exist_ok=True)
    examples_by_cls = build_f1a_train_text_examples(convs, train_idx)

    train_questions: dict[str, Any] = {
        "main_domain": ChoiceQuestion(
            input_prompt=InputPrompt.CLASSIFICATION,
            examples=examples_by_cls,
            balance_class_weights=True,
        )
    }
    for sub_key, cls in zip(SUB_KEYS, CLASSES):
        neg_examples = [txt for other_cls in CLASSES if other_cls != cls for txt in examples_by_cls[other_cls]]
        train_questions[sub_key] = BooleanQuestion(
            condition=f"Belongs to domain {cls}",
            input_prompt=InputPrompt.CLASSIFICATION,
            positive_examples=examples_by_cls[cls],
            negative_examples=neg_examples,
        )

    dm_train = DecisionMaker.create_from_options(dm_options)
    t0 = time.perf_counter()
    exported = dm_train.export_fitted_heads(train_questions)
    export_ms = (time.perf_counter() - t0) * 1000.0
    dm_train.close()

    head_sizes: dict[str, int] = {}
    for name, data in exported.items():
        (heads_dir / f"{name}.head").write_bytes(data)
        head_sizes[name] = len(data)

    # Parse exact (W, b) from every exported `.head` binary for batched NumPy BLAS parity
    main_cls, W_main_raw, b_main_raw = parse_linear_head(exported["main_domain"])
    # Reorder rows to canonical CLASSES order
    perm = [main_cls.index(c) for c in CLASSES]
    W_main = np.ascontiguousarray(W_main_raw[perm], dtype=np.float32)
    b_main = np.ascontiguousarray(b_main_raw[perm], dtype=np.float32)

    W_sub_rows: list[np.ndarray] = []
    b_sub_vals: list[float] = []
    for sk in SUB_KEYS:
        _, Wb, bb = parse_linear_head(exported[sk])
        assert Wb.shape[0] == 1 and bb.shape[0] == 1, f"Unexpected Boolean head shape for {sk}: {Wb.shape}, {bb.shape}"
        W_sub_rows.append(Wb[0])
        b_sub_vals.append(float(bb[0]))

    W_sub = np.stack(W_sub_rows, axis=0).astype(np.float32)
    b_sub = np.asarray(b_sub_vals, dtype=np.float32)

    loaded_schema: dict[str, Any] = {
        "main_domain": ChoiceQuestion(fitted_head=exported["main_domain"]),
    }
    for sk in SUB_KEYS:
        loaded_schema[sk] = BooleanQuestion(fitted_head=exported[sk], threshold=0.5)

    return {
        "loaded_schema": loaded_schema,
        "W_main": W_main,
        "b_main": b_main,
        "W_sub": W_sub,
        "b_sub": b_sub,
        "export_ms": round(export_ms, 2),
        "head_sizes_bytes": head_sizes,
        "train_example_counts": {c: len(examples_by_cls[c]) for c in CLASSES},
    }


# ---------------------------------------------------------------------------
# 9. Stage 1 Timing Parser & End-to-End Latency Combiner
# ---------------------------------------------------------------------------

def parse_stage1_test_timings(
    timings_json: dict[str, Any],
    test_idx: np.ndarray,
) -> dict[str, float]:
    """Extract per-conversation Stage 1 embedding latencies strictly for the test split."""
    per_conv = timings_json.get("per_conversation")
    if isinstance(per_conv, list) and len(per_conv) > int(np.max(test_idx)):
        qa_ms = []
        cls_ms = []
        img_qa_ms = []
        trn_qa_ms = []
        for ci in test_idx:
            row = per_conv[int(ci)]
            iq = float(row.get("img_qa_ms", row.get("img_embed_ms", 0.0)))
            tq = float(row.get("turns_qa_ms", row.get("turns_embed_ms", 0.0)))
            ic = float(row.get("img_cls_ms", iq))
            tc = float(row.get("turns_cls_ms", tq))
            img_qa_ms.append(iq)
            trn_qa_ms.append(tq)
            qa_ms.append(iq + tq)
            cls_ms.append(ic + tc)
        qa_arr = np.asarray(qa_ms, dtype=np.float64)
        cls_arr = np.asarray(cls_ms, dtype=np.float64)
        both_arr = qa_arr + cls_arr
        return {
            "img_1prefix_mean_ms": round(float(np.mean(img_qa_ms)), 3),
            "turns_1prefix_mean_ms": round(float(np.mean(trn_qa_ms)), 3),
            "qa_1prefix_mean_ms": round(float(np.mean(qa_arr)), 3),
            "qa_1prefix_median_ms": round(float(np.median(qa_arr)), 3),
            "cls_1prefix_mean_ms": round(float(np.mean(cls_arr)), 3),
            "cls_1prefix_median_ms": round(float(np.median(cls_arr)), 3),
            "hybrid_2prefix_mean_ms": round(float(np.mean(both_arr)), 3),
            "hybrid_2prefix_median_ms": round(float(np.median(both_arr)), 3),
        }

    # Fallback to summary_1prefix if per_conversation is absent
    s1 = timings_json.get("summary_1prefix", {})
    tot = float(s1.get("total_conv_stage1_ms", {}).get("mean_ms", 0.0))
    med = float(s1.get("total_conv_stage1_ms", {}).get("median_ms", tot))
    img_m = float(s1.get("img_embed_ms", {}).get("mean_ms", 0.0))
    trn_m = float(s1.get("turns_embed_ms", {}).get("mean_ms", 0.0))
    return {
        "img_1prefix_mean_ms": round(img_m, 3),
        "turns_1prefix_mean_ms": round(trn_m, 3),
        "qa_1prefix_mean_ms": round(tot, 3),
        "qa_1prefix_median_ms": round(med, 3),
        "cls_1prefix_mean_ms": round(tot, 3),
        "cls_1prefix_median_ms": round(med, 3),
        "hybrid_2prefix_mean_ms": round(2.0 * tot, 3),
        "hybrid_2prefix_median_ms": round(2.0 * med, 3),
    }


def build_latency_summary(
    stage1_mean_ms: float,
    stage2_native_ms: float | None,
    stage2_blas_ms: float,
    cel_ms: float,
) -> dict[str, Any]:
    """Compute Stage 2, Cached E2E, and Uncached E2E latency & throughput (conv/sec)."""
    out: dict[str, Any] = {
        "stage1_embed_mean_ms": round(stage1_mean_ms, 3),
        "cel_eval_median_ms": round(cel_ms, 4),
    }

    blas_stage2_total = stage2_blas_ms + cel_ms
    blas_e2e_uncached = stage1_mean_ms + blas_stage2_total
    out["batched_blas"] = {
        "stage2_scoring_ms": round(stage2_blas_ms, 4),
        "stage2_plus_cel_ms": round(blas_stage2_total, 4),
        "cached_throughput_conv_per_sec": round(1000.0 / blas_stage2_total, 2) if blas_stage2_total > 0 else 0.0,
        "scoring_only_throughput_conv_per_sec": round(1000.0 / stage2_blas_ms, 2) if stage2_blas_ms > 0 else 0.0,
        "uncached_e2e_ms": round(blas_e2e_uncached, 3),
        "uncached_e2e_throughput_conv_per_sec": round(1000.0 / blas_e2e_uncached, 3) if blas_e2e_uncached > 0 else 0.0,
    }

    if stage2_native_ms is not None:
        nat_stage2_total = stage2_native_ms + cel_ms
        nat_e2e_uncached = stage1_mean_ms + nat_stage2_total
        out["native_dm"] = {
            "stage2_scoring_ms": round(stage2_native_ms, 4),
            "stage2_plus_cel_ms": round(nat_stage2_total, 4),
            "cached_throughput_conv_per_sec": round(1000.0 / nat_stage2_total, 2) if nat_stage2_total > 0 else 0.0,
            "uncached_e2e_ms": round(nat_e2e_uncached, 3),
            "uncached_e2e_throughput_conv_per_sec": round(1000.0 / nat_e2e_uncached, 3) if nat_e2e_uncached > 0 else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# 10. Full Strategy Evaluator (Main-Only + CEL-1Level + CEL-2Level)
# ---------------------------------------------------------------------------

def evaluate_strategy(
    name: str,
    agg_eval: AggregatedSignals,
    agg_tune: AggregatedSignals,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    cel_engine: CelDecisionEngine,
    stage1_mean_ms: float,
    stage2_native_ms: float | None,
    stage2_blas_ms: float,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Main-Only, CEL-1Level, and CEL-2Level with strict train-only tuning & real `celpy`."""
    # 1. Main-Only (higher-confidence modality) + single-modality diagnostics
    main_train_preds = main_only_predict(agg_tune, train_idx)
    main_test_preds = main_only_predict(agg_eval, test_idx)
    main_train_m = compute_classification_metrics(y_train, main_train_preds)
    main_test_m = compute_classification_metrics(y_test, main_test_preds)

    img_only_test_m = compute_classification_metrics(y_test, agg_eval.img_main_pred_idx[test_idx])
    txt_only_test_m = compute_classification_metrics(y_test, agg_eval.txt_main_pred_idx[test_idx])

    main_latency = build_latency_summary(
        stage1_mean_ms=stage1_mean_ms,
        stage2_native_ms=stage2_native_ms,
        stage2_blas_ms=stage2_blas_ms,
        cel_ms=0.0,
    )

    # 2. 1-Level Subquestion-Priority CEL Tree (tuned strictly on train_idx)
    tuned_1 = tune_cel_1level_on_train(agg_tune, train_idx, y_train)
    th_1 = (tuned_1["t_chart"], tuned_1["t_doc"], tuned_1["t_diag"], tuned_1["t_photo"])

    # Verify real `celpy` parity on BOTH train and test
    mirror_1_test = mirror_cel_1level(agg_eval, test_idx, tuned_1["w_img"], th_1)
    acts_1_test = cel_engine.build_activations(agg_eval, test_idx, tuned_1["w_img"], th_1, t_strong=None)
    cel_1_preds, cel_1_branches, cel_1_timing = cel_engine.evaluate_batch(acts_1_test, level=1)
    assert np.array_equal(cel_1_preds, mirror_1_test), (
        f"[{name}] CEL-1Level parity mismatch between celpy and float64 mirror!"
    )

    cel_1_test_m = compute_classification_metrics(y_test, cel_1_preds)
    cel_1_branch_summary = summarize_cel_branches(cel_1_branches, y_test, cel_1_preds)
    cel_1_latency = build_latency_summary(
        stage1_mean_ms=stage1_mean_ms,
        stage2_native_ms=stage2_native_ms,
        stage2_blas_ms=stage2_blas_ms,
        cel_ms=cel_1_timing["per_conv_median_ms"],
    )

    # 3. 2-Level Modality-Priority CEL Tree (tuned strictly on train_idx)
    tuned_2 = tune_cel_2level_on_train(agg_tune, train_idx, y_train, seed_1level=tuned_1)
    th_2 = (tuned_2["t_chart"], tuned_2["t_doc"], tuned_2["t_diag"], tuned_2["t_photo"])

    mirror_2_test = mirror_cel_2level(agg_eval, test_idx, tuned_2["w_img"], th_2, tuned_2["t_strong"])
    acts_2_test = cel_engine.build_activations(
        agg_eval, test_idx, tuned_2["w_img"], th_2, t_strong=tuned_2["t_strong"]
    )
    cel_2_preds, cel_2_branches, cel_2_timing = cel_engine.evaluate_batch(acts_2_test, level=2)
    assert np.array_equal(cel_2_preds, mirror_2_test), (
        f"[{name}] CEL-2Level parity mismatch between celpy and float64 mirror!"
    )

    cel_2_test_m = compute_classification_metrics(y_test, cel_2_preds)
    cel_2_branch_summary = summarize_cel_branches(cel_2_branches, y_test, cel_2_preds)
    cel_2_latency = build_latency_summary(
        stage1_mean_ms=stage1_mean_ms,
        stage2_native_ms=stage2_native_ms,
        stage2_blas_ms=stage2_blas_ms,
        cel_ms=cel_2_timing["per_conv_median_ms"],
    )

    result: dict[str, Any] = {
        "strategy": name,
        "main_only": {
            "train_macro_f1": main_train_m["macro_f1"],
            "train_accuracy": main_train_m["accuracy"],
            "test_metrics": main_test_m,
            "modality_diagnostics": {
                "image_only_test_macro_f1": img_only_test_m["macro_f1"],
                "image_only_test_accuracy": img_only_test_m["accuracy"],
                "text_only_test_macro_f1": txt_only_test_m["macro_f1"],
                "text_only_test_accuracy": txt_only_test_m["accuracy"],
            },
            "latency": main_latency,
        },
        "cel_1level": {
            "tuned_params": tuned_1,
            "test_metrics": cel_1_test_m,
            "delta_vs_main_macro_f1": round(cel_1_test_m["macro_f1"] - main_test_m["macro_f1"], 4),
            "delta_vs_main_accuracy": round(cel_1_test_m["accuracy"] - main_test_m["accuracy"], 4),
            "branch_breakdown": cel_1_branch_summary,
            "cel_timing": cel_1_timing,
            "latency": cel_1_latency,
            "celpy_mirror_exact_parity": True,
        },
        "cel_2level": {
            "tuned_params": tuned_2,
            "test_metrics": cel_2_test_m,
            "delta_vs_main_macro_f1": round(cel_2_test_m["macro_f1"] - main_test_m["macro_f1"], 4),
            "delta_vs_main_accuracy": round(cel_2_test_m["accuracy"] - main_test_m["accuracy"], 4),
            "branch_breakdown": cel_2_branch_summary,
            "cel_timing": cel_2_timing,
            "latency": cel_2_latency,
            "celpy_mirror_exact_parity": True,
        },
    }
    if extra_meta:
        result["metadata"] = extra_meta
    return result


# ---------------------------------------------------------------------------
# 11. Pretty Console Summary Printer
# ---------------------------------------------------------------------------

def print_summary_table(results: dict[str, Any]) -> None:
    print("\n" + "=" * 122, flush=True)
    print(
        f"{'Strategy / Variant':44s} | {'Acc':>6s} | {'Mac-F1':>6s} | {'Prec':>6s} | {'Rec':>6s} | "
        f"{'SubQ%':>6s} | {'S2+CEL(BLAS)':>12s} | {'Cached c/s':>10s} | {'E2E c/s':>7s}",
        flush=True,
    )
    print("-" * 122, flush=True)

    for strat_key, strat in results["strategies"].items():
        for variant_key, label_suffix in [
            ("main_only", "Main-Only"),
            ("cel_1level", "CEL-1Level"),
            ("cel_2level", "CEL-2Level"),
        ]:
            v = strat[variant_key]
            m = v["test_metrics"]
            sub_pct = (
                f"{v['branch_breakdown']['subquestion_resolved_pct']:5.1f}%"
                if "branch_breakdown" in v
                else "   -  "
            )
            blas = v["latency"]["batched_blas"]
            row_name = f"{strat_key} [{label_suffix}]"
            print(
                f"{row_name:44s} | {m['accuracy']*100:5.1f}% | {m['macro_f1']:6.4f} | "
                f"{m['macro_precision']:6.4f} | {m['macro_recall']:6.4f} | {sub_pct:>6s} | "
                f"{blas['stage2_plus_cel_ms']:9.3f} ms | {blas['cached_throughput_conv_per_sec']:10.1f} | "
                f"{blas['uncached_e2e_throughput_conv_per_sec']:7.2f}",
                flush=True,
            )
        print("-" * 122, flush=True)
    print("=" * 122 + "\n", flush=True)


# ---------------------------------------------------------------------------
# 12. Real Benchmark Runner
# ---------------------------------------------------------------------------

def embed_zero_shot_option_matrix(
    ue: UniversalEmbedder,
    strategy_name: str,
) -> np.ndarray:
    """Embed the 12 zero-shot option prompts (4 main + 4*2 subquestions) once with 270M."""
    spec = PROMPT_STRATEGIES[strategy_name]
    prompts: list[str] = []
    for cls in CLASSES:
        prompts.append(f"title: none | text: {spec['main_instructions']}\n{spec['main_criteria'][cls]}")
    for sk in SUB_KEYS:
        sub = spec["subquestions"][sk]
        prompts.append(f"title: none | text: {sub['instructions']}\n{sub['criteria']['yes']}")
        prompts.append(f"title: none | text: {sub['instructions']}\n{sub['criteria']['no']}")
    vecs = [
        np.asarray(ue.embed_text(p).embeddings[0].embedding, dtype=np.float32)
        for p in prompts
    ]
    return np.stack(vecs, axis=0)


def run_real_benchmark(
    data_dir: Path = DEFAULT_DATA_DIR,
    heads_dir: Path = DEFAULT_HEADS_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    dataset_path = data_dir / "dataset.json"
    npz_path = data_dir / "cached_embeddings.npz"
    timings_path = data_dir / "embed_timings.json"

    for p in (dataset_path, npz_path, timings_path):
        if not p.exists():
            raise FileNotFoundError(f"Required cached dataset file missing: {p}")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    timings_json = json.loads(timings_path.read_text(encoding="utf-8"))
    convs: list[dict[str, Any]] = dataset["conversations"]
    assert dataset["classes"] == CLASSES, f"Class mismatch: {dataset['classes']} != {CLASSES}"

    with np.load(npz_path, allow_pickle=False) as npz:
        img_qa = np.ascontiguousarray(npz["img_qa"], dtype=np.float32)
        img_cls = np.ascontiguousarray(npz["img_cls"], dtype=np.float32)
        turn_qa = np.ascontiguousarray(npz["turn_qa"], dtype=np.float32)
        turn_cls = np.ascontiguousarray(npz["turn_cls"], dtype=np.float32)
        turn_offsets = np.ascontiguousarray(npz["turn_offsets"], dtype=np.int32)

    n_conv = len(convs)
    assert img_qa.shape == (n_conv, 768) and img_cls.shape == (n_conv, 768)
    assert turn_offsets.shape == (n_conv + 1,) and int(turn_offsets[-1]) == turn_qa.shape[0]

    labels_idx = np.array([CLASS_TO_IDX[c["label"]] for c in convs], dtype=np.int64)
    train_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "train"], dtype=np.int64)
    test_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "test"], dtype=np.int64)
    y_train = labels_idx[train_idx]
    y_test = labels_idx[test_idx]

    stage1 = parse_stage1_test_timings(timings_json, test_idx)
    print(
        f"Loaded {n_conv} real multimodal conversations ({len(train_idx)} train, {len(test_idx)} test, "
        f"{turn_qa.shape[0]} turns total) | Stage 1 QA mean={stage1['qa_1prefix_mean_ms']:.1f} ms/conv",
        flush=True,
    )

    cel_engine = CelDecisionEngine()
    dm_options = DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_270M)),
        max_num_tokens=2048,
    )

    # Pre-embed 12 zero-shot option prompts per prompt strategy (for batched NumPy BLAS speed test)
    print("Embedding zero-shot option matrices (270M) for batched BLAS timing...", flush=True)
    ue = UniversalEmbedder.create_from_options(
        UniversalEmbedderOptions(base_options=BaseOptions(model_asset_path=str(MODEL_270M)), l2_normalize=True)
    )
    zs_opt_mats: dict[str, np.ndarray] = {}
    for pname in ("P1_terse", "P2_descriptive", "P3_contrastive"):
        zs_opt_mats[pname] = embed_zero_shot_option_matrix(ue, pname)
    ue.close()

    # Load 270M DecisionMaker once for zero-shot P1/P2/P3 + F1a native evaluation
    print("Loading 270M DecisionMaker for native prewarm & cached-embedding evaluation...", flush=True)
    t_dm0 = time.perf_counter()
    dm = DecisionMaker.create_from_options(dm_options)
    dm_load_ms = (time.perf_counter() - t_dm0) * 1000.0
    print(f"270M DecisionMaker loaded in {dm_load_ms:.1f} ms", flush=True)

    strategies_out: dict[str, Any] = {}
    zs_aggs: dict[str, AggregatedSignals] = {}
    zs_native_ms: dict[str, float] = {}
    zs_blas_ms: dict[str, float] = {}

    # --- Strategies 1-3: Zero-Shot Prompt Optimization (P1, P2, P3) ---
    for pname in ("P1_terse", "P2_descriptive", "P3_contrastive"):
        print(f"\nEvaluating {pname} (270M Native DM + BLAS + CEL)...", flush=True)
        schema = build_zero_shot_schema(pname)
        agg, nat_timing = eval_native_dm_schema(
            dm, schema, img_qa, turn_qa, turn_offsets, test_idx, sub_is_boolean=False
        )
        blas_timing = benchmark_zero_shot_blas_equivalent(
            img_qa, turn_qa, turn_offsets, test_idx, zs_opt_mats[pname]
        )
        zs_aggs[pname] = agg
        zs_native_ms[pname] = nat_timing["per_conv_mean_ms"]
        zs_blas_ms[pname] = blas_timing["per_conv_median_ms"]

        strategies_out[pname] = evaluate_strategy(
            name=pname,
            agg_eval=agg,
            agg_tune=agg,
            train_idx=train_idx,
            test_idx=test_idx,
            y_train=y_train,
            y_test=y_test,
            cel_engine=cel_engine,
            stage1_mean_ms=stage1["qa_1prefix_mean_ms"],
            stage2_native_ms=nat_timing["per_conv_mean_ms"],
            stage2_blas_ms=blas_timing["per_conv_median_ms"],
            extra_meta={
                "embedding_space": "qa",
                "prompt_description": PROMPT_STRATEGIES[pname]["description"],
                "native_dm_timing": nat_timing,
                "blas_timing": blas_timing,
            },
        )

    # --- Strategy 4: F1a_mp_text_fitted_head (True MediaPipe .head exported from train text turns) ---
    print("\nTraining & exporting F1a_mp_text_fitted_head (MediaPipe export_fitted_heads on 24 train convs)...", flush=True)
    f1a = export_and_parse_f1a_heads(dm_options, convs, train_idx, heads_dir)
    print(
        f"Exported 5 MediaPipe .head files in {f1a['export_ms']:.1f} ms | "
        f"sizes={f1a['head_sizes_bytes']}",
        flush=True,
    )

    f1a_agg_native, f1a_nat_timing = eval_native_dm_schema(
        dm, f1a["loaded_schema"], img_cls, turn_cls, turn_offsets, test_idx, sub_is_boolean=True
    )
    dm.close()

    f1a_agg_blas, f1a_blas_timing = score_linear_heads_batched(
        img_cls, turn_cls, f1a["W_main"], f1a["b_main"], f1a["W_sub"], f1a["b_sub"],
        turn_offsets, test_idx,
    )

    # Verify float32 parity between Native MediaPipe .head and parsed (W, b) batched BLAS!
    max_main_diff = float(np.max(np.abs(f1a_agg_native.img_main_probs - f1a_agg_blas.img_main_probs)))
    max_sub_diff = float(np.max(np.abs(f1a_agg_native.img_sub - f1a_agg_blas.img_sub)))
    max_txt_main_diff = float(np.max(np.abs(f1a_agg_native.txt_main_probs - f1a_agg_blas.txt_main_probs)))
    max_txt_sub_diff = float(np.max(np.abs(f1a_agg_native.txt_sub - f1a_agg_blas.txt_sub)))
    print(
        f"F1a Native `.head` vs Parsed `(W, b)` BLAS max prob diff: "
        f"img_main={max_main_diff:.2e}, img_sub={max_sub_diff:.2e}, "
        f"txt_main={max_txt_main_diff:.2e}, txt_sub={max_txt_sub_diff:.2e}",
        flush=True,
    )

    strategies_out["F1a_mp_text_fitted_head"] = evaluate_strategy(
        name="F1a_mp_text_fitted_head",
        agg_eval=f1a_agg_native,
        agg_tune=f1a_agg_native,
        train_idx=train_idx,
        test_idx=test_idx,
        y_train=y_train,
        y_test=y_test,
        cel_engine=cel_engine,
        stage1_mean_ms=stage1["cls_1prefix_mean_ms"],
        stage2_native_ms=f1a_nat_timing["per_conv_mean_ms"],
        stage2_blas_ms=f1a_blas_timing["per_conv_median_ms"],
        extra_meta={
            "embedding_space": "cls",
            "export_ms": f1a["export_ms"],
            "head_sizes_bytes": f1a["head_sizes_bytes"],
            "train_example_counts": f1a["train_example_counts"],
            "native_dm_timing": f1a_nat_timing,
            "blas_timing": f1a_blas_timing,
            "native_vs_blas_max_prob_diff": {
                "img_main": float(f"{max_main_diff:.3e}"),
                "img_sub": float(f"{max_sub_diff:.3e}"),
                "txt_main": float(f"{max_txt_main_diff:.3e}"),
                "txt_sub": float(f"{max_txt_sub_diff:.3e}"),
            },
        },
    )

    # --- Strategy 5: F1b_multimodal_fitted_head (Linear W, b on combined train img_cls + turn_cls) ---
    print("\nTraining F1b_multimodal_fitted_head (6-fold grouped CV on train img_cls + turn_cls)...", flush=True)
    f1b = train_f1b_multimodal_heads_with_oof(
        train_idx, img_cls, turn_cls, turn_offsets, convs, labels_idx
    )
    f1b_agg_eval, f1b_blas_timing = score_linear_heads_batched(
        img_cls, turn_cls, f1b["W_main"], f1b["b_main"], f1b["W_sub"], f1b["b_sub"],
        turn_offsets, test_idx,
    )
    print(
        f"F1b trained ({f1b['n_train_samples']} multimodal samples, {f1b['n_folds']}-fold CV): "
        f"reg_main={f1b['best_reg_main']} (OOF F1={f1b['oof_main_cv_f1']}), "
        f"reg_sub={f1b['best_reg_sub']} (OOF F1={f1b['oof_sub_cv_f1']}), refit={f1b['refit_ms']:.2f} ms",
        flush=True,
    )

    strategies_out["F1b_multimodal_fitted_head"] = evaluate_strategy(
        name="F1b_multimodal_fitted_head",
        agg_eval=f1b_agg_eval,
        agg_tune=f1b["oof_agg"],  # Strictly out-of-fold train predictions -> zero threshold overfit!
        train_idx=train_idx,
        test_idx=test_idx,
        y_train=y_train,
        y_test=y_test,
        cel_engine=cel_engine,
        stage1_mean_ms=stage1["cls_1prefix_mean_ms"],
        stage2_native_ms=None,
        stage2_blas_ms=f1b_blas_timing["per_conv_median_ms"],
        extra_meta={
            "embedding_space": "cls",
            "threshold_tuning_source": "6fold_grouped_oof_train",
            "n_train_samples": f1b["n_train_samples"],
            "n_cv_folds": f1b["n_folds"],
            "best_reg_main": f1b["best_reg_main"],
            "best_reg_sub": f1b["best_reg_sub"],
            "oof_main_cv_f1": f1b["oof_main_cv_f1"],
            "oof_sub_cv_f1": f1b["oof_sub_cv_f1"],
            "refit_ms": f1b["refit_ms"],
            "blas_timing": f1b_blas_timing,
        },
    )

    # --- Strategy 6: Hybrid (Best Train Zero-Shot Main + F1b Multimodal Fitted Subquestions) ---
    best_prompt_name = max(
        ("P1_terse", "P2_descriptive", "P3_contrastive"),
        key=lambda p: (
            strategies_out[p]["main_only"]["train_macro_f1"],
            strategies_out[p]["main_only"]["train_accuracy"],
        ),
    )
    print(
        f"\nEvaluating Hybrid_best_prompt_fitted_subq "
        f"(Main={best_prompt_name} selected on train + Subquestions=F1b_multimodal_fitted_head)...",
        flush=True,
    )
    bp_agg = zs_aggs[best_prompt_name]

    hybrid_agg_eval = AggregatedSignals(
        img_main_probs=bp_agg.img_main_probs,
        img_main_pred_idx=bp_agg.img_main_pred_idx,
        img_main_conf=bp_agg.img_main_conf,
        img_sub=f1b_agg_eval.img_sub,
        txt_main_probs=bp_agg.txt_main_probs,
        txt_main_pred_idx=bp_agg.txt_main_pred_idx,
        txt_main_conf=bp_agg.txt_main_conf,
        txt_sub=f1b_agg_eval.txt_sub,
        txt_best_turn_rel=bp_agg.txt_best_turn_rel,
    )
    hybrid_agg_tune = AggregatedSignals(
        img_main_probs=bp_agg.img_main_probs,
        img_main_pred_idx=bp_agg.img_main_pred_idx,
        img_main_conf=bp_agg.img_main_conf,
        img_sub=f1b["oof_agg"].img_sub,
        txt_main_probs=bp_agg.txt_main_probs,
        txt_main_pred_idx=bp_agg.txt_main_pred_idx,
        txt_main_conf=bp_agg.txt_main_conf,
        txt_sub=f1b["oof_agg"].txt_sub,
        txt_best_turn_rel=bp_agg.txt_best_turn_rel,
    )

    strategies_out["Hybrid_best_prompt_fitted_subq"] = evaluate_strategy(
        name="Hybrid_best_prompt_fitted_subq",
        agg_eval=hybrid_agg_eval,
        agg_tune=hybrid_agg_tune,
        train_idx=train_idx,
        test_idx=test_idx,
        y_train=y_train,
        y_test=y_test,
        cel_engine=cel_engine,
        stage1_mean_ms=stage1["hybrid_2prefix_mean_ms"],
        stage2_native_ms=zs_native_ms[best_prompt_name] + f1b_blas_timing["per_conv_median_ms"],
        stage2_blas_ms=zs_blas_ms[best_prompt_name] + f1b_blas_timing["per_conv_median_ms"],
        extra_meta={
            "embedding_space": "qa_main + cls_subquestions",
            "selected_main_prompt_by_train_f1": best_prompt_name,
            "subquestion_source": "F1b_multimodal_fitted_head",
            "note": "Uncached E2E reflects 2-prefix Stage 1 (qa + cls); cached E2E scores precomputed vectors.",
        },
    )

    total_sec = time.perf_counter() - t_start
    output = {
        "benchmark": "embeddinggemma2_prompt_opt_fitted_heads_cel",
        "mode": "real",
        "classes": CLASSES,
        "subquestion_keys": SUB_KEYS,
        "dataset_summary": {
            "data_dir": str(data_dir),
            "n_conversations": n_conv,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_turns_total": int(turn_qa.shape[0]),
            "mean_turns_per_conv": round(turn_qa.shape[0] / n_conv, 3),
        },
        "models": {
            "stage2_decision_maker": str(MODEL_270M),
            "dm_270m_load_ms": round(dm_load_ms, 2),
            "stage1_test_timings": stage1,
        },
        "cel_expressions": {
            "cel_1level": CEL_TREE_1LEVEL_EXPR,
            "cel_2level": CEL_TREE_2LEVEL_EXPR,
        },
        "strategies": strategies_out,
        "runtime_sec": round(total_sec, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print_summary_table(output)
    print(f"Saved full results to {out_json} (total runtime: {total_sec:.1f}s)", flush=True)
    return output


# ---------------------------------------------------------------------------
# 13. Synthetic Self-Test Mode (`--selftest`) — Zero Heavy Model Runs!
# ---------------------------------------------------------------------------

def run_selftest() -> None:
    """Fast, comprehensive unit test of the full pipeline using synthetic 768-d dummy data.

    Verifies:
      1. All P1/P2/P3 prompt schemas construct valid MediaPipe `ChoiceQuestion` objects.
      2. `parse_linear_head` parses existing Choice & Boolean `.head` files (if present).
      3. Per-turn & per-modality aggregation (max across turns for subq, max-conf turn for main).
      4. `F1b` pure-NumPy SVD-reduced exact Newton logistic heads + 6-fold grouped CV + OOF tuning.
      5. Real `celpy.Environment` compilation, execution, timing, and 100% parity with float64 mirror
         for BOTH 1-level and 2-level Modality-Priority CEL trees.
      6. Zero-leakage train-only threshold tuning, branch breakdown accounting, Hybrid strategy,
         latency/throughput math, and JSON serialization.
    """
    t0 = time.perf_counter()
    print("=== Running --selftest (synthetic 64-conv multimodal pipeline + real celpy) ===", flush=True)

    # 1. Verify all P1/P2/P3 MediaPipe ChoiceQuestion schemas
    for pname in ("P1_terse", "P2_descriptive", "P3_contrastive"):
        schema = build_zero_shot_schema(pname)
        assert set(schema.keys()) == {"main_domain", *SUB_KEYS}
        assert set(schema["main_domain"].criteria.keys()) == set(CLASSES)
        for sk in SUB_KEYS:
            assert set(schema[sk].criteria.keys()) == {"yes", "no"}
    print("  [PASS] P1/P2/P3 MediaPipe ChoiceQuestion schemas validated", flush=True)

    # 2. Verify parse_linear_head on existing .head files if available
    existing_heads_dir = BASE_DIR / "heads"
    for hname, expected_k in [("agnews_fitted.head", 4), ("needs_escalation.head", 1)]:
        hp = existing_heads_dir / hname
        if hp.exists():
            cls_names, W, b = parse_linear_head(hp.read_bytes())
            assert W.shape == (expected_k, 768) and b.shape == (expected_k,)
            print(f"  [PASS] parse_linear_head({hname}): classes={cls_names}, W={W.shape}, b={b.shape}", flush=True)

    # 3. Synthesize realistic 64-conv (24 train / 40 test, 4 balanced classes, multi-turn) dataset
    rng = np.random.default_rng(2026)
    d = 768
    n_train_per_cls, n_test_per_cls = 6, 10
    n_conv = 4 * (n_train_per_cls + n_test_per_cls)  # 64

    # Orthogonal class prototypes in 768-d space
    proto_raw = rng.standard_normal((4, d)).astype(np.float64)
    protos, _ = np.linalg.qr(proto_raw.T)
    protos = protos[:, :4].T.astype(np.float32)  # [4, 768] orthonormal

    convs: list[dict[str, Any]] = []
    img_qa = np.zeros((n_conv, d), dtype=np.float32)
    img_cls = np.zeros((n_conv, d), dtype=np.float32)
    turn_qa_list: list[np.ndarray] = []
    turn_cls_list: list[np.ndarray] = []
    turn_offsets = [0]

    def _unit(v: np.ndarray) -> np.ndarray:
        return (v / np.maximum(np.linalg.norm(v), 1e-12)).astype(np.float32)

    idx = 0
    for split, per_cls in [("train", n_train_per_cls), ("test", n_test_per_cls)]:
        for c_idx, cls in enumerate(CLASSES):
            for j in range(per_cls):
                n_turns = int(rng.integers(2, 7))
                turns = []
                # Image has strong class signal on 80% of convs, noisy on 20%
                img_sig = 0.55 if rng.random() < 0.8 else 0.10
                base_noise_qa = rng.standard_normal(d).astype(np.float32) * 0.15
                base_noise_cls = rng.standard_normal(d).astype(np.float32) * 0.15
                img_qa[idx] = _unit(img_sig * protos[c_idx] + base_noise_qa)
                img_cls[idx] = _unit(img_sig * protos[c_idx] + base_noise_cls)

                for t in range(n_turns):
                    role = "user" if t % 2 == 0 else "assistant"
                    # User turns carry stronger class signal than short assistant answers
                    t_sig = 0.45 if role == "user" else 0.12
                    turns.append({
                        "role": role,
                        "text": f"Synthetic {cls} turn {t} with detailed question text." if role == "user" else "42",
                    })
                    turn_qa_list.append(_unit(t_sig * protos[c_idx] + rng.standard_normal(d).astype(np.float32) * 0.18))
                    turn_cls_list.append(_unit(t_sig * protos[c_idx] + rng.standard_normal(d).astype(np.float32) * 0.18))

                turn_offsets.append(len(turn_qa_list))
                convs.append({
                    "id": f"{cls}_{idx:02d}",
                    "split": split,
                    "label": cls,
                    "source_config": "synthetic",
                    "image_path": f"/tmp/{cls}_{idx:02d}.jpg",
                    "turns": turns,
                })
                idx += 1

    turn_qa = np.stack(turn_qa_list, axis=0)
    turn_cls = np.stack(turn_cls_list, axis=0)
    turn_offsets_arr = np.asarray(turn_offsets, dtype=np.int32)
    labels_idx = np.array([CLASS_TO_IDX[c["label"]] for c in convs], dtype=np.int64)
    train_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "train"], dtype=np.int64)
    test_idx = np.array([i for i, c in enumerate(convs) if c["split"] == "test"], dtype=np.int64)
    y_train = labels_idx[train_idx]
    y_test = labels_idx[test_idx]

    # Verify F1a train text builder
    ex_by_cls = build_f1a_train_text_examples(convs, train_idx)
    assert all(len(ex_by_cls[c]) >= 6 for c in CLASSES)
    print(f"  [PASS] Synthetic dataset built: 64 convs (24 train / 40 test), {len(turn_qa)} turns", flush=True)

    # Verify Stage 1 timings parser
    dummy_timings = {
        "per_conversation": [
            {
                "id": c["id"],
                "split": c["split"],
                "img_qa_ms": 2400.0,
                "img_cls_ms": 2400.0,
                "turns_qa_ms": 180.0 * len(c["turns"]),
                "turns_cls_ms": 180.0 * len(c["turns"]),
            }
            for c in convs
        ]
    }
    stage1 = parse_stage1_test_timings(dummy_timings, test_idx)
    assert stage1["qa_1prefix_mean_ms"] > 2500.0 and stage1["hybrid_2prefix_mean_ms"] > 5000.0
    print(f"  [PASS] Stage 1 timings parser validated: QA={stage1['qa_1prefix_mean_ms']:.1f} ms/conv", flush=True)

    # 4. Synthetic Zero-Shot P1/P2/P3 (increasing prototype alignment) + real celpy engine
    cel_engine = CelDecisionEngine()
    strategies_out: dict[str, Any] = {}
    zs_aggs: dict[str, AggregatedSignals] = {}
    zs_blas_ms: dict[str, float] = {}

    for pname, noise_scale in [("P1_terse", 0.35), ("P2_descriptive", 0.20), ("P3_contrastive", 0.10)]:
        W_main_syn = np.stack([_unit(protos[c] + rng.standard_normal(d).astype(np.float32) * noise_scale) for c in range(4)]) * 8.0
        b_main_syn = np.zeros(4, dtype=np.float32)
        W_sub_syn = np.stack([_unit(protos[c] + rng.standard_normal(d).astype(np.float32) * (noise_scale * 0.7)) for c in range(4)]) * 9.0
        b_sub_syn = np.full(4, -0.5, dtype=np.float32)

        agg, blas_t = score_linear_heads_batched(
            img_qa, turn_qa, W_main_syn, b_main_syn, W_sub_syn, b_sub_syn, turn_offsets_arr, test_idx
        )
        opt12 = np.vstack([W_main_syn, W_sub_syn, -W_sub_syn])
        zs_blas_t = benchmark_zero_shot_blas_equivalent(img_qa, turn_qa, turn_offsets_arr, test_idx, opt12)
        zs_aggs[pname] = agg
        zs_blas_ms[pname] = zs_blas_t["per_conv_median_ms"]

        strategies_out[pname] = evaluate_strategy(
            name=pname,
            agg_eval=agg,
            agg_tune=agg,
            train_idx=train_idx,
            test_idx=test_idx,
            y_train=y_train,
            y_test=y_test,
            cel_engine=cel_engine,
            stage1_mean_ms=stage1["qa_1prefix_mean_ms"],
            stage2_native_ms=0.85,
            stage2_blas_ms=zs_blas_t["per_conv_median_ms"],
        )

    # 5. Synthetic F1a (text-only linear head) and real F1b (multimodal linear head + 6-fold CV OOF)
    f1b = train_f1b_multimodal_heads_with_oof(
        train_idx, img_cls, turn_cls, turn_offsets_arr, convs, labels_idx
    )
    f1b_agg, f1b_blas_t = score_linear_heads_batched(
        img_cls, turn_cls, f1b["W_main"], f1b["b_main"], f1b["W_sub"], f1b["b_sub"],
        turn_offsets_arr, test_idx,
    )
    strategies_out["F1b_multimodal_fitted_head"] = evaluate_strategy(
        name="F1b_multimodal_fitted_head",
        agg_eval=f1b_agg,
        agg_tune=f1b["oof_agg"],
        train_idx=train_idx,
        test_idx=test_idx,
        y_train=y_train,
        y_test=y_test,
        cel_engine=cel_engine,
        stage1_mean_ms=stage1["cls_1prefix_mean_ms"],
        stage2_native_ms=None,
        stage2_blas_ms=f1b_blas_t["per_conv_median_ms"],
    )

    # 6. Synthetic Hybrid (Best Train Prompt + F1b Fitted Subquestions)
    best_p = max(
        ("P1_terse", "P2_descriptive", "P3_contrastive"),
        key=lambda p: (strategies_out[p]["main_only"]["train_macro_f1"], strategies_out[p]["main_only"]["train_accuracy"]),
    )
    bp_agg = zs_aggs[best_p]
    hyb_eval = AggregatedSignals(
        img_main_probs=bp_agg.img_main_probs,
        img_main_pred_idx=bp_agg.img_main_pred_idx,
        img_main_conf=bp_agg.img_main_conf,
        img_sub=f1b_agg.img_sub,
        txt_main_probs=bp_agg.txt_main_probs,
        txt_main_pred_idx=bp_agg.txt_main_pred_idx,
        txt_main_conf=bp_agg.txt_main_conf,
        txt_sub=f1b_agg.txt_sub,
        txt_best_turn_rel=bp_agg.txt_best_turn_rel,
    )
    hyb_tune = AggregatedSignals(
        img_main_probs=bp_agg.img_main_probs,
        img_main_pred_idx=bp_agg.img_main_pred_idx,
        img_main_conf=bp_agg.img_main_conf,
        img_sub=f1b["oof_agg"].img_sub,
        txt_main_probs=bp_agg.txt_main_probs,
        txt_main_pred_idx=bp_agg.txt_main_pred_idx,
        txt_main_conf=bp_agg.txt_main_conf,
        txt_sub=f1b["oof_agg"].txt_sub,
        txt_best_turn_rel=bp_agg.txt_best_turn_rel,
    )
    strategies_out["Hybrid_best_prompt_fitted_subq"] = evaluate_strategy(
        name="Hybrid_best_prompt_fitted_subq",
        agg_eval=hyb_eval,
        agg_tune=hyb_tune,
        train_idx=train_idx,
        test_idx=test_idx,
        y_train=y_train,
        y_test=y_test,
        cel_engine=cel_engine,
        stage1_mean_ms=stage1["hybrid_2prefix_mean_ms"],
        stage2_native_ms=0.85 + f1b_blas_t["per_conv_median_ms"],
        stage2_blas_ms=zs_blas_ms[best_p] + f1b_blas_t["per_conv_median_ms"],
    )

    # Verify JSON round-trip & sanity bounds
    payload = {
        "benchmark": "embeddinggemma2_prompt_opt_fitted_heads_cel",
        "mode": "selftest",
        "strategies": strategies_out,
    }
    serialized = json.dumps(payload, indent=2)
    parsed = json.loads(serialized)
    assert len(parsed["strategies"]) == 5
    for skey, sval in parsed["strategies"].items():
        for lvl in ("cel_1level", "cel_2level"):
            assert sval[lvl]["celpy_mirror_exact_parity"] is True
            bb = sval[lvl]["branch_breakdown"]
            assert bb["subquestion_resolved"] + bb["main_fallback"] == 40
            assert 0.0 <= sval[lvl]["test_metrics"]["macro_f1"] <= 1.0

    print_summary_table(payload)
    print(
        f"=== ALL --selftest CHECKS PASSED in {time.perf_counter() - t0:.2f}s "
        f"(100% celpy parity, JSON valid, 0 errors) ===",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prompt Optimization + Fitted Heads + Real CEL Tree Benchmark (EmbeddingGemma 2)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run fast synthetic unit test of the full pipeline & real celpy engine without loading heavy models.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing dataset.json, cached_embeddings.npz, and embed_timings.json.",
    )
    parser.add_argument(
        "--heads-dir",
        type=Path,
        default=DEFAULT_HEADS_DIR,
        help="Directory to save exported F1a MediaPipe .head files.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Path to write full benchmark results JSON.",
    )
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
    else:
        run_real_benchmark(data_dir=args.data_dir, heads_dir=args.heads_dir, out_json=args.out_json)


if __name__ == "__main__":
    main()
