#!/usr/bin/env python3
"""Generate publication-quality figures for MULTIMODAL_CACHE_DECISION_TREES.md.

Reads only:
  - results/benchmark_hard_multimodal_trees.json
  - results/benchmark_images_help_text.json
Writes 3 PNGs (240 DPI) to docs/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#555555"


def _load_json(name: str) -> dict[str, Any]:
    path = ROOT / "results" / name
    return json.loads(path.read_text(encoding="utf-8"))


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#999999")
    ax.set_axisbelow(True)


SARCASM_KEYS = [
    ("mono_zs", "Mono ZS"),
    ("text_only", "Text\nTree"),
    ("image_only", "Image\nTree"),
    ("mm_tree_zs", "MM ZS\nTree"),
    ("late_fusion_linear", "Late\nFusion"),
    ("mm_tree_hybrid", "MM\nHybrid"),
    ("raw_emb_xgb", "Raw Emb\nXGB"),
    ("joint_mm", "Joint MM\nStump"),
]


def _extract_sarcasm_rows(
    d: dict[str, Any], op: str
) -> tuple[list[str], list[float], list[float], list[float], list[float]]:
    labels = [lbl for _, lbl in SARCASM_KEYS]
    f1_768 = [_get_metric(d["fp32_768d"], k, op)["f1"] * 100.0 for k, _ in SARCASM_KEYS]
    f1_256 = [_get_metric(d["int8_256d"], k, op)["f1"] * 100.0 for k, _ in SARCASM_KEYS]
    acc_768 = [_get_metric(d["fp32_768d"], k, op)["acc"] * 100.0 for k, _ in SARCASM_KEYS]
    acc_256 = [_get_metric(d["int8_256d"], k, op)["acc"] * 100.0 for k, _ in SARCASM_KEYS]
    return labels, f1_768, f1_256, acc_768, acc_256


def _get_metric(block: dict[str, Any], key: str, op: str) -> dict[str, float]:
    if key == "mono_zs":
        return block["mono_zs_baseline"]["test_metrics"][op]
    return block["cel_models"][key]["test_metrics"][op]


def _plot_fig1_left(ax: plt.Axes, d: dict[str, Any]) -> None:
    labels, f1_768, f1_256, acc_768, acc_256 = _extract_sarcasm_rows(d, "max_f1")
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1_768, w, label="768d fp32 F1", color=BLUE)
    b2 = ax.bar(x + w / 2, f1_256, w, label="256d int8 F1", color=SKY)
    ax.scatter(x - w / 2, acc_768, color=ORANGE, s=36, zorder=5, label="768d Acc")
    ax.scatter(x + w / 2, acc_256, color=AMBER, marker="D", s=30, zorder=5, label="256d Acc")
    _annotate_bars(ax, b1, "{:.1f}", dy=1.8, fs=7.2, dot_ys=acc_768)
    _annotate_bars(ax, b2, "{:.1f}", dy=1.8, fs=7.2, dot_ys=acc_256)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Locked Test Score (%)", fontsize=9.5)
    ax.set_title("A. MMSD2.0 Locked Test (N=70): Max-F1 & Accuracy", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=False)
    _style_ax(ax)


def _plot_fig1_right(ax: plt.Axes, d: dict[str, Any]) -> None:
    labels, f1_768, f1_256, _, _ = _extract_sarcasm_rows(d, "high_precision")
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1_768, w, label="768d fp32 HP-F1", color=GREEN)
    b2 = ax.bar(x + w / 2, f1_256, w, label="256d int8 HP-F1", color=PURPLE)
    _annotate_bars(ax, b1, "{:.1f}", dy=1.2, fs=7.5)
    _annotate_bars(ax, b2, "{:.1f}", dy=1.2, fs=7.5)
    _add_fig1_callouts(ax, d)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 96)
    ax.set_ylabel("High-Precision F1 (%)", fontsize=9.5)
    ax.set_title("B. High-Precision F1 Collapse vs. Multimodal Rescue", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, frameon=False)
    _style_ax(ax)


def _add_fig1_callouts(ax: plt.Axes, d: dict[str, Any]) -> None:
    c99_j7 = d["fp32_768d"]["cel_models"]["joint_mm"]["throughput"]["c99_m_docs_s"]
    c99_j2 = d["int8_256d"]["cel_models"]["joint_mm"]["throughput"]["c99_m_docs_s"]
    c99_raw = d["fp32_768d"]["cel_models"]["raw_emb_xgb"]["throughput"]["c99_m_docs_s"]
    note = (
        f"C99 CEL Throughput (10k docs):\n"
        f"  Joint MM (256d): {c99_j2:.1f}M docs/s\n"
        f"  Joint MM (768d): {c99_j7:.1f}M docs/s\n"
        f"  Raw 768d XGB:    {c99_raw:.1f}M docs/s"
    )
    ax.text(
        0.03, 0.72, note, transform=ax.transAxes, fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F7F9FB", "edgecolor": "#CCCCCC"},
        family="monospace",
    )


def _annotate_bars(
    ax: plt.Axes, bars: Any, fmt: str, dy: float = 1.0,
    fs: float = 7.5, dot_ys: list[float] | None = None,
    small_fmt: str | None = None,
) -> None:
    for idx, rect in enumerate(bars):
        h = rect.get_height()
        y_base = max(h, dot_ys[idx]) if dot_ys is not None else h
        use_fmt = small_fmt if (small_fmt and h < 0.1) else fmt
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, y_base + dy,
            use_fmt.format(h), ha="center", va="bottom",
            fontsize=fs, color="#222222",
        )


def make_fig1(d: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), constrained_layout=True)
    _plot_fig1_left(ax1, d)
    _plot_fig1_right(ax2, d)
    fig.suptitle(
        "MMSD2.0 Multimodal Sarcasm: Joint Multimodal Embedding Beats Text-Only & Rescues High-Precision F1",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig-mm-1-sarcasm-modalities-and-trees.png", dpi=240)
    plt.close(fig)


FIG2_LABELS = [
    "Uncached\n3-Mode\n(proj.)",
    "Uncached\nJoint MM\n(proj.)",
    "SQLite\n768d fp32\nCache",
    "SQLite\n256d int8\n(Default)",
]


def _fig2_left_data(
    cl: dict[str, Any]
) -> tuple[list[str], list[float], list[str]]:
    s7, s2 = cl["fp32_768d_sweep_ms"] / 1000.0, cl["int8_256d_sweep_ms"] / 1000.0
    h3, hj = cl["proj_132iter_3mode_hours"], cl["proj_132iter_joint_hours"]
    secs = [h3 * 3600.0, hj * 3600.0, s7, s2]
    tags = [
        f"{h3:.1f} h",
        f"{hj:.1f} h",
        f"{s7:.2f} s\n({cl['fp32_768d_speedup_vs_3mode']:,.0f}x)",
        f"{s2:.2f} s\n({cl['int8_256d_speedup_vs_3mode']:,.0f}x)",
    ]
    return FIG2_LABELS, secs, tags


def _plot_fig2_left(ax: plt.Axes, d: dict[str, Any]) -> None:
    labels, secs, tags = _fig2_left_data(d["cold_latency_5item"])
    bars = ax.bar(labels, secs, color=[GREY, AMBER, BLUE, GREEN], width=0.52)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1.5e6)
    for rect, tag in zip(bars, tags):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, rect.get_height() * 1.35,
            tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )
    ax.set_ylabel("Wall Time for 132 Tree Iterations (s, log)", fontsize=9.5)
    ax.set_title("A. 132-Iteration Decision-Tree Sweep (300 Items)", fontsize=10.5, fontweight="bold")
    _style_ax(ax)


def _plot_fig2_right(ax: plt.Axes, d: dict[str, Any]) -> None:
    models = ["joint_mm\n(256d)", "joint_mm\n(768d)", "late_fusion\n(768d)", "mm_hybrid\n(768d)", "raw_xgb\n(768d)"]
    c99_ms = [
        d["int8_256d"]["cel_models"]["joint_mm"]["throughput"]["c99_10k_ms"],
        d["fp32_768d"]["cel_models"]["joint_mm"]["throughput"]["c99_10k_ms"],
        d["fp32_768d"]["cel_models"]["late_fusion_linear"]["throughput"]["c99_10k_ms"],
        d["fp32_768d"]["cel_models"]["mm_tree_hybrid"]["throughput"]["c99_10k_ms"],
        d["fp32_768d"]["cel_models"]["raw_emb_xgb"]["throughput"]["c99_10k_ms"],
    ]
    xgb_ms = [
        d["int8_256d"]["cel_models"]["joint_mm"]["throughput"]["xgb_10k_ms"],
        d["fp32_768d"]["cel_models"]["joint_mm"]["throughput"]["xgb_10k_ms"],
        d["fp32_768d"]["cel_models"]["late_fusion_linear"]["throughput"]["xgb_10k_ms"],
        d["fp32_768d"]["cel_models"]["mm_tree_hybrid"]["throughput"]["xgb_10k_ms"],
        d["fp32_768d"]["cel_models"]["raw_emb_xgb"]["throughput"]["xgb_10k_ms"],
    ]
    _draw_latency_bars(ax, models, c99_ms, xgb_ms)
    _add_db_size_inset(ax, d["db_size_comparison"])


def _draw_latency_bars(
    ax: plt.Axes, models: list[str], c99_ms: list[float], xgb_ms: list[float]
) -> None:
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, c99_ms, w, label="C99 CEL (0-diff)", color=GREEN)
    b2 = ax.bar(x + w / 2, xgb_ms, w, label="XGBoost C++", color=ORANGE)
    _annotate_bars(ax, b1, "{:.2f}", dy=0.06, fs=7.5, small_fmt="{:.3f}")
    _annotate_bars(ax, b2, "{:.2f}", dy=0.06, fs=7.5, small_fmt="{:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.3)
    ax.set_ylim(0, max(xgb_ms) * 1.25)
    ax.set_ylabel("10,000-Doc Latency (ms, lower is faster)", fontsize=9.5)
    ax.set_title("B. Stage-2 Serving Latency (10k Docs) & 900-Vec DB Size", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2, frameon=False)
    _style_ax(ax)


def _add_db_size_inset(ax: plt.Axes, db: dict[str, Any]) -> None:
    note = (
        f"900-Vec SQLite DB Size:\n"
        f"  768d fp32: {db['fp32_768d_only_kb']:,.0f} KB\n"
        f"  256d int8:   {db['int8_256d_kb']:,.0f} KB ({db['compression_ratio']:.1f}x smaller)"
    )
    ax.text(
        0.03, 0.66, note, transform=ax.transAxes, fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F7F9FB", "edgecolor": "#CCCCCC"},
        family="monospace",
    )


def make_fig2(d: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)
    _plot_fig2_left(ax1, d)
    _plot_fig2_right(ax2, d)
    fig.suptitle(
        "SqliteAssetCache (256d int8 Default) Cuts Sweep Time 116,358x (59.7h -> 1.85s) & Shrinks DB 6.8x",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig-mm-2-cache-tree-iteration-speedup.png", dpi=240)
    plt.close(fig)


def _curve_series(
    block: dict[str, Any], method: str, metric: str = "macro_f1"
) -> tuple[list[int], list[float]]:
    ks = [pt["k_text_per_class"] for pt in block["curve"]]
    ys = [pt["methods"][method][metric] * 100.0 for pt in block["curve"]]
    return ks, ys


def _plot_fig3_left(ax: plt.Axes, d: dict[str, Any]) -> None:
    b7, b2 = d["regime_b1_cauldron_768d"], d["regime_b1_cauldron_256d"]
    ks, y_txt7 = _curve_series(b7, "text_only", "acc")
    _, y_ctr7 = _curve_series(b7, "centered_text_plus_images", "acc")
    _, y_zs7 = _curve_series(b7, "image_only_to_text_raw", "acc")
    _, y_txt2 = _curve_series(b2, "text_only", "acc")
    _, y_ctr2 = _curve_series(b2, "centered_text_plus_images", "acc")
    ax.plot(ks, y_txt7, "o--", color=GREY, lw=2.0, label="Text-Only (768d)")
    ax.plot(ks, y_ctr7, "o-", color=BLUE, lw=2.4, label="Centered Text+Images (768d)")
    ax.plot(ks, y_zs7, ":", color=GREEN, lw=2.0, label=f"Zero-Shot Image->Text ({y_zs7[0]:.2f}%)")
    ax.plot(ks, y_txt2, "s--", color=AMBER, lw=1.6, alpha=0.85, label="Text-Only (256d int8)")
    ax.plot(ks, y_ctr2, "s-", color=SKY, lw=1.8, alpha=0.9, label="Centered Text+Images (256d int8)")
    _annotate_cauldron(ax, y_zs7[0])
    ax.set_xlabel("Labeled Text Examples per Class (k)", fontsize=9.5)
    ax.set_ylabel("Pure-Text Test Accuracy (%)", fontsize=9.5)
    ax.set_ylim(20, 105)
    ax.set_title("A. the_cauldron (N=128, 4-Class): Zero-Image Test", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, frameon=False)
    _style_ax(ax)


def _annotate_cauldron(ax: plt.Axes, zs_acc: float) -> None:
    ax.annotate(
        f"Zero-shot Image->Text:\n{zs_acc:.2f}% (k=0 text!)",
        xy=(0, zs_acc), xytext=(2.2, 74.0),
        arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.2},
        fontsize=8.0, fontweight="bold", color=GREEN,
    )


def _plot_fig3_right(ax: plt.Axes, d: dict[str, Any]) -> None:
    b7, b2 = d["regime_b2_mmsd2_768d"], d["regime_b2_mmsd2_256d"]
    ks, y_txt7 = _curve_series(b7, "text_only", "macro_f1")
    _, y_ctr7 = _curve_series(b7, "centered_text_plus_images", "macro_f1")
    _, y_nai7 = _curve_series(b7, "naive_text_plus_images", "macro_f1")
    _, y_txt2 = _curve_series(b2, "text_only", "macro_f1")
    _, y_ctr2 = _curve_series(b2, "centered_text_plus_images", "macro_f1")
    ax.plot(ks, y_txt7, "o--", color=GREY, lw=2.0, label="Text-Only (768d)")
    ax.plot(ks, y_ctr7, "o-", color=BLUE, lw=2.2, label="Centered Text+Imgs (768d)")
    ax.plot(ks, y_nai7, "^-", color=PURPLE, lw=1.8, label="Naive Text+Imgs (768d)")
    ax.plot(ks, y_txt2, "s--", color=AMBER, lw=1.8, label="Text-Only (256d int8)")
    ax.plot(ks, y_ctr2, "s-", color=ORANGE, lw=2.4, label="Centered Text+Imgs (256d int8)")
    _annotate_mmsd_curve(ax, b7, b2)
    ax.set_xlabel("Labeled Text Examples per Class (k)", fontsize=9.5)
    ax.set_ylabel("Pure-Text Test Macro-F1 (%)", fontsize=9.5)
    ax.set_ylim(45, 86)
    ax.set_title("B. MMSD2.0 (N=300, Sarcasm): Zero-Image Test", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, frameon=False)
    _style_ax(ax)


def _annotate_mmsd_curve(
    ax: plt.Axes, b7: dict[str, Any], b2: dict[str, Any]
) -> None:
    k4_t = b7["curve"][1]["methods"]["text_only"]["macro_f1"] * 100.0
    k4_c = b7["curve"][1]["methods"]["centered_text_plus_images"]["macro_f1"] * 100.0
    k80_t2 = b2["curve"][-1]["methods"]["text_only"]["macro_f1"] * 100.0
    k80_c2 = b2["curve"][-1]["methods"]["centered_text_plus_images"]["macro_f1"] * 100.0
    k80_a2 = b2["curve"][-1]["methods"]["centered_text_plus_images"]["acc"] * 100.0
    ax.annotate(
        f"+{k4_c - k4_t:.1f} pp F1 at k=4\n({k4_t:.1f}% -> {k4_c:.1f}%)",
        xy=(4, k4_c), xytext=(12, 60.0),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2},
        fontsize=8.0, fontweight="bold", color=BLUE,
    )
    ax.annotate(
        f"256d int8 at k=80:\n{k80_t2:.1f}% -> {k80_c2:.1f}% F1 / {k80_a2:.1f}% Acc",
        xy=(80, k80_c2), xytext=(38, 81.5),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.2},
        fontsize=8.0, fontweight="bold", color=ORANGE,
    )


def make_fig3(d: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), constrained_layout=True)
    _plot_fig3_left(ax1, d)
    _plot_fig3_right(ax2, d)
    fig.suptitle(
        "Cached Training Images Improve Pure-Text Classifiers (Zero Images at Test Time)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig-mm-3-images-for-text-classifiers.png", dpi=240)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d_trees = _load_json("benchmark_hard_multimodal_trees.json")
    d_img_txt = _load_json("benchmark_images_help_text.json")
    make_fig1(d_trees)
    make_fig2(d_trees)
    make_fig3(d_img_txt)
    print("Generated 3 figures in", OUT_DIR)


if __name__ == "__main__":
    main()
