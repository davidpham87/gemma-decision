#!/usr/bin/env python3
"""Generate 240-DPI publication figures for MMSD2.0 visual-token distance study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#555555"
PALETTE = (BLUE, ORANGE, GREEN, PURPLE, AMBER)


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean publication spine and grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#999999")
    ax.set_axisbelow(True)


def _smooth_density(counts: list[int], edges: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized bin density and Gaussian-smoothed curve from histogram."""
    c = np.asarray(counts, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    widths = np.maximum(np.diff(e), 1e-12)
    density = c / max(float(np.sum(c * widths)), 1e-12)
    centers = 0.5 * (e[:-1] + e[1:])
    kernel = np.exp(-0.5 * (np.linspace(-2.0, 2.0, 7) ** 2))
    kernel /= np.sum(kernel)
    smooth = np.convolve(density, kernel, mode="same")
    return centers, density, smooth


def _plot_hist_group(
    ax: plt.Axes,
    items: list[tuple[str, dict[str, Any]]],
    title: str,
    xlabel: str,
) -> None:
    """Plot translucent histograms, smooth curves, and median lines."""
    for idx, (label, block) in enumerate(items):
        color = PALETTE[idx % len(PALETTE)]
        d_cos = block["d_cos"]
        centers, dens, smooth = _smooth_density(d_cos["hist_counts"], d_cos["hist_edges"])
        widths = np.diff(d_cos["hist_edges"])
        ax.bar(centers, dens, width=widths, alpha=0.18, color=color)
        ax.plot(centers, smooth, color=color, lw=2.0, label=f"{label} (med={d_cos['p50']:.3f})")
        ax.axvline(d_cos["p50"], color=color, ls="--", lw=1.1, alpha=0.8)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel("Density", fontsize=9.5)
    ax.legend(fontsize=8.0, frameon=False, loc="upper right")
    _style_ax(ax)


def _ecdf_series(cb: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    """Build ECDF series tuples from cross_budget dict."""
    adj = cb["adjacent_steps"]
    return [
        ("70 -> 140", adj["70_to_140"]["d_cos"], BLUE),
        ("140 -> 280", adj["140_to_280"]["d_cos"], SKY),
        ("280 -> 560", adj["280_to_560"]["d_cos"], GREEN),
        ("560 -> 1120", adj["560_to_1120"]["d_cos"], AMBER),
        ("70 -> 1120", cb["baseline_vs_70"]["70_vs_1120"]["d_cos"], ORANGE),
    ]


def _plot_ecdfs(ax: plt.Axes, cb: dict[str, Any]) -> None:
    """Plot empirical CDFs for adjacent steps and 70->1120 baseline drift."""
    for label, d, color in _ecdf_series(cb):
        c = np.asarray(d["hist_counts"], dtype=np.float64)
        e = np.asarray(d["hist_edges"], dtype=np.float64)
        cdf = np.concatenate([[0.0], np.cumsum(c) / max(float(np.sum(c)), 1.0)])
        ax.plot(e, cdf, color=color, lw=2.0, label=f"{label} (p50={d['p50']:.3f}, p95={d['p95']:.3f})")
        ax.scatter([d["p50"], d["p95"]], [0.5, 0.95], color=color, s=22, zorder=5)
    ax.axhline(0.5, color=GREY, ls=":", lw=0.9)
    ax.axhline(0.95, color=GREY, ls=":", lw=0.9)
    ax.set_title("C. Empirical CDFs of Adjacent & Full Drift", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cosine Distance (d_cos)", fontsize=9.5)
    ax.set_ylabel("Cumulative Probability", fontsize=9.5)
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    _style_ax(ax, grid_axis="both")


def _plot_heatmap(ax: plt.Axes, cb: dict[str, Any], budgets: list[int]) -> None:
    """Plot 5x5 pairwise median cosine distance heatmap with d_cos & d_l2 labels."""
    m_cos = np.asarray(cb["matrix_median_d_cos"], dtype=np.float64)
    m_l2 = np.asarray(cb["matrix_median_d_l2"], dtype=np.float64)
    im = ax.imshow(m_cos, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(budgets)), [str(b) for b in budgets], fontsize=8.8)
    ax.set_yticks(range(len(budgets)), [str(b) for b in budgets], fontsize=8.8)
    vmax = max(float(np.max(m_cos)), 1e-6)
    for i in range(len(budgets)):
        for j in range(len(budgets)):
            tc = "white" if m_cos[i, j] > 0.55 * vmax else "black"
            ax.text(j, i, f"{m_cos[i, j]:.3f}\n({m_l2[i, j]:.2f})",
                    ha="center", va="center", color=tc, fontsize=7.6)
    ax.set_title("D. Pairwise Median d_cos (d_l2)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Visual Token Budget (vt)", fontsize=9.5)
    ax.set_ylabel("Visual Token Budget (vt)", fontsize=9.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_fig1_distributions(res: dict[str, Any], out_path: Path) -> None:
    """Render Fig 1: 2x2 cross-budget cosine distance distributions & heatmap."""
    cb = res["cross_budget"]
    budgets = res["budgets"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    base_items = [(f"70 vs {b}", cb["baseline_vs_70"][f"70_vs_{b}"]) for b in budgets[1:]]
    conv_items = [(f"{b} vs 1120", cb["convergence_to_1120"][f"{b}_vs_1120"]) for b in budgets[:-1]]
    _plot_hist_group(axes[0, 0], base_items, "A. Drift Relative to Baseline (vt=70)", "Cosine Distance d_cos(70, vt)")
    _plot_hist_group(axes[0, 1], conv_items, "B. Convergence Toward Max Budget (vt=1120)", "Cosine Distance d_cos(vt, 1120)")
    _plot_ecdfs(axes[1, 0], cb)
    _plot_heatmap(axes[1, 1], cb, budgets)
    n_1120 = res["cross_modal"].get("1120", {}).get("n_valid", res["n_rows"])
    fig.suptitle(
        f"MMSD2.0 (N={res['n_rows']:,}; vt=1120 finite n={n_1120:,}): Visual-Token Distance Distributions",
        fontsize=12.0, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_adjacent_iqr(ax: plt.Axes, cb: dict[str, Any], budgets: list[int]) -> None:
    """Plot adjacent step d_cos & d_l2 median with IQR error bars."""
    steps = [f"{a}_to_{b}" for a, b in zip(budgets[:-1], budgets[1:])]
    labels = [f"{a}->{b}" for a, b in zip(budgets[:-1], budgets[1:])]
    x = np.arange(len(steps))
    med_cos = [cb["adjacent_steps"][s]["d_cos"]["p50"] for s in steps]
    iqr_cos = [[cb["adjacent_steps"][s]["d_cos"]["p50"] - cb["adjacent_steps"][s]["d_cos"]["p25"] for s in steps],
               [cb["adjacent_steps"][s]["d_cos"]["p75"] - cb["adjacent_steps"][s]["d_cos"]["p50"] for s in steps]]
    med_l2 = [cb["adjacent_steps"][s]["d_l2"]["p50"] for s in steps]
    ax.errorbar(x - 0.1, med_cos, yerr=iqr_cos, fmt="-o", color=BLUE, lw=2.0, capsize=4, label="Median d_cos (IQR)")
    ax2 = ax.twinx()
    ax2.plot(x + 0.1, med_l2, "--s", color=ORANGE, lw=1.8, label="Median d_l2")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylabel("Euclidean Distance (d_l2)", fontsize=9.0, color=ORANGE)
    ax.set_xticks(x, labels, fontsize=8.8)
    ax.set_ylabel("Cosine Distance (d_cos)", fontsize=9.0, color=BLUE)
    ax.set_title("A. Adjacent-Step Convergence (Diminishing Drift)", fontsize=10.5, fontweight="bold")
    _combine_legends(ax, ax2, "upper right")
    _style_ax(ax)


def _plot_crossmodal_panel(ax: plt.Axes, res: dict[str, Any], budgets: list[int]) -> None:
    """Plot cross-modal txt<->img distance by class & modality gap."""
    x = np.arange(len(budgets))
    cm = res["cross_modal"]
    y0_m = [cm[str(b)]["y0_non_sarcastic"]["mean"] for b in budgets]
    y1_m = [cm[str(b)]["y1_sarcastic"]["mean"] for b in budgets]
    gap = [cm[str(b)]["modality_gap_l2"] for b in budgets]
    ax.plot(x, y0_m, "-o", color=BLUE, lw=2.0, label="y=0 Non-sarcastic d_cos")
    ax.plot(x, y1_m, "-s", color=ORANGE, lw=2.0, label="y=1 Sarcastic d_cos")
    ax2 = ax.twinx()
    ax2.plot(x, gap, ":D", color=GREEN, lw=1.8, label="Modality gap ||mu_txt - mu_img||_2")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylabel("Modality Gap L2", fontsize=9.0, color=GREEN)
    ax.set_xticks(x, [f"{b}*" if cm[str(b)].get("n_nan_overflow") else str(b) for b in budgets], fontsize=8.8)
    ax.set_xlabel("Visual Token Budget (vt; * = finite subset)", fontsize=9.5)
    ax.set_ylabel("Cross-Modal Cosine Distance", fontsize=9.0)
    ax.set_title("B. Cross-Modal Text<->Image Distance & Gap", fontsize=10.5, fontweight="bold")
    _combine_legends(ax, ax2, "lower left")
    _style_ax(ax)


def _plot_resolution_panel(ax: plt.Axes, res: dict[str, Any]) -> None:
    """Plot megapixel quantile bins vs d_cos(70, 1120) median & IQR."""
    rs = res["resolution_sensitivity"]
    bins = rs["megapixel_bins"]
    if not bins:
        ax.text(0.5, 0.5, "No resolution bins", ha="center", va="center")
        return
    mp = [b["mp_median"] for b in bins]
    p50 = [b["p50"] for b in bins]
    yerr = [[b["p50"] - b["p25"] for b in bins], [b["p75"] - b["p50"] for b in bins]]
    ax.errorbar(mp, p50, yerr=yerr, fmt="-o", color=PURPLE, lw=2.0, capsize=4)
    rho = rs["correlations"]["spearman_rho"]
    pr = rs["correlations"]["pearson_r"]
    ax.text(0.05, 0.90, f"Spearman rho={rho:.3f}\nPearson r={pr:.3f}",
            transform=ax.transAxes, fontsize=8.5, va="top")
    ax.set_title("C. Image Resolution vs Drift d_cos(70, 1120)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Image Area (Megapixels, bin median)", fontsize=9.5)
    ax.set_ylabel("Cosine Drift d_cos(70, 1120)", fontsize=9.5)
    _style_ax(ax)


def _combine_legends(ax: plt.Axes, ax2: plt.Axes, loc: str) -> None:
    """Merge primary and twin-axis legends into one clean legend."""
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc=loc, fontsize=7.6, frameon=False)


RUNTIME_BAR_SPECS = (
    (-0.25, "full_1x_t4_min", BLUE, "1x T4 (min)"),
    (0.0, "full_4x_t4_min", SKY, "4x T4 (min)"),
    (0.25, "full_a100_5x_min", GREEN, "Est. A100 5x (min)"),
)


def _plot_runtime_panel(ax: plt.Axes, res: dict[str, Any], budgets: list[int]) -> None:
    """Plot measured T4 throughput and predicted full 24,635-row runtime."""
    rt = res["runtime"]["per_vt"]
    valid = [b for b in budgets if rt[str(b)].get("measured_2k_sec")]
    if not valid:
        ax.text(0.5, 0.5, "Awaiting T4 runtime metadata", ha="center", va="center")
        ax.set_title("D. T4 Throughput & Full MMSD2.0 ETA", fontsize=10.5, fontweight="bold")
        return
    x = np.arange(len(valid))
    for off, key, col, lbl in RUNTIME_BAR_SPECS:
        ax.bar(x + off, [rt[str(b)][key] for b in valid], 0.25, color=col, label=lbl)
    ax2 = ax.twinx()
    ax2.plot(x, [rt[str(b)]["throughput_img_per_sec"] for b in valid], "-o", color=ORANGE, lw=2.0, label="Measured T4 (img/s)")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylabel("Measured T4 Throughput (img/s)", fontsize=9.0, color=ORANGE)
    ax.set_xticks(x, [str(b) for b in valid], fontsize=8.8)
    ax.set(xlabel="Visual Token Budget (vt)", ylabel="Predicted Full 24,635-Row Time (min)")
    ax.set_title("D. T4 Throughput & Full MMSD2.0 ETA", fontsize=10.5, fontweight="bold")
    _combine_legends(ax, ax2, "upper left")
    _style_ax(ax)


def plot_fig2_crossmodal_runtime(res: dict[str, Any], out_path: Path) -> None:
    """Render Fig 2: 2x2 convergence, cross-modal, resolution, and runtime."""
    budgets = res["budgets"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    _plot_adjacent_iqr(axes[0, 0], res["cross_budget"], budgets)
    _plot_crossmodal_panel(axes[0, 1], res, budgets)
    _plot_resolution_panel(axes[1, 0], res)
    _plot_runtime_panel(axes[1, 1], res, budgets)
    fig.suptitle(
        f"MMSD2.0 (N={res['n_rows']:,}): Convergence, Cross-Modal Gap, Resolution & Runtime",
        fontsize=12.2, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_apo_panel(
    ax: plt.Axes, traj: list[dict[str, Any]], legacy_test_f1: float,
) -> None:
    """Plot local CPU positive-terms APO trajectory."""
    qs = [r["n_subquestions"] for r in traj]
    ax.plot(qs, [r["val_f1"] for r in traj], "o-", label="Val F1")
    ax.plot(qs, [r["test_f1"] for r in traj], "s-", label="Test F1")
    ax.plot(qs, [r["val_auc"] for r in traj], "^--", label="Val ROC-AUC")
    ax.axhline(legacy_test_f1, color="gray", ls=":", label=f"Legacy Test F1 ({legacy_test_f1:.3f})")
    ax.set(xlabel="# Positive-Term Sub-Questions (Q)", ylabel="Score")
    ax.set_title("Local CPU Positive-Terms APO Trajectory")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _plot_vt_panel(
    ax: plt.Axes, vt_res: dict[str, Any], matched: dict[str, Any], budgets: tuple[int, ...],
) -> None:
    """Plot matched-finite (n=857) vs full-2k cross-token transfer."""
    vts = [vt for vt in budgets if f"vt_{vt}" in matched]
    if vts:
        n_m = matched[f"vt_{vts[0]}"]["n_rows"]
        ax.plot(vts, [matched[f"vt_{v}"]["logreg"]["f1"] for v in vts], "o-", label=f"LogReg F1 (matched n={n_m})")
        ax.plot(vts, [matched[f"vt_{v}"]["logreg"]["roc_auc"] for v in vts], "s--", label=f"LogReg AUC (matched n={n_m})")
        ax.plot(vts, [matched[f"vt_{v}"]["xgb_c99_cel"]["f1"] for v in vts], "^-", label=f"XGB C99 F1 (matched n={n_m})")
        full_vts = [v for v in vts if vt_res[f"vt_{v}"]["n_nan_overflow"] == 0]
        ax.plot(full_vts, [vt_res[f"vt_{v}"]["logreg"]["f1"] for v in full_vts], "D:", label="LogReg F1 (full 2k)")
        ax.set_xticks(vts)
    ax.set(xlabel="Vision Token Budget (vt)", ylabel="Eval Score (Fixed vt=70 Schema)")
    ax.set_title("Cross-Token Transfer (Matched Finite vs Full 2k)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)


def plot_positive_apo_figure(
    traj: list[dict[str, Any]], vt_res: dict[str, Any],
    matched: dict[str, Any], legacy_test_f1: float,
    out_fig: Path, budgets: tuple[int, ...] = (70, 140, 280, 560, 1120),
) -> None:
    """Save 240-DPI 2-panel figure of APO trajectory and vt=70..1120 eval."""
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=240)
    _plot_apo_panel(ax1, traj, legacy_test_f1)
    _plot_vt_panel(ax2, vt_res, matched, budgets)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=240)
    plt.close(fig)


def generate_all_plots(
    results_json: Path, docs_dir: Path, plots_dir: Path
) -> list[Path]:
    """Generate both 240-DPI PNGs in docs_dir and copy to plots_dir."""
    res = json.loads(results_json.read_text(encoding="utf-8"))
    docs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    f1 = docs_dir / "fig-vt-1-distance-distributions.png"
    f2 = docs_dir / "fig-vt-2-crossmodal-resolution-runtime.png"
    plot_fig1_distributions(res, f1)
    plot_fig2_crossmodal_runtime(res, f2)
    outputs = [f1, f2]
    for src in (f1, f2):
        dst = plots_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        outputs.append(dst)
    return outputs


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for plotting."""
    p = argparse.ArgumentParser(description="Plot MMSD2.0 VT distance figures.")
    p.add_argument("--results-json", type=Path,
                   default=ROOT / "results" / "mmsd2_vt_2k_distances.json")
    p.add_argument("--docs-dir", type=Path, default=ROOT / "docs" / "figures")
    p.add_argument("--plots-dir", type=Path,
                   default=ROOT / "data" / "mmsd2_vt_2k" / "plots")
    return p.parse_args()


def main() -> None:
    """CLI entry point."""
    args = _parse_args()
    outs = generate_all_plots(args.results_json, args.docs_dir, args.plots_dir)
    for path in outs:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
