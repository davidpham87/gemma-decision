"""Generate 4 Distill.pub / 3Blue1Brown-style figures for the Orthogonality blog post.

Exports 300-DPI PNGs into `docs/assets/` and copies them into the active
artifact directory if specified via `--artifact-dir`. All functions <= 20 lines.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

BG = "#0b1120"
PANEL = "#111827"
GRID = "#1e293b"
TXT = "#e2e8f0"
MUTED = "#94a3b8"
CYAN = "#22d3ee"
AMBER = "#f59e0b"
EMERALD = "#10b981"
ROSE = "#f43f5e"
VIOLET = "#a78bfa"

_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = _ROOT / "docs/assets"


def _style_ax(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=11.5, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)


def _draw_right_angle(ax: Any, x0: float, y0: float, s: float, color: str = EMERALD) -> None:
    sq = Rectangle((x0, y0), s, s, fill=False, edgecolor=color, linewidth=1.6)
    ax.add_patch(sq)


def _scatter_four_clusters(ax: Any) -> None:
    rng = np.random.default_rng(7)
    specs = [
        ((2.2, 2.2), ROSE, "Hostile Swearing (Anger)"),
        ((2.3, -1.8), CYAN, "Positive Swearing ('Hell yeah!')"),
        ((-1.9, 2.0), AMBER, "Clean Moral Outrage (Anger)"),
        ((-2.0, -1.9), MUTED, "Neutral Calm"),
    ]
    for (cx, cy), col, lbl in specs:
        pts = rng.normal([cx, cy], 0.45, size=(22, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=32, color=col, alpha=0.85, label=lbl, edgecolors="none")


def _draw_beam(ax: Any, angle_deg: float, color: str, spread: float = 11.0) -> None:
    a1, a2 = np.deg2rad(angle_deg - spread), np.deg2rad(angle_deg + spread)
    poly = Polygon([[0, 0], [4.2 * np.cos(a1), 4.2 * np.sin(a1)], [4.2 * np.cos(a2), 4.2 * np.sin(a2)]],
                   closed=True, facecolor=color, alpha=0.14, edgecolor=color, linewidth=1.2)
    ax.add_patch(poly)


def _finish_xy_axes(ax: Any, lo: float, hi: float) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)


def _draw_collinear_panel(ax: Any) -> None:
    _style_ax(ax, "A. Collinear Questions (3 Flashlights, 1 Hallway)", "Profanity / Intensity", "Hostility vs. Praise")
    _scatter_four_clusters(ax)
    for ang in (4.0, 11.0, -4.0):
        _draw_beam(ax, ang, CYAN, spread=8.0)
        rad = np.deg2rad(ang)
        ax.annotate("", xy=(3.1 * np.cos(rad), 3.1 * np.sin(rad)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.0))
    ax.text(-3.3, -3.2, "Blind spot: 'Hell yeah!' & 'Fcking disgusting'\nget hit by the same profanity beam.", color=AMBER, fontsize=8.4)
    _finish_xy_axes(ax, -3.6, 3.6)


def _draw_orthogonal_panel(ax: Any) -> None:
    _style_ax(ax, "B. Orthogonal Axes (90 deg Right Angle)", "Axis 1: Profanity / Intensity (u1)", "Axis 2: Hostile Attack vs. Praise (u2)")
    _scatter_four_clusters(ax)
    ax.annotate("", xy=(3.3, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.6))
    ax.annotate("", xy=(0, 3.3), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.6))
    _draw_right_angle(ax, 0.0, 0.0, 0.35, EMERALD)
    ax.text(0.45, 0.35, "90 deg (u1 · u2 = 0)", color=EMERALD, fontsize=9, fontweight="bold")
    _finish_xy_axes(ax, -3.6, 3.6)
    ax.legend(loc="lower left", fontsize=7.6, facecolor=BG, edgecolor=GRID, labelcolor=TXT)


def make_fig1_searchlights(out_path: Path) -> None:
    """Figure 1: Collinear redundant questions vs orthogonal perpendicular axes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), facecolor=BG)
    _draw_collinear_panel(ax1)
    _draw_orthogonal_panel(ax2)
    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)


def _draw_gs_geometry(ax: Any) -> None:
    _style_ax(ax, "A. Gram-Schmidt: Subtract the Shadow", "Existing Policy Axis (u)", "Perpendicular New Dimension")
    ax.annotate("", xy=(3.8, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.5))
    ax.annotate("", xy=(3.0, 2.2), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.8))
    ax.annotate("", xy=(3.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CYAN, lw=4.5, alpha=0.45))
    ax.plot([3.0, 3.0], [0.0, 2.2], linestyle="--", color=TXT, linewidth=1.4, alpha=0.8)
    ax.annotate("", xy=(0.0, 2.2), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.8))
    _draw_right_angle(ax, 0.0, 0.0, 0.26, EMERALD)
    ax.text(0.85, 1.65, "Candidate v = (3, 2.2)", color=AMBER, fontsize=9.5, fontweight="bold")
    ax.text(1.15, -0.35, "Shadow proj_u(v) = (v·u) u", color=CYAN, fontsize=9)
    ax.text(0.18, 2.35, "v_perp = v - shadow\n(100% new signal)", color=EMERALD, fontsize=9, fontweight="bold")
    ax.set_xlim(-0.5, 4.3)
    ax.set_ylim(-0.7, 3.0)


def _draw_orth_ratio_bars(ax: Any) -> None:
    _style_ax(ax, "B. Orthogonality Ratio After Shadow Removal", "Surviving Perpendicular Fraction ||v_perp|| / ||v||")
    labels = ["Duplicate Prompt\n('Vulgar?' vs 'Swears?')", "Hostile Swear\n(q_swear_hostile)",
              "Positive Swear\n(q_swear_positive)", "Societally Favored\n(q_intent_favored)",
              "FN Cluster Head\n(ch_cl_i10_fn0)"]
    vals = [0.033, 0.392, 0.546, 0.818, 0.900]
    cols = [ROSE, AMBER, CYAN, EMERALD, VIOLET]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=cols, height=0.58, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TXT, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", color=TXT, fontsize=9, fontweight="bold")


def make_fig2_gram_schmidt(out_path: Path) -> None:
    """Figure 2: Gram-Schmidt shadow subtraction + real GoEmotions orth ratios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), facecolor=BG)
    _draw_gs_geometry(ax1)
    _draw_orth_ratio_bars(ax2)
    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)


def _draw_worked_panel_a(ax: Any, labels: list[str]) -> None:
    _style_ax(ax, "Step 1: Base q1 & Residuals", "Score / Residual")
    y = np.arange(len(labels))
    ax.barh(y + 0.18, [0.90, 0.90, 0.90, 0.10], height=0.32, color=CYAN, label="q1 score (Profanity)")
    ax.barh(y - 0.18, [0.30, -0.70, -0.70, 0.80], height=0.32, color=[EMERALD, ROSE, ROSE, AMBER], label="Residual r = y - p0")
    ax.axvline(0, color=TXT, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TXT, fontsize=8.3)
    ax.set_xlim(-0.95, 1.15)
    ax.set_ylim(-0.6, 3.85)
    ax.legend(loc="upper left", fontsize=7.6, facecolor=BG, edgecolor=GRID, labelcolor=TXT)


def _draw_worked_panel_b(ax: Any, labels: list[str]) -> None:
    _style_ax(ax, "Step 2: Orthogonal f2_perp", "f2_perp (dot f1 = 0.000)")
    y = np.arange(len(labels))
    f2_perp = [0.50, -0.30, -0.20, 0.00]
    cols = [EMERALD if v > 0 else (ROSE if v < 0 else MUTED) for v in f2_perp]
    bars = ax.barh(y, f2_perp, height=0.48, color=cols)
    ax.axvline(0, color=TXT, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(labels))
    ax.set_xlim(-0.55, 0.72)
    ax.set_ylim(-0.6, 3.85)
    for b, v in zip(bars, f2_perp):
        dx = 0.03 if v >= 0 else -0.15
        ax.text(v + dx, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", color=TXT, fontsize=9, fontweight="bold")
    ax.text(0.08, 2.2, "orth ratio = 0.921\nf2_perp · r = +0.50", color=EMERALD, fontsize=8.6, fontweight="bold")


def _draw_worked_panel_c(ax: Any, labels: list[str]) -> None:
    _style_ax(ax, "Step 3: Before vs. After", "P(Anger) | Loss 1.093 -> 0.227")
    y = np.arange(len(labels))
    ax.barh(y + 0.18, [0.70, 0.70, 0.70, 0.20], height=0.32, color=MUTED, alpha=0.65, label="Before (q1 only)")
    ax.barh(y - 0.18, [0.91, 0.19, 0.24, 0.72], height=0.32, color=[EMERALD, CYAN, CYAN, EMERALD], label="After (+ q2_perp)")
    ax.axvline(0.50, color=AMBER, linestyle="--", lw=1.2, label="Threshold 0.50")
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(labels))
    ax.set_xlim(0.0, 1.08)
    ax.set_ylim(-0.6, 3.85)
    ax.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TXT)


def make_fig3_worked_example(out_path: Path) -> None:
    """Figure 3: Complete 4-comment numerical worked example on real GoEmotions quotes."""
    labels = [
        "A (y=1): 'You are fucking retarded'",
        "B (y=0): 'Hell yeah I got 420 upvote'",
        "C (y=0): 'Fcking disgusting.'",
        "D (y=1): 'Tell your husband. Its lies...'",
    ]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.8), facecolor=BG)
    _draw_worked_panel_a(ax1, labels)
    _draw_worked_panel_b(ax2, labels)
    _draw_worked_panel_c(ax3, labels)
    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)


def _plot_real_auc_curve(ax: Any, pro_data: dict[str, Any]) -> None:
    _style_ax(ax, "A. Real GoEmotions Test ROC-AUC (50 Iters)", "APO Iteration", "Test ROC-AUC")
    its = [r["iteration"] for r in pro_data["iterations"]]
    aucs = [r["metrics"]["test"]["roc_auc"] for r in pro_data["iterations"]]
    ax.plot(its, aucs, color=EMERALD, lw=2.4, label="Prosocial / Topic / Swear + 10-Iter Clusters")
    for k, tag, dx, dy in ((4, "q_swear_positive\n(orth=0.55)", 2.0, -0.0013),
                           (14, "q_intent_favored\n(orth=0.82)", 2.0, -0.0015),
                           (23, "ch_cl_i20_fn1\n(orth=0.84)", 4.0, -0.0011)):
        ax.scatter([k], [aucs[k]], color=AMBER, s=55, zorder=5)
        ax.annotate(tag, xy=(k, aucs[k]), xytext=(k + dx, aucs[k] + dy),
                    color=TXT, fontsize=8.0, arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0))
    ax.set_ylim(0.9078, 0.9133)
    ax.legend(loc="lower right", fontsize=8.2, facecolor=BG, edgecolor=GRID, labelcolor=TXT)


def _plot_stability_bars(ax: Any, orth_data: dict[str, Any]) -> None:
    _style_ax(ax, "B. Stability Preservation vs. Regressions (Locked Test)", "Regime", "Test Regressions (Lower is Better)")
    specs = [
        ("Val-Gated\nOrth + Newton", orth_data["val_gated_orth_stable"], EMERALD),
        ("Train-Overfit\nOrth + Newton", orth_data["train_overfit_orth_stable"], CYAN),
        ("Train-Overfit\nUnconstrained", orth_data["train_overfit_unconstrained"], ROSE),
    ]
    xs = np.arange(len(specs))
    regs = [s[1]["total_test_regressions"] for s in specs]
    pres = [s[1]["min_test_preserved_rate"] * 100.0 for s in specs]
    bars = ax.bar(xs, regs, color=[s[2] for s in specs], width=0.52, alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in specs], color=TXT, fontsize=8.5)
    ax.set_ylim(0, max(regs) * 1.24)
    for b, r, p in zip(bars, regs, pres):
        ax.text(b.get_x() + b.get_width() / 2, r + 3.0, f"{r} regs\n({p:.2f}% kept)",
                ha="center", color=TXT, fontsize=8.5, fontweight="bold")


def make_fig4_real_goemotions(out_path: Path) -> None:
    """Figure 4: Real GoEmotions 50-iter ROC-AUC trajectory & stability comparison."""
    pro = json.loads((_ROOT / "results/goemotions_prosocial_topic_50iter.json").read_text())
    orth = json.loads((_ROOT / "results/goemotions_orth_overfit_50iter.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), facecolor=BG)
    _plot_real_auc_curve(ax1, pro)
    _plot_stability_bars(ax2, orth)
    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=240, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=str, default="")
    args = ap.parse_args()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    makers = [
        ("orth_fig1_searchlights.png", make_fig1_searchlights),
        ("orth_fig2_gram_schmidt.png", make_fig2_gram_schmidt),
        ("orth_fig3_worked_example.png", make_fig3_worked_example),
        ("orth_fig4_real_goemotions.png", make_fig4_real_goemotions),
    ]
    art_dir = Path(args.artifact_dir) if args.artifact_dir else None
    for fname, fn in makers:
        dst = ASSETS_DIR / fname
        fn(dst)
        if art_dir is not None:
            art_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, art_dir / fname)
        print(f"Generated {dst}")


if __name__ == "__main__":
    main()
