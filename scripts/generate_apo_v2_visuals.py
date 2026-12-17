#!/usr/bin/env python3
"""Generate 2x-supersampled dark-mode visuals for APO v2 + Wave 4."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _apo_v2_viz_data as vd
import _gif_canvas as gc

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [ROOT / "assets" / "gifs", ROOT / "docs" / "figures"]


def _interp_val(vals: list[float], t_idx: float) -> float:
    """Linearly interpolate a sequence at fractional index t_idx."""
    lo = max(0, min(len(vals) - 1, int(t_idx)))
    hi = min(len(vals) - 1, lo + 1)
    return gc.lerp(vals[lo], vals[hi], t_idx - lo)


def _draw_traj_card(
    draw: Any, item: dict[str, Any], box: tuple[float, float, float, float],
    t_rnd: float, show_test: bool,
) -> None:
    """Draw one task trajectory card in the 2x4 grid."""
    x, y, w, h = box
    gc.rrect(draw, x, y, w, h, r=8, fill=gc.CARD, outline=gc.BORDER, width=1)
    gc.draw_text(draw, x + 10, y + 8, item["label"], gc.font(9.5, True))
    gc.draw_text(draw, x + 10, y + 22, item["meta"], gc.font(7.5), gc.MUTED)
    cur_v = _interp_val(item["traj"], t_rnd)
    col = gc.GREEN if cur_v >= item["traj"][0] else gc.AMBER
    gc.draw_text(draw, x + w - 10, y + 8, f"{cur_v:.3f}",
                 gc.font(9.5, True, True), col, anchor="rt")
    _draw_traj_plot(draw, (x + 34, y + 40, w - 46, 94), item, t_rnd)
    _draw_traj_footer(draw, x, y + h - 24, w, item, cur_v, show_test)


def _draw_traj_plot(
    draw: Any, pbox: tuple[float, float, float, float],
    item: dict[str, Any], t_rnd: float,
) -> None:
    """Draw the sparkline plot inside a trajectory card."""
    px0, py0, pw, ph = pbox
    traj = item["traj"]
    all_v = traj + [item["r0_test"], item["r10_test"]]
    lo, hi = min(all_v), max(all_v)
    pad = max(0.015, (hi - lo) * 0.22)
    ymin, ymax = max(0.0, lo - pad), min(1.0, hi + pad)
    _draw_traj_gridlines(draw, pbox, ymin, ymax)
    pts = _traj_points(traj, t_rnd, pbox, ymin, ymax)
    if len(pts) >= 2:
        draw.line(pts, fill=gc.CYAN, width=gc.S(2.2))
    hx, hy = pts[-1]
    r = gc.S(3.5)
    draw.ellipse([hx - r, hy - r, hx + r, hy + r], fill=gc.GREEN)


def _draw_traj_gridlines(
    draw: Any, pbox: tuple[float, float, float, float],
    ymin: float, ymax: float,
) -> None:
    """Draw horizontal gridlines and y-tick labels for a card."""
    px0, py0, pw, ph = pbox
    for g in (0.0, 0.5, 1.0):
        gy = py0 + ph * (1.0 - g)
        draw.line([gc.S(px0), gc.S(gy), gc.S(px0 + pw), gc.S(gy)],
                  fill=gc.GRID, width=gc.S(1))
        yv = gc.lerp(ymin, ymax, g)
        gc.draw_text(draw, px0 - 4, gy, f"{yv:.2f}",
                     gc.font(7, mono=True), gc.SUBTLE, anchor="rm")


def _traj_points(
    traj: list[float], t_rnd: float, pbox: tuple[float, float, float, float],
    ymin: float, ymax: float,
) -> list[tuple[int, int]]:
    """Convert trajectory up to t_rnd into supersampled pixel points."""
    px0, py0, pw, ph = pbox
    span = max(1e-6, ymax - ymin)
    whole = int(t_rnd)
    pts = [
        (gc.S(px0 + (i / 10.0) * pw),
         gc.S(py0 + (1.0 - (traj[i] - ymin) / span) * ph))
        for i in range(whole + 1)
    ]
    if t_rnd > whole and whole < 10:
        vx = _interp_val(traj, t_rnd)
        pts.append((gc.S(px0 + (t_rnd / 10.0) * pw),
                    gc.S(py0 + (1.0 - (vx - ymin) / span) * ph)))
    return pts


def _draw_traj_footer(
    draw: Any, x: float, fy: float, w: float,
    item: dict[str, Any], cur_v: float, show_test: bool,
) -> None:
    """Draw Val or Locked Test callout at the bottom of a card."""
    if show_test:
        r0t, r10t = item["r0_test"], item["r10_test"]
        dt = (r10t - r0t) * 100.0
        bg = gc.GREEN_BG if dt >= 0 else gc.AMBER_BG
        fg = gc.GREEN if dt >= 0 else gc.AMBER
        gc.rrect(draw, x + 8, fy - 2, w - 16, 20, r=4, fill=bg, outline=fg)
        txt = f"Test {r0t:.3f}->{r10t:.3f} ({dt:+.1f}pp)"
        gc.draw_text(draw, x + w / 2, fy + 8, txt,
                     gc.font(7.5, True, True), fg, anchor="mm")
        return
    r0v = item["traj"][0]
    dv = (cur_v - r0v) * 100.0
    txt = f"Val {r0v:.3f}->{cur_v:.3f} ({dv:+.1f}pp)"
    gc.draw_text(draw, x + w / 2, fy + 8, txt,
                 gc.font(7.5, mono=True), gc.MUTED, anchor="mm")


def _traj_frame(
    items: list[dict[str, Any]], t_rnd: float, show_test: bool,
) -> Image.Image:
    """Render one frame of the 8-task trajectory GIF."""
    img, draw = gc.new_canvas()
    badge = "LOCKED TEST" if show_test else f"ROUND {int(round(t_rnd))}/10"
    bfg = gc.GREEN if show_test else gc.CYAN
    bbg = gc.GREEN_BG if show_test else gc.CYAN_BG
    sub = ("7 datasets, 8 tasks, 457,691 rows | Locked Test Split"
           if show_test else
           "7 datasets, 8 tasks, 457,691 rows | Val F1 R0 -> R10")
    gc.draw_header(draw, "10-Round Positive-Choice APO: F1 Trajectory",
                   sub, badge, bfg, bbg)
    _draw_traj_grid(draw, items, t_rnd, show_test)
    ftxt = "gemma-decision | Locked Test Callout" if show_test else (
        "gemma-decision | Track A + Track B APO")
    gc.draw_footer(draw, ftxt, 1.0 if show_test else t_rnd / 10.0)
    return gc.downsample_frame(img)


def build_trajectory_gif(items: list[dict[str, Any]]) -> list[Path]:
    """Render and save apo_v2_7dataset_trajectory.gif."""
    frames = [_traj_frame(items, i / 3.0, False) for i in range(31)]
    durs = [90] * 31
    for k in range(12):
        frames.append(_traj_frame(items, 10.0, True))
        durs.append(1800 if k == 11 else 140)
    return _save_gif_both("apo_v2_7dataset_trajectory.gif", frames, durs)


def _draw_traj_grid(
    draw: Any, items: list[dict[str, Any]], t_rnd: float, show_test: bool,
) -> None:
    """Draw the 2x4 grid of trajectory cards."""
    cw, ch, gx, gy = 205, 184, 12, 12
    for idx, item in enumerate(items):
        bx = 22 + (idx % 4) * (cw + gx)
        by = 64 + (idx // 4) * (ch + gy)
        _draw_traj_card(draw, item, (bx, by, cw, ch), t_rnd, show_test)


def _bar_color(val: float) -> tuple[int, int, int]:
    """Choose semantic color for cosine alignment bar."""
    if val >= 0.78:
        return gc.GREEN
    if val >= 0.70:
        return gc.CYAN
    if val >= 0.60:
        return gc.BLUE
    return gc.AMBER


def _draw_cosine_frame(
    heads: list[dict[str, Any]], t_idx: float, show_delta: bool,
) -> Image.Image:
    """Render one frame of the 17-head Track B cosine bar race."""
    img, draw = gc.new_canvas()
    badge = "R10 FINAL" if show_delta else f"ROUND {int(round(t_idx)) + 1}/10"
    bfg = gc.GREEN if show_delta else gc.CYAN
    bbg = gc.GREEN_BG if show_delta else gc.CYAN_BG
    gc.draw_header(draw, "Track B Head Alignment: cos(w_margin, w_fit) Race",
                   "17 fitted linear heads across 7 datasets | Rounds 1 -> 10",
                   badge, bfg, bbg)
    _draw_cosine_axes(draw)
    scored = sorted(
        [(h["head"], _interp_val(h["vals"], t_idx), h["vals"][0])
         for h in heads], key=lambda x: -x[1])
    for rank, (name, val, v1) in enumerate(scored):
        _draw_cosine_row(draw, rank, name, val, v1, show_delta)
    gc.draw_footer(draw, "cos(w_margin, w_fit) | Track B APO", t_idx / 9.0)
    return gc.downsample_frame(img)


def _draw_cosine_axes(draw: Any) -> None:
    """Draw vertical gridlines for the cosine bar race."""
    x0, x1 = 232, 800
    for tick in (0.2, 0.4, 0.6, 0.8, 1.0):
        tx = x0 + tick * (x1 - x0)
        draw.line([gc.S(tx), gc.S(60), gc.S(tx), gc.S(448)],
                  fill=gc.GRID, width=gc.S(1))
        gc.draw_text(draw, tx, 450, f"{tick:.1f}",
                     gc.font(7.5, mono=True), gc.SUBTLE, anchor="mt")


def _draw_cosine_row(
    draw: Any, rank: int, name: str, val: float, v1: float, show_delta: bool,
) -> None:
    """Draw a single ranked horizontal bar in the cosine race."""
    ry = 64 + rank * 22.5
    gc.draw_text(draw, 22, ry + 8, f"#{rank + 1:02d}",
                 gc.font(8, mono=True), gc.SUBTLE, anchor="lm")
    gc.draw_text(draw, 48, ry + 8, name,
                 gc.font(8.5, mono=True), gc.TEXT, anchor="lm")
    x0, bw_max = 232, 568
    col = _bar_color(val)
    gc.rrect(draw, x0, ry + 2, bw_max, 13, r=3, fill=gc.CARD)
    gc.rrect(draw, x0, ry + 2, max(6, val * bw_max), 13, r=3, fill=col)
    lbl = f"{val:.3f} (+{val - v1:.3f})" if show_delta else f"{val:.3f}"
    gc.draw_text(draw, x0 + val * bw_max + 6, ry + 8, lbl,
                 gc.font(8, True, True), col, anchor="lm")


def build_cosine_race_gif(heads: list[dict[str, Any]]) -> list[Path]:
    """Render and save apo_v2_trackb_cosine_race.gif."""
    frames = [_draw_cosine_frame(heads, i / 3.0, False) for i in range(28)]
    durs = [95] * 28
    for k in range(10):
        frames.append(_draw_cosine_frame(heads, 9.0, True))
        durs.append(1800 if k == 9 else 140)
    return _save_gif_both("apo_v2_trackb_cosine_race.gif", frames, durs)


def build_wave4_png(rows: list[dict[str, Any]]) -> list[Path]:
    """Render and save apo_v2_wave4_comparison.png."""
    img, draw = gc.new_canvas()
    gc.draw_header(draw, "Wave 4 Atomic-Fact Models vs R0/R10 APO",
                   "Locked Test Macro-F1 across 8 tasks + 4C C99 throughput",
                   "WAVE 4 + C99", gc.GREEN, gc.GREEN_BG)
    series = [
        ("r0", "R0 Tree", gc.SUBTLE), ("r10", "R10 Tree", gc.BLUE),
        ("m4a", "4A Linear", gc.CYAN), ("m4b", "4B 1-Tree XGB", gc.AMBER),
        ("m4c", "4C Linear-Leaf", gc.GREEN),
    ]
    _draw_legend(draw, series, 64)
    _draw_wave4_bars(draw, rows, series)
    gc.draw_footer(draw, "Wave 4: 4C Linear-Leaf C99 throughput (M docs/s)", 1)
    return _save_png_both("apo_v2_wave4_comparison.png",
                          gc.downsample_frame(img))


def _draw_legend(
    draw: Any, series: list[tuple[str, str, tuple[int, int, int]]], y: float,
) -> None:
    """Draw a horizontal legend strip."""
    x = 22.0
    for _, name, col in series:
        gc.rrect(draw, x, y + 2, 12, 10, r=2, fill=col)
        gc.draw_text(draw, x + 17, y + 7, name,
                     gc.font(8.5, True), gc.TEXT, anchor="lm")
        tw, _ = gc.text_size(draw, name, gc.font(8.5, True))
        x += tw + 34


def _draw_wave4_bars(
    draw: Any, rows: list[dict[str, Any]],
    series: list[tuple[str, str, tuple[int, int, int]]],
) -> None:
    """Draw grouped bar chart for Wave 4 comparison."""
    px0, py0, pw, ph = 54, 102, 824, 294
    for g in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = py0 + ph * (1.0 - g)
        draw.line([gc.S(px0), gc.S(gy), gc.S(px0 + pw), gc.S(gy)],
                  fill=gc.GRID, width=gc.S(1))
        gc.draw_text(draw, px0 - 6, gy, f"{g:.1f}",
                     gc.font(8, mono=True), gc.MUTED, anchor="rm")
    gw = pw / len(rows)
    for idx, row in enumerate(rows):
        _draw_wave4_group(draw, row, px0 + idx * gw, gw, py0, ph, series)


def _draw_wave4_group(
    draw: Any, row: dict[str, Any], gx: float, gw: float, py0: float,
    ph: float, series: list[tuple[str, str, tuple[int, int, int]]],
) -> None:
    """Draw one 5-bar task group with centered C99 speed badge."""
    bw, gap = 14, 3
    sx = gx + (gw - (len(series) * bw + (len(series) - 1) * gap)) / 2
    cx, best_y = gx + gw / 2, py0 + ph
    for j, (key, _, col) in enumerate(series):
        bh = row[key] * ph
        by = py0 + ph - bh
        best_y = min(best_y, by)
        gc.rrect(draw, sx + j * (bw + gap), by, bw, bh, r=2, fill=col)
    _draw_centered_pill(draw, cx, max(84, best_y - 24),
                        f"{row['c99_m']:.1f}M/s", gc.GREEN, gc.GREEN_BG)
    gc.draw_text(draw, cx, py0 + ph + 10, row["label"],
                 gc.font(8.5, True), gc.TEXT, anchor="mt")
    best_f1 = max(row[k] for k, _, _ in series)
    gc.draw_text(draw, cx, py0 + ph + 24, f"best {best_f1:.3f}",
                 gc.font(7.5, mono=True), gc.CYAN, anchor="mt")


def _draw_centered_pill(
    draw: Any, cx: float, y: float, txt: str,
    fg: tuple[int, int, int], bg: tuple[int, int, int],
) -> None:
    """Draw a pill badge centered horizontally at cx."""
    fnt = gc.font(7.5, bold=True, mono=True)
    tw, _ = gc.text_size(draw, txt, fnt)
    gc.draw_pill(draw, cx - (tw + 16) / 2, y, txt, fg, bg, 7.5, True)


def build_neg_recall_png(rows: list[dict[str, Any]]) -> list[Path]:
    """Render and save apo_v2_neg_recall_precision.png."""
    img, draw = gc.new_canvas()
    gc.draw_header(draw, "Positive-Choice APO: Precision & TNR Lift",
                   "Before (R0) vs After (R10) on locked Test | 6 binary tasks",
                   "NO PINK ELEPHANTS", gc.AMBER, gc.AMBER_BG)
    _draw_pr_panel(draw, rows, (22, 66, 420, 382),
                   "Test Precision  TP / (TP + FP)", "p0", "p10", gc.CYAN)
    _draw_pr_panel(draw, rows, (458, 66, 420, 382),
                   "Test Negative Recall / TNR  TN / (TN + FP)",
                   "t0", "t10", gc.GREEN)
    gc.draw_footer(draw, "Affirmative negative poles lift precision & TNR", 1)
    return _save_png_both("apo_v2_neg_recall_precision.png",
                          gc.downsample_frame(img))


def _draw_pr_panel(
    draw: Any, rows: list[dict[str, Any]],
    box: tuple[float, float, float, float], title: str,
    k0: str, k10: str, col: tuple[int, int, int],
) -> None:
    """Draw one side-by-side Precision or TNR lift panel."""
    x, y, w, h = box
    gc.rrect(draw, x, y, w, h, r=8, fill=gc.CARD, outline=gc.BORDER, width=1)
    gc.draw_text(draw, x + 14, y + 12, title, gc.font(10.5, True), gc.TEXT)
    gc.draw_text(draw, x + w - 14, y + 12, "R0 vs R10",
                 gc.font(8.5, mono=True), gc.MUTED, anchor="rt")
    for idx, row in enumerate(rows):
        _draw_pr_row(draw, x + 14, y + 46 + idx * 54, w - 28,
                     row["label"], row[k0], row[k10], col)


def _draw_pr_row(
    draw: Any, x: float, y: float, w: float, label: str,
    v0: float, v10: float, col: tuple[int, int, int],
) -> None:
    """Draw one R0 vs R10 paired horizontal bar row."""
    gc.draw_text(draw, x, y + 2, label, gc.font(9, True), gc.TEXT)
    diff = (v10 - v0) * 100.0
    dcol = col if diff >= -0.05 else gc.AMBER
    dstr = "+0.0pp" if abs(diff) < 0.05 else f"{diff:+.1f}pp"
    gc.draw_text(draw, x + w, y + 2, f"{v0:.3f} -> {v10:.3f} ({dstr})",
                 gc.font(8.5, True, True), dcol, anchor="rt")
    bw = w - 4
    gc.rrect(draw, x, y + 18, bw, 9, r=3, fill=gc.GRID)
    gc.rrect(draw, x, y + 18, max(6, v0 * bw), 9, r=3, fill=gc.SUBTLE)
    gc.rrect(draw, x, y + 30, bw, 9, r=3, fill=gc.GRID)
    gc.rrect(draw, x, y + 30, max(6, v10 * bw), 9, r=3, fill=col)


def _save_gif_both(
    name: str, frames: list[Image.Image], durs: list[int],
) -> list[Path]:
    """Save GIF to assets/gifs and copy byte-identically to docs/figures."""
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    p1, p2 = OUT_DIRS[0] / name, OUT_DIRS[1] / name
    gc.save_gif(frames, p1, durs, colors=64)
    shutil.copy2(p1, p2)
    return [p1, p2]


def _save_png_both(name: str, img: Image.Image) -> list[Path]:
    """Save PNG to assets/gifs and copy byte-identically to docs/figures."""
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    p1, p2 = OUT_DIRS[0] / name, OUT_DIRS[1] / name
    img.save(p1, format="PNG", optimize=True)
    shutil.copy2(p1, p2)
    return [p1, p2]


def main() -> None:
    """Generate all 4 APO v2 + Wave 4 visuals."""
    paths = (
        build_trajectory_gif(vd.load_trajectories())
        + build_cosine_race_gif(vd.load_trackb_cosines())
        + build_wave4_png(vd.load_wave4_rows())
        + build_neg_recall_png(vd.load_binary_pr_tnr())
    )
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
