#!/usr/bin/env python3
"""Generate introductory AoS vs SoA animated GIFs from benchmark JSON."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from _gif_canvas import (
    AMBER, AMBER_BG, BLUE, BORDER, CARD, CARD_ALT, CYAN, CYAN_BG,
    GREEN, GREEN_BG, GRID, MUTED, RED, RED_BG, SUBTLE, TEXT,
    blend_rgb, clamp01, downsample_frame, draw_footer, draw_header,
    draw_pill, draw_text, ease_out_cubic, font, lerp, new_canvas,
    rrect, save_gif,
)

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "results" / "benchmark_aos_vs_soa.json"
ASSETS_DIR = ROOT / "assets" / "gifs"
DOCS_DIR = ROOT / "docs" / "figures"
PREVIEW_DIR = Path("/tmp/gif_preview")


def _find_row(
    rows: list[dict[str, Any]], n: int, q: int, k: int | None = None
) -> dict[str, Any]:
    """Find matching sweep row by n, q, and optional k."""
    for row in rows:
        if row["n"] == n and row["q"] == q:
            if k is None or row.get("k") == k:
                return row["variants"]
    raise KeyError(f"Missing row n={n}, q={q}, k={k}")


def load_metrics() -> dict[str, Any]:
    """Load required AoS vs SoA metrics from benchmark JSON."""
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    m10 = _find_row(d["mixed_schema_sweep"], 10000, 20)
    m128 = _find_row(d["mixed_schema_sweep"], 128, 20)
    q40 = _find_row(d["schema_sweep"], 10000, 40, 4)
    c40_10k = _find_row(d["cel_stage2_sweep"], 10000, 40)
    c40_128 = _find_row(d["cel_stage2_sweep"], 128, 40)
    c5_10k = _find_row(d["cel_stage2_sweep"], 10000, 5)
    ak = "soa_lib_arr" if "soa_lib_arr" in m10 else "soa_arrays"
    qk = "soa_lib_arr" if "soa_lib_arr" in q40 else "soa_arrays"
    q40_sp = q40[qk]["docs_per_s"] / q40["batch_to_aos"]["docs_per_s"]
    return {
        "mix_10k": m10, "mix_aos_obs": m128["aos_per_obs"]["docs_per_s"],
        "arr_key": ak, "q40_speedup": q40_sp, "cel_40_10k": c40_10k,
        "cel_celpy": c40_128["cel_aos_celpy"]["docs_per_s"],
        "cel_5_peak": c5_10k["cel_soa_numpy"]["docs_per_s"],
    }


def _draw_grid_labels(
    draw: ImageDraw.ImageDraw, x0: float, y0: float, cell_w: float
) -> None:
    """Draw d0..d3 row labels and q0..q4 column headers."""
    fnt = font(8.5, mono=True)
    for c in range(5):
        cx = x0 + 32 + c * (cell_w + 6) + cell_w / 2
        draw_text(draw, cx, y0 - 12, f"q{c}", fnt, fill=MUTED, anchor="mm")
    for r in range(4):
        cy = y0 + r * 36 + 15
        draw_text(draw, x0 + 12, cy, f"d{r}", fnt, fill=MUTED, anchor="mm")


def _draw_cell(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, w: float,
    txt: str, fill: Any, edge: Any, fg: Any,
) -> None:
    """Draw one rounded matrix cell with centered mono text."""
    rrect(draw, cx, cy, w, 30, r=5, fill=fill, outline=edge)
    draw_text(draw, cx + w / 2, cy + 15, txt, font(9, mono=True), fg, "mm")


def _draw_aos_cells(
    draw: ImageDraw.ImageDraw, x0: float, y0: float, step: float
) -> None:
    """Draw 4x5 AoS matrix with row-by-row dict-hopping highlight."""
    cell_w = 66.0
    _draw_grid_labels(draw, x0, y0, cell_w)
    active = min(19, int(step * 20))
    for r in range(4):
        for c in range(5):
            idx = r * 5 + c
            cur = idx == active and step < 0.99
            done = idx < active or step >= 0.99
            fill = RED_BG if cur else (AMBER_BG if done else CARD_ALT)
            edge = RED if cur else (AMBER if done else BORDER)
            fg = TEXT if cur else (AMBER if done else SUBTLE)
            _draw_cell(
                draw, x0 + 32 + c * (cell_w + 6), y0 + r * 36,
                cell_w, "{}" if (cur or done) else "..", fill, edge, fg,
            )


def _draw_soa_cells(
    draw: ImageDraw.ImageDraw, x0: float, y0: float, step: float
) -> None:
    """Draw 4x5 SoA matrix with column-by-column array sweep."""
    cell_w = 66.0
    _draw_grid_labels(draw, x0, y0, cell_w)
    active_col = min(4, int(step * 5))
    for c in range(5):
        cur = c == active_col and step < 0.99
        done = c < active_col or step >= 0.99
        fill = CYAN_BG if cur else (GREEN_BG if done else CARD_ALT)
        edge = CYAN if cur else (GREEN if done else BORDER)
        fg = TEXT if cur else (GREEN if done else SUBTLE)
        txt = "arr" if (cur or done) else ".."
        for r in range(4):
            _draw_cell(
                draw, x0 + 32 + c * (cell_w + 6), y0 + r * 36,
                cell_w, txt, fill, edge, fg,
            )


def _draw_panel_chrome(
    draw: ImageDraw.ImageDraw, px: float, title: str,
    pill: tuple[str, Any, Any], code: str, cap: str, cap_col: Any,
) -> None:
    """Draw panel card, header, pill, code box, and grid caption."""
    rrect(draw, px, 64, 418, 334, r=10, fill=CARD, outline=BORDER)
    draw_text(draw, px + 14, 78, title, font(12, bold=True), fill=TEXT)
    draw_pill(draw, px + 404, 75, pill[0], pill[1], pill[2], 8.5, True, True)
    rrect(draw, px + 14, 104, 390, 25, r=5, fill=CARD_ALT, outline=GRID)
    draw_text(
        draw, px + 22, 116.5, code, font(8.8, mono=True), MUTED, "lm"
    )
    draw_text(draw, px + 14, 310, cap, font(9.2), fill=cap_col)


def _draw_metric_box(
    draw: ImageDraw.ImageDraw, px: float, top_lbl: str,
    sub_lbl: str, rate_k: float, color: Any,
) -> None:
    """Draw bottom metric counter card inside a panel."""
    rrect(draw, px + 14, 334, 390, 52, r=7, fill=CARD_ALT, outline=BORDER)
    draw_text(draw, px + 26, 343, top_lbl, font(9.5, bold=True), fill=MUTED)
    draw_text(draw, px + 26, 363, sub_lbl, font(8.8, mono=True), fill=SUBTLE)
    draw_text(
        draw, px + 392, 360, f"{rate_k:,.1f}k docs/s",
        font(15.5, bold=True, mono=True), fill=color, anchor="rm",
    )


def _soa_stage_info(
    m: dict[str, Any], anim_t: float
) -> tuple[str, float, float]:
    """Compute animated SoA stage label, throughput (k/s), and ms/10k."""
    mix = m["mix_10k"]
    r_pq = mix["soa_per_q"]["docs_per_s"] / 1000.0
    r_pk = mix["soa_packed"]["docs_per_s"] / 1000.0
    r_ar = mix[m["arr_key"]]["docs_per_s"] / 1000.0
    ms = mix[m["arr_key"]]["median_ms"]
    if anim_t < 0.35:
        val = lerp(0.0, r_pq, ease_out_cubic(anim_t / 0.35))
        return "SoA-PerQ (1-shot / Q)", val, ms
    if anim_t < 0.70:
        val = lerp(r_pq, r_pk, ease_out_cubic((anim_t - 0.35) / 0.35))
        return "SoA-Pack (1 SGEMM)", val, ms
    val = lerp(r_pk, r_ar, ease_out_cubic((anim_t - 0.70) / 0.30))
    return "SoA-Arr (return_str_labels=False)", val, ms


def _draw_flow_banner(
    draw: ImageDraw.ImageDraw, m: dict[str, Any], t: float
) -> None:
    """Draw bottom callout banner fading in near end of flow animation."""
    if t < 0.62:
        rrect(draw, 22, 406, 856, 36, r=8, fill=CARD, outline=BORDER)
        msg = "Comparing row-by-row dict allocation vs. OpenBLAS SGEMM..."
        draw_text(draw, 450, 424, msg, font(10), fill=MUTED, anchor="mm")
        return
    a = ease_out_cubic((t - 0.62) / 0.25)
    mix = m["mix_10k"]
    bk = mix["batch_to_aos"]["docs_per_s"] / 1000.0
    ak = mix[m["arr_key"]]["docs_per_s"] / 1000.0
    fg, bg = blend_rgb(BORDER, GREEN, a), blend_rgb(CARD, GREEN_BG, a)
    rrect(draw, 22, 406, 856, 36, r=8, fill=bg, outline=fg)
    msg = (
        f"{ak / bk:.1f}x faster ({ak:.1f}k vs {bk:.1f}k docs/s)"
        "  |  100% exact parity  |  zero dict allocation"
    )
    draw_text(draw, 450, 424, msg, font(10.5, bold=True), TEXT, "mm")


def _draw_aos_panel(
    draw: ImageDraw.ImageDraw, m: dict[str, Any], anim_t: float
) -> None:
    """Draw left AoS panel for GIF 1."""
    aos_k = m["mix_10k"]["batch_to_aos"]["docs_per_s"] / 1000.0
    aos_ms = m["mix_10k"]["batch_to_aos"]["median_ms"]
    _draw_panel_chrome(
        draw, 22, "AoS: list[dict] (Row-by-Row)",
        ("Python Dict Loop", AMBER, AMBER_BG),
        '[{"q0": 0.91, "q1": 0.12, ...}, ...]  # N x Q dicts',
        "Hops doc-by-doc: allocates 200,000 dict entries", AMBER,
    )
    _draw_aos_cells(draw, 36, 162, anim_t)
    val = lerp(0.0, aos_k, ease_out_cubic(anim_t))
    _draw_metric_box(
        draw, 22, "Batch>AoS (for_sample)", f"{aos_ms:.1f} ms / 10k docs",
        val, AMBER,
    )


def _draw_flow_panels(
    draw: ImageDraw.ImageDraw, m: dict[str, Any], anim_t: float
) -> None:
    """Draw both AoS and SoA panels for GIF 1."""
    _draw_aos_panel(draw, m, anim_t)
    _draw_panel_chrome(
        draw, 460, "SoA: dict[str, ndarray] (Columnar)",
        ("1 Packed SGEMM", GREEN, GREEN_BG),
        '{"q0": f32[N], "q1": f32[N], ...}  # Q arrays',
        "Sweeps each question across all N docs in 1 shot", GREEN,
    )


def render_flow_frame(m: dict[str, Any], t: float) -> Image.Image:
    """Render one frame of GIF 1: AoS vs SoA memory flow."""
    img, draw = new_canvas()
    draw_header(
        draw, "Array of Maps (AoS) vs. Map of Arrays (SoA)",
        "Evaluating N docs x Q questions: row-by-row dicts vs. columnar arrays",
        "Mixed Q=20 | N=10,000", CYAN, CYAN_BG,
    )
    anim_t = clamp01(t / 0.80)
    _draw_flow_panels(draw, m, anim_t)
    _draw_soa_cells(draw, 474, 162, clamp01(anim_t / 0.55))
    lbl, soa_k, soa_ms = _soa_stage_info(m, anim_t)
    _draw_metric_box(
        draw, 460, lbl, f"{soa_ms:.1f} ms / 10k docs | 0 dicts", soa_k, GREEN
    )
    _draw_flow_banner(draw, m, t)
    draw_footer(draw, "results/benchmark_aos_vs_soa.json | Mixed Q=20", t)
    return downsample_frame(img)


def _stage1_bars(m: dict[str, Any]) -> list[tuple[str, float, str, Any]]:
    """Build Stage 1 bar specs from live benchmark JSON."""
    mix = m["mix_10k"]
    b = mix["batch_to_aos"]["docs_per_s"]
    pq = mix["soa_per_q"]["docs_per_s"]
    pk = mix["soa_packed"]["docs_per_s"]
    ar = mix[m["arr_key"]]["docs_per_s"]
    obs = m["mix_aos_obs"]
    return [
        ("AoS-Obs (1 doc x Q)", obs, f"~{obs/1e3:.1f}k/s (est.)", RED),
        ("Batch>AoS (for_sample)", b, f"{b/1e3:.1f}k/s (1.0x)", AMBER),
        ("SoA-PerQ (1-shot / Q)", pq, f"{pq/1e3:.1f}k/s ({pq/b:.1f}x)", BLUE),
        ("SoA-Pack (Compiled)", pk, f"{pk/1e3:.1f}k/s ({pk/b:.1f}x)", CYAN),
        ("SoA-Arr (no str lbl)", ar, f"{ar/1e3:.1f}k/s ({ar/b:.1f}x)", GREEN),
    ]


def _stage2_bars(m: dict[str, Any]) -> list[tuple[str, float, str, Any]]:
    """Build Stage 2 CEL bar specs from live benchmark JSON."""
    cel = m["cel_40_10k"]
    cp = m["cel_celpy"]
    mp = cel["cel_aos_c_mat_pack"]["docs_per_s"]
    np_r = cel["cel_soa_numpy"]["docs_per_s"]
    return [
        ("AoS celpy (dict/doc)", cp, f"{cp:.0f}/s (1x)", RED),
        ("Mat-Pack (Row-major C)", mp, f"{mp/1e6:.1f}M/s", CYAN),
        (
            "SoA-NP (Columnar NumPy)", np_r,
            f"{np_r/1e6:.1f}M/s ({np_r/cp/1e3:.0f}kx)", GREEN,
        ),
    ]


def _draw_bar_row(
    draw: ImageDraw.ImageDraw, y: float, label: str,
    frac: float, val_txt: str, color: Any,
) -> None:
    """Draw a single horizontal waterfall bar row."""
    draw_text(draw, 36, y + 12, label, font(9.5, mono=True), TEXT, "lm")
    rrect(draw, 246, y + 2, 444, 20, r=4, fill=CARD_ALT, outline=GRID)
    if frac > 0.0:
        bw = max(6.0, 444.0 * clamp01(frac))
        rrect(draw, 246, y + 2, bw, 20, r=4, fill=color)
        draw_text(
            draw, 702, y + 12, val_txt,
            font(9.5, bold=True, mono=True), color, "lm",
        )


def _draw_waterfall_stage(
    draw: ImageDraw.ImageDraw, y0: float, h: float, title: str,
    pill: tuple[str, Any, Any], bars: list[tuple[str, float, str, Any]],
    t: float, t_start: float, step_dt: float,
) -> None:
    """Draw one waterfall panel with staggered animated bars."""
    rrect(draw, 22, y0, 856, h, r=10, fill=CARD, outline=BORDER)
    draw_text(draw, 36, y0 + 11, title, font(11.5, bold=True))
    draw_pill(draw, 864, y0 + 8, pill[0], pill[1], pill[2], 8.5, True, True)
    max_v = bars[-1][1]
    for i, (lbl, val, txt, col) in enumerate(bars):
        u = ease_out_cubic((t - t_start - i * step_dt) / 0.16)
        _draw_bar_row(
            draw, y0 + 40 + i * 34, lbl, (val / max_v) * u, txt, col
        )


def render_waterfall_frame(m: dict[str, Any], t: float) -> Image.Image:
    """Render one frame of GIF 2: Speedup waterfall."""
    img, draw = new_canvas()
    draw_header(
        draw, "Where the 16x Batch Speedup Comes From",
        "Throughput at N=10,000 docs (Stage 2a Schema + Stage 2b CEL)",
        "N=10,000 | OpenBLAS", GREEN, GREEN_BG,
    )
    _draw_waterfall_stage(
        draw, 62, 222, "Stage 2a: Schema Evaluation (Mixed Q=20)",
        (f"Q=40 K=4: {m['q40_speedup']:.1f}x", CYAN, CYAN_BG),
        _stage1_bars(m), t, 0.0, 0.09,
    )
    _draw_waterfall_stage(
        draw, 294, 148, "Stage 2b: CEL Decision Rules (Q=40)",
        (f"Q=5 peak: {m['cel_5_peak']/1e6:.1f}M/s", GREEN, GREEN_BG),
        _stage2_bars(m), t, 0.48, 0.12,
    )
    draw_footer(draw, "results/benchmark_aos_vs_soa.json | Columnar NumPy", t)
    return downsample_frame(img)


def _build_frames(
    m: dict[str, Any], renderer: Any, n_anim: int, n_hold: int
) -> tuple[list[Image.Image], list[int]]:
    """Build animation frames and per-frame durations in ms."""
    frames = [renderer(m, i / max(1, n_anim - 1)) for i in range(n_anim)]
    durs = [75] * n_anim + [160] * n_hold
    frames.extend([frames[-1]] * n_hold)
    return frames, durs


def _save_and_preview(
    name: str, frames: list[Image.Image], durs: list[int]
) -> dict[str, Any]:
    """Save GIF to assets/gifs & docs/figures and dump 3 preview PNGs."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    out_a = ASSETS_DIR / name
    info = save_gif(frames, out_a, durs, colors=64)
    shutil.copyfile(out_a, DOCS_DIR / name)
    stem = Path(name).stem
    for tag, idx in [("start", 0), ("mid", len(frames) // 2), ("end", -1)]:
        frames[idx].save(PREVIEW_DIR / f"{stem}_{tag}.png")
    return info


def main() -> None:
    """Generate both AoS vs SoA GIFs and print summary JSON."""
    metrics = load_metrics()
    f1, d1 = _build_frames(metrics, render_flow_frame, 34, 14)
    i1 = _save_and_preview("aos_vs_soa_memory_flow.gif", f1, d1)
    f2, d2 = _build_frames(metrics, render_waterfall_frame, 36, 16)
    i2 = _save_and_preview("aos_vs_soa_speedup_waterfall.gif", f2, d2)
    print(json.dumps({"memory_flow": i1, "speedup_waterfall": i2}, indent=2))


if __name__ == "__main__":
    main()
