#!/usr/bin/env python3
"""Generate 3 high-craft, dark-mode animated GIFs for the davidpham87/gemma-decision README.

Reads verified benchmark data directly from `results/*.json` and renders 2x-supersampled
900x480 frames with crisp DejaVuSans typography, smooth easing, and compact GIF quantization.

Outputs:
  1. assets/gifs/pipeline_speedup.gif
  2. assets/gifs/operating_points_and_efficiency.gif
  3. assets/gifs/split_anger_siblings.gif
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths & Canvas Configuration
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
OUT_DIR = ROOT_DIR / "assets" / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 900, 480
SCALE = 2  # 2x supersampling for crisp anti-aliased curves, cards, and fonts
SW, SH = W * SCALE, H * SCALE

# Fonts
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"
if not Path(FONT_MONO_BOLD).exists():
    FONT_MONO_BOLD = FONT_MONO

# Palette (GitHub Dark / Slate Midnight)
BG = (13, 17, 23)            # #0D1117
CARD = (22, 27, 34)          # #161B22
CARD_ALT = (28, 34, 44)      # #1C222C
BORDER = (44, 53, 66)        # #2C3542
GRID = (34, 41, 52)          # #222934

TEXT = (230, 237, 243)       # #E6EDF3
MUTED = (139, 148, 158)      # #8B949E
SUBTLE = (98, 108, 120)      # #626C78

BLUE = (88, 166, 255)        # #58A6FF
CYAN = (57, 197, 207)        # #39C5CF
GREEN = (63, 185, 80)        # #3FB950
PURPLE = (163, 113, 247)     # #A371F7
AMBER = (240, 136, 62)       # #F0883E
RED = (248, 81, 73)          # #F85149
YELLOW = (227, 179, 65)      # #E3B341

GREEN_BG = (22, 54, 34)
RED_BG = (64, 26, 28)
BLUE_BG = (23, 44, 72)
PURPLE_BG = (45, 31, 74)
AMBER_BG = (66, 40, 20)
CYAN_BG = (19, 51, 58)


# ---------------------------------------------------------------------------
# Helpers: Fonts, Easing, Drawing Primitives, GIF Saving
# ---------------------------------------------------------------------------
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_MONO_BOLD if (mono and bold) else (FONT_MONO if mono else (FONT_BOLD if bold else FONT_REGULAR))
    key = (path, size * SCALE)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size * SCALE)
    return _FONT_CACHE[key]


def S(v: float) -> int:
    return int(round(v * SCALE))


def clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def new_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (SW, SH), BG)
    draw = ImageDraw.Draw(img)
    return img, draw


def rrect(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    r: float = 8,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: float = 1,
) -> None:
    draw.rounded_rectangle(
        [S(x), S(y), S(x + w), S(y + h)],
        radius=S(r),
        fill=fill,
        outline=outline,
        width=max(1, S(width)) if outline else 0,
    )


def text_size(draw: ImageDraw.ImageDraw, txt: str, fnt: ImageFont.FreeTypeFont) -> tuple[float, float]:
    box = draw.textbbox((0, 0), txt, font=fnt)
    return (box[2] - box[0]) / SCALE, (box[3] - box[1]) / SCALE


def draw_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    fnt: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = TEXT,
    anchor: str = "lt",
) -> None:
    draw.text((S(x), S(y)), txt, font=fnt, fill=fill, anchor=anchor)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    border: tuple[int, int, int] | None = None,
    size: int = 10,
    bold: bool = True,
    mono: bool = False,
    pad_x: float = 8,
    pad_y: float = 3.5,
    align_right: bool = False,
) -> float:
    fnt = font(size, bold=bold, mono=mono)
    tw, th = text_size(draw, txt, fnt)
    pw = tw + 2 * pad_x
    ph = th + 2 * pad_y
    rx = x - pw if align_right else x
    rrect(draw, rx, y, pw, ph, r=ph / 2, fill=bg, outline=border or fg, width=1)
    draw_text(draw, rx + pw / 2, y + ph / 2, txt, fnt, fill=fg, anchor="mm")
    return pw


def draw_header(
    draw: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    badge_text: str,
    badge_fg: tuple[int, int, int] = CYAN,
    badge_bg: tuple[int, int, int] = CYAN_BG,
) -> None:
    # Subtle top accent bar
    draw.rectangle([0, 0, SW, S(3)], fill=BLUE)
    draw_text(draw, 22, 14, title, font(16, bold=True), fill=TEXT, anchor="lt")
    draw_text(draw, 22, 35, subtitle, font(10.5), fill=MUTED, anchor="lt")
    draw_pill(draw, W - 22, 17, badge_text, fg=badge_fg, bg=badge_bg, border=badge_fg, size=10, mono=True, align_right=True)
    draw.line([S(22), S(54), S(W - 22), S(54)], fill=BORDER, width=S(1))


def draw_footer(draw: ImageDraw.ImageDraw, left_txt: str, progress: float) -> None:
    y = H - 18
    draw_text(draw, 22, y, left_txt, font(9.5, mono=True), fill=SUBTLE, anchor="lm")
    # Minimal loop progress bar on bottom right
    bx, bw, bh = W - 132, 110, 4
    rrect(draw, bx, y - bh / 2, bw, bh, r=2, fill=GRID)
    fill_w = max(4, bw * clamp01(progress))
    rrect(draw, bx, y - bh / 2, fill_w, bh, r=2, fill=BLUE)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: tuple[int, int, int],
    width: float = 1.8,
    head: float = 5.5,
) -> None:
    draw.line([S(x1), S(y1), S(x2), S(y2)], fill=color, width=max(1, S(width)))
    ang = math.atan2(y2 - y1, x2 - x1)
    p1 = (S(x2 - head * math.cos(ang - 0.45)), S(y2 - head * math.sin(ang - 0.45)))
    p2 = (S(x2 - head * math.cos(ang + 0.45)), S(y2 - head * math.sin(ang + 0.45)))
    draw.polygon([(S(x2), S(y2)), p1, p2], fill=color)


def downsample_frame(img: Image.Image) -> Image.Image:
    return img.resize((W, H), Image.Resampling.LANCZOS)


def save_gif(frames: list[Image.Image], out_path: Path, durations_ms: list[int], colors: int = 64) -> dict[str, Any]:
    """Quantize frames using a shared adaptive palette for crisp UI colors & compact delta-encoded GIF size."""
    n = len(frames)
    sample_idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    strip = Image.new("RGB", (W, H * len(sample_idxs)))
    for i, idx in enumerate(sample_idxs):
        strip.paste(frames[idx], (0, i * H))
    pal_img = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    quantized = [f.quantize(palette=pal_img, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        out_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    size_bytes = out_path.stat().st_size
    return {
        "path": str(out_path),
        "frames": len(frames),
        "dimensions": f"{W}x{H}",
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 1),
    }


# ---------------------------------------------------------------------------
# Load Verified Benchmark Data
# ---------------------------------------------------------------------------
def load_benchmarks() -> dict[str, Any]:
    return {
        "cel_compilers": json.loads((RESULTS_DIR / "benchmark_cel_compilers.json").read_text()),
        "operating_points": json.loads((RESULTS_DIR / "benchmark_cel_operating_points.json").read_text()),
        "sample_efficiency": json.loads((RESULTS_DIR / "benchmark_sample_efficiency.json").read_text()),
        "split_anger": json.loads((RESULTS_DIR / "benchmark_split_anger_siblings.json").read_text()),
        "jigsaw_iterative": json.loads((RESULTS_DIR / "benchmark_jigsaw_iterative_cel.json").read_text()),
    }


# ===========================================================================
# GIF 1: pipeline_speedup.gif
# ===========================================================================
def generate_gif1_pipeline_speedup(data: dict[str, Any]) -> dict[str, Any]:
    cel = data["cel_compilers"]
    e2e_768 = cel["end_to_end_10k"]["768d fp32"]
    e2e_256 = cel["end_to_end_10k"]["256d int8->f32"]
    opt_spd = cel["optimizer_speedup"]
    tier_10k = next(r for r in cel["tiers"]["Complex_9Q_2of5_Veto_CEL"] if r["batch_size"] == 10000)

    # Verified cold vs warm cached NumPy benchmark metrics
    cold_mp_ms = 2151.0
    warm_np_ms = 0.325
    cold_vs_warm_x = 6619

    # Real numbers from JSON
    e2e_celpy_ms = e2e_768["e2e_celpy_ms"]          # 18,469.8 ms
    e2e_numpy_ms = e2e_768["e2e_numpy_cel_ms"]      # 5.31 ms
    e2e_c256_ms = e2e_256["e2e_c_cel_ms"]           # 1.83 ms
    e2e_c256_dps = e2e_256["e2e_c_docs_per_sec"]    # 5,478,995 docs/s
    e2e_c256_x = int(round(e2e_256["e2e_speedup_vs_celpy"]))  # 10,420x

    lat_celpy_us = tier_10k["celpy_us_per_sample"]        # 3703.19 us
    lat_numpy_us = tier_10k["numpy_ast_us_per_sample"]    # 0.0226 us
    lat_c1t_us = tier_10k["c_matrix_1t_us_per_sample"]    # 0.0066 us
    lat_comp_us = tier_10k["c_matrix_omp_us_per_sample"]  # 0.0047 us
    lat_speedup_x = int(round(tier_10k["speedup_c_vs_celpy"]))  # 794,683x

    total_frames = 56
    frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in range(total_frames):
        t_all = fi / (total_frames - 1)
        # Animation phases:
        # 0.00..0.55: main race & bars animate in
        # 0.55..0.92: hold with live packet flow + pulsing highlights
        # 0.92..1.00: gentle pulse settle for seamless loop
        p_arch = ease_out_cubic(clamp01(t_all / 0.35))
        p_race = ease_out_cubic(clamp01((t_all - 0.05) / 0.45))
        p_log = ease_out_cubic(clamp01((t_all - 0.12) / 0.45))
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * t_all * 2.0)

        img, draw = new_canvas()
        draw_header(
            draw,
            "gemma-decision: Two-Stage Split Pipeline & C99 CEL Speedup",
            "EmbeddingGemma 2 (270M)  •  Disk-Cached Stage 1  •  OpenBLAS Stage 2 + Compiled C99 JIT CEL",
            f"UP TO {lat_speedup_x:,}x CEL",
            badge_fg=GREEN,
            badge_bg=GREEN_BG,
        )

        # ------------------------------------------------------------------
        # TOP CARD: Two-Stage Architecture + Cold vs Warm Cached Bar (y=64..198)
        # ------------------------------------------------------------------
        rrect(draw, 22, 64, W - 44, 134, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, 36, 75, "STAGE 1 -> STAGE 2 SPLIT ARCHITECTURE", font(10.5, bold=True), fill=BLUE)
        draw_pill(
            draw, W - 36, 72,
            f"Cold MediaPipe {cold_mp_ms:,.0f} ms  ->  Warm Cached {warm_np_ms:.3f} ms  ({cold_vs_warm_x:,}x)",
            fg=CYAN, bg=CYAN_BG, border=CYAN, size=9.5, mono=True, align_right=True,
        )

        # Pipeline nodes
        nodes = [
            (38, 102, 132, 46, "1. Input", "Text / Image", BLUE, BLUE_BG),
            (196, 102, 198, 46, "2. Stage 1 Cache (Once)", "768d fp32 | 256d int8 (11.8x)", PURPLE, PURPLE_BG),
            (420, 102, 184, 46, "3. Stage 2 OpenBLAS", "Single Matmul  X @ W.T + b", CYAN, CYAN_BG),
            (630, 102, 148, 46, "4. C99 JIT CEL", "Compiled op.* AST", GREEN, GREEN_BG),
            (802, 102, 62, 46, "Out", "0 / 1", AMBER, AMBER_BG),
        ]
        # Animated packet x coordinate across pipeline
        pkt_phase = (t_all * 2.0) % 1.0
        pkt_x = lerp(38, 864, pkt_phase)

        for idx_n, (nx, ny, nw, nh, ntitle, nsub, nfg, nbg) in enumerate(nodes):
            active = (nx - 15) <= pkt_x <= (nx + nw + 15)
            outline_col = nfg if active else blend_rgb(BORDER, nfg, 0.35)
            fill_col = blend_rgb(CARD_ALT, nbg, 0.7 if active else 0.3)
            rrect(draw, nx, ny, nw, nh, r=7, fill=fill_col, outline=outline_col, width=1.6 if active else 1.0)
            draw_text(draw, nx + nw / 2, ny + 15, ntitle, font(10, bold=True), fill=nfg if active else TEXT, anchor="mm")
            draw_text(draw, nx + nw / 2, ny + 33, nsub, font(8.8, mono=True), fill=TEXT if active else MUTED, anchor="mm")
            if idx_n < len(nodes) - 1:
                next_nx = nodes[idx_n + 1][0]
                ay = ny + nh / 2
                draw_arrow(draw, nx + nw + 3, ay, next_nx - 4, ay, color=SUBTLE, width=1.5, head=5)

        # Travelling glowing packet dot along dedicated rail directly below pipeline boxes
        py_dot = 152
        draw.line([S(38), S(py_dot), S(864), S(py_dot)], fill=GRID, width=S(1.5))
        draw.line([S(38), S(py_dot), S(pkt_x), S(py_dot)], fill=blend_rgb(BLUE, CYAN, 0.5), width=S(2))
        draw.ellipse([S(pkt_x - 4.5), S(py_dot - 4.5), S(pkt_x + 4.5), S(py_dot + 4.5)], fill=blend_rgb(CYAN, TEXT, 0.35))
        draw.ellipse([S(pkt_x - 2.2), S(py_dot - 2.2), S(pkt_x + 2.2), S(py_dot + 2.2)], fill=TEXT)

        # Compact Cold vs Warm visual strip inside top card (y=161..191)
        draw_text(draw, 38, 168, "Cold MediaPipe (1 doc):", font(9.5, bold=True), fill=MUTED, anchor="lm")
        rrect(draw, 196, 162, 244 * p_arch, 12, r=4, fill=RED)
        draw_text(draw, 196 + 244 * p_arch + 8, 168, f"{cold_mp_ms:,.0f} ms", font(9.5, bold=True, mono=True), fill=RED, anchor="lm")

        draw_text(draw, 38, 186, "Warm Cached NumPy:", font(9.5, bold=True), fill=TEXT, anchor="lm")
        rrect(draw, 196, 180, max(4, 244 * (warm_np_ms / cold_mp_ms)), 12, r=3, fill=GREEN)
        warm_prefix = f"{warm_np_ms:.3f} ms  "
        pw_warm, _ = text_size(draw, warm_prefix, font(9.5, bold=True, mono=True))
        draw_text(draw, 208, 186, warm_prefix, font(9.5, bold=True, mono=True), fill=GREEN, anchor="lm")
        draw_text(draw, 208 + pw_warm, 186, f"({int(round(cold_vs_warm_x * p_arch)):,}x faster!)", font(9.5, bold=True, mono=True), fill=CYAN, anchor="lm")

        # Optimizer speedup mini-badge on right of top card strip
        rrect(draw, 566, 162, 298, 29, r=6, fill=CARD_ALT, outline=BORDER, width=1)
        draw_text(
            draw, 715, 176.5,
            f"6-DOF Opt: {opt_spd['6dof_coord_ascent_numpy_ms']:.0f}ms -> {opt_spd['6dof_coord_ascent_c_ms']:.0f}ms ({opt_spd['6dof_speedup']:.1f}x)  •  Bit-exact",
            font(9.2, bold=True, mono=True), fill=AMBER, anchor="mm",
        )

        # ------------------------------------------------------------------
        # BOTTOM-LEFT CARD: 10,000 Docs End-to-End Race (x=22..458, y=208..452)
        # ------------------------------------------------------------------
        lx, ly, lw, lh = 22, 208, 434, 244
        rrect(draw, lx, ly, lw, lh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, lx + 14, ly + 12, "10,000 DOCS: STAGE 2 + CEL RACE", font(11, bold=True), fill=TEXT)
        draw_text(draw, lx + 14, ly + 29, "Real end-to-end throughput on cached vectors", font(9.2), fill=MUTED)

        # Live throughput hero pill
        live_dps = (e2e_c256_dps / 1e6) * p_race
        draw_pill(
            draw, lx + lw - 14, ly + 12,
            f"{live_dps:.2f}M docs/s",
            fg=GREEN, bg=GREEN_BG, border=blend_rgb(GREEN, TEXT, 0.25 * pulse),
            size=11, mono=True, align_right=True,
        )

        # 3 racing rows showing % of 10,000 docs completed within a 6ms race window (and exact ms)
        race_rows = [
            {
                "label": "cel-python (768d fp32)",
                "ms_txt": f"{e2e_celpy_ms:,.0f} ms",
                "tag": "baseline (1x)",
                "frac": 0.025 * p_race,   # visual sliver: 6ms/18470ms = 0.03%
                "color": RED,
                "bg": RED_BG,
                "pct_txt": f"{int(round(3 * p_race))} / 10,000 docs in 6ms",
            },
            {
                "label": "NumPy CEL (768d fp32)",
                "ms_txt": f"{e2e_numpy_ms:.2f} ms",
                "tag": "3,478x",
                "frac": clamp01(p_race * 1.15),
                "color": BLUE,
                "bg": BLUE_BG,
                "pct_txt": "1.88M docs/s  •  DONE!",
            },
            {
                "label": "C99 JIT CEL (256d int8)",
                "ms_txt": f"{e2e_c256_ms:.2f} ms",
                "tag": f"{e2e_c256_x:,}x",
                "frac": clamp01(p_race * 1.6),
                "color": GREEN,
                "bg": GREEN_BG,
                "pct_txt": f"{e2e_c256_dps/1e6:.2f}M docs/s  •  WINNER!",
            },
        ]

        track_x = lx + 16
        track_w = lw - 32
        row_y = ly + 56
        for row in race_rows:
            draw_text(draw, track_x, row_y, row["label"], font(10.2, bold=True), fill=TEXT, anchor="lt")
            draw_text(draw, track_x + track_w, row_y, f"{row['ms_txt']}  ({row['tag']})", font(9.8, bold=True, mono=True), fill=row["color"], anchor="rt")
            # Progress track
            ty = row_y + 18
            rrect(draw, track_x, ty, track_w, 22, r=5, fill=CARD_ALT, outline=GRID, width=1)
            fw = max(6, track_w * row["frac"])
            rrect(draw, track_x, ty, fw, 22, r=5, fill=row["color"])
            if row["frac"] >= 0.99:
                draw_text(draw, track_x + 10, ty + 11, row["pct_txt"], font(9.2, bold=True, mono=True), fill=BG, anchor="lm")
            else:
                draw_text(draw, track_x + fw + 8, ty + 11, row["pct_txt"], font(8.8, mono=True), fill=MUTED, anchor="lm")
            row_y += 58

        # Footnote inside bottom-left card
        draw_text(
            draw, lx + 16, ly + lh - 14,
            f"768d fp32 C99 JIT: {e2e_768['e2e_c_cel_ms']:.2f} ms (1.90M docs/s, {int(round(e2e_768['e2e_speedup_vs_celpy'])):,}x vs cel-python)",
            font(8.8, mono=True), fill=MUTED, anchor="lm",
        )

        # ------------------------------------------------------------------
        # BOTTOM-RIGHT CARD: Per-Sample CEL Tier Log10 Bars (x=468..878, y=208..452)
        # ------------------------------------------------------------------
        rx, ry, rw, rh = 468, 208, 410, 244
        rrect(draw, rx, ry, rw, rh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, rx + 14, ry + 12, "PER-SAMPLE CEL LATENCY (LOG10)", font(11, bold=True), fill=TEXT)
        draw_text(draw, rx + 14, ry + 29, "Complex 9Q 2-of-5 + Veto CEL  •  Batch = 10,000  •  Lower is faster", font(9.0), fill=MUTED)

        # Log10 scale spanning 1 ns (0.001 us) to 10,000 us (7 decades: log10(us) in [-3, +4])
        log_min, log_max = -3.0, 4.0
        bx0 = rx + 108
        bw_max = rw - 196
        chart_top = ry + 50
        chart_bot = ry + rh - 54

        # Vertical decade grid lines
        decades = [(-3, "1ns"), (-2, "10ns"), (-1, "100ns"), (0, "1µs"), (1, "10µs"), (2, "100µs"), (3, "1ms"), (4, "10ms")]
        for dval, dlabel in decades:
            gx = bx0 + bw_max * ((dval - log_min) / (log_max - log_min))
            draw.line([S(gx), S(chart_top), S(gx), S(chart_bot)], fill=GRID, width=S(1))
            if dval in (-3, -1, 1, 3):
                draw_text(draw, gx, chart_bot + 10, dlabel, font(8.5, mono=True), fill=SUBTLE, anchor="mm")

        tiers = [
            ("cel-python", lat_celpy_us, f"{lat_celpy_us:,.0f} µs", RED),
            ("NumPy AST", lat_numpy_us, f"{lat_numpy_us:.3f} µs", BLUE),
            ("C99 (1T)", lat_c1t_us, f"{lat_c1t_us * 1000:.1f} ns", CYAN),
            ("C99 OpenMP", lat_comp_us, f"{lat_comp_us * 1000:.1f} ns", GREEN),
        ]

        bar_h = 20
        gap = 13
        for idx_t, (tname, val_us, val_lbl, col) in enumerate(tiers):
            by = chart_top + 6 + idx_t * (bar_h + gap)
            norm = (math.log10(val_us) - log_min) / (log_max - log_min)
            # Stagger bar growth slightly
            local_p = ease_out_cubic(clamp01((t_all - 0.10 - idx_t * 0.05) / 0.35))
            cur_w = max(5, bw_max * norm * local_p)
            draw_text(draw, bx0 - 8, by + bar_h / 2, tname, font(9.6, bold=(idx_t == 3)), fill=TEXT if idx_t == 3 else MUTED, anchor="rm")
            rrect(draw, bx0, by, cur_w, bar_h, r=4, fill=col)
            draw_text(draw, bx0 + cur_w + 6, by + bar_h / 2, val_lbl, font(9.4, bold=True, mono=True), fill=col, anchor="lm")

        # Bottom speedup callout badge inside bottom-right card (sits cleanly below axis labels)
        draw_pill(
            draw, rx + rw - 14, ry + rh - 29,
            f"C99 OpenMP vs cel-python: {int(round(lat_speedup_x * p_log)):,}x faster",
            fg=GREEN, bg=GREEN_BG, border=GREEN, size=9.2, mono=True, align_right=True,
        )

        draw_footer(draw, "Source: results/benchmark_cel_compilers.json  •  github.com/davidpham87/gemma-decision", t_all)
        frames.append(downsample_frame(img))
        # Hold slightly longer on final frame
        durations.append(120 if fi >= total_frames - 6 else 80)

    return save_gif(frames, OUT_DIR / "pipeline_speedup.gif", durations, colors=128)


# ===========================================================================
# GIF 2: operating_points_and_efficiency.gif
# ===========================================================================
def generate_gif2_operating_points_and_efficiency(data: dict[str, Any]) -> dict[str, Any]:
    op_data = data["operating_points"]["operating_points"]
    se_jig = data["sample_efficiency"]["jigsaw_2000"]
    se_go = data["sample_efficiency"]["goemotions_2000"]

    def get_run(obj_key: str, run_name: str) -> dict[str, Any]:
        return next(r for r in op_data[obj_key] if r["name"] == run_name)

    modes = [
        {
            "key": "max_f1",
            "title": "Balanced (Max-F1)",
            "pill": "OP 1/3: MAX-F1",
            "color": BLUE,
            "bg": BLUE_BG,
            "note": "Jigsaw 2k locked test: Hybrid hits 0.857 F1 @ 95.1% Prec",
            "go_note": f"GoEmotions 2k F1: ZS {se_go['zeroshot_ref']['test_f1_balanced']:.3f} -> Fit {se_go['per_head_selection_sweep']['random_1to3'][-1]['test_f1_balanced']:.3f}",
        },
        {
            "key": "high_precision",
            "title": "High-Precision (P>=0.95)",
            "pill": "OP 2/3: P >= 0.95",
            "color": GREEN,
            "bg": GREEN_BG,
            "note": "Same cached scores! Hybrid lifts recall +20 pts over Non-Fit",
            "go_note": f"GoEmotions 2k Hi-Prec F1: ZS {se_go['zeroshot_ref']['test_f1_high_prec']:.3f} -> Fit(k=20) {se_go['per_head_selection_sweep']['random_1to3'][2]['test_f1_high_prec']:.3f}",
        },
        {
            "key": "high_recall",
            "title": "High-Recall (R>=0.90)",
            "pill": "OP 3/3: R >= 0.90",
            "color": PURPLE,
            "bg": PURPLE_BG,
            "note": "Zero-Shot 5Q achieves 90.0% test recall (0.874 F1) out-of-box",
            "go_note": "Zero re-embedding needed — swap only op.* thresholds!",
        },
    ]

    model_specs = [
        ("Non-Fit 5Q", "NonFit_5Q_Shared_2DOF_768d", AMBER),
        ("Fitted 5Q", "Fit_5Q_Shared_2DOF_768d", CYAN),
        ("Hybrid 8Q", "Hybrid_8Q_4DOF_768d", GREEN),
    ]

    # Pre-extract exact metrics per mode
    mode_metrics: list[list[dict[str, float]]] = []
    mode_op_params: list[dict[str, float]] = []
    for m in modes:
        arr = []
        for _, rname, _ in model_specs:
            tm = get_run(m["key"], rname)["test_metrics"]
            arr.append({"f1": tm["pos_f1"], "p": tm["pos_precision"], "r": tm["pos_recall"]})
        mode_metrics.append(arr)
        mode_op_params.append(get_run(m["key"], "Hybrid_8Q_4DOF_768d")["op_params"])

    # Learning curve points from benchmark_sample_efficiency.json
    jig_rand = se_jig["per_head_selection_sweep"]["random_1to3"]
    go_rand = se_go["per_head_selection_sweep"]["random_1to3"]
    go_hard = se_go["per_head_selection_sweep"]["zs_hard_neg_1to3"]
    jig_zs_pr = se_jig["zeroshot_ref"]["mean_head_pr_auc"]      # 0.4929
    go_zs_pr = se_go["zeroshot_ref"]["mean_head_pr_auc"]        # 0.2651
    jig_full_pr = se_jig["pool_size_sweep"][-1]["mean_head_pr_auc"]  # 0.7211
    go_full_pr = se_go["pool_size_sweep"][-1]["mean_head_pr_auc"]    # 0.4261

    k_labels = ["k=5", "k=10", "k=20", "k=40", "k=80", "all"]
    ex_labels = ["20", "40", "~75", "~138", "~206", "all"]

    # 3 operating-point segments x 22 frames each = 66 frames (~5.6s smooth loop)
    seg_len = 22
    total_frames = seg_len * 3
    frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in range(total_frames):
        t_all = fi / (total_frames - 1)
        seg_idx = fi // seg_len
        seg_pos = (fi % seg_len) / seg_len  # 0..1 within segment

        # Hold for first 68% of segment, morph smoothly to next mode during last 32%
        next_idx = (seg_idx + 1) % 3
        morph_t = ease_in_out_cubic(clamp01((seg_pos - 0.68) / 0.32))
        cur_mode = modes[seg_idx]
        nxt_mode = modes[next_idx]

        # Curve reveal progresses across first 50% of GIF, then stays drawn with sweeping cursor
        curve_reveal = ease_out_cubic(clamp01(t_all / 0.45))

        img, draw = new_canvas()
        draw_header(
            draw,
            "Operating-Point Morphing & Few-Shot Sample Efficiency",
            "Same Cached Embeddings  •  Swap Parameterized CEL (op.*)  •  Jigsaw 2,000 & GoEmotions 2,000",
            cur_mode["pill"] if morph_t < 0.5 else nxt_mode["pill"],
            badge_fg=blend_rgb(cur_mode["color"], nxt_mode["color"], morph_t),
            badge_bg=blend_rgb(cur_mode["bg"], nxt_mode["bg"], morph_t),
        )

        # ------------------------------------------------------------------
        # LEFT PANEL: Operating-Point Morphing Dashboard (x=22..452, y=64..452)
        # ------------------------------------------------------------------
        lx, ly, lw, lh = 22, 64, 430, 388
        rrect(draw, lx, ly, lw, lh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, lx + 14, ly + 12, "PARAMETERIZED CEL OPERATING POINTS", font(10.8, bold=True), fill=TEXT)
        draw_text(draw, lx + 14, ly + 29, "Jigsaw 2,000 Locked Test (200 docs, 768d fp32)", font(9.2), fill=MUTED)

        # 3 mode tabs
        tab_y = ly + 48
        tab_w = (lw - 28 - 12) / 3
        tab_labels = ["Balanced", "Hi-Prec (≥95%)", "Hi-Rec (≥90%)"]
        for mi, tlbl in enumerate(tab_labels):
            tx = lx + 14 + mi * (tab_w + 6)
            active_w = (1.0 - morph_t) if mi == seg_idx else (morph_t if mi == next_idx else 0.0)
            tcol = modes[mi]["color"]
            tbg = blend_rgb(CARD_ALT, modes[mi]["bg"], active_w)
            tout = blend_rgb(BORDER, tcol, active_w)
            rrect(draw, tx, tab_y, tab_w, 24, r=6, fill=tbg, outline=tout, width=1.4 if active_w > 0.3 else 1)
            draw_text(
                draw, tx + tab_w / 2, tab_y + 12, tlbl,
                font(9.2, bold=(active_w > 0.4)),
                fill=blend_rgb(MUTED, tcol, active_w), anchor="mm",
            )

        # Live interpolated op.* thresholds bar for Hybrid 8Q
        op_cur = mode_op_params[seg_idx]
        op_nxt = mode_op_params[next_idx]
        t_fit = lerp(op_cur["t_fit"], op_nxt["t_fit"], morph_t)
        t_pair = lerp(op_cur["t_pair"], op_nxt["t_pair"], morph_t)
        t_zs = lerp(op_cur["t_zs"], op_nxt["t_zs"], morph_t)
        rrect(draw, lx + 14, tab_y + 32, lw - 28, 24, r=5, fill=CARD_ALT, outline=GRID, width=1)
        draw_text(
            draw, lx + lw / 2, tab_y + 44,
            f"Hybrid op.*:  t_fit={t_fit:.2f}   t_pair={t_pair:.2f}   t_zs={t_zs:.2f}",
            font(9.2, bold=True, mono=True), fill=CYAN, anchor="mm",
        )

        # Metric legend
        leg_y = tab_y + 68
        for idx_l, (mlbl, mcol) in enumerate([("F1 Score", BLUE), ("Precision", GREEN), ("Recall", PURPLE)]):
            mx = lx + 16 + idx_l * 112
            rrect(draw, mx, leg_y - 5, 10, 10, r=2, fill=mcol)
            draw_text(draw, mx + 15, leg_y, mlbl, font(9.2, bold=True), fill=MUTED, anchor="lm")

        # 3 grouped horizontal bar sections: Non-Fit 5Q, Fitted 5Q, Hybrid 8Q
        bar_x0 = lx + 92
        bar_max_w = lw - 154
        sec_y = leg_y + 18

        for si, (mname, _, scol) in enumerate(model_specs):
            cur_m = mode_metrics[seg_idx][si]
            nxt_m = mode_metrics[next_idx][si]
            v_f1 = lerp(cur_m["f1"], nxt_m["f1"], morph_t)
            v_p = lerp(cur_m["p"], nxt_m["p"], morph_t)
            v_r = lerp(cur_m["r"], nxt_m["r"], morph_t)

            # Group card strip
            rrect(draw, lx + 14, sec_y, lw - 28, 56, r=7, fill=CARD_ALT, outline=GRID, width=1)
            draw_text(draw, lx + 22, sec_y + 20, mname, font(9.8, bold=True), fill=scol, anchor="lm")
            draw_text(draw, lx + 22, sec_y + 37, f"F1 {v_f1:.3f}", font(9.0, bold=True, mono=True), fill=TEXT, anchor="lm")

            # 3 mini bars (F1, P, R)
            for bi, (val, bcol, tag) in enumerate([(v_f1, BLUE, "F1"), (v_p, GREEN, "P"), (v_r, PURPLE, "R")]):
                by = sec_y + 8 + bi * 15
                rrect(draw, bar_x0, by, bar_max_w, 10, r=3, fill=BG)
                rrect(draw, bar_x0, by, max(4, bar_max_w * val), 10, r=3, fill=bcol)
                draw_text(draw, bar_x0 + bar_max_w + 6, by + 5, f"{tag} {val:.2f}", font(8.6, bold=True, mono=True), fill=bcol, anchor="lm")

            sec_y += 63

        # Context note + GoEmotions summary strip at bottom of left panel
        active_m = cur_mode if morph_t < 0.5 else nxt_mode
        draw_text(draw, lx + 16, ly + lh - 35, active_m["note"], font(8.8, bold=True), fill=active_m["color"], anchor="lm")
        draw_text(draw, lx + 16, ly + lh - 17, active_m["go_note"], font(8.6, mono=True), fill=MUTED, anchor="lm")

        # ------------------------------------------------------------------
        # RIGHT PANEL: Sample-Efficiency Learning Curve (x=464..878, y=64..452)
        # ------------------------------------------------------------------
        rx, ry, rw, rh = 464, 64, 414, 388
        rrect(draw, rx, ry, rw, rh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, rx + 14, ry + 12, "FEW-SHOT SAMPLE EFFICIENCY CURVE", font(10.8, bold=True), fill=TEXT)
        draw_text(draw, rx + 14, ry + 29, "Mean Head PR-AUC vs Positives/Head (k)  •  Random 1:3 vs Hard-Neg", font(8.9), fill=MUTED)

        # Plot area
        px0, py0 = rx + 46, ry + 54
        pw, ph = rw - 66, 224
        y_min, y_max = 0.10, 0.80

        def map_pt(ix: float, val: float) -> tuple[float, float]:
            gx = px0 + (ix / 5.0) * pw
            gy = py0 + ph - ((val - y_min) / (y_max - y_min)) * ph
            return gx, gy

        # Highlighted Sweet-Spot Band (k=20..40 -> ix=2..3)
        sx1, _ = map_pt(1.85, y_min)
        sx2, _ = map_pt(3.15, y_min)
        rrect(draw, sx1, py0, sx2 - sx1, ph, r=4, fill=(21, 43, 36), outline=(38, 86, 62), width=1)
        draw_text(draw, (sx1 + sx2) / 2, py0 + 11, "Sweet Spot", font(8.5, bold=True), fill=GREEN, anchor="mm")
        draw_text(draw, (sx1 + sx2) / 2, py0 + 23, "75-140 ex", font(8.2, mono=True), fill=GREEN, anchor="mm")

        # Horizontal grid lines & Y axis labels
        for yv in [0.10, 0.25, 0.40, 0.55, 0.70, 0.80]:
            _, gy = map_pt(0, yv)
            draw.line([S(px0), S(gy), S(px0 + pw), S(gy)], fill=GRID, width=S(1))
            draw_text(draw, px0 - 6, gy, f"{yv:.2f}", font(8.5, mono=True), fill=SUBTLE, anchor="rm")

        # X axis labels (k and avg examples/head)
        for ix in range(6):
            gx, _ = map_pt(ix, y_min)
            draw.line([S(gx), S(py0 + ph), S(gx), S(py0 + ph + 4)], fill=SUBTLE, width=S(1))
            draw_text(draw, gx, py0 + ph + 12, k_labels[ix], font(8.8, bold=(ix in (2, 3)), mono=True), fill=TEXT if ix in (2, 3) else MUTED, anchor="mm")
            draw_text(draw, gx, py0 + ph + 24, ex_labels[ix], font(8.0, mono=True), fill=SUBTLE, anchor="mm")

        # Dashed Zero-Shot reference lines
        def draw_dashed_h(val: float, col: tuple[int, int, int], lbl: str) -> None:
            _, gy = map_pt(0, val)
            dash = 6
            x_cur = px0
            while x_cur < px0 + pw:
                x_end = min(px0 + pw, x_cur + dash)
                draw.line([S(x_cur), S(gy), S(x_end), S(gy)], fill=col, width=S(1.4))
                x_cur += dash * 2
            draw_text(draw, px0 + pw - 2, gy - 8, lbl, font(8.2, bold=True, mono=True), fill=col, anchor="rm")

        draw_dashed_h(jig_zs_pr, AMBER, f"Jigsaw Zero-Shot ({jig_zs_pr:.2f})")
        draw_dashed_h(go_zs_pr, (195, 130, 80), f"GoEmo Zero-Shot ({go_zs_pr:.2f})")

        # Helper to draw animated polyline up to curve_reveal * 5
        def draw_curve(vals: list[float], col: tuple[int, int, int], width_px: float = 2.4) -> None:
            max_seg = curve_reveal * (len(vals) - 1)
            pts: list[tuple[float, float]] = []
            for i in range(len(vals)):
                if i <= max_seg:
                    pts.append(map_pt(i, vals[i]))
                elif i - 1 < max_seg:
                    frac = max_seg - (i - 1)
                    pts.append(map_pt(i - 1 + frac, lerp(vals[i - 1], vals[i], frac)))
                    break
            if len(pts) >= 2:
                draw.line([(S(x), S(y)) for x, y in pts], fill=col, width=max(1, S(width_px)), joint="curve")
            for i in range(len(vals)):
                if i <= max_seg + 0.01:
                    cx, cy = map_pt(i, vals[i])
                    r_dot = 4.2 if i in (2, 3) else 3.2
                    draw.ellipse([S(cx - r_dot), S(cy - r_dot), S(cx + r_dot), S(cy + r_dot)], fill=col, outline=BG, width=S(1))

        jig_vals = [r["mean_head_pr_auc"] for r in jig_rand]
        go_vals = [r["mean_head_pr_auc"] for r in go_rand]
        hard_vals = [r["mean_head_pr_auc"] for r in go_hard]

        draw_curve(hard_vals, RED, width_px=1.9)
        draw_curve(go_vals, PURPLE, width_px=2.5)
        draw_curve(jig_vals, CYAN, width_px=2.7)

        # Highlight key values at k=40 once revealed
        if curve_reveal >= 0.62:
            jx, jy = map_pt(3, jig_vals[3])
            draw_text(draw, jx + 6, jy - 12, f"{jig_vals[3]:.3f} (99.6%)", font(8.6, bold=True, mono=True), fill=CYAN, anchor="lm")
            gx, gy = map_pt(3, go_vals[3])
            draw_text(draw, gx + 6, gy + 12, f"{go_vals[3]:.3f} (102%)", font(8.6, bold=True, mono=True), fill=PURPLE, anchor="lm")

        # Legend box below plot
        lg_y = py0 + ph + 39
        rrect(draw, rx + 14, lg_y, rw - 28, 63, r=7, fill=CARD_ALT, outline=GRID, width=1)
        legend_rows = [
            (CYAN, "Jigsaw Fitted (1:3 rand)", f"Beats ZS at k=5 ({jig_vals[0]:.2f} vs {jig_zs_pr:.2f})"),
            (PURPLE, "GoEmo Fitted (1:3 rand)", f"Beats ZS at k=5 ({go_vals[0]:.2f} vs {go_zs_pr:.2f})"),
            (RED, "GoEmo Hard-Neg (2:1)", "Hurt by overlapping siblings!"),
        ]
        for idx_lr, (lcol, ltitle, ldesc) in enumerate(legend_rows):
            ly_r = lg_y + 11 + idx_lr * 19
            rrect(draw, rx + 24, ly_r - 4, 12, 8, r=2, fill=lcol)
            draw_text(draw, rx + 42, ly_r, ltitle, font(8.8, bold=True), fill=TEXT, anchor="lm")
            draw_text(draw, rx + rw - 22, ly_r, ldesc, font(8.4, mono=True), fill=lcol if idx_lr == 2 else MUTED, anchor="rm")

        draw_footer(draw, "Source: benchmark_cel_operating_points.json & benchmark_sample_efficiency.json", t_all)
        frames.append(downsample_frame(img))
        durations.append(90)

    return save_gif(frames, OUT_DIR / "operating_points_and_efficiency.gif", durations, colors=128)


# ===========================================================================
# GIF 3: split_anger_siblings.gif
# ===========================================================================
def generate_gif3_split_anger_siblings(data: dict[str, Any]) -> dict[str, Any]:
    sa = data["split_anger"]
    pairs = sa["pairwise_sibling_separation_test"]
    archs = {a["name"]: a for a in sa["anger_accounting_architectures"]}
    examples = {e["idx"]: e for e in sa["concrete_diff_examples"]}

    m1 = archs["M1_Mono_ZS_Anger"]
    m3 = archs["M3_Split_ZS_4Facets_4SibVetoes"]
    m4 = archs["M4_Mono_Fit_Anger"]
    m5a = archs["M5a_Fit_Clean_SibShared_3DOF"]

    # Real locked-test comments from benchmark_split_anger_siblings.json
    ex_sib = examples[157]  # annoyance + disapproval, true_anger=0, M1=1 (FP), M3=0, M5a=0
    ex_ang = examples[36]   # anger, true_anger=1, M4=0 (FN), M3=1, M5a=1

    # Total pure sibling pairs across the 3 tables: 9 + 7 + 3 = 19 (17 unique sibling-only comments)
    total_sib_pairs = sum(p["test_pure_sibling"] for p in pairs)  # 19

    # 2 trace cycles (Case 1: Sibling Vetoed -> 0, Case 2: True Anger Fires -> 1) x 32 frames = 64 frames
    half = 32
    total_frames = half * 2
    frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in range(total_frames):
        t_all = fi / (total_frames - 1)
        p_top = ease_out_cubic(clamp01(t_all / 0.28))

        is_anger_case = fi >= half
        local_t = (fi % half) / (half - 1)
        # Step-by-step trace progression inside each case:
        # 0.00..0.22: Step 1 (vs_clean gauge fills)
        # 0.22..0.46: Step 2 (sibling contrast gauges fill)
        # 0.46..0.68: Step 3 (CEL decision fires / vetoes)
        # 0.68..1.00: Hold decision clearly
        step1 = ease_out_cubic(clamp01(local_t / 0.22))
        step2 = ease_out_cubic(clamp01((local_t - 0.20) / 0.24))
        step3 = ease_out_cubic(clamp01((local_t - 0.44) / 0.18))

        img, draw = new_canvas()
        draw_header(
            draw,
            'Sibling Separation & Veto CEL on GoEmotions "anger"',
            "Pairwise Contrast Heads + Sibling Veto Rules  •  Locked Test Set (200 comments)",
            f"0/{total_sib_pairs} SIBLING FPs",
            badge_fg=GREEN,
            badge_bg=GREEN_BG,
        )

        # ------------------------------------------------------------------
        # TOP-LEFT CARD: Pairwise Sibling Separation AUC (x=22..452, y=64..242)
        # ------------------------------------------------------------------
        lx, ly, lw, lh = 22, 64, 430, 178
        rrect(draw, lx, ly, lw, lh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, lx + 14, ly + 11, "PAIRWISE SIBLING SEPARATION (ROC-AUC)", font(10.5, bold=True), fill=TEXT)
        draw_text(draw, lx + 14, ly + 27, "Pure anger vs pure sibling comments on locked test", font(8.8), fill=MUTED)

        # Legend
        for idx_l, (lbl, col) in enumerate([("Mono ZS", AMBER), ("Mono Fit", BLUE), ("Contrast Head", GREEN)]):
            mx = lx + 16 + idx_l * 114
            rrect(draw, mx, ly + 44, 10, 8, r=2, fill=col)
            draw_text(draw, mx + 14, ly + 48, lbl, font(8.6, bold=True), fill=MUTED, anchor="lm")

        # 3 sibling groups (annoyance, disapproval, disgust)
        bx0 = lx + 104
        bmax = lw - 190
        row_y = ly + 62
        for p in pairs:
            sib_name = f"vs {p['sibling']}"
            zs_v = p["mono_zs_auc"]
            ft_v = p["mono_fit_auc"]
            ct_v = p["contrast_head_auc"]
            draw_text(draw, bx0 - 8, row_y + 15, sib_name, font(9.4, bold=True), fill=TEXT, anchor="rm")

            # Scale bars from 0.50 to 1.00 so gains pop crisply
            for bi, (val, col) in enumerate([(zs_v, AMBER), (ft_v, BLUE), (ct_v, GREEN)]):
                by = row_y + bi * 10.5
                norm = clamp01((val - 0.50) / 0.50) * p_top
                rrect(draw, bx0, by, bmax, 7.5, r=2.5, fill=BG)
                rrect(draw, bx0, by, max(4, bmax * norm), 7.5, r=2.5, fill=col)

            # Right summary jump label
            draw_text(
                draw, bx0 + bmax + 8, row_y + 15,
                f"{zs_v:.2f} -> {ct_v:.2f}",
                font(9.2, bold=True, mono=True), fill=GREEN, anchor="lm",
            )
            row_y += 38

        # ------------------------------------------------------------------
        # TOP-RIGHT CARD: Anger F1 Jump & Precision (x=464..878, y=64..242)
        # ------------------------------------------------------------------
        rx, ry, rw, rh = 464, 64, 414, 178
        rrect(draw, rx, ry, rw, rh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, rx + 14, ry + 11, 'LOCKED-TEST "anger" F1 & PRECISION', font(10.5, bold=True), fill=TEXT)
        draw_text(draw, rx + 14, ry + 27, "Splitting into atomic facets + sibling vetoes eliminates FPs", font(8.8), fill=MUTED)

        arch_rows = [
            ("Mono ZS (M1)", m1["test_metrics"]["pos_f1"], f"P={m1['test_metrics']['pos_precision']*100:.1f}%  8 FP", AMBER),
            ("Split+Veto ZS (M3)", m3["test_metrics"]["pos_f1"], f"P={m3['test_metrics']['pos_precision']*100:.0f}%  0/{total_sib_pairs} sib FP", GREEN),
            ("Mono Fit (M4)", m4["test_metrics"]["pos_f1"], f"P={m4['test_metrics']['pos_precision']*100:.0f}%  R=25%", BLUE),
            ("Clean+Contrast (M5a)", m5a["test_metrics"]["pos_f1"], f"P={m5a['test_metrics']['pos_precision']*100:.0f}%  R=33%  0 FP", CYAN),
        ]

        ax0 = rx + 144
        amax = 136
        ay = ry + 48
        for idx_a, (aname, f1v, meta, col) in enumerate(arch_rows):
            is_winner = idx_a in (1, 3)
            draw_text(draw, ax0 - 8, ay + 11, aname, font(9.0, bold=is_winner), fill=TEXT if is_winner else MUTED, anchor="rm")
            rrect(draw, ax0, ay + 3, amax, 16, r=4, fill=BG)
            fw = max(6, amax * (f1v / 0.70) * p_top)
            rrect(draw, ax0, ay + 3, fw, 16, r=4, fill=col)
            draw_text(draw, ax0 + fw - 5 if fw > 42 else ax0 + fw + 6, ay + 11, f"{f1v:.2f}", font(8.8, bold=True, mono=True), fill=BG if fw > 42 else col, anchor="rm" if fw > 42 else "lm")
            draw_text(draw, ax0 + amax + 8, ay + 11, meta, font(8.4, bold=is_winner, mono=True), fill=col if is_winner else MUTED, anchor="lm")
            ay += 31

        # ------------------------------------------------------------------
        # BOTTOM FULL-WIDTH CARD: Live Animated CEL Trace (x=22..878, y=252..452)
        # ------------------------------------------------------------------
        bx, by, bw, bh = 22, 252, W - 44, 200
        rrect(draw, bx, by, bw, bh, r=10, fill=CARD, outline=BORDER, width=1)

        if not is_anger_case:
            ex = ex_sib
            case_pill = "LIVE TRACE 1/2: SIBLING COMMENT VETOED -> 0"
            case_fg, case_bg = CYAN, CYAN_BG
            quote = '"Or...ya both wrong and wasted your energy being dumb asses instead of enjoying..."'
            true_lbl = "True: [annoyance, disapproval]  (NOT anger)"
            baseline_txt = "Mono ZS (M1): 1 (WRONG FP)"
            baseline_col = RED
            verdict_txt = "VETOED -> 0"
            verdict_sub = "True Negative!"
            verdict_fg, verdict_bg = GREEN, GREEN_BG
            s_clean = ex["scores"]["fit_ang_vs_clean"]   # 0.689
            s_ann = ex["scores"]["vs_ann"]               # 0.476
            s_dis = ex["scores"]["vs_disapp"]            # 0.659
            s_dsg = ex["scores"]["vs_disg"]              # 0.609
            clean_pass = False  # 0.689 < 0.744
            sib_pass = False    # vs_ann 0.476 < 0.630
        else:
            ex = ex_ang
            case_pill = "LIVE TRACE 2/2: REAL ANGER FIRES -> 1"
            case_fg, case_bg = GREEN, GREEN_BG
            quote = '"Are you daft ... ? [NAME] don\'t listen and don\'t care though. Fuckin..."'
            true_lbl = "True: [anger]  (IS anger)"
            baseline_txt = "Mono Fit (M4): 0 (MISSED FN)"
            baseline_col = AMBER
            verdict_txt = "ANGER -> 1"
            verdict_sub = "True Positive!"
            verdict_fg, verdict_bg = GREEN, GREEN_BG
            s_clean = ex["scores"]["fit_ang_vs_clean"]   # 0.931
            s_ann = ex["scores"]["vs_ann"]               # 0.523
            s_dis = ex["scores"]["vs_disapp"]            # 0.908
            s_dsg = ex["scores"]["vs_disg"]              # 0.758
            clean_pass = True   # 0.931 >= 0.930 (t_strong!)
            sib_pass = True     # Strong clean bypass + high disapp/disg

        draw_text(draw, bx + 14, by + 11, "LIVE PARAMETERIZED CEL TRACE (M5a Clean+Contrast / M3 Split+Veto)", font(10.5, bold=True), fill=TEXT)
        draw_pill(draw, bx + bw - 14, by + 9, case_pill, fg=case_fg, bg=case_bg, border=case_fg, size=9.2, mono=True, align_right=True)

        # Comment input banner
        rrect(draw, bx + 14, by + 35, bw - 28, 38, r=7, fill=CARD_ALT, outline=GRID, width=1)
        draw_text(draw, bx + 24, by + 46, quote, font(9.3, bold=True), fill=TEXT, anchor="lm")
        draw_text(draw, bx + 24, by + 63, true_lbl, font(8.6, mono=True), fill=MUTED, anchor="lm")
        draw_text(draw, bx + bw - 24, by + 63, baseline_txt, font(8.8, bold=True, mono=True), fill=baseline_col, anchor="rm")

        # 3-Stage Animated Decision Flow inside bottom card (y=83..186)
        fy = by + 84
        fh = 98

        # Box 1: Clean vs Anger Gate
        b1x, b1w = bx + 14, 240
        b1_col = (GREEN if clean_pass else RED) if step1 > 0.75 else BLUE
        rrect(draw, b1x, fy, b1w, fh, r=8, fill=CARD_ALT, outline=blend_rgb(BORDER, b1_col, step1), width=1.6)
        draw_text(draw, b1x + 12, fy + 14, "1. Anger vs Clean Head", font(9.5, bold=True), fill=TEXT, anchor="lm")
        draw_text(draw, b1x + 12, fy + 31, "t_clean=0.744 | t_strong=0.930", font(8.2, mono=True), fill=MUTED, anchor="lm")
        # Animated score gauge
        rrect(draw, b1x + 12, fy + 46, b1w - 24, 16, r=4, fill=BG)
        rrect(draw, b1x + 12, fy + 46, max(4, (b1w - 24) * s_clean * step1), 16, r=4, fill=b1_col)
        # Threshold ticks on gauge
        for tval in (0.744, 0.930):
            tx = b1x + 12 + (b1w - 24) * tval
            draw.line([S(tx), S(fy + 43), S(tx), S(fy + 65)], fill=TEXT, width=S(1.2))
        s1_status = ("STRONG PASS (>=0.93)" if clean_pass else "BELOW 0.744") if step1 > 0.7 else "scoring..."
        draw_text(draw, b1x + 12, fy + 79, f"score = {s_clean * step1:.3f}", font(9.2, bold=True, mono=True), fill=b1_col, anchor="lm")
        draw_text(draw, b1x + b1w - 12, fy + 79, s1_status, font(8.4, bold=True, mono=True), fill=b1_col, anchor="rm")

        draw_arrow(draw, b1x + b1w + 4, fy + fh / 2, b1x + b1w + 26, fy + fh / 2, color=b1_col if step1 > 0.7 else SUBTLE, width=2.0)

        # Box 2: Pairwise Sibling Contrast Gates
        b2x, b2w = b1x + b1w + 30, 344
        b2_col = (GREEN if sib_pass else RED) if step2 > 0.75 else PURPLE
        rrect(draw, b2x, fy, b2w, fh, r=8, fill=CARD_ALT, outline=blend_rgb(BORDER, b2_col, step2), width=1.6)
        draw_text(draw, b2x + 12, fy + 14, "2. Pairwise Sibling Vetoes (t_sib = 0.630)", font(9.5, bold=True), fill=TEXT, anchor="lm")

        sib_scores = [
            ("vs_annoyance", s_ann, s_ann >= 0.63),
            ("vs_disapproval", s_dis, s_dis >= 0.63),
            ("vs_disgust", s_dsg, s_dsg >= 0.63),
        ]
        for idx_s, (slbl, sval, spass) in enumerate(sib_scores):
            sy = fy + 33 + idx_s * 21
            draw_text(draw, b2x + 12, sy + 6, slbl, font(8.6, mono=True), fill=MUTED, anchor="lm")
            gx0, gw = b2x + 120, 146
            rrect(draw, gx0, sy, gw, 12, r=3, fill=BG)
            scol = (GREEN if spass else (AMBER if is_anger_case else RED)) if step2 > 0.5 else PURPLE
            rrect(draw, gx0, sy, max(4, gw * sval * step2), 12, r=3, fill=scol)
            # 0.63 threshold line
            tx = gx0 + gw * 0.63
            draw.line([S(tx), S(sy - 2), S(tx), S(sy + 14)], fill=TEXT, width=S(1.1))
            tag = "OK" if spass else ("BYPASS" if is_anger_case else "VETO!")
            draw_text(draw, gx0 + gw + 8, sy + 6, f"{sval * step2:.2f} {tag if step2 > 0.7 else ''}", font(8.4, bold=True, mono=True), fill=scol, anchor="lm")

        draw_arrow(draw, b2x + b2w + 4, fy + fh / 2, b2x + b2w + 26, fy + fh / 2, color=b2_col if step2 > 0.7 else SUBTLE, width=2.0)

        # Box 3: Final CEL Verdict
        b3x, b3w = b2x + b2w + 30, bx + bw - 14 - (b2x + b2w + 30)
        v_outline = blend_rgb(BORDER, verdict_fg, step3)
        v_fill = blend_rgb(CARD_ALT, verdict_bg, step3)
        rrect(draw, b3x, fy, b3w, fh, r=8, fill=v_fill, outline=v_outline, width=2.0 if step3 > 0.5 else 1.0)
        draw_text(draw, b3x + b3w / 2, fy + 16, "3. CEL DECISION", font(9.2, bold=True), fill=MUTED, anchor="mm")
        if step3 > 0.25:
            draw_text(draw, b3x + b3w / 2, fy + 48, verdict_txt, font(14.5, bold=True, mono=True), fill=verdict_fg, anchor="mm")
            draw_text(draw, b3x + b3w / 2, fy + 74, verdict_sub, font(9.5, bold=True), fill=TEXT, anchor="mm")
        else:
            draw_text(draw, b3x + b3w / 2, fy + 54, "evaluating...", font(10, mono=True), fill=SUBTLE, anchor="mm")

        draw_footer(draw, "Source: results/benchmark_split_anger_siblings.json  •  Real GoEmotions locked-test traces", t_all)
        frames.append(downsample_frame(img))
        durations.append(130 if (fi % half) >= half - 5 else 85)

    return save_gif(frames, OUT_DIR / "split_anger_siblings.gif", durations, colors=128)


def main() -> None:
    data = load_benchmarks()
    results = [
        generate_gif1_pipeline_speedup(data),
        generate_gif2_operating_points_and_efficiency(data),
        generate_gif3_split_anger_siblings(data),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
