#!/usr/bin/env python3
"""Shared 2x-supersampled Pillow drawing helpers for AoS vs SoA GIFs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

W, H = 900, 480
SCALE = 2
SW, SH = W * SCALE, H * SCALE

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_LIB_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"
FONT_MONO_BOLD = _LIB_MONO if Path(_LIB_MONO).exists() else FONT_MONO

BG = (13, 17, 23)
CARD = (22, 27, 34)
CARD_ALT = (28, 34, 44)
BORDER = (44, 53, 66)
GRID = (34, 41, 52)

TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
SUBTLE = (98, 108, 120)

BLUE = (88, 166, 255)
CYAN = (57, 197, 207)
GREEN = (63, 185, 80)
PURPLE = (163, 113, 247)
AMBER = (240, 136, 62)
RED = (248, 81, 73)
YELLOW = (227, 179, 65)

GREEN_BG = (22, 54, 34)
RED_BG = (64, 26, 28)
BLUE_BG = (23, 44, 72)
PURPLE_BG = (45, 31, 74)
AMBER_BG = (66, 40, 20)
CYAN_BG = (19, 51, 58)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False, mono: bool = False) -> Any:
    """Return cached FreeType font scaled by SCALE."""
    if mono and bold:
        path = FONT_MONO_BOLD
    elif mono:
        path = FONT_MONO
    else:
        path = FONT_BOLD if bold else FONT_REG
    key = (path, size * SCALE)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size * SCALE)
    return _FONT_CACHE[key]


def S(v: float) -> int:
    """Scale logical coordinate to supersampled pixel."""
    return int(round(v * SCALE))


def clamp01(t: float) -> float:
    """Clamp t to [0.0, 1.0]."""
    return max(0.0, min(1.0, t))


def ease_out_cubic(t: float) -> float:
    """Cubic ease-out."""
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation."""
    return a + (b - a) * t


def blend_rgb(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    """Blend two RGB colors by t in [0, 1]."""
    t = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def new_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Create a fresh 2x-supersampled RGB canvas."""
    img = Image.new("RGB", (SW, SH), BG)
    return img, ImageDraw.Draw(img)


def rrect(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    r: float = 8,
    fill: Any = None,
    outline: Any = None,
    width: float = 1,
) -> None:
    """Draw a rounded rectangle in logical coordinates."""
    draw.rounded_rectangle(
        [S(x), S(y), S(x + w), S(y + h)],
        radius=S(r),
        fill=fill,
        outline=outline,
        width=max(1, S(width)) if outline else 0,
    )


def text_size(
    draw: ImageDraw.ImageDraw, txt: str, fnt: Any
) -> tuple[float, float]:
    """Measure logical (width, height) of text."""
    box = draw.textbbox((0, 0), txt, font=fnt)
    return (box[2] - box[0]) / SCALE, (box[3] - box[1]) / SCALE


def draw_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    fnt: Any,
    fill: tuple[int, int, int] = TEXT,
    anchor: str = "lt",
) -> None:
    """Draw text at logical coordinates."""
    draw.text((S(x), S(y)), txt, font=fnt, fill=fill, anchor=anchor)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    size: int = 10,
    mono: bool = False,
    align_right: bool = False,
) -> float:
    """Draw a rounded pill badge and return its logical width."""
    fnt = font(size, bold=True, mono=mono)
    tw, th = text_size(draw, txt, fnt)
    pw, ph = tw + 16, th + 7
    rx = x - pw if align_right else x
    rrect(draw, rx, y, pw, ph, r=ph / 2, fill=bg, outline=fg, width=1)
    draw_text(draw, rx + pw / 2, y + ph / 2, txt, fnt, fill=fg, anchor="mm")
    return pw


def draw_header(
    draw: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    badge_txt: str,
    badge_fg: tuple[int, int, int] = CYAN,
    badge_bg: tuple[int, int, int] = CYAN_BG,
) -> None:
    """Draw standard 54px top header with title, subtitle, and badge."""
    draw.rectangle([0, 0, SW, S(3)], fill=BLUE)
    draw_text(draw, 22, 13, title, font(15.5, bold=True), fill=TEXT)
    draw_text(draw, 22, 34, subtitle, font(10), fill=MUTED)
    draw_pill(
        draw, W - 22, 16, badge_txt, badge_fg, badge_bg, 9.5, True, True
    )
    draw.line([S(22), S(54), S(W - 22), S(54)], fill=BORDER, width=S(1))


def draw_footer(
    draw: ImageDraw.ImageDraw, left_txt: str, progress: float
) -> None:
    """Draw standard bottom footer with progress bar."""
    y = H - 17
    draw_text(
        draw, 22, y, left_txt, font(9, mono=True), fill=SUBTLE, anchor="lm"
    )
    bx, bw, bh = W - 132, 110, 4
    rrect(draw, bx, y - bh / 2, bw, bh, r=2, fill=GRID)
    fill_w = max(4, bw * clamp01(progress))
    rrect(draw, bx, y - bh / 2, fill_w, bh, r=2, fill=BLUE)


def downsample_frame(img: Image.Image) -> Image.Image:
    """Downsample 2x canvas to 900x480 with Lanczos."""
    return img.resize((W, H), Image.Resampling.LANCZOS)


def _build_palette(frames: list[Image.Image], colors: int) -> Image.Image:
    """Build shared adaptive palette from 5 evenly spaced keyframes."""
    n = len(frames)
    idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    strip = Image.new("RGB", (W, H * len(idxs)))
    for i, idx in enumerate(idxs):
        strip.paste(frames[idx], (0, i * H))
    return strip.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )


def save_gif(
    frames: list[Image.Image], out_path: Path, durations_ms: list[int],
    colors: int = 64,
) -> dict[str, Any]:
    """Quantize frames with shared adaptive palette and save compact GIF."""
    pal = _build_palette(frames, colors)
    qframes = [
        f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames
    ]
    qframes[0].save(
        out_path, save_all=True, append_images=qframes[1:],
        duration=durations_ms, loop=0, optimize=True,
    )
    sz = out_path.stat().st_size
    return {
        "path": str(out_path), "frames": len(frames),
        "dimensions": f"{W}x{H}", "size_bytes": sz,
        "size_kb": round(sz / 1024, 1),
    }
