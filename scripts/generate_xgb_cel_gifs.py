#!/usr/bin/env python3
"""Generate 2 educational dark-mode animated GIFs for XGBoost-on-Schemas -> C99 CEL.

Reads verified tree dumps, margin-accumulation traces, operating points, and benchmark
results directly from:
  - results/xgb_multitree_examples.json
  - results/benchmark_xgboost_vs_cel.json

Renders 2x-supersampled 900x500 frames with crisp DejaVuSans typography, smooth easing,
and compact shared-palette GIF quantization (<300 KB each, loop=0).

Outputs:
  1. assets/gifs/xgb_trees_to_cel_flow.gif
  2. assets/gifs/xgb_cel_structure_and_opt.gif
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

W, H = 900, 500
SCALE = 2  # 2x supersampling for crisp anti-aliased curves, cards, and fonts
SW, SH = W * SCALE, H * SCALE

# Fonts (matching scripts/generate_readme_gifs.py)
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


def font(size: float, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_MONO_BOLD if (mono and bold) else (FONT_MONO if mono else (FONT_BOLD if bold else FONT_REGULAR))
    px = int(round(size * SCALE))
    key = (path, px)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, px)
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
    size: float = 10,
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
    accent: tuple[int, int, int] = BLUE,
) -> None:
    draw.rectangle([0, 0, SW, S(3)], fill=accent)
    draw_text(draw, 22, 13, title, font(15.5, bold=True), fill=TEXT, anchor="lt")
    draw_text(draw, 22, 34, subtitle, font(10.0), fill=MUTED, anchor="lt")
    draw_pill(draw, W - 22, 16, badge_text, fg=badge_fg, bg=badge_bg, border=badge_fg, size=9.8, mono=True, align_right=True)
    draw.line([S(22), S(54), S(W - 22), S(54)], fill=BORDER, width=S(1))


def draw_footer(draw: ImageDraw.ImageDraw, left_txt: str, progress: float) -> None:
    y = H - 15
    draw_text(draw, 22, y, left_txt, font(9.0, mono=True), fill=SUBTLE, anchor="lm")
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
    width: float = 1.6,
    head: float = 5.0,
) -> None:
    draw.line([S(x1), S(y1), S(x2), S(y2)], fill=color, width=max(1, S(width)))
    ang = math.atan2(y2 - y1, x2 - x1)
    p1 = (S(x2 - head * math.cos(ang - 0.45)), S(y2 - head * math.sin(ang - 0.45)))
    p2 = (S(x2 - head * math.cos(ang + 0.45)), S(y2 - head * math.sin(ang + 0.45)))
    draw.polygon([(S(x2), S(y2)), p1, p2], fill=color)


def downsample_frame(img: Image.Image) -> Image.Image:
    return img.resize((W, H), Image.Resampling.LANCZOS)


def save_gif(frames: list[Image.Image], out_path: Path, durations_ms: list[int], colors: int = 96) -> dict[str, Any]:
    """Quantize frames using a shared adaptive palette for crisp UI colors & compact delta-encoded GIF size."""
    n = len(frames)
    sample_idxs = sorted({0, n // 6, n // 3, n // 2, (2 * n) // 3, (5 * n) // 6, n - 1})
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


def short_feat(name: str) -> str:
    """Short, readable alias for schema feature names inside compact tree nodes."""
    mapping = {
        "s_disappointment": "s_disapp",
        "s_disapproval": "s_disappv",
        "s_annoyance": "s_annoy",
        "s_anger": "s_anger",
        "s_sadness": "s_sadness",
        "s_disgust": "s_disgust",
        "zs_s_disappointment": "zs_disapp",
        "zs_s_disapproval": "zs_disappv",
        "zs_s_disgust": "zs_disgust",
        "zs_s_sadness": "zs_sadness",
        "zs_s_admiration": "zs_admir",
        "zs_s_gratitude": "zs_grat",
        "zs_s_joy": "zs_joy",
    }
    return mapping.get(name, name)


# ---------------------------------------------------------------------------
# Load Verified Data
# ---------------------------------------------------------------------------
def load_data() -> dict[str, Any]:
    return {
        "examples": json.loads((RESULTS_DIR / "xgb_multitree_examples.json").read_text()),
        "xgb_vs_cel": json.loads((RESULTS_DIR / "benchmark_xgboost_vs_cel.json").read_text()),
    }


# ===========================================================================
# GIF 1: xgb_trees_to_cel_flow.gif
# ===========================================================================
def generate_gif1_trees_to_cel_flow(data: dict[str, Any]) -> dict[str, Any]:
    go = data["examples"]["goemotions_2000"]
    selected_trees = go["selected_trees"]
    ops = go["operating_points"]

    t_hr = ops["high_recall"]["t_score"]         # 0.105404
    t_f1 = ops["max_f1"]["t_score"]              # 0.600754
    t_hp = ops["high_precision"]["t_score"]      # 1.717190

    op_specs = [
        ("High-Recall", t_hr, PURPLE, PURPLE_BG),
        ("Max-F1", t_f1, BLUE, BLUE_BG),
        ("High-Prec", t_hp, AMBER, AMBER_BG),
    ]

    tp_trace = go["comment_traces"]["true_positive"]
    vn_trace = go["comment_traces"]["vetoed_true_negative"]
    bl_trace = go["comment_traces"]["borderline_op_flip_true_negative"]

    # Two real cases contrasted sequentially:
    # Case 0: True Positive (idx=100) -> accumulates +1.950 -> TRUE across all 3 ops
    # Case 1: Vetoed True Negative (idx=6) -> zs_joy=0.758 vetoes margin to -0.277 -> FALSE across all 3 ops
    cases = [
        {
            "tag": "CASE 1/2: TRUE POSITIVE",
            "short_label": "TRUE POSITIVE (y=1)",
            "accent": GREEN,
            "accent_bg": GREEN_BG,
            "trace": tp_trace,
            "quote": "\"This is some of the worst passing I've ever seen.\"",
            "subtitle": "Locked test idx=100  •  20/20 trees add positive evidence",
        },
        {
            "tag": "CASE 2/2: VETOED NEGATIVE",
            "short_label": "VETOED NEGATIVE (y=0)",
            "accent": CYAN,
            "accent_bg": CYAN_BG,
            "trace": vn_trace,
            "quote": "\"Just a minute... I'm late for GOLF!!\"",
            "subtitle": "Locked test idx=6  •  zs_joy=0.76 vetoes margin below op.t_score",
        },
    ]

    # Featured trees shown in the live binary-tree diagram (each exists in selected_trees)
    featured_trees = [0, 1, 2, 3, 19]

    # Timeline per case (30 frames per case -> 60 frames total, crisp & compact):
    #   Frames 0..3   (4f): Tree 0 active (cum up to T0)
    #   Frames 4..7   (4f): Tree 1 active (cum up to T1)
    #   Frames 8..11  (4f): Tree 2 active (cum up to T2)
    #   Frames 12..15 (4f): Tree 3 active (cum up to T3, zs_joy split!)
    #   Frames 16..20 (5f): Fast-forward T4..T19 -> Tree 19 active (cum reaches final)
    #   Frames 21..29 (9f): Operating-point sweep: High-Recall -> Max-F1 -> High-Prec
    frames_per_case = 30
    total_frames = frames_per_case * len(cases)

    # 6 key schema features displayed in the top feature strip
    chip_features = [
        ("s_disappointment", "s_disapp", BLUE),
        ("s_annoyance", "s_annoy", BLUE),
        ("s_disapproval", "s_disappv", BLUE),
        ("zs_s_disgust", "zs_disgust", PURPLE),
        ("zs_s_joy", "zs_joy", GREEN),
        ("zs_s_admiration", "zs_admir", GREEN),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in range(total_frames):
        t_all = fi / (total_frames - 1)
        case_idx = fi // frames_per_case
        local_f = fi % frames_per_case
        case = cases[case_idx]
        tr = case["trace"]
        per_tree = tr["per_tree_trace"]
        fscores = tr["feature_scores"]

        # Determine active tree stage and how many of the 20 trees are revealed
        if local_f < 4:
            stage_idx = 0
            active_tree_idx = 0
            revealed_count = 1
            op_sweep_idx = 1  # default Max-F1 while trees accumulate
            op_slider_val = t_f1
        elif local_f < 8:
            stage_idx = 1
            active_tree_idx = 1
            revealed_count = 2
            op_sweep_idx = 1
            op_slider_val = t_f1
        elif local_f < 12:
            stage_idx = 2
            active_tree_idx = 2
            revealed_count = 3
            op_sweep_idx = 1
            op_slider_val = t_f1
        elif local_f < 16:
            stage_idx = 3
            active_tree_idx = 3
            revealed_count = 4
            op_sweep_idx = 1
            op_slider_val = t_f1
        elif local_f < 21:
            stage_idx = 4
            active_tree_idx = 19
            frac = (local_f - 16) / 4.0
            revealed_count = min(20, 5 + int(round(frac * 15)))
            op_sweep_idx = 1
            op_slider_val = t_f1
        else:
            stage_idx = 4
            active_tree_idx = 19
            revealed_count = 20
            # Sweep smoothly across 3 operating points over 9 frames (21..29)
            sf = local_f - 21  # 0..8
            if sf <= 2:
                op_sweep_idx = 0
                op_slider_val = t_hr
            elif sf == 3:
                op_sweep_idx = 1
                op_slider_val = lerp(t_hr, t_f1, 0.55)
            elif sf <= 5:
                op_sweep_idx = 1
                op_slider_val = t_f1
            elif sf == 6:
                op_sweep_idx = 2
                op_slider_val = lerp(t_f1, t_hp, 0.55)
            else:
                op_sweep_idx = 2
                op_slider_val = t_hp

        cur_running_sum = per_tree[revealed_count - 1]["running_sum"]
        tree_obj = selected_trees[f"tree_{active_tree_idx}"]
        tree_json = tree_obj["json_dump"]
        tree_trace = per_tree[active_tree_idx]

        # Which features does the active tree touch?
        active_feats = {step["feature"] for step in tree_trace["path"]}

        img, draw = new_canvas()
        draw_header(
            draw,
            "Multi-Tree XGBoost -> Parameterized CEL: Live Decision Flow",
            "GoEmotions 2,000 Hybrid (20 Trees, depth=2)  •  Schema Probabilities -> Additive Margin -> op.t_score",
            case["tag"],
            badge_fg=case["accent"],
            badge_bg=case["accent_bg"],
            accent=case["accent"],
        )

        # ------------------------------------------------------------------
        # TOP STRIP: Real Comment + Schema Probability Chips (y=62..122)
        # ------------------------------------------------------------------
        rrect(draw, 22, 62, 370, 60, r=8, fill=CARD, outline=case["accent"], width=1.2)
        draw_pill(draw, 32, 69, case["short_label"], fg=case["accent"], bg=case["accent_bg"], size=8.3, pad_x=6, pad_y=2)
        draw_text(draw, 382, 76, f"idx={tr['test_idx']}", font(8.4, mono=True), fill=MUTED, anchor="rm")
        draw_text(draw, 32, 92, case["quote"], font(9.5, bold=True), fill=TEXT, anchor="lt")
        draw_text(draw, 32, 108, case["subtitle"], font(8.2), fill=MUTED, anchor="lt")

        rrect(draw, 400, 62, 478, 60, r=8, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, 410, 68, "SCHEMA PROBABILITIES (Stage 2 OpenBLAS -> 17 dims, 6 shown)", font(8.0, bold=True), fill=MUTED, anchor="lt")
        chip_w = 148
        chip_h = 18
        for ci, (fkey, flbl, fcol) in enumerate(chip_features):
            col_i = ci % 3
            row_i = ci // 3
            cx = 410 + col_i * (chip_w + 7)
            cy = 81 + row_i * (chip_h + 4)
            val = fscores[fkey]
            is_used = fkey in active_feats
            c_outline = YELLOW if is_used else GRID
            c_fill = blend_rgb(CARD_ALT, AMBER_BG, 0.45) if is_used else CARD_ALT
            rrect(draw, cx, cy, chip_w, chip_h, r=4, fill=c_fill, outline=c_outline, width=1.2 if is_used else 0.8)
            bar_x = cx + 64
            bar_w = 48
            rrect(draw, bar_x, cy + 5, bar_w, 8, r=2, fill=BG)
            rrect(draw, bar_x, cy + 5, max(2, bar_w * clamp01(val)), 8, r=2, fill=YELLOW if is_used else fcol)
            draw_text(draw, cx + 5, cy + 9, flbl, font(8.0, bold=is_used, mono=True), fill=TEXT if is_used else MUTED, anchor="lm")
            draw_text(draw, cx + chip_w - 5, cy + 9, f"{val:.2f}", font(8.0, bold=True, mono=True), fill=YELLOW if is_used else TEXT, anchor="rm")

        # ------------------------------------------------------------------
        # MIDDLE-LEFT: Live Decision Tree Walkthrough (x=22..486, y=130..354)
        # ------------------------------------------------------------------
        tx0, ty0, tw0, th0 = 22, 130, 464, 224
        rrect(draw, tx0, ty0, tw0, th0, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, tx0 + 12, ty0 + 11, f"LEARNED TREE T{active_tree_idx:02d} -> ACTIVE BRANCH", font(10.0, bold=True), fill=TEXT)

        tab_labels = ["T0", "T1", "T2", "T3", "T19"]
        for ti, tlbl in enumerate(tab_labels):
            px = tx0 + tw0 - 12 - (len(tab_labels) - ti) * 34 + 4
            is_cur = (ti == stage_idx)
            rrect(
                draw, px, ty0 + 8, 30, 17, r=4,
                fill=BLUE_BG if is_cur else CARD_ALT,
                outline=BLUE if is_cur else GRID,
                width=1.2 if is_cur else 0.8,
            )
            draw_text(draw, px + 15, ty0 + 16.5, tlbl, font(8.2, bold=is_cur, mono=True), fill=BLUE if is_cur else MUTED, anchor="mm")

        root = tree_json
        left_c = root["children"][0]
        right_c = root["children"][1]
        leaves = [
            left_c["children"][0],
            left_c["children"][1],
            right_c["children"][0],
            right_c["children"][1],
        ]

        p0_yes = tree_trace["path"][0]["took_yes"]
        p1_yes = tree_trace["path"][1]["took_yes"]
        active_leaf_slot = (0 if p1_yes else 1) if p0_yes else (2 if p1_yes else 3)
        leaf_val = tree_trace["leaf_value"]
        path_col = GREEN if leaf_val >= 0 else RED
        path_bg = GREEN_BG if leaf_val >= 0 else RED_BG

        root_cx, root_y = tx0 + tw0 / 2, ty0 + 36
        root_w, root_h = 186, 30
        d1_y, d1_w, d1_h = ty0 + 96, 178, 30
        d1_lx, d1_rx = tx0 + 122, tx0 + tw0 - 122
        lf_y, lf_w, lf_h = ty0 + 156, 94, 30
        lf_xs = [tx0 + 64, tx0 + 174, tx0 + 290, tx0 + 400]

        # Draw edges root -> depth-1 (labels positioned cleanly outside diagonal line)
        for side_i, (cx_child, took_edge) in enumerate([(d1_lx, p0_yes), (d1_rx, not p0_yes)]):
            ecol = path_col if took_edge else BORDER
            ew = 2.4 if took_edge else 1.2
            draw.line([S(root_cx), S(root_y + root_h), S(cx_child), S(d1_y)], fill=ecol, width=S(ew))
            mx = lerp(root_cx, cx_child, 0.42) + (-38 if side_i == 0 else 38)
            my = lerp(root_y + root_h, d1_y, 0.42)
            elbl = "yes (<)" if side_i == 0 else "no (>=)"
            draw_text(draw, mx, my, elbl, font(8.0, bold=took_edge, mono=True), fill=ecol if took_edge else SUBTLE, anchor="mm")

        # Draw edges depth-1 -> leaves
        edge_pairs = [
            (d1_lx, lf_xs[0], p0_yes and p1_yes, "<"),
            (d1_lx, lf_xs[1], p0_yes and (not p1_yes), ">="),
            (d1_rx, lf_xs[2], (not p0_yes) and p1_yes, "<"),
            (d1_rx, lf_xs[3], (not p0_yes) and (not p1_yes), ">="),
        ]
        for idx_e, (px_top, px_bot, took_e, sym) in enumerate(edge_pairs):
            ecol = path_col if took_e else BORDER
            ew = 2.4 if took_e else 1.1
            draw.line([S(px_top), S(d1_y + d1_h), S(px_bot), S(lf_y)], fill=ecol, width=S(ew))
            mx = lerp(px_top, px_bot, 0.48) + (-15 if idx_e % 2 == 0 else 15)
            my = lerp(d1_y + d1_h, lf_y, 0.48)
            draw_text(draw, mx, my, sym, font(8.0, bold=took_e, mono=True), fill=ecol if took_e else SUBTLE, anchor="mm")

        # Root node box
        r_feat = root["split"]
        r_cond = root["split_condition"]
        r_val = fscores[r_feat]
        rrect(draw, root_cx - root_w / 2, root_y, root_w, root_h, r=6, fill=BLUE_BG, outline=BLUE, width=1.5)
        draw_text(draw, root_cx, root_y + 10, f"{short_feat(r_feat)} < {r_cond:.3f}", font(8.8, bold=True, mono=True), fill=TEXT, anchor="mm")
        draw_text(draw, root_cx, root_y + 22, f"val = {r_val:.3f}  ({'<' if p0_yes else '>='})", font(8.0, mono=True), fill=YELLOW, anchor="mm")

        # Depth-1 split boxes
        for side_i, (node_d1, cx_d1, is_active_d1) in enumerate([(left_c, d1_lx, p0_yes), (right_c, d1_rx, not p0_yes)]):
            d1_feat = node_d1["split"]
            d1_cond = node_d1["split_condition"]
            d1_val = fscores[d1_feat]
            rrect(
                draw, cx_d1 - d1_w / 2, d1_y, d1_w, d1_h, r=6,
                fill=blend_rgb(CARD_ALT, path_bg, 0.65) if is_active_d1 else CARD_ALT,
                outline=path_col if is_active_d1 else BORDER,
                width=1.5 if is_active_d1 else 1.0,
            )
            draw_text(draw, cx_d1, d1_y + 10, f"{short_feat(d1_feat)} < {d1_cond:.3f}", font(8.4, bold=is_active_d1, mono=True), fill=TEXT if is_active_d1 else MUTED, anchor="mm")
            if is_active_d1:
                draw_text(draw, cx_d1, d1_y + 22, f"val = {d1_val:.3f}  ({'<' if p1_yes else '>='})", font(7.9, mono=True), fill=YELLOW, anchor="mm")
            else:
                draw_text(draw, cx_d1, d1_y + 22, "(untaken branch)", font(7.6, mono=True), fill=SUBTLE, anchor="mm")

        # 4 Leaf pills
        for li, (lf_node, lcx) in enumerate(zip(leaves, lf_xs)):
            lv = lf_node["leaf"]
            is_hit = (li == active_leaf_slot)
            l_col = GREEN if lv >= 0 else RED
            l_bg = GREEN_BG if lv >= 0 else RED_BG
            rrect(
                draw, lcx - lf_w / 2, lf_y, lf_w, lf_h, r=6,
                fill=l_bg if is_hit else CARD_ALT,
                outline=l_col if is_hit else GRID,
                width=2.0 if is_hit else 0.9,
            )
            draw_text(draw, lcx, lf_y + 10, f"{lv:+.4f}", font(9.0, bold=True, mono=True), fill=l_col if is_hit else MUTED, anchor="mm")
            draw_text(draw, lcx, lf_y + 22, "ACTIVE LEAF" if is_hit else "leaf", font(7.4, bold=is_hit, mono=True), fill=TEXT if is_hit else SUBTLE, anchor="mm")

        # Compact transpiled CEL ternary line at bottom of tree card
        rrect(draw, tx0 + 10, ty0 + th0 - 28, tw0 - 20, 20, r=4, fill=CARD_ALT, outline=GRID, width=1)
        cel_preview = (
            f"CEL T{active_tree_idx:02d}: ({short_feat(r_feat)}<{r_cond:.2f} ? "
            f"({short_feat(left_c['split'])}<{left_c['split_condition']:.2f} ? {leaves[0]['leaf']:+.2f} : {leaves[1]['leaf']:+.2f}) : "
            f"({short_feat(right_c['split'])}<{right_c['split_condition']:.2f} ? {leaves[2]['leaf']:+.2f} : {leaves[3]['leaf']:+.2f}))"
        )
        draw_text(draw, tx0 + tw0 / 2, ty0 + th0 - 18, cel_preview, font(7.5, mono=True), fill=CYAN, anchor="mm")

        # ------------------------------------------------------------------
        # MIDDLE-RIGHT: 20-Tree Additive Margin Accumulator (x=496..878, y=130..354)
        # ------------------------------------------------------------------
        ax0, ay0, aw0, ah0 = 496, 130, 382, 224
        rrect(draw, ax0, ay0, aw0, ah0, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, ax0 + 12, ay0 + 11, "ADDITIVE MARGIN SUM", font(10.0, bold=True), fill=TEXT)
        sum_col = GREEN if cur_running_sum >= 0 else RED
        sum_bg = GREEN_BG if cur_running_sum >= 0 else RED_BG
        draw_pill(
            draw, ax0 + aw0 - 12, ay0 + 8,
            f"sum(T0..T{revealed_count-1}) = {cur_running_sum:+.3f}",
            fg=sum_col, bg=sum_bg, border=sum_col, size=8.6, mono=True, align_right=True, pad_x=7, pad_y=2.5,
        )

        px0, py0 = ax0 + 38, ay0 + 38
        pw0, ph0 = aw0 - 52, 134
        y_min_c, y_max_c = -0.55, 2.15

        def map_y_cum(val: float) -> float:
            return py0 + ph0 - ((val - y_min_c) / (y_max_c - y_min_c)) * ph0

        y_zero = map_y_cum(0.0)

        for yv in [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
            gy = map_y_cum(yv)
            draw.line([S(px0), S(gy), S(px0 + pw0), S(gy)], fill=BORDER if yv == 0.0 else GRID, width=S(1.2 if yv == 0.0 else 0.8))
            draw_text(draw, px0 - 5, gy, f"{yv:+.1f}", font(7.8, mono=True), fill=MUTED if yv == 0.0 else SUBTLE, anchor="rm")

        gy_f1 = map_y_cum(t_f1)
        x_cur = px0
        while x_cur < px0 + pw0:
            draw.line([S(x_cur), S(gy_f1), S(min(px0 + pw0, x_cur + 5)), S(gy_f1)], fill=BLUE, width=S(1.1))
            x_cur += 10
        draw_text(draw, px0 + pw0 - 2, gy_f1 - 7, f"Max-F1 op.t={t_f1:.2f}", font(7.4, bold=True, mono=True), fill=BLUE, anchor="rm")

        slot_w = pw0 / 20.0
        bar_w = slot_w * 0.62
        cum_pts: list[tuple[float, float]] = []

        for ti in range(20):
            bcx = px0 + (ti + 0.5) * slot_w
            lv = per_tree[ti]["leaf_value"]
            rs = per_tree[ti]["running_sum"]
            is_rev = ti < revealed_count
            is_hl = (ti == active_tree_idx)

            if is_rev:
                bar_top = map_y_cum(lv * 2.2)
                b_col = GREEN if lv >= 0 else RED
                if is_hl:
                    b_col = YELLOW
                y1_b, y2_b = min(y_zero, bar_top), max(y_zero, bar_top)
                rrect(draw, bcx - bar_w / 2, y1_b, bar_w, max(2.5, y2_b - y1_b), r=2, fill=b_col)
                cum_pts.append((bcx, map_y_cum(rs)))
            else:
                rrect(draw, bcx - bar_w / 2, y_zero - 1.5, bar_w, 3, r=1, fill=GRID)

            if ti in (0, 5, 10, 15, 19):
                draw_text(draw, bcx, py0 + ph0 + 9, f"T{ti}", font(7.6, mono=True), fill=TEXT if is_hl else SUBTLE, anchor="mm")

        if len(cum_pts) >= 2:
            draw.line([(S(x), S(y)) for x, y in cum_pts], fill=CYAN if case_idx == 0 else AMBER, width=S(2.2), joint="curve")
        if cum_pts:
            lx_p, ly_p = cum_pts[-1]
            dot_c = GREEN if cur_running_sum >= 0 else RED
            draw.ellipse([S(lx_p - 4), S(ly_p - 4), S(lx_p + 4), S(ly_p + 4)], fill=dot_c, outline=TEXT, width=S(1.2))

        if case_idx == 1 and revealed_count >= 6:
            draw_pill(
                draw, px0 + pw0 - 4, py0 + 6,
                "T5 & T13: zs_joy=0.76 VETO (-0.25)",
                fg=AMBER, bg=AMBER_BG, border=AMBER, size=7.8, mono=True, align_right=True, pad_x=6, pad_y=2,
            )

        draw_text(draw, ax0 + 14, ay0 + ah0 - 15, "Bars: tree leaf (2.2x)   Line: cumulative margin sum(T0..Tk)", font(7.9, mono=True), fill=MUTED, anchor="lm")

        # ------------------------------------------------------------------
        # BOTTOM BAR: Sliding op.t_score Operating-Point Decision (y=362..474)
        # ------------------------------------------------------------------
        bx0, by0, bw0, bh0 = 22, 362, W - 44, 112
        rrect(draw, bx0, by0, bw0, bh0, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, bx0 + 14, by0 + 11, "RUNTIME OPERATING-POINT GATE:   sum(tree_0..tree_19) >= op.t_score", font(9.8, bold=True), fill=TEXT)
        draw_text(draw, bx0 + 14, by0 + 27, "Swap a single float op.t_score at runtime (0 retraining, 0 C recompilation)", font(8.6), fill=MUTED)

        op_pill_x = bx0 + bw0 - 14
        for oi in reversed(range(3)):
            oname, oval, ocol, obg = op_specs[oi]
            is_cur_op = (oi == op_sweep_idx)
            w_p = draw_pill(
                draw, op_pill_x, by0 + 10,
                f"{oname} ({oval:.2f})",
                fg=ocol if is_cur_op else MUTED,
                bg=obg if is_cur_op else CARD_ALT,
                border=ocol if is_cur_op else GRID,
                size=8.3, mono=True, align_right=True, pad_x=7, pad_y=2.5,
            )
            op_pill_x -= (w_p + 6)

        trk_x = bx0 + 22
        trk_w = 620
        trk_y = by0 + 68
        trk_h = 16
        m_min, m_max = -0.50, 2.20

        def map_m(val: float) -> float:
            return trk_x + clamp01((val - m_min) / (m_max - m_min)) * trk_w

        rrect(draw, trk_x, trk_y, trk_w, trk_h, r=6, fill=CARD_ALT, outline=GRID, width=1)
        x_op = map_m(op_slider_val)
        rrect(draw, trk_x, trk_y, max(4, x_op - trk_x), trk_h, r=5, fill=(40, 22, 26))
        rrect(draw, x_op, trk_y, max(4, trk_x + trk_w - x_op), trk_h, r=5, fill=(19, 44, 30))

        x_zero = map_m(0.0)
        draw.line([S(x_zero), S(trk_y - 3), S(x_zero), S(trk_y + trk_h + 3)], fill=SUBTLE, width=S(1))

        x_cur_m = map_m(cur_running_sum)
        m_bar_col = GREEN if cur_running_sum >= op_slider_val else (BLUE if revealed_count < 20 else RED)
        x1_f, x2_f = min(x_zero, x_cur_m), max(x_zero, x_cur_m)
        rrect(draw, x1_f, trk_y + 3, max(4, x2_f - x1_f), trk_h - 6, r=3, fill=m_bar_col)
        draw.ellipse([S(x_cur_m - 5.5), S(trk_y + trk_h / 2 - 5.5), S(x_cur_m + 5.5), S(trk_y + trk_h / 2 + 5.5)], fill=m_bar_col, outline=TEXT, width=S(1.4))
        draw_text(draw, x_cur_m, trk_y - 10, f"margin = {cur_running_sum:+.3f}", font(8.6, bold=True, mono=True), fill=m_bar_col, anchor="mm")

        # Reference triangle for borderline TN (idx=150, +0.580)
        x_bl = map_m(bl_trace["final_xgb_margin"])
        draw.polygon(
            [(S(x_bl), S(trk_y + trk_h + 2)), (S(x_bl - 3.5), S(trk_y + trk_h + 7)), (S(x_bl + 3.5), S(trk_y + trk_h + 7))],
            fill=SUBTLE,
        )

        for oname, oval, ocol, _ in op_specs:
            ox = map_m(oval)
            draw.line([S(ox), S(trk_y), S(ox), S(trk_y + trk_h + 4)], fill=ocol, width=S(1.2))
            draw_text(draw, ox, trk_y + trk_h + 14, f"{oname} {oval:.2f}", font(7.8, bold=True, mono=True), fill=ocol, anchor="mm")

        active_op_col = op_specs[op_sweep_idx][2]
        draw.line([S(x_op), S(trk_y - 5), S(x_op), S(trk_y + trk_h + 5)], fill=active_op_col, width=S(2.8))
        draw.polygon(
            [(S(x_op), S(trk_y - 3)), (S(x_op - 5), S(trk_y - 10)), (S(x_op + 5), S(trk_y - 10))],
            fill=active_op_col,
        )

        draw_text(draw, trk_x, trk_y + trk_h + 14, "-0.50", font(7.6, mono=True), fill=SUBTLE, anchor="lm")
        draw_text(draw, trk_x + trk_w, trk_y + trk_h + 14, "+2.20", font(7.6, mono=True), fill=SUBTLE, anchor="rm")

        # Right-side Live Decision Box: distinguish accumulating state vs final 20-tree decision
        dec_is_true = cur_running_sum >= op_slider_val
        cmp_sym = ">=" if dec_is_true else "<"
        if revealed_count < 20:
            dec_col = BLUE
            dec_bg = BLUE_BG
            dec_txt = f"SUMMING ({revealed_count}/20 TREES)"
        else:
            dec_col = GREEN if dec_is_true else RED
            dec_bg = GREEN_BG if dec_is_true else RED_BG
            dec_txt = "DECISION: TRUE (1)" if dec_is_true else "DECISION: FALSE (0)"
        rrect(draw, bx0 + 654, by0 + 44, 188, 56, r=8, fill=dec_bg, outline=dec_col, width=1.8)
        draw_text(draw, bx0 + 748, by0 + 62, dec_txt, font(9.6, bold=True, mono=True), fill=dec_col, anchor="mm")
        draw_text(
            draw, bx0 + 748, by0 + 82,
            f"{cur_running_sum:+.2f} {cmp_sym} {op_slider_val:.2f} ({op_specs[op_sweep_idx][0]})",
            font(8.0, mono=True), fill=TEXT, anchor="mm",
        )

        draw_footer(draw, "Source: results/xgb_multitree_examples.json  •  0-diff vs xgboost C++ & cel-python", t_all)
        frames.append(downsample_frame(img))
        if local_f in (3, 7, 11, 15, 20, 23, 26, 29):
            durations.append(260)
        else:
            durations.append(105)

    return save_gif(frames, OUT_DIR / "xgb_trees_to_cel_flow.gif", durations, colors=128)


# ===========================================================================
# GIF 2: xgb_cel_structure_and_opt.gif
# ===========================================================================
def generate_gif2_structure_and_opt(data: dict[str, Any]) -> dict[str, Any]:
    ex_go = data["examples"]["goemotions_2000"]
    bench = data["xgb_vs_cel"]
    lat = bench["latency_10k_docs_ms"]

    def find_f1(ds: str, name: str) -> float:
        m = next(x for x in bench[ds]["models"] if x["name"] == name)
        return m["operating_points"]["max_f1"]["test"]["pos_f1"]

    # Verified locked-test Max-F1 numbers from results/benchmark_xgboost_vs_cel.json
    f1_direct_go = find_f1("goemotions_2000", "XGB_Direct_100T_d4_RawEmb_768d")     # 0.6947
    f1_direct_jg = find_f1("jigsaw_2000", "XGB_Direct_100T_d4_RawEmb_768d")         # 0.8627
    f1_hand_go = find_f1("goemotions_2000", "HandAuthored_CEL_2DOF_on_Fit")         # 0.7156
    f1_hand_jg = find_f1("jigsaw_2000", "HandAuthored_CEL_2DOF_on_Fit")             # 0.8571
    f1_xgbcel_go = find_f1("goemotions_2000", "XGB_20T_d2_TrainOOF_Hybrid->CEL")    # 0.7925
    f1_xgbcel_jg = find_f1("jigsaw_2000", "XGB_20T_d2_TrainOOF_Hybrid->CEL")        # 0.8696

    # Verified 10,000-doc latencies (ms)
    ms_direct_10k = lat["xgb_raw_768d_100tree_native_cpp_ms"]       # 1.0853 ms (108.5 ns/doc)
    ms_native20_10k = lat["xgb_20tree_d2_native_cpp_ms"]            # 0.1647 ms (16.5 ns/doc)
    ms_c99_20_10k = lat["xgb_20tree_d2_transpiled_c99_cel_ms"]      # 0.1573 ms (15.7 ns/doc -> 63.6M docs/s)
    ms_hand_10k = lat["hand_authored_c99_cel_ms"]                   # 0.0492 ms (4.9 ns/doc)

    ns_c99_20 = (ms_c99_20_10k * 1e6) / 10000.0                     # 15.73 ns/doc
    mdps_c99_20 = 10000.0 / (ms_c99_20_10k / 1000.0) / 1e6          # 63.57M docs/s
    speedup_vs_direct = ms_direct_10k / ms_c99_20_10k               # 6.9x

    # Real T0 split gain from GoEmotions
    t0_stats = ex_go["selected_trees"]["tree_0"]["json_dump_with_stats"]
    t0_gain = t0_stats["gain"]                                       # 562.27
    t0_cond = t0_stats["split_condition"]                            # 0.36476
    cel_chars_go = ex_go["full_20tree_cel_chars"]                    # 3228

    steps = [
        {
            "num": "1",
            "title": "Gradient / Hessian Split Gain (Train Only)",
            "color": BLUE,
            "bg": BLUE_BG,
            "line1": "Gain = 0.5 * [G_L^2/(H_L+L) + G_R^2/(H_R+L) - G^2/(H+L)]",
            "line2": f"4-fold OOF schemas -> Best T0: s_disapp < {t0_cond:.3f} (Gain {t0_gain:.1f})",
        },
        {
            "num": "2",
            "title": "JSON Tree Node Dump (20 Trees x depth=2)",
            "color": PURPLE,
            "bg": PURPLE_BG,
            "line1": '{"split":"s_disapp", "cond":0.3648, "yes":1, "no":2}',
            "line2": "Depth-2 leaves: w* = -G / (H + lambda)  ->  -0.193 .. +0.158",
        },
        {
            "num": "3",
            "title": "Recursive CEL Ternary + Additive op.t_score",
            "color": CYAN,
            "bg": CYAN_BG,
            "line1": "((s_disapp < 0.365) ? ((s_disappv < 0.540) ? -0.193 : 0.075) : ...)",
            "line2": f"((T0) + (T1) + ... + (T19)) >= op.t_score   ({cel_chars_go:,} chars)",
        },
        {
            "num": "4",
            "title": "Lark CEL AST -> Immutable Tuple IR",
            "color": AMBER,
            "bg": AMBER_BG,
            "line1": "('ge', ('add', ('ite', ('lt', f0, 0.365), ...), ...), ('op', 0))",
            "line2": "Exact float64 semantics  •  0 / 200 diffs vs xgboost & cel-python",
        },
        {
            "num": "5",
            "title": "C99 JIT Shared Library (.so) at Serve Time",
            "color": GREEN,
            "bg": GREEN_BG,
            "line1": "out[i] = ((((double)c_0[i]<0.365)?...:...) >= op_0) ? 1 : 0;",
            "line2": f"gcc -O3 -> {ns_c99_20:.1f} ns/doc ({mdps_c99_20:.1f}M/s)  •  0 XGBoost runtime dep!",
        },
    ]

    total_frames = 60
    frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in range(total_frames):
        t_all = fi / (total_frames - 1)
        # Left pipeline steps illuminate sequentially 0..4 over frames 0..44, then hold all glowing 45..59
        if fi < 45:
            active_step = fi // 9  # 9 frames per step
            step_progress = (fi % 9) / 8.0
            all_done = False
        else:
            active_step = 4
            step_progress = 1.0
            all_done = True

        # Right scoreboard bars animate in smoothly over first 55% of loop, then pulse gently
        p_f1 = ease_out_cubic(clamp01((t_all - 0.04) / 0.44))
        p_lat = ease_out_cubic(clamp01((t_all - 0.16) / 0.44))
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * t_all * 2.0)

        img, draw = new_canvas()
        draw_header(
            draw,
            "How XGBoost Creates CEL Structure & Verified Benchmark Scoreboard",
            "Gradient/Hessian Split -> JSON -> Recursive Ternary CEL -> Tuple IR -> C99 .so  •  GoEmotions & Jigsaw 2,000",
            f"{ns_c99_20:.1f} ns/doc  •  {mdps_c99_20:.1f}M/s",
            badge_fg=GREEN,
            badge_bg=GREEN_BG,
            accent=GREEN,
        )

        # ------------------------------------------------------------------
        # LEFT PANEL: 5-Step CEL Synthesis Pipeline (x=22..458, y=62..474)
        # ------------------------------------------------------------------
        lx, ly, lw, lh = 22, 62, 436, 412
        rrect(draw, lx, ly, lw, lh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, lx + 14, ly + 11, "HOW CEL STRUCTURE IS CREATED (5 STEPS)", font(10.2, bold=True), fill=TEXT)
        draw_pill(
            draw, lx + lw - 12, ly + 9,
            "STEP 5/5 READY" if all_done else f"STEP {active_step+1}/5",
            fg=steps[active_step]["color"],
            bg=steps[active_step]["bg"],
            size=8.4, mono=True, align_right=True, pad_x=6, pad_y=2,
        )

        card_x = lx + 12
        card_w = lw - 24
        card_h = 62
        gap_y = 14
        start_y = ly + 36

        for si, st in enumerate(steps):
            cy = start_y + si * (card_h + gap_y)
            is_cur = (si == active_step) and not all_done
            is_done = (si < active_step) or all_done
            col = st["color"]
            bg_c = st["bg"]

            if is_cur:
                c_fill = blend_rgb(CARD_ALT, bg_c, 0.72)
                c_out = col
                c_w = 1.8
            elif is_done:
                c_fill = blend_rgb(CARD_ALT, bg_c, 0.28)
                c_out = blend_rgb(BORDER, col, 0.55)
                c_w = 1.1
            else:
                c_fill = CARD_ALT
                c_out = GRID
                c_w = 1.0

            rrect(draw, card_x, cy, card_w, card_h, r=7, fill=c_fill, outline=c_out, width=c_w)

            # Number badge circle
            nx_c, ny_c = card_x + 17, cy + 17
            draw.ellipse(
                [S(nx_c - 9.5), S(ny_c - 9.5), S(nx_c + 9.5), S(ny_c + 9.5)],
                fill=col if (is_cur or is_done) else GRID,
            )
            draw_text(draw, nx_c, ny_c, st["num"], font(9.0, bold=True, mono=True), fill=BG if (is_cur or is_done) else MUTED, anchor="mm")

            # Step title
            draw_text(draw, card_x + 33, cy + 17, st["title"], font(9.3, bold=True), fill=col if is_cur else (TEXT if is_done else MUTED), anchor="lm")

            # Code / Formula lines
            draw_text(draw, card_x + 12, cy + 35, st["line1"], font(7.9, bold=is_cur, mono=True), fill=TEXT if (is_cur or is_done) else SUBTLE, anchor="lm")
            draw_text(draw, card_x + 12, cy + 50, st["line2"], font(7.9, mono=True), fill=col if (is_cur or (all_done and si == 4)) else MUTED, anchor="lm")

            # Connecting arrow to next step
            if si < len(steps) - 1:
                ay1 = cy + card_h + 1
                ay2 = cy + card_h + gap_y - 2
                arr_col = col if is_done else (blend_rgb(SUBTLE, col, step_progress) if is_cur else GRID)
                draw_arrow(draw, card_x + card_w / 2, ay1, card_x + card_w / 2, ay2, color=arr_col, width=1.8 if (is_cur or is_done) else 1.2, head=4.5)

        # ------------------------------------------------------------------
        # RIGHT PANEL: GoEmotions & Jigsaw Scoreboard (x=468..878, y=62..474)
        # ------------------------------------------------------------------
        rx, ry, rw, rh = 468, 62, 410, 412
        rrect(draw, rx, ry, rw, rh, r=10, fill=CARD, outline=BORDER, width=1)
        draw_text(draw, rx + 14, ry + 11, "LOCKED-TEST MAX-F1", font(10.2, bold=True), fill=TEXT)
        draw_text(draw, rx + 14, ry + 27, "GoEmotions 2,000 & Jigsaw 2,000  •  Same 768d embeddings", font(8.6), fill=MUTED)

        # Legend for GoEmotions vs Jigsaw
        rrect(draw, rx + rw - 178, ry + 11, 10, 10, r=2, fill=CYAN)
        draw_text(draw, rx + rw - 164, ry + 16, "GoEmotions", font(8.3, bold=True), fill=CYAN, anchor="lm")
        rrect(draw, rx + rw - 82, ry + 11, 10, 10, r=2, fill=BLUE)
        draw_text(draw, rx + rw - 68, ry + 16, "Jigsaw", font(8.3, bold=True), fill=BLUE, anchor="lm")

        # 3 Model comparison cards
        models_viz = [
            {
                "name": "Direct Emb XGBoost (100T, 768d)",
                "tag": "XGB C++ dep",
                "tag_col": RED,
                "go": f1_direct_go,
                "jg": f1_direct_jg,
                "winner": False,
            },
            {
                "name": "Hand-Authored CEL (2-DOF)",
                "tag": "0 XGB dep",
                "tag_col": AMBER,
                "go": f1_hand_go,
                "jg": f1_hand_jg,
                "winner": False,
            },
            {
                "name": "Schema + 20T XGB -> C99 CEL",
                "tag": "+9.8 GoEmo F1!",
                "tag_col": GREEN,
                "go": f1_xgbcel_go,
                "jg": f1_xgbcel_jg,
                "winner": True,
            },
        ]

        m_y = ry + 45
        bar_x0 = rx + 80
        bar_max = rw - 156
        # Scale F1 axis from 0.50 to 0.92 so differences pop clearly while staying honest
        f1_lo, f1_hi = 0.50, 0.92

        for mi, mv in enumerate(models_viz):
            is_w = mv["winner"]
            box_h = 56 if is_w else 50
            w_out = blend_rgb(GREEN, TEXT, 0.25 * pulse) if is_w else GRID
            w_fill = blend_rgb(CARD_ALT, GREEN_BG, 0.45) if is_w else CARD_ALT
            rrect(draw, rx + 12, m_y, rw - 24, box_h, r=7, fill=w_fill, outline=w_out, width=1.6 if is_w else 1.0)
            draw_text(draw, rx + 20, m_y + 11, mv["name"], font(9.1, bold=True), fill=GREEN if is_w else TEXT, anchor="lm")
            draw_text(draw, rx + rw - 20, m_y + 11, mv["tag"], font(8.2, bold=True, mono=True), fill=mv["tag_col"], anchor="rm")

            # Two bars: GoEmotions and Jigsaw
            local_p = ease_out_cubic(clamp01((t_all - 0.04 - mi * 0.06) / 0.36))
            for bi, (ds_lbl, f1_val, b_col) in enumerate([("GoEmo", mv["go"], GREEN if is_w else CYAN), ("Jigsaw", mv["jg"], BLUE)]):
                by = m_y + (22 if not is_w else 24) + bi * 14
                frac = clamp01((f1_val - f1_lo) / (f1_hi - f1_lo)) * local_p
                draw_text(draw, bar_x0 - 8, by + 5, ds_lbl, font(8.0, mono=True), fill=MUTED, anchor="rm")
                rrect(draw, bar_x0, by, bar_max, 10, r=3, fill=BG)
                rrect(draw, bar_x0, by, max(4, bar_max * frac), 10, r=3, fill=b_col)
                cur_disp = lerp(f1_lo, f1_val, local_p)
                draw_text(draw, bar_x0 + bar_max + 6, by + 5, f"{cur_disp:.4f}", font(8.4, bold=is_w, mono=True), fill=b_col if is_w else TEXT, anchor="lm")

            m_y += box_h + 7

        # Divider between F1 scoreboard and 10k-doc Latency Race
        div_y = m_y + 3
        draw.line([S(rx + 14), S(div_y), S(rx + rw - 14), S(div_y)], fill=BORDER, width=S(1))

        # ------------------------------------------------------------------
        # RIGHT-BOTTOM: 10,000-Doc Latency Comparison (ms / 10k, lower is faster)
        # ------------------------------------------------------------------
        lat_top = div_y + 10
        draw_text(draw, rx + 14, lat_top, "10,000-DOC STAGE-2 LOGIC LATENCY (LOWER = FASTER)", font(9.4, bold=True), fill=TEXT)

        lat_rows = [
            ("Direct Emb XGB C++ (100T)", ms_direct_10k, f"{ms_direct_10k:.3f} ms (109 ns)", RED),
            ("20T Schema XGB Native C++", ms_native20_10k, f"{ms_native20_10k:.3f} ms (16.5 ns)", AMBER),
            ("20T Schema -> C99 CEL .so", ms_c99_20_10k, f"{ms_c99_20_10k:.3f} ms (15.7 ns)", GREEN),
            ("Hand-Authored C99 CEL", ms_hand_10k, f"{ms_hand_10k:.3f} ms (4.9 ns)", CYAN),
        ]

        lbar_x0 = rx + 154
        lbar_max = rw - 270
        ly_cur = lat_top + 20
        for idx_l, (lname, ms_v, ltxt, lcol) in enumerate(lat_rows):
            is_hero = (idx_l == 2)
            # Sqrt scale so both 1.085ms and 0.157ms are clearly visible without collapsing
            norm_v = math.sqrt(ms_v / ms_direct_10k)
            lp = ease_out_cubic(clamp01((t_all - 0.18 - idx_l * 0.05) / 0.34))
            bw_cur = max(5, lbar_max * norm_v * lp)
            draw_text(draw, lbar_x0 - 6, ly_cur + 6, lname, font(7.9, bold=is_hero), fill=GREEN if is_hero else MUTED, anchor="rm")
            rrect(draw, lbar_x0, ly_cur, lbar_max, 12, r=3, fill=CARD_ALT)
            rrect(draw, lbar_x0, ly_cur, bw_cur, 12, r=3, fill=lcol)
            draw_text(draw, lbar_x0 + lbar_max + 6, ly_cur + 6, ltxt, font(7.8, bold=is_hero, mono=True), fill=lcol, anchor="lm")
            ly_cur += 21

        # 3 Bottom Hero KPI Tiles inside Right Panel
        tile_y = ry + rh - 52
        tile_w = (rw - 24 - 12) / 3
        kpis = [
            (f"{f1_xgbcel_go:.4f}", "GoEmo F1 (+9.8)", GREEN, GREEN_BG),
            (f"{mdps_c99_20:.1f}M/s", f"{ns_c99_20:.1f} ns ({speedup_vs_direct:.1f}x)", CYAN, CYAN_BG),
            ("0 XGB Dep", f"Jigsaw {f1_xgbcel_jg:.4f}", PURPLE, PURPLE_BG),
        ]
        for ki, (kbig, ksub, kcol, kbg) in enumerate(kpis):
            kx = rx + 12 + ki * (tile_w + 6)
            rrect(draw, kx, tile_y, tile_w, 42, r=7, fill=kbg, outline=kcol, width=1.1)
            draw_text(draw, kx + tile_w / 2, tile_y + 15, kbig, font(10.8, bold=True, mono=True), fill=kcol, anchor="mm")
            draw_text(draw, kx + tile_w / 2, tile_y + 31, ksub, font(7.9, bold=True), fill=TEXT, anchor="mm")

        draw_footer(draw, "Source: results/benchmark_xgboost_vs_cel.json & results/xgb_multitree_examples.json", t_all)
        frames.append(downsample_frame(img))
        durations.append(130 if fi >= total_frames - 10 else 90)

    return save_gif(frames, OUT_DIR / "xgb_cel_structure_and_opt.gif", durations, colors=128)


def main() -> None:
    data = load_data()
    print("Generating educational XGBoost -> CEL GIFs (900x500, 2x supersampled)...")
    r1 = generate_gif1_trees_to_cel_flow(data)
    print(f"  1. {r1['path']}  ({r1['frames']} frames, {r1['dimensions']}, {r1['size_kb']} KB)")
    r2 = generate_gif2_structure_and_opt(data)
    print(f"  2. {r2['path']}  ({r2['frames']} frames, {r2['dimensions']}, {r2['size_kb']} KB)")


if __name__ == "__main__":
    main()
