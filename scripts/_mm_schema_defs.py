"""Multimodal sub-question schemas and cross-modal incongruity features.

Pure data definitions and NumPy feature builders for:
  - MMSD2.0 (Multimodal Sarcasm Detection, binary)
  - the_cauldron (4-class document/chart/science/photo routing)
Zero top-level MediaPipe imports.
"""

from __future__ import annotations

import numpy as np

from gemma_decision import ContrastQuestion

MMSD2_TXT_SUBQS: dict[str, tuple[str, str]] = {
    "txt_praise": (
        "Enthusiastic praise, love, gratitude, or glowing compliment about how great something is.",
        "Neutral statement, complaint, or factual description without praise.",
    ),
    "txt_complaint": (
        "Frustrated complaint, annoyance, criticism, or venting about a bad experience.",
        "Happy praise, neutral news, or calm factual observation.",
    ),
    "txt_exaggeration": (
        "Hyperbolic, over-the-top, or dramatically exaggerated phrasing like best ever or totally ruined.",
        "Understated, literal, matter-of-fact statement without hyperbole.",
    ),
    "txt_mundane": (
        "Ordinary everyday routine, chores, commuting, weather, or mundane daily life update.",
        "Breaking news, dramatic event, or intense emotional outburst.",
    ),
    "txt_celebration": (
        "Happy milestone, birthday, holiday, wedding, or joyful personal celebration.",
        "Failure, accident, complaint, or gloomy situation.",
    ),
    "txt_sports_score": (
        "Sports match commentary, game score, team rivalry, or athletic performance tweet.",
        "Politics, technology, cooking, or unrelated everyday topic.",
    ),
    "txt_tech_fail": (
        "Software bug, crash, broken device, slow internet, or frustrating tech malfunction.",
        "Smoothly working product, nature photo, or non-technical topic.",
    ),
    "txt_literal_news": (
        "Straightforward factual news headline, announcement, or informative caption.",
        "Ironic joke, sarcastic remark, or emotional personal rant.",
    ),
}

MMSD2_TXT_MONO: tuple[str, str] = (
    "Sarcastic or ironic tweet saying the opposite of what is meant for humor or mockery.",
    "Sincere, literal, non-sarcastic tweet or straightforward caption.",
)

MMSD2_IMG_SUBQS: dict[str, tuple[str, str]] = {
    "img_fail_broken": (
        "Broken object, error screen, spill, burnt food, empty shelf, or visibly ruined situation.",
        "Clean, intact, normal, or pleasant scene without visible failure.",
    ),
    "img_screenshot_text": (
        "Screenshot of a chat, tweet, notification, sign, or text-heavy digital capture.",
        "Natural outdoor photograph or candid scene without overlaid text.",
    ),
    "img_meme_ironic": (
        "Internet meme, reaction image, edited joke graphic, or absurd staged visual.",
        "Serious documentary photograph, product shot, or ordinary snapshot.",
    ),
    "img_mundane_scene": (
        "Plain everyday object, desk, street, food plate, or unremarkable candid photo.",
        "Edited meme, dramatic disaster, or formal celebration.",
    ),
    "img_happy_celebration": (
        "Smiling people, party, cake, trophy, or joyful celebratory scene.",
        "Broken item, error message, grim face, or unpleasant mess.",
    ),
    "img_crowd_event": (
        "Large crowd, stadium, concert, traffic jam, or busy public gathering.",
        "Single close-up object or quiet empty indoor scene.",
    ),
}

CAULDRON_CLASSES: tuple[str, ...] = (
    "chart_data",
    "document_ocr",
    "science_diagram",
    "natural_photo",
)

CAULDRON_SUBQS: dict[str, tuple[str, str]] = {
    "chart_data": (
        "Bar chart, line plot, pie chart, scatter graph, or data visualization with axes and numbers.",
        "Natural photograph, scanned text page, or biological anatomy diagram.",
    ),
    "document_ocr": (
        "Scanned document page, receipt, form, table of text, or dense printed paragraphs.",
        "Outdoor photograph, bar chart, or scientific illustration.",
    ),
    "science_diagram": (
        "Scientific schematic, physics circuit, chemistry molecule, math geometry, or labeled diagram.",
        "Casual street photo, receipt, or financial bar graph.",
    ),
    "natural_photo": (
        "Real-world camera photograph of people, animals, food, buildings, or outdoor scenery.",
        "Synthetic chart, scanned document page, or textbook schematic.",
    ),
}


def build_contrast_spec(
    pairs: dict[str, tuple[str, str]],
    temperature: float = 0.05,
) -> dict[str, ContrastQuestion]:
    """Build a dict of cls-mode ContrastQuestions from (pos, neg) prompt pairs."""
    return {
        name: ContrastQuestion(
            positive=pos,
            negative=neg,
            temperature=temperature,
            prompt_mode="cls",
        )
        for name, (pos, neg) in pairs.items()
    }


def build_mmsd2_specs(
    temperature: float = 0.05,
) -> tuple[dict[str, ContrastQuestion], dict[str, ContrastQuestion], dict[str, ContrastQuestion]]:
    """Return (txt_subq_spec, img_subq_spec, txt_mono_spec) for MMSD2.0."""
    txt_spec = build_contrast_spec(MMSD2_TXT_SUBQS, temperature=temperature)
    img_spec = build_contrast_spec(MMSD2_IMG_SUBQS, temperature=temperature)
    mono_spec = build_contrast_spec(
        {"txt_monolithic_sarcasm": MMSD2_TXT_MONO},
        temperature=temperature,
    )
    return txt_spec, img_spec, mono_spec


def build_cauldron_spec(temperature: float = 0.05) -> dict[str, ContrastQuestion]:
    """Return 4-class cls-mode ContrastQuestion spec for the_cauldron."""
    return build_contrast_spec(CAULDRON_SUBQS, temperature=temperature)


def build_incongruity_features(
    X_txt: np.ndarray,
    X_img: np.ndarray,
    s_txt: dict[str, np.ndarray],
    s_img: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute pure cross-modal incongruity features."""
    xt = np.asarray(X_txt, dtype=np.float32)
    xi = np.asarray(X_img, dtype=np.float32)
    cos_ti = np.sum(xt * xi, axis=1).astype(np.float32)
    gap = (1.0 - cos_ti).astype(np.float32)
    praise = np.asarray(s_txt["txt_praise"], dtype=np.float32)
    fail = np.asarray(s_img["img_fail_broken"], dtype=np.float32)
    exag = np.asarray(s_txt["txt_exaggeration"], dtype=np.float32)
    return {
        "cos_txt_img": cos_ti,
        "incongruity_gap": gap,
        "praise_x_img_fail": (praise * fail).astype(np.float32),
        "exag_x_incongruity": (exag * np.clip(gap, 0.0, 2.0)).astype(np.float32),
    }
