"""Plain-data positive-terms-only sub-question bank for MMSD2.0 APO.

Zero third-party imports. Every prompt describes an affirmative phenomenon
that IS present (sarcasm/incongruity or literal/sincere counter-signal) and
must pass `lint_positive_term` with zero negation tokens.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

POSITIVE_TERMS_JSON = "/tmp/positive_terms_prompts.json"

_NEGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("no", re.compile(r"\bno\b", re.IGNORECASE)),
    ("not", re.compile(r"\bnot\b", re.IGNORECASE)),
    ("without", re.compile(r"\bwithout\b", re.IGNORECASE)),
    ("zero", re.compile(r"\bzero\b", re.IGNORECASE)),
    ("never", re.compile(r"\bnever\b", re.IGNORECASE)),
    ("non-", re.compile(r"\bnon-", re.IGNORECASE)),
    ("unironic", re.compile(r"\bunironic\b", re.IGNORECASE)),
    ("lack", re.compile(r"\black\b", re.IGNORECASE)),
    ("absent", re.compile(r"\babsent\b", re.IGNORECASE)),
    ("free of", re.compile(r"\bfree\s+of\b", re.IGNORECASE)),
    ("nothing", re.compile(r"\bnothing\b", re.IGNORECASE)),
    ("neither", re.compile(r"\bneither\b", re.IGNORECASE)),
    ("nor", re.compile(r"\bnor\b", re.IGNORECASE)),
    ("n't", re.compile(r"n't\b", re.IGNORECASE)),
    ("none", re.compile(r"\bnone\b", re.IGNORECASE)),
    ("nobody", re.compile(r"\bnobody\b", re.IGNORECASE)),
    ("cannot", re.compile(r"\bcannot\b", re.IGNORECASE)),
)


def _term(name: str, polarity: str, modality: str, prompt: str) -> dict[str, Any]:
    return {"name": name, "polarity": polarity, "modality": modality, "prompt": prompt}


MONOLITHIC_POSITIVE_TERM: dict[str, Any] = _term(
    "mono_sarcastic_incongruity",
    "sarcasm",
    "multimodal",
    (
        "Sarcastic or ironic social media post where upbeat, mocking, or "
        "deadpan caption text clashes with an absurd, grim, or messy image."
    ),
)

POSITIVE_TERMS_BANK: tuple[dict[str, Any], ...] = (
    # --- 16 Text-Focused Sarcasm / Irony / Incongruity Positive Terms ---
    _term(
        "pos_mocking_praise", "sarcasm", "text",
        "Mocking reverse-meaning praise calling an obvious disaster, "
        "mistake, or terrible outcome amazing, brilliant, or awesome.",
    ),
    _term(
        "pos_deadpan_complaint", "sarcasm", "text",
        "Deadpan understatement framing an annoying mishap or daily "
        "frustration as a thrilling triumph or blessed gift.",
    ),
    _term(
        "pos_exaggerated_enthusiasm", "sarcasm", "text",
        "Over-the-top fake cheer like best day ever or living the dream "
        "paired with an ordinary, dreary, or unpleasant situation.",
    ),
    _term(
        "pos_snarky_commentary", "sarcasm", "text",
        "Snarky cynical remark ridiculing questionable judgment, "
        "corporate buzzwords, or absurd public behavior.",
    ),
    _term(
        "pos_scare_quotes_irony", "sarcasm", "text",
        "Caption using quotation marks, ellipses, or hashtags like "
        "#blessed or #winning to signal ironic mockery.",
    ),
    _term(
        "pos_self_deprecating_vent", "sarcasm", "text",
        "Self-deprecating humorous vent joking about personal exhaustion, "
        "clumsiness, procrastination, or poor life choices.",
    ),
    _term(
        "pos_mundane_delay_hassle", "sarcasm", "text",
        "Ironic post celebrating long queues, gridlocked traffic, "
        "delayed trains, or tedious waiting as pure joy.",
    ),
    _term(
        "pos_work_monday_dread", "sarcasm", "text",
        "Sardonic workplace humor mocking Monday mornings, endless "
        "meetings, inbox overload, or office coffee misery.",
    ),
    _term(
        "pos_sports_blowout_pain", "sarcasm", "text",
        "Bitterly ironic sports fan reaction praising a humiliating "
        "defeat, blown lead, or referee blunder.",
    ),
    _term(
        "pos_political_satire_jibe", "sarcasm", "text",
        "Satirical political jibe mocking hypocrisy, campaign promises, "
        "or bureaucratic incompetence with dry wit.",
    ),
    _term(
        "pos_weather_ruined_plans", "sarcasm", "text",
        "Sarcastic comment praising torrential rain, freezing sleet, or "
        "sweltering heat for ruining outdoor plans.",
    ),
    _term(
        "pos_tech_bug_frustration", "sarcasm", "text",
        "Ironic praise for frozen software, forced system reboots, "
        "broken updates, or dropped internet connections.",
    ),
    _term(
        "pos_customer_service_fail", "sarcasm", "text",
        "Sarcastic thank-you note aimed at an airline, delivery courier, "
        "or utility company after damaged or late service.",
    ),
    _term(
        "pos_expectation_reality_clash", "sarcasm", "text",
        "Expectation versus reality joke contrasting glossy marketing "
        "promises against a disappointing outcome.",
    ),
    _term(
        "pos_rhetorical_eyeroll_question", "sarcasm", "text",
        "Rhetorical disbelief question like what could possibly go wrong "
        "or who thought this was smart.",
    ),
    _term(
        "pos_forced_positivity_tag", "sarcasm", "text",
        "Social post pairing a grim complaint with cheerful emojis, "
        "thanks Obama, or sarcastic applause.",
    ),
    # --- 12 Image-Focused Sarcasm / Irony / Incongruity Positive Terms ---
    _term(
        "img_reaction_meme_panel", "sarcasm", "image",
        "Internet reaction meme, captioned image macro, or multi-panel "
        "comparison template used for sarcastic punchlines.",
    ),
    _term(
        "img_error_crash_screen", "sarcasm", "image",
        "Computer monitor or phone showing an error dialog, blue screen, "
        "frozen progress bar, or low battery warning.",
    ),
    _term(
        "img_broken_damaged_object", "sarcasm", "image",
        "Photo of a shattered screen, flat tire, spilled drink, cracked "
        "mug, or duct-taped makeshift repair.",
    ),
    _term(
        "img_burnt_messy_food", "sarcasm", "image",
        "Photo of charred burnt food, collapsed cake, soggy fast food, "
        "or an unappetizing kitchen disaster.",
    ),
    _term(
        "img_traffic_crowded_line", "sarcasm", "image",
        "Photo of bumper-to-bumper highway gridlock, packed subway "
        "platform, or an endless airport security queue.",
    ),
    _term(
        "img_text_screenshot_quote", "sarcasm", "image",
        "Cropped screenshot of an absurd tweet, awkward text message, "
        "or ridiculous corporate email.",
    ),
    _term(
        "img_absurd_sign_typo", "sarcasm", "image",
        "Photo of an ironic street sign, misspelled store banner, or "
        "contradictory warning label.",
    ),
    _term(
        "img_gloomy_rain_mess", "sarcasm", "image",
        "Photo of gray rainy streets, flooded sidewalk, snow-buried car, "
        "or dreary overcast commute.",
    ),
    _term(
        "img_awkward_staged_pose", "sarcasm", "image",
        "Person or pet making an unimpressed side-eye, facepalm, "
        "deadpan stare, or staged grimace.",
    ),
    _term(
        "img_comic_cartoon_strip", "sarcasm", "image",
        "Editorial cartoon, satirical comic strip, or hand-drawn doodle "
        "mocking modern habits.",
    ),
    _term(
        "img_cluttered_work_desk", "sarcasm", "image",
        "Messy desk covered in empty coffee cups, tangled cables, sticky "
        "notes, or stacks of paperwork.",
    ),
    _term(
        "img_empty_shelf_receipt", "sarcasm", "image",
        "Photo of an empty store shelf, absurdly tiny food portion, or "
        "overpriced paper receipt.",
    ),
    # --- 16 Text-Focused Benign / Literal / Sincere Positive Terms ---
    _term(
        "lit_breaking_news_headline", "literal", "text",
        "Straightforward breaking news headline or factual journalism "
        "update reporting an event directly.",
    ),
    _term(
        "lit_sports_score_report", "literal", "text",
        "Objective sports match score, player stats announcement, or "
        "sincere team victory celebration.",
    ),
    _term(
        "lit_sincere_gratitude", "literal", "text",
        "Heartfelt thank-you message expressing genuine appreciation to "
        "friends, family, or colleagues.",
    ),
    _term(
        "lit_birthday_holiday_wish", "literal", "text",
        "Warm birthday greeting, wedding toast, or sincere holiday "
        "celebration message.",
    ),
    _term(
        "lit_pet_affection_post", "literal", "text",
        "Affectionate caption admiring a cute dog, cat, or beloved pet "
        "with genuine warmth.",
    ),
    _term(
        "lit_food_recipe_review", "literal", "text",
        "Appreciative restaurant recommendation, homemade recipe share, "
        "or sincere food compliment.",
    ),
    _term(
        "lit_travel_scenery_caption", "literal", "text",
        "Sincere vacation caption describing a sunset, beach, mountain "
        "hike, or historic landmark.",
    ),
    _term(
        "lit_product_launch_promo", "literal", "text",
        "Earnest product announcement, store sale advertisement, or "
        "book release promotion.",
    ),
    _term(
        "lit_event_concert_invite", "literal", "text",
        "Direct community event flyer, concert ticket announcement, or "
        "live show schedule update.",
    ),
    _term(
        "lit_art_drawing_showcase", "literal", "text",
        "Artist sharing a new painting, photography project, or "
        "handcrafted design portfolio piece.",
    ),
    _term(
        "lit_weather_bulletin", "literal", "text",
        "Plain meteorological forecast, sunrise observation, or seasonal "
        "temperature update.",
    ),
    _term(
        "lit_academic_science_fact", "literal", "text",
        "Informative science fact, wildlife trivia, or historical "
        "archive note shared to educate readers.",
    ),
    _term(
        "lit_inspirational_quote", "literal", "text",
        "Earnest motivational quote or uplifting personal reflection on "
        "kindness and perseverance.",
    ),
    _term(
        "lit_fitness_workout_log", "literal", "text",
        "Genuine fitness milestone post celebrating a morning run, gym "
        "session, or marathon finish.",
    ),
    _term(
        "lit_fashion_ootd_caption", "literal", "text",
        "Sincere outfit-of-the-day caption or styling showcase praising "
        "colors, textures, and accessories.",
    ),
    _term(
        "lit_direct_photo_description", "literal", "text",
        "Literal descriptive caption naming the exact people, objects, "
        "or location shown in the photo.",
    ),
    # --- 12 Image-Focused Benign / Literal / Sincere Positive Terms ---
    _term(
        "img_pet_animal_portrait", "literal", "image",
        "Clear adorable portrait of a happy dog, cat, bird, or wildlife "
        "animal in natural light.",
    ),
    _term(
        "img_appetizing_plated_meal", "literal", "image",
        "Well-plated delicious restaurant dish, fresh pastry, or "
        "colorful homemade meal.",
    ),
    _term(
        "img_scenic_nature_landscape", "literal", "image",
        "Crisp landscape photograph of mountains, ocean waves, forest "
        "trails, or golden hour sky.",
    ),
    _term(
        "img_smiling_group_portrait", "literal", "image",
        "Warm candid photo of smiling friends, family members, or "
        "teammates posing together.",
    ),
    _term(
        "img_clean_product_photo", "literal", "image",
        "Polished studio product photograph of shoes, gadgets, books, or "
        "cosmetics on a tidy background.",
    ),
    _term(
        "img_sports_action_shot", "literal", "image",
        "Dynamic stadium or field photograph capturing athletes mid-play "
        "or celebrating a goal.",
    ),
    _term(
        "img_concert_stage_lights", "literal", "image",
        "Live music stage illuminated by spotlights with musicians "
        "performing for an enthusiastic crowd.",
    ),
    _term(
        "img_art_illustration_sketch", "literal", "image",
        "Detailed canvas painting, watercolor illustration, or digital "
        "character artwork.",
    ),
    _term(
        "img_architecture_cityscape", "literal", "image",
        "Clean architectural photo of a skyline, bridge, cathedral, or "
        "historic street facade.",
    ),
    _term(
        "img_clean_infographic_chart", "literal", "image",
        "Crisp educational infographic, data chart, or clean promotional "
        "event poster.",
    ),
    _term(
        "img_flowers_garden_bloom", "literal", "image",
        "Close-up photograph of vibrant blooming flowers, botanical "
        "garden beds, or indoor houseplants.",
    ),
    _term(
        "img_cozy_coffee_book", "literal", "image",
        "Aesthetic flat-lay of latte art, an open notebook, or a tidy "
        "reading nook.",
    ),
)


def lint_positive_term(text: str) -> dict[str, Any]:
    """Verify `text` is strictly affirmative with zero negation tokens."""
    violations = [
        tok for tok, pat in _NEGATION_PATTERNS if pat.search(text)
    ]
    return {"ok": len(violations) == 0, "violations": violations, "text": text}


def all_positive_term_entries() -> tuple[dict[str, Any], ...]:
    """Return monolithic positive prompt plus all bank entries."""
    return (MONOLITHIC_POSITIVE_TERM, *POSITIVE_TERMS_BANK)


def export_positive_terms_prompts(
    path: str | Path = POSITIVE_TERMS_JSON,
) -> list[str]:
    """Validate all positive-term prompts and export sorted unique list."""
    entries = all_positive_term_entries()
    prompts = sorted({entry["prompt"] for entry in entries})
    for prompt in prompts:
        lint = lint_positive_term(prompt)
        if not lint["ok"]:
            raise ValueError(f"Negation in prompt: {lint}")
    Path(path).write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
    return prompts


if __name__ == "__main__":
    exported = export_positive_terms_prompts()
    print(f"Exported {len(exported)} positive prompts -> {POSITIVE_TERMS_JSON}")
