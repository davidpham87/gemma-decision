"""Plain-data Multimodal Sarcasm & Incongruity Decision Policy for MMSD2.0.

Zero third-party imports. Defines policy specification, 0-shot monolithic
baseline, 10 atomic sub-questions (4 five-level rubrics, 3 binary contrast
facets, 3 benign counter-signal vetoes), 20 APO candidate mutations, and
train-only image-as-example prototype specs for Colab T4 & local APO.
"""

from __future__ import annotations

from typing import Any

POLICY_SPEC: dict[str, Any] = {
    "name": "mmsd2_sarcasm_incongruity_v1",
    "dataset": "coderchen01/MMSD2.0",
    "total_rows": 24635,
    "splits": {"train": 19816, "val": 2410, "test": 2409},
    "positive_criteria": (
        "Cross-modal incongruity where upbeat or admiring text clashes with "
        "a broken, mundane, or unpleasant image.",
        "Ironic or deadpan hyperbole mocking everyday frustration, tech "
        "failure, traffic, weather, or public absurdity.",
        "Mocking caption or reaction meme using reverse-meaning praise, "
        "scare quotes, or exaggerated enthusiasm.",
    ),
    "veto_criteria": (
        "Straightforward factual news headline, sports score report, or "
        "informative announcement without irony.",
        "Sincere gratitude, genuine celebration, or heartfelt compliment "
        "matching a pleasant visual scene.",
        "Plain literal photo caption describing objects, pets, food, or "
        "places with zero ironic twist.",
    ),
    "rubric_scale": {
        "levels": 5,
        "range": (0.0, 1.0),
        "labels": ("none", "weak", "ambiguous", "clear", "strong"),
    },
    "operating_points": {
        "max_f1": {"objective": "max_f1", "target": None},
        "high_precision": {"objective": "high_precision", "target": 0.85},
        "high_recall": {"objective": "high_recall", "target": 0.90},
    },
}

MONOLITHIC_ZS: tuple[str, str] = (
    "Sarcastic or ironic social media post where the caption and image "
    "say the opposite of what is meant for humor or mockery.",
    "Sincere, literal, non-sarcastic social media post, factual news "
    "headline, or straightforward photo caption.",
)

BASE_SUBQUESTIONS: dict[str, dict[str, Any]] = {
    "rubric_irony_tone": {
        "kind": "rubric",
        "role": "rubric",
        "instructions": "Degree of ironic or reverse-meaning tone",
        "temperature": 0.05,
        "rubric": (
            "Completely literal and sincere statement with zero irony.",
            "Factual or conversational remark with slight dry humor.",
            "Playful or ambiguous phrasing that might be joking.",
            "Clearly ironic remark implying the opposite of its words.",
            "Sharp biting sarcasm mocking an obvious failure or flaw.",
        ),
    },
    "rubric_exaggerated_praise": {
        "kind": "rubric",
        "role": "rubric",
        "instructions": "Degree of sarcastic over-the-top praise",
        "temperature": 0.05,
        "rubric": (
            "Neutral observation or direct complaint with no praise.",
            "Mild polite compliment matching an ordinary situation.",
            "Warm praise that feels slightly dramatic for the context.",
            "Over-the-top praise like best day ever for a minor hassle.",
            "Blatant mock enthusiasm praising a disaster or total mess.",
        ),
    },
    "rubric_visual_mismatch": {
        "kind": "rubric",
        "role": "rubric",
        "instructions": "Cross-modal mismatch between caption and image",
        "temperature": 0.05,
        "rubric": (
            "Caption directly and accurately describes what is shown.",
            "Caption loosely relates to the photo with no tension.",
            "Slight tonal gap between a casual photo and dramatic text.",
            "Clear contrast between upbeat words and an unpleasant scene.",
            "Stark visual contradiction mocking a broken or grim image.",
        ),
    },
    "rubric_mundane_complaint": {
        "kind": "rubric",
        "role": "rubric",
        "instructions": "Everyday annoyance framed with deadpan humor",
        "temperature": 0.05,
        "rubric": (
            "Major breaking event or joyful milestone with no complaint.",
            "Routine daily update about weather, food, or work.",
            "Mildly annoyed comment about waiting, traffic, or chores.",
            "Deadpan joke about a frustrating delay, bug, or spill.",
            "Sardonic venting turning a daily nuisance into mock triumph.",
        ),
    },
    "has_mocking_caption": {
        "kind": "contrast",
        "role": "facet",
        "temperature": 0.05,
        "positive": (
            "Mocking social media caption using air-quotes, fake cheer, or "
            "snarky commentary to ridicule a situation."
        ),
        "negative": (
            "Genuine supportive comment, neutral observation, or polite "
            "everyday caption without mockery."
        ),
    },
    "has_visual_contradiction": {
        "kind": "contrast",
        "role": "facet",
        "temperature": 0.05,
        "positive": (
            "Upbeat or admiring words paired with a broken object, error "
            "screen, burnt food, traffic jam, or dismal scene."
        ),
        "negative": (
            "Consistent image and text where smiling faces, nice scenery, "
            "or clean products match positive or neutral words."
        ),
    },
    "has_deadpan_hyperbole": {
        "kind": "contrast",
        "role": "facet",
        "temperature": 0.05,
        "positive": (
            "Deadpan hyperbole like love when this happens, totally fine, or "
            "best Monday ever about something annoying."
        ),
        "negative": (
            "Understated literal statement or factual summary without "
            "exaggerated claims or ironic catchphrases."
        ),
    },
    "veto_literal_news": {
        "kind": "contrast",
        "role": "veto",
        "temperature": 0.05,
        "positive": (
            "Straightforward breaking news headline, sports score update, "
            "weather alert, or official public announcement."
        ),
        "negative": (
            "Personal sarcastic joke, mocking meme caption, or ironic "
            "complaint about everyday life."
        ),
    },
    "veto_sincere_praise": {
        "kind": "contrast",
        "role": "veto",
        "temperature": 0.05,
        "positive": (
            "Heartfelt gratitude, proud celebration, birthday wish, or "
            "sincere compliment matching a happy photograph."
        ),
        "negative": (
            "Fake enthusiasm, backhanded compliment, or sarcastic praise "
            "about a ruined or frustrating situation."
        ),
    },
    "veto_plain_caption": {
        "kind": "contrast",
        "role": "veto",
        "temperature": 0.05,
        "positive": (
            "Plain descriptive photo caption naming a pet, meal, sunset, "
            "selfie, or travel spot with zero ironic subtext."
        ),
        "negative": (
            "Snarky tweet, reaction meme, or absurd visual joke relying on "
            "hidden sarcasm or contradiction."
        ),
    },
}

APO_CANDIDATE_POOL: dict[str, dict[str, Any]] = {
    "mut_irony_sharp": {
        "target": "rubric_irony_tone",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Earnest literal post with straightforward meaning.",
            "Casual update with light humor and no reverse meaning.",
            "Borderline dry remark where intent is hard to tell.",
            "Ironic tweet saying one thing while meaning the opposite.",
            "Biting multimodal sarcasm ridiculing an obvious failure.",
        ),
    },
    "mut_irony_social": {
        "target": "rubric_irony_tone",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Informative post or genuine reaction without snark.",
            "Playful banter between friends without mockery.",
            "Mildly wry comment on an ordinary situation.",
            "Snarky social post flipping praise into a veiled jab.",
            "Full-blown sarcastic roast aimed at a visual blunder.",
        ),
    },
    "mut_praise_twitter": {
        "target": "rubric_exaggerated_praise",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Matter-of-fact caption or direct criticism with no praise.",
            "Simple thank-you or modest positive remark.",
            "Enthusiastic praise that sounds slightly overdone.",
            "Mocking praise like awesome job or just what I needed.",
            "Extreme fake adoration over a total mess or failure.",
        ),
    },
    "mut_mismatch_strict": {
        "target": "rubric_visual_mismatch",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Text and picture align naturally in mood and subject.",
            "Picture adds minor context to a literal caption.",
            "Unclear link between a quirky image and short text.",
            "Positive caption clashes visibly with an unpleasant photo.",
            "Absurd clash where cheerful words mock a ruined scene.",
        ),
    },
    "mut_mismatch_meme": {
        "target": "rubric_visual_mismatch",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Standard photo with a matching descriptive sentence.",
            "Candid snapshot with a casual non-ironic comment.",
            "Reaction photo paired with an ambiguous one-liner.",
            "Meme or screenshot contradicting the caption claim.",
            "Stark ironic juxtaposition between text and visual fail.",
        ),
    },
    "mut_complaint_daily": {
        "target": "rubric_mundane_complaint",
        "kind": "rubric",
        "temperature": 0.05,
        "rubric": (
            "Happy announcement or neutral factual report.",
            "Ordinary errand or meal shared without complaint.",
            "Direct gripe about weather, commute, or slow service.",
            "Wry joke framing a daily annoyance as a fake blessing.",
            "Sarcastic rant celebrating a miserable commute or crash.",
        ),
    },
    "mut_mocking_sharp": {
        "target": "has_mocking_caption",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Snarky tweet using fake politeness, yeah right, or mocking "
            "hashtags to poke fun at a bad outcome."
        ),
        "negative": (
            "Earnest question, factual report, or friendly photo caption "
            "with no ridicule or snark."
        ),
    },
    "mut_mocking_quotes": {
        "target": "has_mocking_caption",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Caption with ironic scare quotes, ellipses, or exaggerated "
            "so glad phrasing to signal disbelief."
        ),
        "negative": (
            "Clear literal statement using normal punctuation and direct "
            "everyday phrasing."
        ),
    },
    "mut_contradict_fail": {
        "target": "has_visual_contradiction",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Cheerful words like great or lovely paired with spilled food, "
            "cracked screens, empty shelves, or grim weather."
        ),
        "negative": (
            "Happy words paired with sunny scenery, smiling people, or a "
            "genuinely appealing meal."
        ),
    },
    "mut_contradict_expect": {
        "target": "has_visual_contradiction",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Expectation versus reality joke where proud text highlights a "
            "visibly botched, ugly, or disappointing result."
        ),
        "negative": (
            "Accurate product photo or faithful event update with no "
            "expectation-versus-reality twist."
        ),
    },
    "mut_hyperbole_love": {
        "target": "has_deadpan_hyperbole",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Ironic love-this or best-ever superlative exaggerating a "
            "minor inconvenience into a faux triumph."
        ),
        "negative": (
            "Measured, realistic description of an event or sincere "
            "expression of joy."
        ),
    },
    "mut_hyperbole_thanks": {
        "target": "has_deadpan_hyperbole",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Sarcastic thanks-a-lot or wonderful-start remark reacting "
            "to an unwanted delay, error, or mishap."
        ),
        "negative": (
            "Genuine thank-you note expressing real appreciation for a "
            "helpful gift or kind gesture."
        ),
    },
    "cue_tech_error": {
        "target": "cue_tech_error",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Screenshot of a software crash, frozen loading bar, or "
            "absurd error message mocked with upbeat text."
        ),
        "negative": (
            "Normal app tutorial, product launch photo, or non-ironic "
            "tech news update."
        ),
    },
    "cue_reaction_meme": {
        "target": "cue_reaction_meme",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Staged reaction meme, side-eye face, or absurd edited "
            "image expressing disbelief or dry mockery."
        ),
        "negative": (
            "Unedited candid portrait, landscape photo, or official "
            "press photograph."
        ),
    },
    "cue_sign_irony": {
        "target": "cue_sign_irony",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Photo of a ridiculous public sign, typo, or broken rule "
            "paired with dryly approving commentary."
        ),
        "negative": (
            "Informative street sign or travel snapshot shared purely "
            "for directions or memories."
        ),
    },
    "cue_work_monday": {
        "target": "cue_work_monday",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Office, commute, or Monday morning misery mocked with fake "
            "hustle excitement or coffee-fueled irony."
        ),
        "negative": (
            "Genuine career milestone, team celebration, or neutral "
            "workplace announcement."
        ),
    },
    "mut_veto_news_sports": {
        "target": "veto_literal_news",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Factual journalism, match score graphic, weather forecast, "
            "or civic notice with zero personal snark."
        ),
        "negative": (
            "Sarcastic fan rant, ironic meme, or mocking commentary on "
            "a headline."
        ),
    },
    "mut_veto_praise_milestone": {
        "target": "veto_sincere_praise",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Authentic wedding, graduation, family, or pet appreciation "
            "post with warm, unironic affection."
        ),
        "negative": (
            "Backhanded praise or ironic celebration of a minor disaster."
        ),
    },
    "mut_veto_plain_food": {
        "target": "veto_plain_caption",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Simple food, nature, or outfit photo captioned literally "
            "with hashtags and no hidden contradiction."
        ),
        "negative": (
            "Burnt meal or ugly outfit praised sarcastically as gourmet "
            "or high fashion."
        ),
    },
    "mut_veto_quote_inspirational": {
        "target": "veto_plain_caption",
        "kind": "contrast",
        "temperature": 0.05,
        "positive": (
            "Sincere motivational quote, art showcase, or earnest "
            "personal reflection without irony."
        ),
        "negative": (
            "Cynical parody of motivational quotes paired with a bleak "
            "or chaotic picture."
        ),
    },
}

IMAGE_EXEMPLAR_SPEC: dict[str, Any] = {
    "leakage_guard": "train_only",
    "allowed_split": "train",
    "forbidden_splits": ("val", "test"),
    "seed": 42,
    "selection_strategy": "stratified_kmeans_medoid",
    "embedding_space": "shared_256d_int8_or_768d_fp32",
    "reg_grid": (0.005, 0.02, 0.08, 0.25),
    "prototypes": {
        "img_proto_sarcasm_global": {
            "kind": "binary_examples",
            "k_pos": 24,
            "k_neg": 24,
            "n_clusters": 8,
            "filter_hint": "diverse_train_all",
            "description": "24 sarcastic vs 24 literal train imgs (8 clus).",
        },
        "img_proto_fail_vs_clean": {
            "kind": "binary_examples",
            "k_pos": 16,
            "k_neg": 16,
            "n_clusters": 4,
            "filter_hint": "high_has_visual_contradiction",
            "description": "16 visual-fail vs 16 clean literal imgs.",
        },
        "img_proto_meme_vs_photo": {
            "kind": "binary_examples",
            "k_pos": 16,
            "k_neg": 16,
            "n_clusters": 4,
            "filter_hint": "meme_screenshot_vs_natural",
            "description": "16 sarcastic memes vs 16 natural literal photos.",
        },
    },
}


def _collect_entry_strings(entry: dict[str, Any]) -> list[str]:
    """Extract all prompt strings from one rubric or contrast entry."""
    if entry.get("kind") == "rubric":
        return list(entry["rubric"])
    return [entry["positive"], entry["negative"]]


def all_unique_prompt_strings() -> list[str]:
    """Return deduplicated sorted prompt strings for one-pass embedding."""
    raw: list[str] = list(MONOLITHIC_ZS)
    for entry in BASE_SUBQUESTIONS.values():
        raw.extend(_collect_entry_strings(entry))
    for entry in APO_CANDIDATE_POOL.values():
        raw.extend(_collect_entry_strings(entry))
    return sorted({s.strip() for s in raw if s and s.strip()})
