"""Positive-choice R0 base & frozen R1..R10 specs for 5 remaining datasets."""

from __future__ import annotations

from typing import Any

R0_TRACK_A: dict[str, list[dict[str, Any]]] = {
    "mmsd2": [
        {
            "name": "mc_sarcastic_irony", "mod": "mm",
            "pos_choices": [
                "Sharp sarcastic remark, mocking irony, or exaggerated praise "
                "clashing with an awkward photo.",
            ],
            "neg_choices": [
                "Sincere heartfelt compliment, genuine gratitude, or warm "
                "everyday caption matching the photo.",
                "Plain factual news headline, product listing, or neutral "
                "event announcement.",
            ],
        },
        {
            "name": "mc_txt_img_clash", "mod": "mm",
            "pos_choices": [
                "Caption celebrating perfection or luxury paired with a "
                "chaotic, broken, or gloomy image.",
            ],
            "neg_choices": [
                "Caption directly describing the exact scene, person, or "
                "object shown in the photo.",
                "Inspirational quote or motivational slogan paired with "
                "uplifting scenic photography.",
            ],
        },
        {
            "name": "mc_meme_mockery", "mod": "txt",
            "pos_choices": [
                "Cynical eye-roll joke, deadpan exaggeration, or biting "
                "humorous jab at a mishap.",
            ],
            "neg_choices": [
                "Playful affectionate teasing, cheerful celebration, or "
                "excited fan reaction.",
                "Informative travel tip, recipe description, or casual "
                "daily update.",
            ],
        },
        {
            "name": "mc_img_disaster", "mod": "img",
            "pos_choices": [
                "Visual scene of traffic jam, spilled mess, empty shelf, "
                "broken item, or annoyed grimace.",
            ],
            "neg_choices": [
                "Visual scene of smiling friends, sunny vacation landscape, "
                "or appetizing meal.",
                "Clean infographic, sports action shot, or calm pet "
                "portrait.",
            ],
        },
    ],
    "goemotions_neg7": [
        {
            "name": "mc_neg7_hostile", "mod": "txt",
            "pos_choices": [
                "Angry outrage, bitter hostility, or aggressive resentment "
                "toward a person or group.",
            ],
            "neg_choices": [
                "Warm supportive encouragement, joyful praise, or friendly "
                "enthusiasm.",
                "Calm factual observation, neutral question, or polite "
                "everyday agreement.",
            ],
        },
        {
            "name": "mc_neg7_annoy_disapprove", "mod": "txt",
            "pos_choices": [
                "Irritated frustration, sharp disapproval, or disgusted "
                "condemnation of bad behavior.",
            ],
            "neg_choices": [
                "Playful amused laughter, lighthearted joking, or cheerful "
                "banter.",
                "Curious reflection, balanced analysis, or appreciative "
                "thanks.",
            ],
        },
        {
            "name": "mc_neg7_sad_disappoint", "mod": "txt",
            "pos_choices": [
                "Deep sorrow, heartbreak, bitter disappointment, or heavy "
                "grief over a loss.",
            ],
            "neg_choices": [
                "Hopeful optimism, proud celebration, or relieved happy "
                "excitement.",
                "Neutral storytelling, matter-of-fact summary, or casual "
                "chat.",
            ],
        },
        {
            "name": "mc_neg7_embarrass_cringe", "mod": "txt",
            "pos_choices": [
                "Awkward shame, painful embarrassment, or humiliated regret "
                "after a blunder.",
            ],
            "neg_choices": [
                "Confident pride, amused self-storytelling, or warm "
                "admiration.",
                "Polite curiosity, helpful advice, or calm technical reply.",
            ],
        },
    ],
    "sst2": [
        {
            "name": "mc_sst2_praise", "mod": "txt",
            "pos_choices": [
                "Glowing film praise celebrating brilliant acting, moving "
                "drama, and captivating storytelling.",
            ],
            "neg_choices": [
                "Harsh critical pan condemning dull pacing, wooden acting, "
                "and wasted potential.",
                "Bitter complaint about clumsy cliches, flat humor, or "
                "tedious runtime.",
            ],
        },
        {
            "name": "mc_sst2_joy_charm", "mod": "txt",
            "pos_choices": [
                "Delightful charming comedy, witty dialogue, and deeply "
                "satisfying emotional warmth.",
            ],
            "neg_choices": [
                "Grim joyless slog, irritating characters, and painful "
                "boredom.",
                "Disappointed critique of hollow spectacle and sloppy "
                "direction.",
            ],
        },
        {
            "name": "mc_sst2_nuance_win", "mod": "txt",
            "pos_choices": [
                "Thoughtful rewarding cinema with sharp insight, strong "
                "craft, and earned suspense.",
            ],
            "neg_choices": [
                "Silly contrived nonsense, heavy-handed preaching, and "
                "predictable melodrama.",
                "Forgettable mediocrity, awkward editing, and weak "
                "performances.",
            ],
        },
    ],
    "ag_news_4way": [
        {
            "name": "mc_ag_world", "mod": "txt",
            "pos_choices": [
                "International diplomacy, foreign government policy, "
                "elections, or armed conflict abroad.",
            ],
            "neg_choices": [
                "Professional sports match, tournament score, or athlete "
                "contract news.",
                "Corporate earnings report, stock market rally, or "
                "consumer software launch.",
            ],
        },
        {
            "name": "mc_ag_sports", "mod": "txt",
            "pos_choices": [
                "Athletic competition, championship game, team victory, "
                "coach hire, or player stats.",
            ],
            "neg_choices": [
                "Diplomatic summit, United Nations resolution, or national "
                "border treaty.",
                "Quarterly profit report, gadget release, or space "
                "telescope discovery.",
            ],
        },
        {
            "name": "mc_ag_business", "mod": "txt",
            "pos_choices": [
                "Wall Street trading, corporate merger, oil prices, "
                "quarterly earnings, or central bank rates.",
            ],
            "neg_choices": [
                "Olympic medal race, football match, or baseball playoff "
                "series.",
                "Military ceasefire, parliamentary vote, or scientific "
                "fossil study.",
            ],
        },
        {
            "name": "mc_ag_scitech", "mod": "txt",
            "pos_choices": [
                "Computer software, semiconductor chip, internet security, "
                "space probe, or medical research.",
            ],
            "neg_choices": [
                "Soccer league standings, tennis upset, or basketball draft "
                "pick.",
                "Foreign minister visit, retail sales dip, or airline "
                "bankruptcy.",
            ],
        },
    ],
    "scienceqa_mm_3way": [
        {
            "name": "mc_sqa_natural", "mod": "mm",
            "pos_choices": [
                "Physics, chemistry, biology, weather, planets, ecosystems, "
                "or scientific experiment diagram.",
            ],
            "neg_choices": [
                "World geography map, historical timeline, civics, or "
                "economics question.",
                "English grammar, sentence structure, vocabulary, or "
                "literary reading passage.",
            ],
        },
        {
            "name": "mc_sqa_social", "mod": "mm",
            "pos_choices": [
                "Historical event, political map, country borders, "
                "government branches, or cultural region.",
            ],
            "neg_choices": [
                "Animal food web, chemical reaction, magnet poles, or cell "
                "anatomy.",
                "Figurative metaphor, punctuation rule, or rhyme scheme "
                "analysis.",
            ],
        },
        {
            "name": "mc_sqa_lang", "mod": "mm",
            "pos_choices": [
                "Reading comprehension, spelling, pronoun usage, synonym, "
                "or literary tone analysis.",
            ],
            "neg_choices": [
                "Force and motion graph, rock cycle, or circuit diagram.",
                "State capital map, ancient civilization, or supply and "
                "demand chart.",
            ],
        },
        {
            "name": "mc_sqa_img_geo", "mod": "img",
            "pos_choices": [
                "Highlighted geographic map of continents, states, oceans, "
                "or historical portrait.",
            ],
            "neg_choices": [
                "Labeled biology organism, physics pulley, or molecular "
                "diagram.",
                "Text-only word card, book illustration, or grammar chart.",
            ],
        },
    ],
    "banking77_binary": [
        {
            "name": "mc_bk_card_trouble", "mod": "txt",
            "pos_choices": [
                "Declined card payment, lost or stolen card freeze, or "
                "frozen account access.",
            ],
            "neg_choices": [
                "General inquiry about supported currencies, branch hours, "
                "or app profile settings.",
                "Routine question about rewards points, metal card tiers, "
                "or referral bonuses.",
            ],
        },
        {
            "name": "mc_bk_transfer_delay", "mod": "txt",
            "pos_choices": [
                "Pending bank transfer, missing deposit, or delayed "
                "incoming wire funds.",
            ],
            "neg_choices": [
                "Apple Pay setup, virtual card creation, or PIN reminder "
                "request.",
                "Currency exchange rate lookup or ATM withdrawal fee "
                "policy.",
            ],
        },
        {
            "name": "mc_bk_charge_dispute", "mod": "txt",
            "pos_choices": [
                "Unrecognized merchant charge, duplicate billing, or "
                "missing refund dispute.",
            ],
            "neg_choices": [
                "Checking account balance, opening a joint account, or "
                "updating home address.",
                "Ordering an extra spare card or checking delivery "
                "tracking.",
            ],
        },
        {
            "name": "mc_bk_topup_verify", "mod": "txt",
            "pos_choices": [
                "Failed wallet top-up, identity document upload issue, or "
                "card PIN unblock.",
            ],
            "neg_choices": [
                "Routine FAQ on travel insurance, auto-convert rules, or "
                "statement export.",
                "Polite inquiry about closing an account or changing "
                "passcode.",
            ],
        },
    ],
}

R0_TRACK_B: dict[str, dict[str, Any]] = {
    "mmsd2:sarcasm": {
        "pos_choices": [
            "Sarcastic mocking caption praising disaster, irony, or "
            "absurd mismatch with photo.",
        ],
        "neg_choices": [
            "Sincere warm compliment, genuine celebration, or direct "
            "literal photo description.",
            "Plain factual news note, neutral announcement, or calm "
            "everyday post.",
        ],
    },
    "goemotions:neg7": {
        "pos_choices": [
            "Angry outrage, bitter annoyance, sharp disapproval, disgust, "
            "sadness, or embarrassment.",
        ],
        "neg_choices": [
            "Happy excitement, warm gratitude, amused laughter, or "
            "friendly praise.",
            "Calm neutral observation, polite curiosity, or balanced "
            "everyday discussion.",
        ],
    },
    "sst2:positive": {
        "pos_choices": [
            "Glowing film praise celebrating brilliant acting, witty "
            "charm, and moving cinema.",
        ],
        "neg_choices": [
            "Harsh negative pan condemning dull pacing, wooden acting, "
            "and clumsy cliches.",
            "Disappointed critique of joyless boredom, flat humor, or "
            "wasted talent.",
        ],
    },
    "ag_news:world": {
        "pos_choices": [
            "International diplomacy, foreign government, military "
            "conflict, or global summit.",
        ],
        "neg_choices": [
            "Sports match result, league standings, or athlete contract.",
            "Corporate earnings, stock market trading, or software "
            "product launch.",
        ],
    },
    "ag_news:sports": {
        "pos_choices": [
            "Athletic game victory, championship tournament, player "
            "injury, or team coach news.",
        ],
        "neg_choices": [
            "Foreign policy summit, diplomatic treaty, or election vote.",
            "Wall Street shares, corporate merger, or scientific research.",
        ],
    },
    "ag_news:business": {
        "pos_choices": [
            "Stock market rally, corporate earnings, oil prices, merger, "
            "or central bank rate.",
        ],
        "neg_choices": [
            "Football match score, tennis tournament, or Olympic medal.",
            "Armed conflict abroad, space mission, or software release.",
        ],
    },
    "ag_news:scitech": {
        "pos_choices": [
            "Software release, computer chip, internet security, space "
            "probe, or science discovery.",
        ],
        "neg_choices": [
            "Sports league game, player trade, or championship trophy.",
            "Diplomatic talks, parliament vote, or quarterly retail "
            "earnings.",
        ],
    },
    "scienceqa_mm:natural_science": {
        "pos_choices": [
            "Physics, chemistry, biology, weather, planets, ecosystems, "
            "or lab experiment.",
        ],
        "neg_choices": [
            "Geography map, historical event, civics, or economics.",
            "English grammar, vocabulary, spelling, or reading passage.",
        ],
    },
    "scienceqa_mm:social_science": {
        "pos_choices": [
            "World geography map, historical timeline, government, "
            "culture, or economics.",
        ],
        "neg_choices": [
            "Biology organism, chemistry molecule, or physics force.",
            "Grammar rule, figurative language, or literary tone.",
        ],
    },
    "scienceqa_mm:language_arts": {
        "pos_choices": [
            "English grammar, sentence revision, synonym, spelling, or "
            "reading comprehension.",
        ],
        "neg_choices": [
            "Science experiment, food web, magnet, or planet orbit.",
            "Continent map, historical figure, or civics question.",
        ],
    },
    "banking77:top10": {
        "pos_choices": [
            "Urgent card decline, lost card freeze, missing transfer, "
            "wrong charge, or pending refund.",
        ],
        "neg_choices": [
            "General FAQ on supported currencies, branch hours, or "
            "routine account settings.",
            "Casual inquiry about metal card perks, rewards points, or "
            "app profile.",
        ],
    },
}

TASKS: tuple[dict[str, Any], ...] = (
    {"id": "mmsd2", "mod": "mm", "n_cls": 2},
    {"id": "goemotions_neg7", "mod": "txt", "n_cls": 2},
    {"id": "sst2", "mod": "txt", "n_cls": 2},
    {"id": "ag_news_4way", "mod": "txt", "n_cls": 4},
    {"id": "scienceqa_mm_3way", "mod": "mm", "n_cls": 3},
    {"id": "banking77_binary", "mod": "txt", "n_cls": 2},
)
TRACK_B_TARGETS: tuple[dict[str, Any], ...] = (
    {"id": "mmsd2:sarcasm", "task": "mmsd2", "mod": "mm", "cls": None},
    {"id": "goemotions:neg7", "task": "goemotions_neg7", "mod": "txt",
     "cls": None},
    {"id": "sst2:positive", "task": "sst2", "mod": "txt", "cls": None},
    {"id": "ag_news:world", "task": "ag_news_4way", "mod": "txt", "cls": 0},
    {"id": "ag_news:sports", "task": "ag_news_4way", "mod": "txt", "cls": 1},
    {"id": "ag_news:business", "task": "ag_news_4way", "mod": "txt", "cls": 2},
    {"id": "ag_news:scitech", "task": "ag_news_4way", "mod": "txt", "cls": 3},
    {"id": "scienceqa_mm:natural_science", "task": "scienceqa_mm_3way",
     "mod": "mm", "cls": 0},
    {"id": "scienceqa_mm:social_science", "task": "scienceqa_mm_3way",
     "mod": "mm", "cls": 1},
    {"id": "scienceqa_mm:language_arts", "task": "scienceqa_mm_3way",
     "mod": "mm", "cls": 2},
    {"id": "banking77:top10", "task": "banking77_binary", "mod": "txt",
     "cls": None},
)

ACCEPTED_ROUNDS: dict[int, dict[str, Any]] = {}


def collect_round_prompts(
    track_a: dict[str, list[dict[str, Any]]],
    track_b: dict[str, dict[str, Any]],
) -> list[str]:
    """Collect deduplicated ordered prompt strings from Track A + B."""
    seen: set[str] = set()
    out: list[str] = []
    for ds_specs in track_a.values():
        for sp in ds_specs:
            for s in list(sp["pos_choices"]) + list(sp["neg_choices"]):
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    for sp in track_b.values():
        for s in list(sp["pos_choices"]) + list(sp["neg_choices"]):
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out
