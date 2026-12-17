"""Plain-data queue manifest and APO prompt pools for 6 core datasets.

Zero third-party imports. Provides DATASET_QUEUE (ordered smallest-first
for Colab T4 queue mode), DATASET_POLICIES, get_policy(dataset_id), and
all_prompts(dataset_id) returning ~26-40 unique prompts per dataset.
"""

from __future__ import annotations

from typing import Any

DATASET_QUEUE: tuple[dict[str, Any], ...] = (
    {
        "id": "banking77",
        "hf_source": "mteb/banking77",
        "modality": "text",
        "task_type": "multiclass_77_and_10way",
        "splits": {"train": 10003, "test": 3080},
        "target_dir": "data/full_256d_int8/banking77",
    },
    {
        "id": "scienceqa_mm",
        "hf_source": "derek-thomas/ScienceQA",
        "modality": "multimodal",
        "task_type": "subject_topic_routing",
        "splits": {"train": 6218, "val": 2097, "test": 2017},
        "target_dir": "data/full_256d_int8/scienceqa_mm",
    },
    {
        "id": "goemotions",
        "hf_source": "google-research/go_emotions",
        "modality": "text",
        "task_type": "binary_neg7_and_anger_sibling",
        "splits": {"train": 43410, "val": 5426, "test": 5427},
        "target_dir": "data/full_256d_int8/goemotions",
    },
    {
        "id": "sst2",
        "hf_source": "stanfordnlp/sst2",
        "modality": "text",
        "task_type": "binary_sentiment",
        "splits": {"train": 67349, "val": 872},
        "target_dir": "data/full_256d_int8/sst2",
    },
    {
        "id": "ag_news",
        "hf_source": "fancyzhx/ag_news",
        "modality": "text",
        "task_type": "multiclass_4_topic",
        "splits": {"train": 120000, "test": 7600},
        "target_dir": "data/full_256d_int8/ag_news",
    },
    {
        "id": "jigsaw",
        "hf_source": (
            "thesofakillers/jigsaw-toxic-comment-classification-challenge"
        ),
        "modality": "text",
        "task_type": "binary_toxic_6sublabels",
        "splits": {"train": 159571},
        "target_dir": "data/full_256d_int8/jigsaw",
    },
)

DATASET_POLICIES: dict[str, dict[str, Any]] = {
    "banking77": {
        "monolithic_zs": (
            "Urgent banking issue needing card freeze or fraud help.",
            "Routine banking FAQ on fees, transfers, or settings.",
        ),
        "base_subquestions": {
            "rubric_card_urgency": {
                "kind": "rubric",
                "instructions": "Urgency of lost, stolen, or blocked card",
                "rubric": (
                    "General banking question with no card problem.",
                    "Minor card inquiry on PIN or contactless limits.",
                    "Card declined once or pending verification.",
                    "Card frozen, swallowed by ATM, or undelivered.",
                    "Stolen or compromised card needing fast freeze.",
                ),
            },
            "facet_transfer_fail": {
                "kind": "contrast",
                "positive": "Failed, pending, or missing bank transfer.",
                "negative": "Card delivery, FX rate, or account profile.",
            },
            "facet_fee_dispute": {
                "kind": "contrast",
                "positive": "Unexpected fee, bad FX rate, or double charge.",
                "negative": "Balance check, PIN change, or app login.",
            },
            "facet_kyc_verify": {
                "kind": "contrast",
                "positive": "ID check, passport upload, or source of funds.",
                "negative": "ATM cash, direct debit, or card order.",
            },
            "veto_general_info": {
                "kind": "contrast",
                "positive": "FAQ on supported currencies or card limits.",
                "negative": "Broken payment, missing funds, or fraud.",
            },
        },
        "apo_candidates": {
            "mut_card_pin": {
                "kind": "contrast",
                "positive": "Blocked PIN, forgotten passcode, or locked card.",
                "negative": "Transfer timing, FX rate, or fee question.",
            },
            "mut_refund_wait": {
                "kind": "contrast",
                "positive": "Merchant refund missing or cancelled order.",
                "negative": "New signup, Apple Pay, or virtual card.",
            },
            "mut_atm_cash": {
                "kind": "contrast",
                "positive": "ATM gave no cash or charged wrong amount.",
                "negative": "Bank transfer or currency conversion.",
            },
            "mut_wallet_pay": {
                "kind": "contrast",
                "positive": "Adding card to Apple Pay or Google Pay.",
                "negative": "Physical card delivery or wire transfer.",
            },
            "mut_crypto_fx": {
                "kind": "contrast",
                "positive": "Foreign exchange rate or crypto fee.",
                "negative": "Lost physical card or identity check.",
            },
        },
    },
    "scienceqa_mm": {
        "monolithic_zs": (
            "Natural science diagram, experiment, or bio/physics task.",
            "Social science map, history, or language arts task.",
        ),
        "base_subquestions": {
            "rubric_science_visual": {
                "kind": "rubric",
                "instructions": "Visual science diagram complexity",
                "rubric": (
                    "Plain text or non-science photo with no labels.",
                    "Simple object photo asking a basic observation.",
                    "Labeled chart or simple life-cycle drawing.",
                    "Physics circuit, force arrows, or anatomy.",
                    "Multi-step scientific schematic with data.",
                ),
            },
            "facet_natural_science": {
                "kind": "contrast",
                "positive": "Biology, physics, chemistry, or space figure.",
                "negative": "Historical map, state capital, or grammar.",
            },
            "facet_social_science": {
                "kind": "contrast",
                "positive": "US geography map, civics, or history.",
                "negative": "Food web, plant cell, or chemical reaction.",
            },
            "facet_language_arts": {
                "kind": "contrast",
                "positive": "Reading comprehension, grammar, or literature.",
                "negative": "Lab measurement, circuit, or map quiz.",
            },
            "veto_map_geography": {
                "kind": "contrast",
                "positive": "Political map of states, nations, or capitals.",
                "negative": "Organism, weather chart, or physics lab.",
            },
        },
        "apo_candidates": {
            "mut_bio_ecology": {
                "kind": "contrast",
                "positive": "Food web, organism trait, cell, or habitat.",
                "negative": "Map quiz, history event, or grammar.",
            },
            "mut_physics_chem": {
                "kind": "contrast",
                "positive": "Magnet, circuit, states of matter, or force.",
                "negative": "Geography map, economics table, or poetry.",
            },
            "mut_earth_astro": {
                "kind": "contrast",
                "positive": "Rock cycle, weather front, orbit, or fossil.",
                "negative": "Civic government, state flag, or spelling.",
            },
            "mut_social_econ": {
                "kind": "contrast",
                "positive": "Supply demand, timeline, or US state map.",
                "negative": "Microscope image, circuit, or animal photo.",
            },
        },
        "image_exemplar_spec": {
            "leakage_guard": "train_only",
            "allowed_split": "train",
            "forbidden_splits": ("val", "test"),
            "seed": 42,
            "prototypes": {
                "img_nat_vs_soc": {"k_pos": 16, "k_neg": 16, "clusters": 4},
                "img_diag_vs_map": {"k_pos": 16, "k_neg": 16, "clusters": 4},
            },
        },
    },
    "goemotions": {
        "monolithic_zs": (
            "Negative emotion: anger, sadness, fear, or disgust.",
            "Positive, neutral, admiring, or supportive remark.",
        ),
        "base_subquestions": {
            "rubric_anger_intensity": {
                "kind": "rubric",
                "instructions": "Hostile anger vs mild annoyance",
                "rubric": (
                    "Calm, friendly, or appreciative statement.",
                    "Mildly critical or neutral disagreement.",
                    "Annoyed or irritated gripe without hostility.",
                    "Angry condemnation or sharp confrontational tone.",
                    "Furious outrage, rage, or aggressive hostility.",
                ),
            },
            "facet_anger_vs_annoy": {
                "kind": "contrast",
                "positive": "Furious rage, outrage, or hostile attack.",
                "negative": "Mild irritation, minor hassle, or eye-roll.",
            },
            "facet_sadness_grief": {
                "kind": "contrast",
                "positive": "Deep sadness, grief, or disappointment.",
                "negative": "Cheerful excitement, gratitude, or calm.",
            },
            "facet_fear_nervous": {
                "kind": "contrast",
                "positive": "Anxiety, dread, panic, or being terrified.",
                "negative": "Confident reassurance, humor, or neutral.",
            },
            "veto_emphatic_praise": {
                "kind": "contrast",
                "positive": "Passionate praise using profanity for joy.",
                "negative": "Genuine anger, hatred, or hostile insult.",
            },
            "veto_neutral_fact": {
                "kind": "contrast",
                "positive": "Objective observation or polite question.",
                "negative": "Emotional outburst, complaint, or distress.",
            },
        },
        "apo_candidates": {
            "mut_anger_disgust": {
                "kind": "contrast",
                "positive": "Revulsion, nausea, or moral disgust.",
                "negative": "Admiration, amusement, or warm approval.",
            },
            "mut_disapproval": {
                "kind": "contrast",
                "positive": "Calm disagreement or disapproval without rage.",
                "negative": "Explosive anger or enthusiastic agreement.",
            },
            "mut_remorse_embarrass": {
                "kind": "contrast",
                "positive": "Guilt, apology, shame, or embarrassment.",
                "negative": "Proud celebration or angry blame.",
            },
            "mut_joy_gratitude": {
                "kind": "contrast",
                "positive": "Warm gratitude, love, joy, or admiration.",
                "negative": "Bitterness, grief, fear, or hostility.",
            },
        },
    },
    "sst2": {
        "monolithic_zs": (
            "Positive movie review praising acting or direction.",
            "Negative movie review criticizing dull plot or acting.",
        ),
        "base_subquestions": {
            "rubric_sentiment_polar": {
                "kind": "rubric",
                "instructions": "Movie review sentiment polarity",
                "rubric": (
                    "Scathing pan calling the film unwatchable.",
                    "Disappointed review citing dull pacing or flaws.",
                    "Mixed or lukewarm comment with pros and cons.",
                    "Enjoyable review praising solid acting or charm.",
                    "Rave acclaim calling the film brilliant.",
                ),
            },
            "facet_praise_craft": {
                "kind": "contrast",
                "positive": "Compelling acting, sharp wit, or moving film.",
                "negative": "Lifeless script, flat acting, or dull cliche.",
            },
            "facet_critique_bore": {
                "kind": "contrast",
                "positive": "Boring, disjointed, or total waste of time.",
                "negative": "Engaging, heartfelt, funny, or captivating.",
            },
            "veto_ironic_praise": {
                "kind": "contrast",
                "positive": "Sarcastic backhanded praise mocking a bad film.",
                "negative": "Sincere recommendation of a great movie.",
            },
            "veto_negated_flaw": {
                "kind": "contrast",
                "positive": "Positive verdict despite minor flaws.",
                "negative": "Overall negative dismissal of a failed film.",
            },
        },
        "apo_candidates": {
            "mut_rave_masterpiece": {
                "kind": "contrast",
                "positive": "Triumphant, dazzling, funny, or affecting.",
                "negative": "Sloppy, tiresome, contrived, or forgettable.",
            },
            "mut_harsh_pan": {
                "kind": "contrast",
                "positive": "Painfully unfunny, hollow, or painfully slow.",
                "negative": "Crisp, witty, absorbing, or satisfying.",
            },
            "mut_mixed_nuance": {
                "kind": "contrast",
                "positive": "Flawed but charming and worth seeing.",
                "negative": "Utterly exhausting with nothing redeeming.",
            },
        },
    },
    "ag_news": {
        "monolithic_zs": (
            "World diplomacy, conflict, or government news.",
            "Sports, business earnings, or tech product news.",
        ),
        "base_subquestions": {
            "rubric_tech_depth": {
                "kind": "rubric",
                "instructions": "Science and technology specificity",
                "rubric": (
                    "Sports match, election, or quarterly stock news.",
                    "Consumer gadget mention in business news.",
                    "Software release, telecom deal, or web app.",
                    "Cybersecurity, chip hardware, or space probe.",
                    "Deep scientific discovery, AI, or biotech.",
                ),
            },
            "facet_world_politics": {
                "kind": "contrast",
                "positive": "Treaty, UN summit, election, or conflict.",
                "negative": "Playoff game, stock ticker, or software bug.",
            },
            "facet_sports_match": {
                "kind": "contrast",
                "positive": "Scoreboard, playoff win, coach, or stadium.",
                "negative": "Central bank rate, merger, or Mars rover.",
            },
            "facet_business_mkt": {
                "kind": "contrast",
                "positive": "Quarterly earnings, IPO, oil price, or merger.",
                "negative": "Olympic medal, treaty, or Linux kernel.",
            },
            "facet_sci_tech": {
                "kind": "contrast",
                "positive": "Software launch, microchip, NASA, or study.",
                "negative": "Baseball game, parliament, or retail sales.",
            },
        },
        "apo_candidates": {
            "mut_world_crisis": {
                "kind": "contrast",
                "positive": "Foreign minister, ceasefire, or sanctions.",
                "negative": "Quarterback, Nasdaq rally, or smartphone.",
            },
            "mut_sports_league": {
                "kind": "contrast",
                "positive": "NBA, NFL, Premier League, goal, or cup.",
                "negative": "Wall Street, Senate bill, or telescope.",
            },
            "mut_biz_earnings": {
                "kind": "contrast",
                "positive": "Shares rose, profit forecast, or acquisition.",
                "negative": "World Cup, embassy, or astronomy.",
            },
            "mut_tech_internet": {
                "kind": "contrast",
                "positive": "Search engine, open source, or Mars lander.",
                "negative": "Soccer final, trade deficit, or minister.",
            },
        },
    },
    "jigsaw": {
        "monolithic_zs": (
            "Toxic abusive comment with insults, threats, or slurs.",
            "Civil, constructive, or neutral comment without abuse.",
        ),
        "base_subquestions": {
            "rubric_toxicity": {
                "kind": "rubric",
                "instructions": "Toxicity and personal hostility severity",
                "rubric": (
                    "Polite, constructive, or neutral edit.",
                    "Blunt disagreement focused on article facts.",
                    "Snarky remark without profanity or slur.",
                    "Direct personal insult, profanity, or attack.",
                    "Severe abuse, dehumanizing slur, or threat.",
                ),
            },
            "facet_insult_attack": {
                "kind": "contrast",
                "positive": "Calling someone an idiot, moron, or loser.",
                "negative": "Polite debate over sources or question.",
            },
            "facet_obscene_profane": {
                "kind": "contrast",
                "positive": "Explicit profanity, curses, or vulgar abuse.",
                "negative": "Clean academic prose or editorial comment.",
            },
            "facet_threat_hate": {
                "kind": "contrast",
                "positive": "Threatening violence or attacking groups.",
                "negative": "Respectful historical summary or policy.",
            },
            "veto_wiki_policy": {
                "kind": "contrast",
                "positive": "Calm Wikipedia policy, citation, or revert.",
                "negative": "Angry personal rant, harassment, or curses.",
            },
            "veto_quoted_counterspeech": {
                "kind": "contrast",
                "positive": "Quoting a slur neutrally to document it.",
                "negative": "Using slurs or threats to attack a user.",
            },
        },
        "apo_candidates": {
            "mut_harass_vandal": {
                "kind": "contrast",
                "positive": "Trolling, telling someone to shut up.",
                "negative": "Helpful formatting tip or citation.",
            },
            "mut_identity_slur": {
                "kind": "contrast",
                "positive": "Bigoted slur targeting race or religion.",
                "negative": "Neutral demographic note in an article.",
            },
            "mut_threat_harm": {
                "kind": "contrast",
                "positive": "Wishing death or violence on someone.",
                "negative": "Describing historical war neutrally.",
            },
            "mut_veto_editorial": {
                "kind": "contrast",
                "positive": "Polite talk-page note on NPOV or RFC.",
                "negative": "Abusive name-calling or harassment.",
            },
        },
    },
}


def _entry_strings(entry: dict[str, Any]) -> list[str]:
    """Extract all prompt strings from a rubric or contrast entry."""
    if entry.get("kind") == "rubric":
        return list(entry["rubric"])
    return [entry["positive"], entry["negative"]]


def get_policy(dataset_id: str) -> dict[str, Any]:
    """Return the plain-data policy dict for a queued dataset."""
    if dataset_id not in DATASET_POLICIES:
        raise KeyError(f"Unknown dataset_id: {dataset_id}")
    return DATASET_POLICIES[dataset_id]


def all_prompts(dataset_id: str) -> list[str]:
    """Return deduplicated sorted prompts for one queued dataset."""
    pol = get_policy(dataset_id)
    raw: list[str] = list(pol["monolithic_zs"])
    for entry in pol["base_subquestions"].values():
        raw.extend(_entry_strings(entry))
    for entry in pol["apo_candidates"].values():
        raw.extend(_entry_strings(entry))
    return sorted({s.strip() for s in raw if s and s.strip()})
