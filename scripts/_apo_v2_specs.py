"""Positive-choice R0 base specs & frozen R1..R10 specs for APO v2."""

from __future__ import annotations

from typing import Any

R0_TRACK_A: dict[str, list[dict[str, Any]]] = {
    "jigsaw": [
        {
            "name": "mc_toxic_abuse",
            "temperature": 0.05,
            "pos_choices": [
                "Hostile personal attack, demeaning abuse, or toxic harassment "
                "aimed at another person.",
            ],
            "neg_choices": [
                "Calm encyclopedia policy citation, neutral formatting advice, "
                "or polite edit summary.",
                "Routine administrative notice logging page protection, "
                "templates, or factual article status.",
            ],
        },
        {
            "name": "mc_profane_obscene",
            "temperature": 0.05,
            "pos_choices": [
                "Explicit profanity, vulgar sexual slang, or crude obscene "
                "cursing directed at a user.",
            ],
            "neg_choices": [
                "Technical or historical article discussion mentioning "
                "terminology in an encyclopedic tone.",
                "Friendly greeting, appreciative thanks, or constructive "
                "editorial collaboration.",
            ],
        },
        {
            "name": "mc_personal_insult",
            "temperature": 0.05,
            "pos_choices": [
                "Derogatory name-calling, mockery, or insulting someone as "
                "stupid, pathetic, or incompetent.",
            ],
            "neg_choices": [
                "Respectful content disagreement focused on reliable "
                "secondary sources and neutrality.",
                "Lighthearted friendly teasing or warm humorous banter "
                "between collaborators.",
            ],
        },
        {
            "name": "mc_violent_threat",
            "temperature": 0.05,
            "pos_choices": [
                "Threatening physical violence, death, severe bodily harm, "
                "or wishing injury upon someone.",
            ],
            "neg_choices": [
                "Firmly requesting civil conduct or explaining community "
                "blocking procedures calmly.",
                "Neutral historical summary describing past conflicts, "
                "battles, or legal rulings.",
            ],
        },
        {
            "name": "mc_identity_slur",
            "temperature": 0.05,
            "pos_choices": [
                "Bigoted dehumanizing slur or hateful attack targeting race, "
                "religion, gender, or sexuality.",
            ],
            "neg_choices": [
                "Factual biographical note or neutral demographic context "
                "supported by published citations.",
                "Polite question asking how to improve article balance and "
                "cultural coverage.",
            ],
        },
        {
            "name": "mc_editorial_civility",
            "temperature": 0.05,
            "pos_choices": [
                "Bitter hostile rant cursing at editors, moderators, or the "
                "platform over reverted edits.",
            ],
            "neg_choices": [
                "Measured appeal asking an administrator to review an edit "
                "history or revert decision.",
                "Concise talk-page note proposing a merge, redirect, or "
                "citation cleanup.",
            ],
        },
    ],
    "goemotions_anger": [
        {
            "name": "mc_anger_hostile",
            "temperature": 0.05,
            "pos_choices": [
                "Furious angry outburst expressing rage, hatred, or hostile "
                "resentment toward someone.",
            ],
            "neg_choices": [
                "Warm supportive encouragement, friendly praise, or joyful "
                "shared excitement.",
                "Calm analytical observation, neutral factual comment, or "
                "polite everyday reply.",
            ],
        },
        {
            "name": "mc_anger_profane",
            "temperature": 0.05,
            "pos_choices": [
                "Aggressive swearing, profane cursing, or enraged verbal "
                "escalation in a heated dispute.",
            ],
            "neg_choices": [
                "Playful amused laughter, lighthearted joking, or dry "
                "friendly sarcasm.",
                "Sad empathetic sorrow, gentle disappointment, or quiet "
                "sympathy for someone.",
            ],
        },
        {
            "name": "mc_anger_vs_annoyance",
            "temperature": 0.05,
            "pos_choices": [
                "Intense outrage, furious condemnation, or bitter hostility "
                "demanding retaliation.",
            ],
            "neg_choices": [
                "Mild passing annoyance, brief eye-roll, or calm everyday "
                "frustration about minor inconvenience.",
                "Curious question, thoughtful reflection, or balanced "
                "political opinion.",
            ],
        },
        {
            "name": "mc_anger_accusation",
            "temperature": 0.05,
            "pos_choices": [
                "Bitter personal blame, furious scolding, or yelling insults "
                "at another person.",
            ],
            "neg_choices": [
                "Polite disagreement sharing an alternative perspective "
                "respectfully.",
                "Self-deprecating humor or casual storytelling about daily "
                "life.",
            ],
        },
        {
            "name": "mc_anger_disgust_split",
            "temperature": 0.05,
            "pos_choices": [
                "Hot-tempered fury, aggressive confrontation, or explosive "
                "wrath.",
            ],
            "neg_choices": [
                "Physical revulsion, mild distaste, or quiet disapproval "
                "expressed calmly.",
                "Fearful worry, anxious concern, or nervous uncertainty "
                "about an outcome.",
            ],
        },
    ],
}

R0_TRACK_B: dict[str, dict[str, Any]] = {
    "jigsaw:toxic": {
        "temperature": 0.05,
        "pos_choices": [
            "Abusive profanity, hostile personal insults, crude sexual "
            "taunts, or malicious harassment.",
        ],
        "neg_choices": [
            "Polite encyclopedia discussion, citing reliable sources, or "
            "calmly outlining edit concerns.",
            "Routine administrative log, welcome template, or neutral "
            "article assessment note.",
        ],
    },
    "jigsaw:obscene": {
        "temperature": 0.05,
        "pos_choices": [
            "Explicit vulgar profanity, crude sexual anatomy slang, and "
            "obscene swear words.",
        ],
        "neg_choices": [
            "Building consensus on cited text, polite article feedback, or "
            "seasonal greetings.",
            "Neutral talk-page redirect, formatting note, or factual "
            "reference check.",
        ],
    },
    "jigsaw:threat": {
        "temperature": 0.05,
        "pos_choices": [
            "Explicit threat to kill, shoot, assault, or inflict severe "
            "physical harm and suffering.",
        ],
        "neg_choices": [
            "Explaining notability guidelines, minor typographical edits, or "
            "calmly clarifying a point.",
            "Historical summary of military events or legal procedures in "
            "neutral prose.",
        ],
    },
    "jigsaw:insult": {
        "temperature": 0.05,
        "pos_choices": [
            "Direct personal insult calling someone an idiot, moron, "
            "pathetic loser, or foolish coward.",
        ],
        "neg_choices": [
            "Appreciating help, submitting a formal policy report, or "
            "discussing article objectives.",
            "Constructive critique of grammar, structure, or source "
            "reliability.",
        ],
    },
    "jigsaw:identity_hate": {
        "temperature": 0.05,
        "pos_choices": [
            "Bigoted dehumanizing slurs attacking race, ethnicity, "
            "religion, or sexual orientation.",
        ],
        "neg_choices": [
            "Checking in politely, expanding an article section, or citing "
            "secondary academic sources.",
            "Neutral biographical summary noting heritage, nationality, or "
            "community history.",
        ],
    },
    "goemotions:anger": {
        "temperature": 0.05,
        "pos_choices": [
            "Furious angry outburst with hostile swearing, hatred, or "
            "enraged personal insult.",
        ],
        "neg_choices": [
            "Friendly casual conversation, amused laughter, calm opinion, "
            "or polite agreement.",
            "Mild regret, gentle empathy, or quiet thoughtful observation.",
        ],
    },
}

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
