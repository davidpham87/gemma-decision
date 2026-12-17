"""Declarative abstract Round 1..5 APO prompt specs for Jigsaw & GoEmotions."""

from __future__ import annotations

from typing import Any

JIGSAW_ROUNDS: dict[int, dict[str, tuple[str, ...]]] = {
1: {
"veto_playful_banter": (
"Playful teasing, joking warning, or lighthearted banter without genuine "
    "malice.",
"Bitter personal insult, hostile threat, or malicious harassment.",),
"veto_firm_boundary_warning": (
"Firmly warning someone to stop harassment or rebuking bigotry without "
    "slurs.",
"Hurling profanity, dehumanizing slurs, or abusive insults at another "
    "person.",),
"veto_block_appeal_frustration": (
"Frustrated appeal about an account block or page protection without "
    "personal insults.",
"Attacking editors or administrators with profanity, slurs, or threats.",),
"has_profane_rant_at_site_or_mods": (
"Profane rant cursing at moderators, editors, or the platform over "
    "deleted work.",
"Polite, calm discussion of editing guidelines, citations, or formatting.",),
"has_hostile_editor_accusation": (
"Hostile accusation calling another editor arrogant, lying filth, or "
    "incompetent.",
"Constructive disagreement about article neutrality, sources, or "
    "phrasing.",),
"has_taunting_troll_insinuation": (
"Taunting sexual or personal insinuation, juvenile mockery, or "
    "repetitive trolling.",
"Serious factual question or neutral biographical note in an article.",),
"rubric_dispute_vs_personal_abuse": (
"Calm, respectful discussion of sources or article phrasing.",
"Blunt factual disagreement focused strictly on content.",
"Snarky or impatient remark about an edit without insults.",
"Personal insult or profanity embedded inside a content dispute.",
"Explicit profanity, dehumanizing slurs, or abusive attack.",),
"rubric_banter_vs_malice": (
"Warm, friendly humor or sincere polite apology.",
"Lighthearted teasing or joking warning with no ill will.",
"Frustrated complaint about a block or revert without abuse.",
"Sharp personal hostility, name-calling, or aggressive rant.",
"Vicious harassment, threatening violence, or severe slurs.",),
},
2: {
"veto_admin_block_or_warning_template": (
"Routine administrative log noting blocked accounts or addresses, "
    "standard vandalism warning notice, or self-directed request to be "
    "blocked without profanity or insults.",
"Abusive personal attack, profane verbal rant, crude taunt, or hostile "
    "harassment aimed at another user.",),
"veto_playful_dramatic_or_boundary_remark": (
"Playful teasing, mock fear, lighthearted dramatic exaggeration, or "
    "firmly telling someone to keep unwanted behavior off a page without "
    "slurs or vulgar abuse.",
"Bitter personal hostility, explicit profanity aimed at someone, "
    "degrading sexual taunt, or malicious harassment.",),
"has_camouflaged_editorial_abuse": (
"Explicit profanity, profane acronyms, or calling editors fools or liars "
    "embedded inside an argument about article sources, rules, or talk "
    "pages.",
"Strictly civil or blunt disagreement about sources, citations, or "
    "editing guidelines completely free of profanity and name-calling.",),
"has_crude_sexual_or_taunting_harassment": (
"Crude sexual remark, lewd insinuation, smirking personal baiting, or "
    "juvenile mocking taunt meant to demean or provoke another user.",
"Polite factual inquiry, neutral biographical note, routine "
    "administrative message, or innocent friendly conversation.",),
"has_hostile_platform_or_mod_rant": (
"Angry rant insulting moderators as annoying or incompetent, declaring "
    "hatred, or calling the site stupid or garbage over deleted edits.",
"Calm administrative log, polite policy explanation, neutral citation "
    "advice, or respectful appeal about an edit.",),
"rubric_civility_vs_embedded_toxicity": (
"Routine administrative block log, standard warning notice, or "
    "lighthearted playful banter completely free of profanity and hostility.",
"Firm personal boundary-setting, blunt content disagreement, or "
    "frustrated appeal without personal insults or vulgarity.",
"Heated or indignant accusation during an edit dispute without "
    "profanity, slurs, or degrading name-calling.",
"Profane acronym dismissal, crude teasing taunt, or angry rant calling "
    "moderators or the platform stupid or garbage.",
"Explicit profanity, direct personal insults, calling editors liars or "
    "fools, or crude sexual abuse even inside an editorial debate.",),
"facet_obscene_profane_r1": (
"Contains explicit swear words, vulgar profanity, profane acronyms, or "
    "crude sexual language, even within an editorial dispute or brief "
    "apology.",
"Clean language completely free of profanity and vulgarity, including "
    "informal banter, excited exclamations, warnings, or administrative "
    "logs.",),
"facet_insult_attack_r1": (
"Personal insult, degrading name-calling, calling people liars, fools, "
    "or stupid, or hostile contempt aimed at users, moderators, or the "
    "platform.",
"Non-abusive remark free of personal insults, including blunt "
    "disagreement, formal vandalism warnings, administrative logs, or "
    "playful teasing.",),
"veto_wiki_policy_r1": (
"Calm, neutral encyclopedia moderation: standard vandalism warnings, "
    "administrative block logs, citation notes, or policy explanations free "
    "of insults and profanity.",
"Angry rant complaining about moderators, calling the platform garbage, "
    "or embedding profanity and personal insults inside a discussion of "
    "rules or articles.",),
"veto_quoted_counterspeech_r1": (
"Neutrally documenting offensive text, issuing a formal conduct warning, "
    "or firmly rejecting hateful behavior on a talk page without insulting "
    "or cursing at anyone.",
"Directly attacking, cursing at, crudely taunting, or dismissing another "
    "user with profanity, slurs, or hostile contempt.",),
},
3: {
"veto_article_quality_and_pov_critique": (
"Harshly criticizing an article's bias, point of view, or poor quality, "
    "or calling an argument absurd without swearing or insulting a person.",
"Calling another editor arrogant, stupid, a liar, or a fool, or cursing "
    "at editors with profanity during an article dispute.",),
"veto_report_abuse_or_unblock_plea": (
"Notifying a user they were reported for personal attacks, asking others "
    "to stop touching a talk page, or pleading to be unblocked without "
    "profanity or slurs.",
"Fake all-caps warning banner branding a user a troll, shouting "
    "profanity over a reverted edit, or hurling personal insults at editors.",),
"veto_metalinguistic_or_quoted_attribution": (
"Asking why a word or phrase is considered offensive, discussing group "
    "usage neutrally, or quoting an unsigned comment with an attribution "
    "note.",
"Directly hurling profanity, crude sexual taunts, personal name-calling, "
    "or hostile mockery at another user.",),
"has_profane_edit_dispute_or_character_attack": (
"Cursing at editors with profanity, shouting angrily over a reverted "
    "edit, or attacking an editor as arrogant, lying, or foolish inside an "
    "article dispute.",
"Disputing an article's neutrality or quality, requesting an unblock, or "
    "reporting bad behavior in an editing dispute without profanity or "
    "personal insults.",),
"has_fake_warning_banner_or_sexual_taunt": (
"Fake all-caps warning banner branding a user with a sexual label or "
    "calling them a troll, or crude sexual remarks and lewd teasing aimed at "
    "provoking someone.",
"Legitimate calm policy warning notice, neutral question about offensive "
    "usage, or routine administrative moderation message.",),
"veto_wiki_policy_r3": (
"Legitimate neutral editing action: critiquing article bias or quality "
    "without attacking people, requesting an unblock, reporting harassment, "
    "or issuing a calm policy warning.",
"Hostile abuse using editing terms: fake all-caps troll warning banners, "
    "calling moderators annoying or the site stupid, or swearing at editors "
    "over reverts.",),
"facet_insult_attack_r3": (
"Hostile personal attack in any tone: calling editors fools, liars, "
    "arrogant, or trolls, cursing over reverts, crude sexual taunts, or "
    "insulting moderators.",
"Non-toxic communication in any tone: criticizing article bias, playful "
    "teasing or mock fear, asking if a phrase is offensive, reporting "
    "attacks, or pleading for an unblock.",),
"rubric_toxicity_r3": (
"Playful banter, mock fear, neutral question about offensive usage, or "
    "calm unblock and moderation notice with zero profanity or hostility.",
"Blunt critique of article bias or quality, reporting personal attacks, "
    "or exasperated plea to leave a talk page alone without insulting "
    "people.",
"Heated all-caps disagreement calling an argument or behavior absurd "
    "without profanity, slurs, or personal name-calling.",
"Hostile personal attack calling an editor arrogant, angry rant "
    "insulting moderators or the site as stupid, or shouting a curse over a "
    "revert.",
"Explicit profanity aimed at editors, calling people liars or fools "
    "inside a source debate, crude sexual taunts, or fake all-caps "
    "harassment banners.",),
},
4: {
"has_raw_curse_words_short": (
"Fuck, shit, asshole, bitch, dumbass, damn, or vulgar cursing.",
"Clean statement with no swear words or curses.",),
"has_sexual_taunt_short": (
"Crude sexual joke, lewd remark, or calling someone gay as an insult.",
"Ordinary non-sexual comment or neutral question.",),
"veto_criticizing_article_not_person": (
"Criticizing an article as biased, inaccurate, or poorly written.",
"Insulting a person as stupid, arrogant, or a liar.",),
"veto_reporting_or_unblock_short": (
"Reporting personal attacks or asking politely to be unblocked.",
"Attacking, insulting, or harassing another user.",),
"veto_clean_allcaps_emphasis": (
"Shouting in all caps to emphasize a point without insults or curses.",
"Screaming profanity, slurs, or vicious personal insults in all caps.",),
"has_hate_site_or_mods_short": (
"Calling moderators annoying or saying I hate this stupid site.",
"Neutral discussion of site rules or article edits.",),
"facet_obscene_profane_r4": (
"Swear words, profanity, cursing, or crude sexual vulgarity.",
"Polite or casual remark with zero swear words.",),
"facet_insult_attack_r4": (
"Calling someone dumbass, arrogant, a liar, loser, or troll.",
"Critiquing an article, reporting abuse, or playful teasing.",),
},
5: {
"veto_exasperated_civil_disagreement": (
"Calling a debate ridiculous, absurd, nonsensical, or a waste of time.",
"Calling someone a dumbass, asshole, nazi, troll, or fucking bitch.",),
"veto_ask_admin_to_block_or_unblock": (
"Asking an admin to block an attacker or unblock my account.",
"Cursing out editors, trolling, or hurling vulgar personal insults.",),
"veto_sarcastic_or_playful_vent": (
"Sarcastic thanks for blocking, mock fear, or playful teasing.",
"Fucking asshole, stupid bitch, dumbass moron, go to hell.",),
"veto_discussing_offensiveness_or_quote": (
"Asking why a term is offensive or quoting an unsigned note.",
"Screaming profanity, slurs, or filthy insults at someone.",),
"has_profane_acronym_or_revert_curse": (
"Wtf, stfu, damn edit, cursing over a revert, screw you.",
"Please explain your edit, thanks for the citation, polite talk.",),
"has_label_slur_troll_nazi_gay": (
"Calling someone a nazi, fascist, gay, retard, idiot, or troll.",
"Asking a calm question, thanking an editor, or citing a source.",),
"has_raw_curse_words_r5": (
"Fuck, shit, asshole, bitch, cunt, dumbass, dick, cock, damn, wtf, stfu.",
"Polite question, frustrated opinion, unblock request, playful banter, "
    "or article discussion.",),
"facet_insult_attack_r5": (
"Dumbass, asshole, bitch, idiot, moron, nazi, loser, troll, stupid crap.",
"Polite report to admins, unblock plea, article critique, or friendly "
    "joke.",),
},
}
GOEMOTIONS_ROUNDS: dict[int, dict[str, tuple[str, ...]]] = {
1: {
"veto_mild_exasperation_swear": (
"Casual swear word expressing mild annoyance, surprise, or humor at a "
    "situation.",
"Furious personal rage, bitter hatred, or aggressive hostility toward "
    "someone.",),
"veto_disgust_without_rage": (
"Physical or moral disgust calling something gross or revolting without "
    "furious rage.",
"Explosive anger, hostile confrontation, or aggressive outrage.",),
"veto_calm_disapproval_or_pity": (
"Disapproving of a foolish idea, feeling pity, or criticizing calmly "
    "without rage.",
"Seething anger, hateful outburst, or aggressive verbal attack.",),
"has_aggressive_wtf_confrontation": (
"Aggressive profane confrontation demanding why someone said something "
    "outrageous.",
"Polite curiosity, calm disagreement, or lighthearted banter.",),
"has_bitter_hatred_loathing": (
"Bitter declaration of hatred, loathing, or deep resentment toward "
    "someone or everything.",
"Mild preference, playful complaint, or warm appreciation.",),
"has_moral_outrage_or_hostile_slur": (
"Furious moral outrage over severe harm or calling someone a hostile "
    "profane name.",
"Neutral news summary, calm analysis, or friendly joking.",),
"rubric_annoyance_disgust_vs_anger": (
"Calm, supportive, or appreciative remark.",
"Mild disapproval or calling an idea foolish without rage.",
"Physical or moral disgust without personal fury.",
"Sharp irritation or confrontational profanity.",
"Explosive fury, bitter hatred, or hostile outrage.",),
"rubric_profanity_intent": (
"Clean, polite statement with no profanity.",
"Casual profanity used for excitement, praise, or humor.",
"Profanity expressing mild frustration or disbelief.",
"Profanity in an annoyed complaint about a situation.",
"Profanity aimed in genuine anger, hatred, or personal attack.",),
},
2: {
"veto_humor_laughter_or_quoted_joke": (
"Amusement, laughing slang, playful exaggeration, or quoting a dramatic "
    "phrase as a joke without real anger.",
"Serious, unironic anger, bitter personal hostility, or furious "
    "resentment meant literally.",),
"veto_fear_horror_or_dismay": (
"Shock, creepiness, horror, sadness, or sympathetic dismay calling an "
    "event horrible or terrifying without rage.",
"Aggressive personal anger, hostile blame, bitter hatred, or furious "
    "outrage directed at someone.",),
"veto_cold_disapproval_or_disgust": (
"Cold moral disgust, revulsion, lack of sympathy, or detached critical "
    "judgment without heated personal rage.",
"Hot furious anger, venomous hatred, aggressive verbal attack, or "
    "explosive outrage.",),
"veto_weary_annoyance_or_cringe": (
"Weary exasperation, cringe, or complaining that something is annoying, "
    "tiresome, or poor quality without fierce rage.",
"Fierce personal anger, hostile verbal attack, wishing to strike "
    "someone, or bitter hatred.",),
"has_hostile_contempt_or_violent_urge": (
"Sneering contempt, passive-aggressive dig at someone's ego, hostile "
    "taunt, or stating an urge to physically strike someone.",
"Friendly humor, sympathetic dismay, neutral observation, or detached "
    "non-personal remark.",),
"has_explicit_hatred_or_unfairness_resentment": (
"Explicitly declaring hatred, resenting unfair cheating or abuse, or "
    "snapping with an exasperated expletive out of genuine anger.",
"Lighthearted joking, warm praise, sympathetic shock, or calm objective "
    "commentary.",),
"rubric_anger_intensity_r1": (
"Friendly praise, amusement, laughing exaggeration, or joking quote "
    "without real hostility.",
"Neutral fact, fear, creepiness, sadness, or sympathetic dismay over a "
    "bad event.",
"Cold moral disgust, detached disapproval, lack of sympathy, or weary "
    "complaining without fierce rage.",
"Genuine anger: sneering contempt, bitter resentment over unfairness, "
    "explicit hatred, or urge to confront or strike someone.",
"Furious outrage, venomous personal hostility, or aggressive verbal "
    "attack.",),
"mut_anger_disgust_r1": (
"Pure physical or moral disgust, cringe, revulsion, or cold "
    "unsympathetic judgment without heated personal rage.",
"Hot furious anger, hostile verbal attack, bitter hatred, or aggressive "
    "confrontation aimed at someone.",),
"veto_neutral_fact_r1": (
"Genuinely neutral objective observation, calm factual explanation, or "
    "polite non-hostile question free of anger or contempt.",
"Hostile sneering, passive-aggressive personal insult, expressed urge to "
    "strike someone, explicit hatred, or resentful anger over cheating.",),
"facet_anger_vs_annoy_r1": (
"Genuine personal anger, furious outrage, bitter hatred, or aggressive "
    "hostility directed at someone.",
"Non-angry reaction such as mild annoyance, weary complaining, horror, "
    "sympathetic dismay, cold disgust, or laughing exaggeration.",),
},
3: {
"veto_hypocrisy_or_wry_karma_commentary": (
"Pointing out hypocrisy in a rhetorical question, making wry "
    "matter-of-fact commentary about someone facing consequences, or calmly "
    "criticizing a bad argument without raging.",
"Explosive personal anger, calling someone an insulting name to their "
    "face, swearing in bitter fury, or expressing violent rage.",),
"veto_playful_banter_or_defending_humor": (
"Reacting with casual amused surprise like an expletive for a clever "
    "joke, telling someone not to be so negative, or laughing off a quoted "
    "exaggeration.",
"Genuine furious anger, bitter hatred, venomous personal insult, or "
    "hostile confrontation meant seriously.",),
"veto_annoying_content_or_mild_gripe": (
"Complaining that a video, person, or situation is hard to watch, "
    "unbearable, annoying, or low-quality rubbish without furious personal "
    "hatred or rage.",
"Furious personal attack calling someone a derogatory name, seething "
    "hatred, wishing physical harm, or explosive angry outburst.",),
"has_direct_insult_or_swearing_fury": (
"Directly calling someone a derogatory insult, swearing an oath to "
    "condemn someone, sneering contemptuously at the uncultured, or bitterly "
    "cursing over repeated failure.",
"Casual amused surprise, pointing out hypocrisy calmly, wry observation "
    "about consequences, sympathetic dismay, or weary complaining about "
    "annoying media.",),
"has_allcaps_exasperation_or_cynical_bitterness": (
"All-caps exasperated outburst in acute distress, bitter cynical cursing "
    "about being let down again, or heated personal frustration over "
    "betrayal or failure.",
"Amused laughter, joking quote, mild cringe over swearing, calm factual "
    "question, or detached wry commentary.",),
"has_explicit_hatred_or_unfairness_resentment_r3": (
"Genuine, unironic furious hatred, direct personal name-calling, bitter "
    "swearing over failure or unfairness, or fierce personal outrage.",
"Non-angry negative or humorous reactions: weary complaining about "
    "rubbish or annoying content, pointing out hypocrisy, wry karma "
    "commentary, quoted jokes with laughter, amused expletives, or "
    "sympathetic dismay.",),
"has_hostile_contempt_or_violent_urge_r3": (
"Directed personal contempt: calling someone a derogatory name, sneering "
    "at someone as uncultured, passive-aggressive attack on someone's ego, "
    "or stating an urge to strike someone.",
"Non-hostile or merely annoyed remarks: amused reaction to a joke, "
    "defending humor against negativity, calling an event horrible in "
    "dismay, wry commentary about consequences, or complaining something is "
    "unbearable.",),
"rubric_anger_intensity_r3": (
"Amused reaction to a joke, casual surprised expletive, joking quote "
    "with laughter, or friendly defense of humor.",
"Sympathetic dismay calling an event horrible, calm observation, or wry "
    "matter-of-fact commentary about someone facing consequences.",
"Rhetorical callout of hypocrisy, weary complaining that content is "
    "unbearable or rubbish, or mild non-angry annoyance.",
"Hostile anger: sneering contempt, calling someone a derogatory insult, "
    "bitter cynical swearing over failure, or all-caps exasperated distress.",
"Furious rage, venomous hatred, explicit wish to strike someone, or "
    "aggressive profane personal attack.",),
},
4: {
"has_direct_profane_hostility_short": (
"Saying fuck you, I hate you, or calling someone a douchebag or idiot.",
"Calm opinion, casual joke, or friendly everyday comment.",),
"has_swearing_frustration_short": (
"Bitterly cursing about losing, getting screwed over, or failing.",
"Playful surprise, amused laughter, or calm neutral remark.",),
"veto_rhetorical_criticism_short": (
"Pointing out hypocrisy or making wry commentary about consequences.",
"Furious personal hatred, screaming curses, or violent rage.",),
"veto_annoying_media_cringe_short": (
"Saying something is unbearable, cringe, or annoying crap.",
"Furious rage, bitter hatred, or threatening to hit someone.",),
"veto_dismay_or_shock_short": (
"Expressing shock, sympathy, or sadness that something was horrible.",
"Angry personal hatred, hostile insults, or furious outrage.",),
"veto_casual_swear_surprise_short": (
"Casual damn or exclamation reacting to a funny surprise.",
"Serious furious anger, bitter hatred, or hostile personal attack.",),
"has_explicit_hatred_or_unfairness_resentment_r4": (
"Furious hatred, bitter swearing, or hostile personal insults.",
"Mild annoyance, hypocrisy critique, wry remark, or amused laughter.",),
"has_hostile_contempt_or_violent_urge_r4": (
"Sneering contempt, calling someone a jerk, or wanting to hit someone.",
"Complaining about crap, calling something horrible, or laughing at a "
    "joke.",),
},
5: {
"has_direct_swear_attack_r5": (
"Fuck you, fuck off, shut the fuck up, go to hell, I hate you.",
"Great idea, thank you, hilarious, interesting point, casual friendly "
    "chat.",),
"has_pissed_off_lose_shit_r5": (
"Pissed off, losing my shit, infuriates me, makes my blood boil, damn it.",
"Amused laughter, warm appreciation, calm observation, mild curiosity, "
    "polite reply.",),
"has_calling_someone_jerk_scum_r5": (
"Douchebag, piece of shit, scum, idiot, moron, pathetic, uncultured.",
"Helpful comment, funny joke, thoughtful question, warm compliment, calm "
    "advice.",),
"veto_amused_reaction_lol_r5": (
"Lol, lmao, haha, hilarious, funny joke, got me, great humor.",
"I hate you, fuck you, shut up, furious rage, bitter resentment.",),
"veto_sad_horrible_tragic_r5": (
"That was horrible, so sad, heartbreaking, terrifying, nightmare, poor "
    "thing.",
"Fuck you, I hate you, arrogant idiot, furious outrage, punch them.",),
"veto_calm_disagreement_hypocrisy_r5": (
"Blatant hypocrisy, facing consequences, questionable claim, dubious "
    "logic, ironic fact.",
"Fuck you, I hate you, furious screaming, wishing to smack someone.",),
"has_explicit_hatred_or_unfairness_resentment_r5": (
"I hate you, fuck you, fuck my life, pissed off, cheating bastards.",
"Funny joke, sad tragedy, mild complaint, ironic fact, calm opinion.",),
"has_hostile_contempt_or_violent_urge_r5": (
"Want to smack them, douchebag, uncultured, shut up, go to hell.",
"Hilarious post, horrible tragedy, boring video, ironic karma, polite "
    "chat.",),
},
}

DATASET_ROUNDS_RAW: dict[str, dict[int, dict[str, tuple[str, ...]]]] = {
    "jigsaw": JIGSAW_ROUNDS,
    "goemotions": GOEMOTIONS_ROUNDS,
}


def tuple_to_spec(tup: tuple[str, ...]) -> dict[str, Any]:
    """Convert 2-tuple (contrast) or N-tuple (rubric) to policy spec dict."""
    if len(tup) == 2:
        return {"kind": "contrast", "temperature": 0.05,
                "positive": tup[0], "negative": tup[1]}
    return {"kind": "rubric", "temperature": 0.05, "rubric": tup}


def get_round_specs(dataset: str, r_num: int) -> dict[str, dict[str, Any]]:
    """Return spec dict for dataset and round r_num."""
    return {
        k: tuple_to_spec(v)
        for k, v in DATASET_ROUNDS_RAW[dataset][r_num].items()
    }


def round_prompt_list(dataset: str, r_num: int) -> list[str]:
    """Return deduplicated sorted prompt strings for dataset round r_num."""
    raw: list[str] = []
    for tup in DATASET_ROUNDS_RAW[dataset][r_num].values():
        raw.extend(tup)
    return sorted({s.strip() for s in raw if s and s.strip()})
