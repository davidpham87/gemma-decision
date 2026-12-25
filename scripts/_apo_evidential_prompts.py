"""In-domain, strictly affirmative `irrel` (insufficient / neutral) prompt banks.

All prompts target genuine in-domain applicability gaps for each dataset while
preserving zero negation tokens (verified by `check_positive_choice_lint`) so
EmbeddingGemma 2 produces clean 3-way Subjective Logic (b, d, u) simplexes.
"""

from __future__ import annotations

IN_DOMAIN_IRREL_PROMPTS: dict[str, tuple[str, ...]] = {
    "thruvislies_covid19": (
        "General public health announcement banner displaying text guidance, phone numbers, or vaccination clinic hours",
        "Portrait photograph of a spokesperson, hospital interior, or laboratory equipment during a pandemic briefing",
        "Casual social commentary sharing personal pandemic reflections or everyday schedule updates",
    ),
    "crisismmd": (
        "Promotional graphic banner, fundraising logo, hashtag campaign card, or digital awareness flyer with stylized typography",
        "General prayer, emotional sympathy message, or broad political opinion commenting on disaster response",
        "Everyday indoor portrait, casual selfie, weather map icon, or routine lifestyle snapshot",
    ),
    "shopify_product_catalogue": (
        "Digital gift card, downloadable software license, online subscription plan, or virtual service voucher",
        "Neutral product sizing guide, color swatch grid, ingredient chart, or typographic brand logo banner",
        "Factory-sealed retail packaging, wholesale multipack SKU photo, or generic manufacturer specification sheet",
    ),
}


def get_in_domain_irrel(ds_id: str) -> list[str]:
    """Return in-domain affirmative `irrel` prompts for `ds_id`."""
    return list(IN_DOMAIN_IRREL_PROMPTS[ds_id])


def all_in_domain_irrel_prompts() -> list[str]:
    """Return sorted unique list of all in-domain `irrel` prompt strings."""
    return sorted({p for ps in IN_DOMAIN_IRREL_PROMPTS.values() for p in ps})
