"""Domain-scoped, strictly affirmative prompt banks for 3-dataset APO.

Every prompt, label, and question uses positive-terms-only phrasing with zero
negation tokens so EmbeddingGemma 2 bi-encoder margins stay sharp and clean.
Each dataset provides 15 atomic (pos, neg) pairs spanning:
  - atomic_facet: concrete visual/textual target cues
  - sibling_anchor: confusable look-alikes & counter-evidence anchors
  - pragmatic_axis: orthogonal tone, staging, and attribution axes
"""

from __future__ import annotations

from typing import Any, Sequence

DATASET_SUBJECTS: dict[str, str] = {
    "thruvislies_covid19": "COVID-19 chart post",
    "crisismmd": "disaster social post",
    "shopify_product_catalogue": "marketplace product listing",
}

V0_PROMPT_IDS: dict[str, tuple[str, ...]] = {
    "thruvislies_covid19": (
        "pd_tvl_truncated_axis",
        "pd_tvl_area_3d",
        "pd_tvl_alarmist_caption",
        "pd_tvl_cherry_window",
    ),
    "crisismmd": (
        "pd_cmd_collapsed_bldg",
        "pd_cmd_flooded_roads",
        "pd_cmd_urgent_relief",
        "pd_cmd_casualty_report",
        "pd_cmd_infra_damage",
    ),
    "shopify_product_catalogue": (
        "pd_shp_surface_wear",
        "pd_shp_amateur_bg",
        "pd_shp_preowned_copy",
        "pd_shp_refurb_openbox",
        "pd_shp_retro_collectible",
    ),
}

# Tuple schema: (id, dim, group, modality, semantic_label, pos_text, neg_text)
_RAW_BANKS: dict[str, tuple[tuple[str, str, str, str, str, str, str], ...]] = {
    "thruvislies_covid19": (
        ("pd_tvl_truncated_axis", "truncated_y_axis", "atomic_facet", "img",
         "Truncated vertical axis exaggerating minor chart shifts",
         "Chart with a truncated vertical axis starting well above baseline to magnify tiny numerical shifts",
         "Chart with an origin-anchored proportional vertical axis showing full scale from baseline"),
        ("pd_tvl_inverted_axis", "inverted_y_axis", "atomic_facet", "img",
         "Inverted vertical axis reversing the visual data trend",
         "Graph with an inverted vertical axis plotting higher counts downward to reverse the visual trend",
         "Graph with a standard ascending vertical axis plotting higher counts upward in direct proportion"),
        ("pd_tvl_dual_axis", "dual_axis_mismatch", "atomic_facet", "img",
         "Dual-axis chart pairing mismatched scales for false crossover",
         "Dual-axis chart pairing mismatched left and right scales to manufacture a dramatic visual crossover",
         "Single unified scale axis plotting all series on a shared directly comparable baseline"),
        ("pd_tvl_area_3d", "area_3d_distortion", "atomic_facet", "img",
         "Perspective 3D bars or oversized bubbles inflating counts",
         "Perspective 3D chart or oversized bubble area inflating foreground bars relative to true counts",
         "Flat two-dimensional bar or line plot mapping height and area strictly to data values"),
        ("pd_tvl_cherry_window", "selective_time_window", "atomic_facet", "mm",
         "Narrowly cropped timeline spotlighting a brief short-term spike",
         "Narrowly cropped date window highlighting a brief short-term spike as an overall trend",
         "Complete multi-month timeline displaying full pandemic context and seasonal waves"),
        ("pd_tvl_cumulative_trick", "cumulative_vs_daily", "atomic_facet", "mm",
         "Cumulative totals framed as an accelerating daily surge",
         "Monotonically rising cumulative totals presented as accelerating daily surge rates",
         "Clearly labeled daily or rolling-average incidence series distinguishing daily flow from totals"),
        ("pd_tvl_alarmist_caption", "alarmist_caption_framing", "atomic_facet", "txt",
         "Sensationalist caption claiming dramatic collapse from a chart",
         "Sensationalist social post caption claiming dramatic collapse or hidden cover-up from a chart",
         "Measured factual statistical summary stating exact rates, dates, and official data sources"),
        ("pd_tvl_irregular_scale", "irregular_axis_intervals", "sibling_anchor", "img",
         "Compressed irregular axis intervals obscuring exponential jumps",
         "Compressed irregular axis intervals with omitted tick marks obscuring steep exponential jumps",
         "Clearly annotated logarithmic or linear axis ticks with explicit gridlines and units"),
        ("pd_tvl_meme_vs_editorial", "partisan_meme_vs_dashboard", "sibling_anchor", "mm",
         "Partisan meme overlay versus cited public-health infographic",
         "Partisan meme graphic overlaying dramatic arrows and bold slogans onto partial figures",
         "Editorial public-health dashboard infographic with source citations and methodological footnotes"),
        ("pd_tvl_raw_vs_percapita", "raw_counts_vs_percapita", "sibling_anchor", "mm",
         "Raw absolute totals comparing vastly different population sizes",
         "Raw absolute case counts comparing huge and tiny regions as equivalent per-capita risk",
         "Per-capita population-adjusted rates comparing regions on an equitable denominator"),
        ("pd_tvl_skewed_choropleth", "skewed_color_map", "sibling_anchor", "img",
         "Skewed color-bin map exaggerating mild regional rates",
         "Skewed color-bin map assigning dark crimson to low counts to exaggerate regional severity",
         "Evenly spaced quantitative color ramp with a transparent numerical legend"),
        ("pd_tvl_outlier_cherrypick", "outlier_cherrypicking_text", "sibling_anchor", "txt",
         "Viral post spotlighting one outlier to dismiss broad evidence",
         "Viral post cherry-picking one outlier data point to dismiss public health consensus",
         "Analytical commentary discussing confidence intervals, reporting lags, and data limitations"),
        ("pd_tvl_tone_valence", "heated_vs_neutral_tone", "pragmatic_axis", "txt",
         "Heated accusatory commentary versus calm neutral reporting",
         "Heated accusatory commentary mocking official figures with outraged exclamation marks",
         "Calm neutral reporting summarizing epidemiological updates in plain matter-of-fact prose"),
        ("pd_tvl_visual_clutter", "annotated_screenshot_vs_clean", "pragmatic_axis", "img",
         "Cluttered hand-annotated screenshot versus publication chart",
         "Cluttered annotated screenshot with hand-drawn red circles, giant arrows, and meme text",
         "Clean publication-grade chart layout with legible typography, legends, and ample whitespace"),
        ("pd_tvl_source_attribution", "anonymous_vs_cited_source", "pragmatic_axis", "mm",
         "Anonymous viral chart repost versus institutional attribution",
         "Anonymous viral repost stripping chart source attribution, dates, and methodology",
         "Verifiable institutional graphic displaying health agency branding, date stamp, and dataset link"),
    ),
    "crisismmd": (
        ("pd_cmd_collapsed_bldg", "collapsed_buildings", "atomic_facet", "img",
         "Field photo of collapsed buildings and shattered concrete rubble",
         "Field photo of collapsed buildings, shattered walls, crumbled concrete rubble, or ruined homes",
         "Polished promotional flyer, event poster, or graphic text banner with clean typography"),
        ("pd_cmd_flooded_roads", "flooded_streets", "atomic_facet", "img",
         "Street photo of submerged highways and flooded neighborhoods",
         "Street-level photograph of submerged highways, flooded neighborhoods, stranded cars, or raging floodwaters",
         "Everyday lifestyle photograph, scenic travel snapshot, or studio portrait in dry calm weather"),
        ("pd_cmd_rescue_response", "rescue_responders", "atomic_facet", "img",
         "Emergency responders actively evacuating disaster survivors",
         "Emergency responders, rescue boats, ambulances, or fire crews actively evacuating disaster survivors",
         "Casual entertainment photo, celebrity appearance, or sports highlight image"),
        ("pd_cmd_displaced_people", "displaced_families", "atomic_facet", "mm",
         "Displaced families at emergency shelters and relief lines",
         "Displaced families crowding emergency shelters, relief camps, or distribution lines for food and water",
         "Routine social media selfie, meme collage, or festive gathering snapshot"),
        ("pd_cmd_urgent_relief", "urgent_relief_request", "atomic_facet", "txt",
         "Urgent tweet requesting rescue, shelter, or medical supplies",
         "Urgent tweet requesting emergency rescue, shelter locations, medical supplies, or verified donation drop-offs",
         "Generic thoughts-and-prayers condolence message or broad inspirational sympathy quote"),
        ("pd_cmd_casualty_report", "concrete_damage_report", "atomic_facet", "txt",
         "Concrete field report citing casualties, outages, or zones",
         "Concrete field report citing specific injured counts, affected neighborhoods, blocked bridges, or outage zones",
         "General political opinion, philosophical reflection, or routine media commentary about disasters"),
        ("pd_cmd_infra_damage", "infrastructure_damage", "atomic_facet", "mm",
         "Photo and caption documenting downed power lines or debris",
         "Photo and caption documenting downed power lines, washed-out bridges, wildfire smoke plumes, or debris-blocked streets",
         "Brand marketing post, commercial advertisement, or off-topic product promotion"),
        ("pd_cmd_prayer_meme", "eyewitness_vs_sympathy_card", "sibling_anchor", "mm",
         "Actionable eyewitness alert versus stylized sympathy graphic",
         "On-the-ground eyewitness update with actionable safety alerts and evacuation routes",
         "Stylized sympathy graphic, ribbon icon, or hashtag prayer card expressing general solidarity"),
        ("pd_cmd_charity_promo", "local_bulletin_vs_promo", "sibling_anchor", "txt",
         "Verified local relief bulletin versus generic fundraising slogan",
         "Verified local relief bulletin listing specific shelter addresses, hotlines, and supply shortages",
         "Generic commercial fundraising banner or viral retweet campaign with vague slogans"),
        ("pd_cmd_stock_news", "raw_field_photo_vs_studio", "sibling_anchor", "img",
         "Authentic smartphone field photo versus studio news graphic",
         "Authentic raw smartphone photo captured directly inside an active disaster impact zone",
         "Generic studio news anchor desk, weather map graphic, or stock archive illustration"),
        ("pd_cmd_political_rant", "eyewitness_vs_partisan_rant", "sibling_anchor", "txt",
         "Direct local condition update versus partisan debate tweet",
         "Direct eyewitness report detailing active road closures, flood depth, and neighborhood conditions",
         "Heated partisan debate or sarcastic joke referencing a storm name in passing"),
        ("pd_cmd_map_vs_scene", "affected_street_vs_forecast", "sibling_anchor", "mm",
         "Affected street damage update versus general weather forecast",
         "Live local damage update pairing a real affected street photo with specific location details",
         "Abstract regional map graphic or broad weather forecast headline with general commentary"),
        ("pd_cmd_urgency_arousal", "urgent_alert_vs_banter", "pragmatic_axis", "txt",
         "High-urgency physical danger alert versus casual banter",
         "High-urgency crisis alert communicating immediate physical danger, rescue coordinates, or evacuation orders",
         "Relaxed casual banter, retrospective commentary, or humorous meme caption"),
        ("pd_cmd_visual_authenticity", "candid_outdoor_vs_vector", "pragmatic_axis", "img",
         "Candid handheld debris photo versus digital quote artwork",
         "Candid handheld outdoor photograph showing raw debris, rain, smoke, or emergency lighting",
         "Clean digital vector artwork, quote card, or staged studio promotional photo"),
        ("pd_cmd_actionable_spec", "geotagged_need_vs_reaction", "pragmatic_axis", "mm",
         "Specific geotagged humanitarian need versus broad reaction",
         "Specific geotagged humanitarian report naming exact streets, shelters, and immediate community needs",
         "Broad emotional reaction or general awareness slogan referencing a disaster at a distance"),
    ),
    "shopify_product_catalogue": (
        ("pd_shp_surface_wear", "visible_surface_wear", "atomic_facet", "img",
         "Product photo showing scuffs, scratches, or fabric wear",
         "Product photo showing visible scuffs, scratches, fabric pilling, faded edges, or creasing from prior ownership",
         "Crisp studio photograph of a pristine factory-fresh item with flawless smooth surfaces"),
        ("pd_shp_vintage_patina", "vintage_patina_finish", "atomic_facet", "img",
         "Vintage collectible displaying aged patina or retro styling",
         "Vintage collectible or antique item displaying aged patina, tarnished metal, yellowed paper, or retro styling",
         "Contemporary mass-produced retail merchandise with bright modern branding and glossy finish"),
        ("pd_shp_preowned_copy", "preowned_listing_copy", "atomic_facet", "txt",
         "Listing copy describing pre-owned, thrift, or estate status",
         "Listing title and description explicitly stating pre-owned, gently worn, estate find, thrift, or secondhand condition",
         "Retail product copy highlighting brand-new factory-sealed stock, full manufacturer warranty, and direct retail fulfillment"),
        ("pd_shp_refurb_openbox", "refurbished_openbox_copy", "atomic_facet", "txt",
         "Listing specifying refurbished, renewed, or open-box unit",
         "Electronics or appliance listing specifying refurbished, renewed, recertified, open-box, or tested pre-owned unit",
         "Authorized retail listing advertising sealed retail box, original accessories, and fresh factory packaging"),
        ("pd_shp_amateur_bg", "amateur_home_background", "atomic_facet", "img",
         "Casual home-taken photo on carpet, wood table, or shelf",
         "Casual home-taken photograph on a carpet, wooden table, bed, or cluttered room shelf with ambient indoor lighting",
         "Professional e-commerce studio shot on a clean pure-white seamless backdrop with even lighting"),
        ("pd_shp_single_size_lot", "single_piece_vintage_lot", "atomic_facet", "mm",
         "One-of-a-kind vintage piece with individual wear notes",
         "One-of-a-kind vintage garment or curated single-piece collectible showing exact measurements and minor wear notes",
         "Multi-size, multi-color retail catalog SKU offering fresh inventory straight from a warehouse"),
        ("pd_shp_retro_collectible", "retro_collectible_era", "atomic_facet", "mm",
         "Out-of-print retro media, antique book, or classic vinyl",
         "Out-of-print retro media, classic vinyl record, antique book, or mid-century decor item from a bygone era",
         "Current-season retail release in shrink-wrapped packaging with modern barcode labeling"),
        ("pd_shp_distressed_new", "worn_vintage_vs_distressed_new", "sibling_anchor", "mm",
         "Authentically worn consignment piece versus distressed retail",
         "Authentically worn secondhand garment with lived-in fading, softened seams, and consignment grading",
         "Brand-new retail fashion piece with intentional distressed wash, crisp store tags, and full size run"),
        ("pd_shp_retro_repro", "period_antique_vs_repro", "sibling_anchor", "mm",
         "Genuine period antique versus modern retro-style reproduction",
         "Genuine period antique or vintage original showing natural age marks and historic maker stamps",
         "Brand-new retro-style reproduction item manufactured fresh in modern retail packaging"),
        ("pd_shp_handmade_craft", "consignment_vs_handmade_new", "sibling_anchor", "mm",
         "Consignment estate-sale find versus newly crafted artisan item",
         "Consignment secondhand find or estate-sale item resold after prior household use",
         "Newly crafted artisan handmade piece made to order from fresh materials in a workshop"),
        ("pd_shp_refurb_parts", "salvaged_part_vs_oem_new", "sibling_anchor", "txt",
         "Salvaged tested component versus factory-sealed OEM part",
         "Salvaged replacement part or tested used component pulled from prior equipment",
         "Brand-new OEM replacement part sealed in original factory blister pack or retail carton"),
        ("pd_shp_book_media_wear", "preread_media_vs_sealed", "sibling_anchor", "mm",
         "Pre-read book or opened vinyl versus shrink-wrapped release",
         "Pre-read book, played video game cartridge, or opened vinyl sleeve with spine creases and shelf wear",
         "Factory-sealed hardcover edition, shrink-wrapped game case, or fresh retail pressing"),
        ("pd_shp_photo_staging", "reseller_snapshot_vs_studio", "pragmatic_axis", "img",
         "Handheld reseller snapshot versus commercial catalog shot",
         "Handheld smartphone snapshot taken by an individual reseller in natural domestic surroundings",
         "Polished commercial catalog photography with crisp studio shadows and brand-ready styling"),
        ("pd_shp_copy_register", "reseller_notes_vs_spec_sheet", "pragmatic_axis", "txt",
         "Personal reseller grading notes versus retail spec sheet",
         "Personal reseller description noting exact cosmetic flaws, prior ownership history, and individual item grading",
         "Standardized retail manufacturer specification sheet with marketing bullet points and SKU details"),
        ("pd_shp_packaging_state", "bare_item_vs_retail_sealed", "pragmatic_axis", "mm",
         "Loose bare item versus mint factory-sealed retail packaging",
         "Loose bare item photographed outside retail packaging or resting beside a worn original box",
         "Mint retail-ready product sealed inside crisp intact manufacturer packaging with tags attached"),
    ),
}


def format_positive_question(
    subject: str, pos: Sequence[str], neg: Sequence[str],
) -> str:
    """Embed full affirmative pos and contrary neg descriptions in a question."""
    pos_txt = " / ".join(p.strip() for p in pos)
    neg_txt = " / ".join(n.strip() for n in neg)
    return (
        f'Which description better matches this {subject}: '
        f'"{pos_txt}" or "{neg_txt}"?'
    )


def make_positive_description_node(
    ds_id: str, dim: str, group: str, mod: str, sem: str,
    pos: Sequence[str], neg: Sequence[str], temperature: float = 0.05,
) -> dict[str, Any]:
    """Construct a reviewer-ready `positive_description` policy judgment node."""
    pos_list = [str(p).strip() for p in pos]
    neg_list = [str(n).strip() for n in neg]
    subject = DATASET_SUBJECTS.get(ds_id, "item")
    return {
        "kind": "positive_description", "modality": mod,
        "source": "positive_description_prompt", "dimension": dim,
        "group": group, "pos": pos_list, "neg": neg_list,
        "temperature": float(temperature),
        "question": format_positive_question(subject, pos_list, neg_list),
        "semantic_label": sem,
        "formula": f"softmax([mean(x · v_pos), mean(x · v_neg)] / {temperature})[0]",
        "chunk_agg": {"op": "mean", "params": {}},
    }


def _build_bank(ds_id: str) -> tuple[dict[str, Any], ...]:
    entries = []
    for pid, dim, grp, mod, sem, pos_t, neg_t in _RAW_BANKS[ds_id]:
        node = make_positive_description_node(
            ds_id, dim, grp, mod, sem, [pos_t], [neg_t], temperature=0.05,
        )
        entries.append({"id": pid, **node})
    return tuple(entries)


PROMPT_BANKS: dict[str, tuple[dict[str, Any], ...]] = {
    ds_id: _build_bank(ds_id) for ds_id in _RAW_BANKS
}


def get_prompt_bank(ds_id: str) -> list[dict[str, Any]]:
    """Return domain-scoped affirmative prompt-pair entries for `ds_id`."""
    return [dict(item) for item in PROMPT_BANKS[ds_id]]


def get_v0_prompt_nodes(ds_id: str) -> dict[str, dict[str, Any]]:
    """Return the subset of `positive_description` nodes included in v0."""
    wanted = set(V0_PROMPT_IDS[ds_id])
    return {
        e["id"]: {k: v for k, v in e.items() if k != "id"}
        for e in PROMPT_BANKS[ds_id]
        if e["id"] in wanted
    }


def all_unique_prompts() -> list[str]:
    """Return sorted deduplicated list of all `pos` and `neg` prompt strings."""
    seen: set[str] = set()
    for entries in PROMPT_BANKS.values():
        for entry in entries:
            seen.update(entry["pos"])
            seen.update(entry["neg"])
    return sorted(seen)
