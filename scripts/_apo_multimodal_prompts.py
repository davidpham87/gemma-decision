"""Prompt templates and HuggingFaceM4/the_cauldron loader for multimodal APO."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

from PIL import Image

CLASSES = ("chart_data", "document_ocr", "science_diagram", "natural_photo")
SUB_KEYS = ("sub_chart", "sub_doc", "sub_diag", "sub_photo")
CAULDRON_CONFIGS = (
    ("chartqa", "chart_data"),
    ("docvqa", "document_ocr"),
    ("ai2d", "science_diagram"),
    ("aokvqa", "natural_photo"),
)
PER_CLASS = 12
TRAIN_END = 4
EVAL_END = 8

S0_TERSE_CRITERIA = {
    "chart_data": "Chart or graph",
    "document_ocr": "Scanned document",
    "science_diagram": "Science diagram",
    "natural_photo": "Natural photograph",
}

S1_PROMPT_VARIANTS: dict[str, dict[str, str]] = {
    "P0_terse": S0_TERSE_CRITERIA,
    "P1_visual": {
        "chart_data": "Statistical bar chart, line plot, or pie chart with axes and bars.",
        "document_ocr": "Scanned paper invoice, form, letter, or typed receipt page.",
        "science_diagram": "Textbook science schematic diagram with arrows and labels.",
        "natural_photo": "Real-world camera photograph of everyday scenes and objects.",
    },
    "P2_descriptive": {
        "chart_data": "Data visualization bar chart, line graph, or pie chart with numeric axes, legends, percentages, and questions comparing plotted values.",
        "document_ocr": "Scanned or printed text document like an invoice, form, memo, receipt, or report with typed text and OCR extraction questions.",
        "science_diagram": "Educational science textbook diagram or schematic such as a food web, life cycle, anatomy, or circuit with arrows and part labels.",
        "natural_photo": "Real-world camera photograph of people, animals, vehicles, streets, rooms, or nature with commonsense visual questions.",
    },
    "P3_contrastive": {
        "chart_data": "Plotted statistical chart with x/y axes, data bars, lines, or percentages. Not a typed letter or science drawing.",
        "document_ocr": "Scanned paper document, form, invoice, or letter with typed text and dates. Not a plotted bar chart or textbook diagram.",
        "science_diagram": "Drawn textbook science diagram with labeled parts and arrows. Not a real camera photo or statistical bar chart.",
        "natural_photo": "Real-world camera photo of real people, animals, objects, or outdoor scenes. Not a drawn diagram, chart, or scanned form.",
    },
}

S2_BASE_CONTRASTS: dict[str, tuple[str, str]] = {
    "sub_chart": (
        "Data visualization bar chart, line graph, or pie chart with numeric axes, legends, and plotted data values.",
        "Scanned paper form, drawn textbook science schematic, or real-world camera photograph.",
    ),
    "sub_doc": (
        "Scanned paper document, invoice, receipt, memo, or printed form containing typed text and OCR questions.",
        "Plotted statistical chart, science textbook diagram, or real-world camera photograph.",
    ),
    "sub_diag": (
        "Educational science textbook diagram or labeled schematic with arrows, food web, anatomy, or cycle.",
        "Statistical bar chart, scanned business document, or unannotated camera photograph.",
    ),
    "sub_photo": (
        "Real-world camera photograph showing everyday scenes, people, animals, vehicles, or nature.",
        "Computer-generated bar chart, scanned paper document, or drawn textbook science diagram.",
    ),
}

S2_MUTATIONS: list[tuple[str, str, tuple[str, str]]] = [
    ("mut_chart_1", "sub_chart", ("Plotted bar chart, line graph, pie chart, or numeric plot with x/y axes and data labels.", S2_BASE_CONTRASTS["sub_chart"][1])),
    ("mut_doc_1", "sub_doc", ("Printed or handwritten paper form, invoice, letter, or tabular OCR document page.", S2_BASE_CONTRASTS["sub_doc"][1])),
    ("mut_diag_1", "sub_diag", ("School science illustration with directional arrows, labeled parts A/B/C, or biological cycle.", S2_BASE_CONTRASTS["sub_diag"][1])),
    ("mut_photo_1", "sub_photo", ("Natural outdoor or indoor camera photograph of real objects, streets, people, or animals.", S2_BASE_CONTRASTS["sub_photo"][1])),
    ("mut_chart_2", "sub_chart", ("Statistical chart comparing percentages or numeric bars across categories.", "Text-heavy scanned document, science drawing, or camera photo.")),
    ("mut_doc_2", "sub_doc", ("Archival business memo, receipt, directory, or form asking verbatim text OCR questions.", "Plotted graph, labeled biology diagram, or camera photo.")),
]


def _http_get(url: str, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gemma-decision-apo/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP fetch failed for {url}: {last_err}")


def _save_clean_jpeg(raw: bytes, dest: Path) -> None:
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        dest.write_bytes(buf.getvalue())


def _extract_capped_text(texts: Any, max_words: int = 140) -> str:
    if not isinstance(texts, list):
        return ""
    parts: list[str] = []
    for pair in texts[:2]:
        if isinstance(pair, dict):
            u, a = (pair.get("user") or "").strip(), (pair.get("assistant") or "").strip()
            if u and a:
                parts.append(f"Q: {u} A: {a}")
    words = " ".join(parts).split()
    return " ".join(words[:max_words])


def _fetch_class_rows(cfg: str, label: str, img_dir: Path) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    offset = 0
    while len(rows_out) < PER_CLASS:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceM4/the_cauldron&config={cfg}&split=train&offset={offset}&length=25"
        )
        rows = json.loads(_http_get(url).decode("utf-8")).get("rows", [])
        if not rows:
            raise RuntimeError(f"Insufficient rows for {cfg}")
        for wrap in rows:
            if len(rows_out) >= PER_CLASS:
                break
            rec = _try_parse_row(wrap.get("row", {}), label, len(rows_out), img_dir)
            if rec is not None:
                rows_out.append(rec)
        offset += 25
    return rows_out


def _try_parse_row(
    row: dict[str, Any], label: str, idx: int, img_dir: Path
) -> dict[str, Any] | None:
    imgs = row.get("images") or []
    txt = _extract_capped_text(row.get("texts"))
    if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("src") or not txt:
        return None
    cid = f"{label}_{idx:02d}"
    img_path = img_dir / f"{cid}.jpg"
    try:
        _save_clean_jpeg(_http_get(imgs[0]["src"]), img_path)
    except Exception:
        return None
    split = "train" if idx < TRAIN_END else ("eval" if idx < EVAL_END else "test")
    return {"id": cid, "split": split, "label": label, "image_path": str(img_path), "text": txt}


def ensure_cauldron_48(out_dir: Path) -> dict[str, Any]:
    """Download/reuse 48 balanced real multimodal items (16 train / 16 eval / 16 test)."""
    ds_json = out_dir / "dataset.json"
    img_dir = out_dir / "images"
    if ds_json.exists():
        ds = json.loads(ds_json.read_text(encoding="utf-8"))
        items = ds.get("items", [])
        if len(items) == PER_CLASS * len(CAULDRON_CONFIGS) and all(Path(it["image_path"]).exists() for it in items):
            return ds
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for cfg, label in CAULDRON_CONFIGS:
        print(f"Downloading {PER_CLASS} {label} ({cfg}) items...", flush=True)
        items.extend(_fetch_class_rows(cfg, label, img_dir))
    ds = {"classes": list(CLASSES), "items": items}
    ds_json.write_text(json.dumps(ds, indent=2), encoding="utf-8")
    return ds
