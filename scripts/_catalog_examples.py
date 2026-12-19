"""Real example extractor (local repo files + polite HF /first-rows + schema fallback)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HF_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "gemma-decision-catalog/1.0"
MAX_TEXT_LEN = 320
MAX_PER_DATASET = 3

REDACTED_KEYWORDS = (
    "beavertails", "toxictags", "safetybench", "vlsbench",
    "memelens", "scaledf", "safesora", "unsafebench", "vlguard",
    "llavaguard", "holisafe", "meme_safety", "safeatlas",
)


def _trim(val: Any, limit: int = MAX_TEXT_LEN) -> str:
    text = str(val).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _ex(
    eid: str,
    source: str,
    modality: str,
    text: str | None,
    labels: list[str],
    meta: dict[str, Any],
    image_url: str | None = None,
    image_redacted: bool = False,
) -> dict[str, Any]:
    return {
        "id": eid,
        "source": source,
        "modality": modality,
        "text": text,
        "image_url": image_url,
        "image_redacted": image_redacted,
        "labels": labels,
        "meta": meta,
    }


def _load_json(rel: str) -> Any:
    p = REPO_ROOT / rel
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _local_jigsaw() -> list[dict[str, Any]]:
    data = _load_json("results/benchmark_evidence_jigsaw.json")
    if not data:
        return []
    errs = data.get("v1_eval_errors", {})
    rows = errs.get("false_negatives", [])[:2] + errs.get("false_positives", [])[:1]
    return [
        _ex(
            f"jigsaw-{i+1}", "local-repo", "text-only",
            _trim(r.get("text_preview", "")),
            ["is_toxic: 1" if i < 2 else "is_toxic: 0", "v1_error_case"],
            {"split": "eval", "file": "results/benchmark_evidence_jigsaw.json"},
        )
        for i, r in enumerate(rows)
    ]


def _local_goemotions() -> list[dict[str, Any]]:
    data = _load_json("webapp/public/data/goemotions_audit.json")
    if not data:
        return []
    pts = data.get("audit_points", [])[:3]
    return [
        _ex(
            f"goemotions-{i+1}", "local-repo", "text-only",
            _trim(p.get("text", "")),
            list(p.get("emotions", [])) + [f"anger: {p.get('y_true', 0)}"],
            {"split": "test", "file": "webapp/public/data/goemotions_audit.json"},
        )
        for i, p in enumerate(pts)
    ]


def _local_food101() -> list[dict[str, Any]]:
    data = _load_json("results/benchmark_multimodal_real_mrl.json")
    if not data:
        return []
    samples = data.get("dataset_a_food101", {}).get("samples", [])[:3]
    return [
        _ex(
            f"food101-{i+1}", "local-repo", "image-only",
            f"Validation image: {s.get('filename', s.get('id', 'sample'))}",
            [f"true: {s.get('true_label')}", f"pred: {s.get('pred_label')}"],
            {"split": "validation", "confidence": s.get("confidence")},
        )
        for i, s in enumerate(samples)
    ]


def _local_flickr8k() -> list[dict[str, Any]]:
    data = _load_json("results/benchmark_multimodal_real_mrl.json")
    if not data:
        return []
    pairs = data.get("dataset_b_flickr8k", {}).get("pairs", [])[:3]
    return [
        _ex(
            f"flickr8k-{i+1}", "local-repo", "image+text",
            _trim(p.get("caption_0", "")),
            [f"img_pred: {p.get('image_pred')}", f"txt_pred: {p.get('caption_pred')}"],
            {"split": "test", "filename": p.get("filename")},
        )
        for i, p in enumerate(pairs)
    ]


def _local_age() -> list[dict[str, Any]]:
    data = _load_json("results/benchmark_age_text.json")
    if not data:
        return []
    recs = data.get("records", {}).get("clean", [])[:3]
    return [
        _ex(
            f"age-{i+1}", "local-repo", "image+text",
            f"Synthetic age probe (true_age={r.get('true_age')}, tokens={r.get('total_tokens_cl100k')})",
            [f"class: {r.get('class_key')}", f"condition: {r.get('condition')}"],
            {"split": "clean", "file": "results/benchmark_age_text.json"},
        )
        for i, r in enumerate(recs)
    ]


def _local_tickets() -> list[dict[str, Any]]:
    specs = [
        ("billing", "INVOICE #8841 - DUPLICATE CHARGE", "Pro Plan $199.00 x2; REFUND REQUESTED"),
        ("technical", "HTTP 502 BAD GATEWAY", "ERR_UPSTREAM_TIMEOUT; api/v2/auth/login"),
        ("shipping", "COURIER TRACKING - DELAYED", "Tracking 1Z999AA101; DAMAGED BOX ON HOLD"),
    ]
    return [
        _ex(
            f"tickets-{i+1}", "local-repo", "image+text",
            f"{hdr} — {body}", [f"label: {lbl}"],
            {"split": "train", "file": "scripts/benchmark_apo_asset_cache.py"},
        )
        for i, (lbl, hdr, body) in enumerate(specs)
    ]


def _local_examples(ds_id: str) -> list[dict[str, Any]]:
    loaders = {
        "jigsaw": _local_jigsaw,
        "goemotions": _local_goemotions,
        "food101": _local_food101,
        "flickr8k": _local_flickr8k,
        "synthetic_age": _local_age,
        "synthetic_tickets": _local_tickets,
    }
    fn = loaders.get(ds_id)
    return fn() if fn else []


def _http_json(url: str, timeout: float = 8.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_split(repo: str, cfg: str, split: str) -> tuple[str, str]:
    if cfg != "auto" and split != "auto":
        return cfg, split
    q = urllib.parse.urlencode({"dataset": repo})
    data = _http_json(f"{HF_SERVER}/splits?{q}")
    splits = data.get("splits", [])
    if not splits:
        raise ValueError("No splits returned by HF /splits")
    chosen = splits[0]
    return str(chosen["config"]), str(chosen["split"])


HF_IMAGE_NOTE = (
    "Image hosted on Hugging Face viewer (signed preview URLs expire)."
)


def _is_expiring_hf_url(url: str) -> bool:
    low = url.lower()
    return (
        "datasets-server.huggingface.co" in low
        or "expires=" in low
        or "signature=" in low
    )


def _hf_viewer_url(repo: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/viewer"


def _extract_image_url(
    row: dict[str, Any], redact: bool,
) -> tuple[str | None, bool, bool]:
    for key, val in row.items():
        if isinstance(val, dict) and isinstance(val.get("src"), str):
            if redact:
                return None, True, False
            url = val["src"]
            if _is_expiring_hf_url(url):
                return None, False, True
            if url.startswith("http") and len(url) < 600:
                return url, False, False
            return None, False, False
        if "image" in key.lower() and isinstance(val, str) and redact:
            return None, True, False
    return None, redact, False


_TEXT_KEYS = (
    "text", "sentence", "caption", "title", "ocr", "instruction",
    "question", "prompt", "claim", "plot", "description", "query", "content",
)
_LABEL_KEYS = (
    "label", "labels", "category", "class", "damage", "informative",
    "humanitarian", "misleading", "safe", "toxic", "target", "severity",
    "secondhand", "genre", "disaster", "harm", "verdict", "emotion",
    "error", "binary", "finegrained", "tags", "subject", "topic", "answer",
)


def _extract_text_and_labels(row: dict[str, Any]) -> tuple[str, list[str]]:
    text_parts: list[str] = []
    labels: list[str] = []
    for k, v in row.items():
        kl = k.lower()
        if isinstance(v, (dict, list)) and "src" in str(v)[:40]:
            continue
        if any(tk in kl for tk in _TEXT_KEYS) and isinstance(v, (str, list)):
            text_parts.append(f"{k}: {_trim(v, 180)}")
        elif any(lk in kl for lk in _LABEL_KEYS) and not isinstance(v, dict):
            labels.append(f"{k}: {_trim(v, 60)}")
    if not text_parts:
        text_parts = [f"{k}: {_trim(v, 120)}" for k, v in row.items() if isinstance(v, str)][:2]
    return _trim(" | ".join(text_parts)), labels[:6]


def _hf_row_to_ex(
    ds_id: str, idx: int, row: dict[str, Any],
    modality: str, cfg: str, split: str, redact: bool, repo: str = "",
) -> dict[str, Any]:
    text, labels = _extract_text_and_labels(row)
    img_url, is_red, has_hf_img = _extract_image_url(row, redact)
    meta: dict[str, Any] = {
        "config": cfg, "split": split, "fields": list(row.keys())[:10],
    }
    if has_hf_img and repo:
        meta["hf_viewer_url"] = _hf_viewer_url(repo)
        meta["image_note"] = HF_IMAGE_NOTE
    return _ex(
        f"{ds_id}-{idx+1}", "hf-first-rows", modality,
        text or f"Record #{idx+1} ({cfg}/{split})",
        labels or [f"split: {split}"],
        meta, image_url=img_url, image_redacted=is_red,
    )


def _fetch_hf_examples(ds: dict[str, Any], spec: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    repo = spec["hf"]
    redact = bool(spec.get("redact", False)) or any(k in ds["id"] for k in REDACTED_KEYWORDS)
    try:
        cfg, split = _resolve_split(repo, spec["config"], spec["split"])
        q = urllib.parse.urlencode({"dataset": repo, "config": cfg, "split": split})
        payload = _http_json(f"{HF_SERVER}/first-rows?{q}", timeout=10.0)
        rows = payload.get("rows", [])[:MAX_PER_DATASET]
        if not rows:
            return [], f"{repo}: empty rows"
        return [
            _hf_row_to_ex(
                ds["id"], i, r["row"], ds["modality"], cfg, split, redact, repo,
            )
            for i, r in enumerate(rows)
        ], None
    except Exception as exc:
        return [], f"{repo}: {type(exc).__name__}: {exc}"


def _schema_fallback(ds: dict[str, Any]) -> list[dict[str, Any]]:
    access = ds["access"]
    src_tag = "hf-gated" if access.startswith("gated") else "schema-only"
    redact = any(k in ds["id"] for k in REDACTED_KEYWORDS)
    return [
        _ex(
            f"{ds['id']}-schema-1", src_tag, ds["modality"],
            f"Schema card: {ds['task_schema']}",
            [f"status: {ds['status']}", f"access: {access}"],
            {"size_label": ds["size_label"], "license": ds["license"]},
            image_url=None, image_redacted=(redact and "image" in ds["modality"]),
        )
    ]


def collect_examples(
    datasets: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    by_id: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []
    for ds in datasets:
        local = _local_examples(ds["id"])
        if local:
            by_id[ds["id"]] = local
            continue
        exs, err = _fetch_hf_examples(ds, ds["_example_spec"]) if ds.get("_example_spec") else ([], None)
        if err:
            errors.append(err)
        by_id[ds["id"]] = exs or _schema_fallback(ds)
    return by_id, errors
