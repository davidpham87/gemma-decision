"""Pure-ish row codec for the embed worker: column detection, text/label
extraction, image decoding, and Hub-path image resolution.

Shipped next to `_embed_colab_worker.py` (Colab /content, GCP /tmp/eg2).
"""

from __future__ import annotations

import functools
import io
from pathlib import Path
from typing import Any

from PIL import Image as PilImage

LABEL_HINTS = (
    "label", "labels", "target", "y", "category", "sentiment", "class",
)
TEXT_HINTS = (
    "text", "caption", "sentence", "question", "title", "description",
    "tweet", "content", "comment", "prompt", "answer", "instruction",
)
# hf_id -> column holding a repo-relative image path, used when the parquet
# `image` column is null (images stored as loose repo files).
HUB_IMAGE_PATH_COL = {"QCRI/CrisisMMD": "image_path"}
# hf_id -> (zip_filename, column holding relative image path inside zip)
HUB_ZIP_IMAGE_COL = {"InternScience/ChartX": ("ChartX_png.zip", "img")}


def _open_rgb(raw: Any) -> PilImage.Image | None:
    if isinstance(raw, PilImage.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict) and raw.get("bytes") is not None:
        return PilImage.open(io.BytesIO(raw["bytes"])).convert("RGB")
    if isinstance(raw, dict) and raw.get("path"):
        return PilImage.open(raw["path"]).convert("RGB")
    return None


def decode_one_image(
    raw: Any, max_side: int = 1536,
) -> tuple[PilImage.Image | None, int, int]:
    """Decode raw bytes/path/PIL (or first of a list) into capped RGB PIL."""
    try:
        raw = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
        im = _open_rgb(raw)
        if im is None:
            return None, 0, 0
        w, h = im.size
        if max(w, h) > int(max_side):
            im.thumbnail((int(max_side), int(max_side)))
        return im, int(w), int(h)
    except Exception:
        return None, 0, 0


@functools.lru_cache(maxsize=8)
def _hub_snapshot(hf_id: str, top_dir: str) -> str:
    """Download `top_dir/**` once per process (parallel, HF-cached)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        hf_id, repo_type="dataset", allow_patterns=[f"{top_dir}/*"], max_workers=32,
    )


@functools.lru_cache(maxsize=4)
def _hub_zip_dir(hf_id: str, zip_name: str) -> Path:
    """Download and extract a repo image zip once per process."""
    import zipfile
    from huggingface_hub import hf_hub_download

    dest = Path("/tmp/eg2_hub_zips") / hf_id.replace("/", "__")
    marker = dest / f".ok_{zip_name}"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    zp = hf_hub_download(hf_id, zip_name, repo_type="dataset")
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(dest)
    marker.write_text("ok", encoding="utf-8")
    return dest


def _resolve_zip_image(row: dict[str, Any], hf_id: str, img_col: str) -> dict[str, Any]:
    zip_name, path_col = HUB_ZIP_IMAGE_COL[hf_id]
    rel = str(row.get(path_col) or "").lstrip("./")
    if not rel:
        return row
    base = _hub_zip_dir(hf_id, zip_name)
    for cand in (base / rel, base / zip_name.removesuffix(".zip") / rel):
        if cand.exists():
            return {**row, img_col: {"path": str(cand), "bytes": None}}
    return row


def resolve_hub_image(row: dict[str, Any], hf_id: str, img_col: str) -> dict[str, Any]:
    """Fill a null/path image cell from a repo snapshot or zip archive."""
    if hf_id in HUB_ZIP_IMAGE_COL and not isinstance(row.get(img_col), dict):
        try:
            return _resolve_zip_image(row, hf_id, img_col)
        except Exception:
            return row
    path_col = HUB_IMAGE_PATH_COL.get(hf_id)
    if not path_col or not img_col or row.get(img_col) is not None:
        return row
    rel = str(row.get(path_col) or "")
    if not rel:
        return row
    try:
        local = Path(_hub_snapshot(hf_id, rel.split("/")[0])) / rel
    except Exception:
        return row
    return {**row, img_col: {"path": str(local), "bytes": None}} if local.exists() else row


def _is_chat(val: Any) -> bool:
    return isinstance(val, list) and bool(val) and isinstance(val[0], dict)


def _turn_text(turn: dict[str, Any], assistant: bool) -> str:
    if "role" in turn:
        return str(turn.get("content") or "") if (turn["role"] == "assistant") == assistant else ""
    key = "assistant" if assistant else "user"
    return str(turn.get(key) or "")


def _chat_content(val: list[dict[str, Any]], assistant: bool) -> str:
    return " ".join(_turn_text(m, assistant) for m in val).strip()


def _text_value(val: Any) -> str:
    if _is_chat(val):
        return _chat_content(val, False)
    if isinstance(val, list):
        return " ".join(str(x).strip() for x in val if x is not None).strip()
    return str(val).strip()


def extract_text(row: dict[str, Any], txt_cols: list[str]) -> str:
    """Join text columns; chat lists contribute non-assistant turns only."""
    parts = [_text_value(row[c]) for c in txt_cols if row.get(c) is not None]
    return " ".join(p for p in parts if p)


def _label_value(val: Any) -> Any:
    if _is_chat(val):
        return _chat_content(val, True)
    return val.item() if hasattr(val, "item") else val


def extract_labels(row: dict[str, Any], lbl_cols: list[str]) -> Any:
    """Single label value, or dict of labels; chat lists -> assistant turns."""
    if not lbl_cols:
        return None
    if len(lbl_cols) == 1:
        return _label_value(row.get(lbl_cols[0]))
    return {c: _label_value(row.get(c)) for c in lbl_cols}


def detect_cols_from_features(
    features: Any, spec: dict[str, Any],
) -> tuple[str, list[str], list[str]]:
    from datasets import ClassLabel, Image as HfImage

    img_col = spec.get("image_col") or ""
    if img_col and features and img_col not in features:
        img_col = ""
    for k, ft in (features or {}).items():
        if not img_col and isinstance(ft, HfImage):
            img_col = k
    lbl_cols = [c for c in (spec.get("label_cols") or []) if not features or c in features]
    if not lbl_cols and features:
        lbl_cols = [k for k, ft in features.items() if isinstance(ft, ClassLabel) or k in LABEL_HINTS]
    txt_cols = [c for c in (spec.get("text_cols") or []) if not features or c in features]
    return img_col, txt_cols, lbl_cols


def _looks_like_image(v: Any) -> bool:
    return isinstance(v, PilImage.Image) or (isinstance(v, dict) and "bytes" in v)


def detect_cols_from_row(
    row: dict[str, Any], img_col: str, txt_cols: list[str], lbl_cols: list[str],
) -> tuple[str, list[str], list[str]]:
    if not img_col or img_col not in row:
        img_col = next((k for k, v in row.items() if _looks_like_image(v)), "")
    txt_cols = [c for c in txt_cols if c in row]
    lbl_cols = [c for c in lbl_cols if c in row] or [k for k in row if k in LABEL_HINTS]
    if not txt_cols:
        cands = [k for k, v in row.items() if isinstance(v, str) and k != img_col and k not in lbl_cols]
        txt_cols = [k for k in cands if k in TEXT_HINTS] or cands[:2]
    return img_col, txt_cols, lbl_cols


COMMON_ID_COLS = (
    "id", "doc_id", "item_id", "image_id", "tweet_id", "comment_id",
    "question_id", "qid", "uid", "uuid", "filename", "file_name",
    "filepath", "key",
)


def _valid_id_scalar(val: Any) -> bool:
    import math

    if val is None or isinstance(val, (bool, bytes, dict, list, tuple, set)):
        return False
    tname = type(val).__name__
    if tname in ("bool", "bool_", "ndarray"):
        return False
    if isinstance(val, float) or tname.startswith("float"):
        if not math.isfinite(float(val)):
            return False
    return bool(str(val).strip())


def extract_native_id(
    row: dict[str, Any], id_cols: list[str] | tuple[str, ...] = (),
    *, config: str = "default", split: str = "train", split_idx: int = 0,
) -> tuple[str, str]:
    """Extract (native_id, source_key) from row or deterministic positional key."""
    cands = tuple(id_cols) + tuple(c for c in COMMON_ID_COLS if c not in id_cols)
    for col in cands:
        val = row.get(col)
        if _valid_id_scalar(val):
            return str(val).strip(), col
    return f"{config}:{split}:{int(split_idx)}", "positional"


def _dup_strings(values: list[str]) -> set[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for v in values:
        if v in seen:
            dups.add(v)
        seen.add(v)
    return dups


def _resolve_unique(cands: list[str], raw: list[str], cs: list[tuple[str, str, int]]) -> list[str]:
    dups, used, out = _dup_strings(cands), set(cands), []
    for cand, r, (c, s, i) in zip(cands, raw, cs):
        if cand not in dups:
            out.append(cand)
            continue
        alt, k = f"{c}:{s}:{i}:{r}", 0
        while alt in used:
            k += 1
            alt = f"{c}:{s}:{i}:{k}:{r}"
        used.add(alt)
        out.append(alt)
    return out


def ensure_unique_native_ids(
    raw_ids: list[str], configs: list[str], splits: list[str], split_idxs: list[int],
) -> list[str]:
    """Validate lengths/triples/blanks and return strictly unique native_ids."""
    n = len(raw_ids)
    if not (len(configs) == len(splits) == len(split_idxs) == n):
        raise ValueError("Length mismatch across id/config/split/split_idx.")
    triples = [(str(c), str(s), int(i)) for c, s, i in zip(configs, splits, split_idxs)]
    if len(set(triples)) != n:
        raise ValueError("Duplicate (config, split, split_idx) coordinate triple.")
    cleaned = [str(v).strip() for v in raw_ids]
    if any(not v for v in cleaned):
        raise ValueError("Empty native_id encountered.")
    dups = _dup_strings(cleaned)
    if not dups:
        return cleaned
    out = [f"{c}:{s}:{r}" if r in dups else r for r, c, s in zip(cleaned, configs, splits)]
    return _resolve_unique(out, cleaned, triples)


def raw_image_bytes(raw: Any) -> bytes | None:
    """Return raw image bytes when directly available without re-encoding."""
    cell = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
    if isinstance(cell, dict) and isinstance(cell.get("bytes"), (bytes, bytearray)):
        return bytes(cell["bytes"])
    return None


def hash_row_content(
    text: str | None = None, image_bytes: bytes | None = None, *, prefix_len: int = 16,
) -> str:
    """Compute a redacted-safe SHA-256 hex prefix (exact parity with row_index.py)."""
    import hashlib

    if text is None and image_bytes is None:
        return ""
    h = hashlib.sha256()
    if text is not None:
        h.update(text.encode("utf-8"))
    h.update(b"\x00")
    if image_bytes is not None:
        h.update(image_bytes)
    digest = h.hexdigest()
    return digest[:prefix_len] if prefix_len > 0 else digest

