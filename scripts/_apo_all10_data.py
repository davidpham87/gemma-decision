"""Unified 10-dataset embedding loader & SHA-256-verified observation resolver.

Provides a single plain-data dataset dict contract across:
- 3 multimodal datasets (`data/embed_vt140/`): local `texts_and_sublabels.jsonl.gz`
- 6 local datasets (`data/full_256d_int8/`) + `mmsd2` (`data/mmsd2_full_256d_int8/`):
  on-demand cached original observation retrieval from
  `https://datasets-server.huggingface.co/rows` indexed via `row_keys.npz`
  and verified against `content_hashes` via `RowKeyMap.verify_content_hash`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.parse
import urllib.request

import numpy as np

from gemma_decision.row_index import load_embeddings_with_keys
from scripts._all6_apo_helpers import (
    JIGSAW_COLS,
    banking77_top10_binary,
    carve_train_val,
    carve_train_val_test,
    goemotions_targets,
    verify_split_disjointness,
)
from scripts._apo_3ds_common import dequantize_l2, load_cached_dataset

ROOT = Path(__file__).resolve().parents[1]
FULL_256_DIR = ROOT / "data" / "full_256d_int8"
MMSD2_DIR = ROOT / "data" / "mmsd2_full_256d_int8"
THREE_DS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")
SIX_DS = ("ag_news", "banking77", "goemotions", "jigsaw", "scienceqa_mm", "sst2")
ALL10_DATASETS = (*THREE_DS, *SIX_DS, "mmsd2")

HF_OBS_SPECS: dict[str, dict[str, Any]] = {
    "ag_news": {"hf_id": "fancyzhx/ag_news", "cfg": "default", "txt_col": "text"},
    "banking77": {"hf_id": "mteb/banking77", "cfg": "default", "txt_col": "text"},
    "goemotions": {"hf_id": "google-research-datasets/go_emotions", "cfg": "simplified", "txt_col": "text"},
    "jigsaw": {"hf_id": "thesofakillers/jigsaw-toxic-comment-classification-challenge", "cfg": "default", "txt_col": "comment_text"},
    "scienceqa_mm": {"hf_id": "derek-thomas/ScienceQA", "cfg": "default", "txt_col": "question"},
    "sst2": {"hf_id": "stanfordnlp/sst2", "cfg": "default", "txt_col": "sentence"},
    "mmsd2": {"hf_id": "coderchen01/MMSD2.0", "cfg": "mmsd-v2", "txt_col": "text"},
}

_AG_CATS = ("World", "Sports", "Business", "Sci/Tech")
_GOE_NAMES = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
)


def _canonical_obs_text(ds_id: str, row: Mapping[str, Any]) -> str:
    if ds_id == "scienceqa_mm":
        return f"{row.get('question', '')} {row.get('hint', '')}".strip()
    col = HF_OBS_SPECS[ds_id]["txt_col"]
    return str(row.get(col, ""))


def _extract_obs_sublabels(ds_id: str, row: Mapping[str, Any]) -> list[str]:
    if ds_id == "ag_news":
        lbl = int(row.get("label", -1))
        return [_AG_CATS[lbl]] if 0 <= lbl < 4 else []
    if ds_id == "banking77":
        return [str(row["label_text"])] if row.get("label_text") else []
    if ds_id == "goemotions":
        ids = row.get("labels") or []
        return [_GOE_NAMES[int(i)] for i in ids if 0 <= int(i) < len(_GOE_NAMES)]
    if ds_id == "jigsaw":
        return [c for c in JIGSAW_COLS if int(row.get(c, 0)) > 0] or ["clean"]
    if ds_id == "scienceqa_mm":
        return [str(row[k]) for k in ("subject", "topic", "category") if row.get(k)]
    if ds_id == "sst2":
        return ["positive" if int(row.get("label", 0)) > 0 else "negative"]
    return ["sarcastic" if int(row.get("label", 0)) > 0 else "literal"]


def _retry_delay(exc: Exception, attempt: int) -> float:
    hdrs = getattr(exc, "headers", None)
    ra = hdrs.get("Retry-After") if hdrs else None
    if ra and str(ra).isdigit():
        return min(float(ra) + 0.5, 45.0)
    return min(2.0 * (2 ** attempt), 30.0)


def _fetch_hf_row(hf_id: str, cfg: str, split: str, split_idx: int) -> dict[str, Any]:
    q = urllib.parse.urlencode({"dataset": hf_id, "config": cfg, "split": split, "offset": int(split_idx), "length": 1})
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    headers = {"User-Agent": "gemma-decision-apo/1.0"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    for attempt in range(7):
        try:
            time.sleep(0.18)
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=25) as resp:
                return dict(json.loads(resp.read().decode("utf-8"))["rows"][0]["row"])
        except Exception as exc:
            if attempt == 6:
                raise
            time.sleep(_retry_delay(exc, attempt))
    return {}


class CachedHFObsResolver:
    """Thread-safe disk-cached original observation fetcher with SHA-256 check."""

    def __init__(self, ds_id: str, cache_path: Path, rk: Any) -> None:
        self.ds_id = ds_id
        self.spec = HF_OBS_SPECS[ds_id]
        self.cache_path = cache_path
        self.rk = rk
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache_locked(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def _fetch_one(self, idx: int) -> tuple[str, dict[str, Any]]:
        meta = self.rk.record_meta(idx)
        cfg = str(meta["config"] or self.spec["cfg"])
        row = _fetch_hf_row(self.spec["hf_id"], cfg, str(meta["split"]), int(meta["split_idx"]))
        txt = _canonical_obs_text(self.ds_id, row)
        ok = bool(self.rk.verify_content_hash(idx, text=txt))
        return str(idx), {
            "sample_text": txt[:360],
            "sublabels": _extract_obs_sublabels(self.ds_id, row),
            "hash_verified": ok,
        }

    def fetch_many(self, row_indices: Sequence[int]) -> dict[int, dict[str, Any]]:
        idxs = [int(i) for i in row_indices]
        with self._lock:
            missing = sorted({i for i in idxs if str(i) not in self._cache})
        for start in range(0, len(missing), 12):
            batch = missing[start:start + 12]
            with ThreadPoolExecutor(max_workers=2) as pool:
                fetched = dict(pool.map(self._fetch_one, batch))
            with self._lock:
                self._cache.update(fetched)
                self._save_cache_locked()
        with self._lock:
            return {i: dict(self._cache[str(i)]) for i in idxs}


def _resolve_target_and_splits(
    ds_id: str, raw: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if ds_id == "ag_news":
        return (raw["labels"] == 3).astype(np.int64), carve_train_val(raw["splits"], raw["labels"], 0.10, 42)
    if ds_id == "banking77":
        sp = carve_train_val(raw["splits"], raw["labels"], 0.15, 42)
        return banking77_top10_binary(raw["labels"], sp)[0], sp
    if ds_id == "goemotions":
        return goemotions_targets(raw["labels_28"])[1], raw["splits"].astype(np.int8)
    if ds_id == "jigsaw":
        return (raw["labels"] > 0).astype(np.int64), carve_train_val_test(raw["labels"], 0.10, 0.10, 42)
    if ds_id == "scienceqa_mm":
        return (raw["labels"] == 0).astype(np.int64), raw["splits"].astype(np.int8)
    if ds_id == "sst2":
        return (raw["labels"] > 0).astype(np.int64), carve_train_val(raw["splits"], raw["labels"], 0.10, 42, 1)
    return (raw["labels"] > 0).astype(np.int64), raw["splits"].astype(np.int8)


def _dequant_modalities(raw: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    mods: dict[str, np.ndarray] = {"txt": dequantize_l2(raw["txt_i8"], raw["txt_scale"])}
    if "img_i8" in raw and "mm_i8" in raw:
        mods["img"] = dequantize_l2(raw["img_i8"], raw["img_scale"])
        mods["mm"] = dequantize_l2(raw["mm_i8"], raw["mm_scale"])
        cos_it = np.clip(np.sum(mods["img"] * mods["txt"], axis=1), -1.0, 1.0).astype(np.float32)
    else:
        cos_it = np.ones(len(mods["txt"]), dtype=np.float32)
    return mods, cos_it


def dataset_dir_for(ds_id: str) -> Path:
    """Return local cached embedding directory for any of the 10 datasets."""
    if ds_id in THREE_DS:
        return ROOT / "data" / "embed_vt140" / ds_id
    return MMSD2_DIR if ds_id == "mmsd2" else FULL_256_DIR / ds_id


def load_any_dataset(ds_id: str) -> dict[str, Any]:
    """Load any of the 10 datasets with verified RowKeyMap & obs resolver."""
    if ds_id in THREE_DS:
        return load_cached_dataset(ds_id)
    ddir = dataset_dir_for(ds_id)
    raw, row_keys = load_embeddings_with_keys(ddir / "embeddings_256d_int8.npz")
    y, sp = _resolve_target_and_splits(ds_id, raw)
    verify_split_disjointness(sp)
    mods, cos_it = _dequant_modalities(raw)
    n = len(y)
    resolver = CachedHFObsResolver(ds_id, ddir / "obs_cache.json", row_keys)
    return {
        "dataset_id": ds_id, "modalities": mods, "cos_it": cos_it,
        "seq_lens": np.zeros(n, dtype=np.int32), "img_widths": np.zeros(n, dtype=np.int32),
        "img_heights": np.zeros(n, dtype=np.int32), "row_indices": np.arange(n, dtype=np.int64),
        "y": y, "aux": {}, "top_cats": [], "labels_raw": [],
        "tr": np.flatnonzero(sp == 0), "va": np.flatnonzero(sp == 1), "te": np.flatnonzero(sp == 2),
        "sp": sp, "row_keys": row_keys, "sidecar": [], "obs_resolver": resolver,
    }
