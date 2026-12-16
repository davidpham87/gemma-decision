"""Dataset download, stratification, dedup, and resumable SQLite embedding helpers."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

from cytoolz import groupby, valmap
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_DATA_ROOT = Path(
    os.environ.get("GEMMA_DECISION_DATA_ROOT", str(REPO_ROOT / "data"))
)
SHARED_MODEL_PATH = Path(
    os.environ.get(
        "GEMMA_DECISION_MODEL_PATH",
        str(REPO_ROOT / "models" / "embeddinggemma-2-text-vision-440m.litertlm"),
    )
)
MODEL_ID = "embeddinggemma-2-text-vision-440m.litertlm:vt70"

CAULDRON_CLASSES = (
    ("chartqa", "chart_data", 0),
    ("docvqa", "document_ocr", 1),
    ("ai2d", "science_diagram", 2),
    ("aokvqa", "natural_photo", 3),
)
MMSD_TARGETS = {"train": 80, "val": 35, "test": 35}
MIN_IMG_SIDE = 32


def normalize_text(text: str) -> str:
    """Normalize text for cross-split deduplication."""
    return " ".join(text.strip().lower().split())


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def http_get_bytes(url: str, retries: int = 4) -> bytes:
    """Fetch URL bytes with retry backoff."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gemma-decision/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP fetch failed for {url}: {last_err}")


def fetch_parquet_urls(dataset: str, config: str) -> dict[str, list[str]]:
    """Fetch HuggingFace parquet file URLs per split."""
    url = f"https://huggingface.co/api/datasets/{dataset}/parquet/{config}"
    return json.loads(http_get_bytes(url).decode("utf-8"))


def load_parquet_table(url: str) -> Any:
    """Download a parquet shard into a PyArrow table."""
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(http_get_bytes(url)))


def encode_valid_rgb_jpeg(raw: bytes) -> tuple[bytes, str] | None:
    """Decode image bytes, enforce >=32x32 RGB, return (jpeg_bytes, sha256)."""
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            if min(im.size) < MIN_IMG_SIDE:
                return None
            buf = io.BytesIO()
            _to_rgb(im).save(buf, format="JPEG", quality=92)
            encoded = buf.getvalue()
            return encoded, sha256_bytes(encoded)
    except Exception:
        return None


def _write_unique_jpeg(raw: bytes, dest: Path, seen_shas: set[str]) -> bool:
    res = encode_valid_rgb_jpeg(raw)
    if res is None:
        return False
    encoded, sha = res
    if sha in seen_shas:
        return False
    seen_shas.add(sha)
    dest.write_bytes(encoded)
    return True


def _to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def _extract_cauldron_text(texts: Any, max_words: int = 140) -> str:
    if not isinstance(texts, list):
        return ""
    parts = [
        f"Q: {u} A: {a}"
        for pair in texts[:2]
        if isinstance(pair, dict)
        for u, a in [((pair.get("user") or "").strip(), (pair.get("assistant") or "").strip())]
        if u and a
    ]
    return " ".join(" ".join(parts).split()[:max_words])


def _cauldron_split_for_idx(idx: int) -> str:
    mod = idx % 4
    if mod < 2:
        return "train"
    return "val" if mod == 2 else "test"


def _collect_cauldron_class(
    cfg: str, label_name: str, label_id: int, img_dir: Path,
    seen_texts: set[str], seen_shas: set[str],
) -> list[dict[str, Any]]:
    url = fetch_parquet_urls("HuggingFaceM4/the_cauldron", cfg)["train"][0]
    tbl = load_parquet_table(url)
    items: list[dict[str, Any]] = []
    step = max(tbl.num_rows // 64, 1)
    for row_idx in range(0, tbl.num_rows, step):
        if len(items) >= 32:
            break
        it = _try_cauldron_row(tbl, row_idx, label_name, label_id, len(items), img_dir, seen_texts, seen_shas)
        if it is not None:
            items.append(it)
    if len(items) < 32:
        raise RuntimeError(f"Only collected {len(items)}/32 for {cfg}")
    return items


def _try_cauldron_row(
    tbl: Any, row_idx: int, label_name: str, label_id: int,
    slot: int, img_dir: Path, seen_texts: set[str], seen_shas: set[str],
) -> dict[str, Any] | None:
    txt = _extract_cauldron_text(tbl.column("texts")[row_idx].as_py())
    norm = normalize_text(txt)
    if len(txt.strip()) < 5 or norm in seen_texts:
        return None
    imgs = tbl.column("images")[row_idx].as_py() or []
    raw = imgs[0].get("bytes") if imgs and isinstance(imgs[0], dict) else None
    cid = f"{label_name}_{slot:02d}"
    img_path = img_dir / f"{cid}.jpg"
    if not raw or not _write_unique_jpeg(raw, img_path, seen_shas):
        return None
    seen_texts.add(norm)
    return _cauldron_record(cid, _cauldron_split_for_idx(slot), label_id, label_name, txt, img_path)


def _cauldron_record(
    cid: str, split: str, label_id: int, label_name: str, txt: str, img_path: Path
) -> dict[str, Any]:
    return {
        "id": cid, "split": split, "label": label_id, "label_name": label_name,
        "text": txt, "image_path": str(img_path),
        "text_asset_id": f"{cid}::txt", "image_asset_id": f"{cid}::img",
    }


def _manifest_ready(ds_json: Path, n_expected: int) -> dict[str, Any] | None:
    if not ds_json.exists():
        return None
    ds = json.loads(ds_json.read_text(encoding="utf-8"))
    items = ds.get("items", [])
    if len(items) == n_expected and all(Path(it["image_path"]).exists() for it in items):
        return ds
    return None


def _build_cauldron_manifest(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "dataset": "HuggingFaceM4/the_cauldron",
        "classes": [c[1] for c in CAULDRON_CLASSES],
        "model_id": MODEL_ID,
        "n_total": 128,
        "splits": {"train": 64, "val": 32, "test": 32},
        "items": items,
    }


def ensure_cauldron_128(out_dir: Path) -> dict[str, Any]:
    """Download/reuse 128 balanced real cauldron items (64 train / 32 val / 32 test)."""
    ds_json, img_dir = out_dir / "dataset.json", out_dir / "images"
    cached = _manifest_ready(ds_json, 128)
    if cached is not None:
        return cached
    img_dir.mkdir(parents=True, exist_ok=True)
    seen_texts: set[str] = set()
    seen_shas: set[str] = set()
    items = [
        it
        for cfg, lname, lid in CAULDRON_CLASSES
        for it in _collect_cauldron_class(cfg, lname, lid, img_dir, seen_texts, seen_shas)
    ]
    ds = _build_cauldron_manifest(items)
    ds_json.write_text(json.dumps(ds, indent=2), encoding="utf-8")
    return ds


def _collect_mmsd_shard(
    tbl: Any, split: str, target_per_label: int, img_dir: Path,
    seen_ids: set[str], seen_texts: set[str], seen_shas: set[str], counts: dict[int, int],
) -> list[dict[str, Any]]:
    labels = tbl.column("label").to_pylist()
    out: list[dict[str, Any]] = []
    for lbl in (0, 1):
        pool = [i for i, v in enumerate(labels) if int(v) == lbl]
        step = max(len(pool) // max(target_per_label * 3, 1), 1)
        for row_idx in pool[::step]:
            if counts[lbl] >= target_per_label:
                break
            rec = _try_mmsd_row(tbl, row_idx, split, lbl, counts[lbl], img_dir, seen_ids, seen_texts, seen_shas)
            if rec is not None:
                counts[lbl] += 1
                out.append(rec)
    return out


def _try_mmsd_row(
    tbl: Any, row_idx: int, split: str, lbl: int, slot: int,
    img_dir: Path, seen_ids: set[str], seen_texts: set[str], seen_shas: set[str],
) -> dict[str, Any] | None:
    orig_id = str(tbl.column("id")[row_idx].as_py())
    txt = str(tbl.column("text")[row_idx].as_py() or "").strip()
    norm = normalize_text(txt)
    if len(txt) < 5 or orig_id in seen_ids or norm in seen_texts:
        return None
    raw = (tbl.column("image")[row_idx].as_py() or {}).get("bytes")
    cid = f"mmsd_{split}_{lbl}_{slot:02d}"
    img_path = img_dir / f"{cid}.jpg"
    if not raw or not _write_unique_jpeg(raw, img_path, seen_shas):
        return None
    seen_ids.add(orig_id)
    seen_texts.add(norm)
    return _mmsd_record(cid, orig_id, split, lbl, txt, img_path)


def _mmsd_record(
    cid: str, orig_id: str, split: str, lbl: int, txt: str, img_path: Path
) -> dict[str, Any]:
    return {
        "id": cid, "orig_id": orig_id, "split": split, "label": lbl,
        "text": txt, "image_path": str(img_path),
        "text_asset_id": f"{cid}::txt",
        "image_asset_id": f"{cid}::img",
        "mm_asset_id": f"{cid}::mm",
    }


def _collect_mmsd_split(
    urls: list[str], split: str, per_label: int, img_dir: Path,
    seen_ids: set[str], seen_texts: set[str], seen_shas: set[str],
) -> list[dict[str, Any]]:
    counts = {0: 0, 1: 0}
    items: list[dict[str, Any]] = []
    for url in urls:
        if counts[0] >= per_label and counts[1] >= per_label:
            break
        tbl = load_parquet_table(url)
        items.extend(_collect_mmsd_shard(tbl, split, per_label, img_dir, seen_ids, seen_texts, seen_shas, counts))
    if counts[0] < per_label or counts[1] < per_label:
        raise RuntimeError(f"MMSD2.0 {split} incomplete: {counts}")
    return items


def ensure_mmsd2_300(out_dir: Path) -> dict[str, Any]:
    """Download/reuse 300 balanced real MMSD2.0 items (160 train / 70 val / 70 test)."""
    ds_json, img_dir = out_dir / "dataset.json", out_dir / "images"
    cached = _manifest_ready(ds_json, 300)
    if cached is not None:
        return cached
    img_dir.mkdir(parents=True, exist_ok=True)
    purls = fetch_parquet_urls("coderchen01/MMSD2.0", "mmsd-clean")
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    seen_shas: set[str] = set()
    split_map = [("train", "train"), ("val", "validation"), ("test", "test")]
    items = [
        it
        for sp, hf_sp in split_map
        for it in _collect_mmsd_split(purls[hf_sp], sp, MMSD_TARGETS[sp], img_dir, seen_ids, seen_texts, seen_shas)
    ]
    ds = _build_mmsd_manifest(items)
    ds_json.write_text(json.dumps(ds, indent=2), encoding="utf-8")
    return ds


def _build_mmsd_manifest(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "dataset": "coderchen01/MMSD2.0",
        "config": "mmsd-clean",
        "model_id": MODEL_ID,
        "n_total": 300,
        "splits": {"train": 160, "val": 70, "test": 70},
        "items": items,
    }


def _assert_disjoint_sets(by_split: dict[str, set[str]], label: str) -> None:
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = by_split[a] & by_split[b]
        if overlap:
            raise AssertionError(f"{label} overlap between {a} and {b}: {len(overlap)}")


def _assert_stratified_counts(items: list[dict[str, Any]], expected: dict[tuple[str, int], int]) -> None:
    actual = valmap(len, groupby(lambda it: (it["split"], int(it["label"])), items))
    if actual != expected:
        raise AssertionError(f"Stratified counts mismatch: {actual} != {expected}")


def verify_zero_split_overlap(items: list[dict[str, Any]], expected: dict[tuple[str, int], int] | None = None) -> None:
    """Assert zero text/orig_id/image-SHA overlap across splits and exact class balance."""
    by_sp = groupby(lambda it: it["split"], items)
    _assert_disjoint_sets(valmap(lambda xs: {normalize_text(x["text"]) for x in xs}, by_sp), "text")
    if all("orig_id" in it for it in items):
        _assert_disjoint_sets(valmap(lambda xs: {str(x["orig_id"]) for x in xs}, by_sp), "orig_id")
    img_shas = valmap(lambda xs: {sha256_bytes(Path(x["image_path"]).read_bytes()) for x in xs}, by_sp)
    _assert_disjoint_sets(img_shas, "image_sha256")
    total_unique_shas = len({s for shas in img_shas.values() for s in shas})
    if total_unique_shas != len(items):
        raise AssertionError(f"Duplicate images within splits: {total_unique_shas} != {len(items)}")
    if expected is not None:
        _assert_stratified_counts(items, expected)


def _register_item_assets(cache: Any, item: dict[str, Any], include_mm: bool) -> None:
    cache.register(id=item["text_asset_id"], description=item["text"])
    cache.register(id=item["image_asset_id"], path=item["image_path"])
    if include_mm:
        cache.register(id=item["mm_asset_id"], description=item["text"], path=item["image_path"])


def _embed_asset_list(
    cache: Any, embedder: Any, asset_ids: list[str],
    batch_size: int, label: str,
) -> float:
    t0 = time.perf_counter()
    for start in range(0, len(asset_ids), batch_size):
        batch = asset_ids[start : start + batch_size]
        cache.get_or_embed_examples(embedder, batch, mode="cls")
        done = min(start + batch_size, len(asset_ids))
        if done % 20 == 0 or done == len(asset_ids):
            print(f"  [{label}] {done}/{len(asset_ids)} embedded", flush=True)
    return (time.perf_counter() - t0) * 1000.0


def populate_sqlite_embeddings(
    db_path: Path, model_path: Path, items: list[dict[str, Any]],
    include_mm: bool, batch_size: int = 10,
) -> dict[str, Any]:
    """Resumably register and embed all items in cls mode into SqliteAssetCache."""
    from gemma_decision import GemmaEmbedder, SqliteAssetCache

    with (
        GemmaEmbedder(model_path, l2_normalize=True, vision_tokens_per_image=70) as emb,
        SqliteAssetCache(db_path, embedding_dim=768, embedding_dtype="float32", store_256_int8=True) as cache,
    ):
        for it in items:
            _register_item_assets(cache, it, include_mm)
        stats = _run_modality_batches(cache, emb, items, include_mm, batch_size)
        db_stats = cache.stats()
    return {"cold_embed_stats": stats, "sqlite_stats": db_stats}


def _run_modality_batches(
    cache: Any, emb: Any, items: list[dict[str, Any]],
    include_mm: bool, batch_size: int,
) -> dict[str, float]:
    n = len(items)
    txt_ms = _embed_asset_list(cache, emb, [it["text_asset_id"] for it in items], batch_size, "txt")
    img_ms = _embed_asset_list(cache, emb, [it["image_asset_id"] for it in items], batch_size, "img")
    mm_ms = _embed_asset_list(cache, emb, [it["mm_asset_id"] for it in items], batch_size, "mm") if include_mm else 0.0
    return _format_embed_stats(n, txt_ms, img_ms, mm_ms, include_mm)


def _format_embed_stats(
    n: int, txt_ms: float, img_ms: float, mm_ms: float, include_mm: bool
) -> dict[str, float]:
    out = {
        f"txt_{n}_ms": round(txt_ms, 2),
        f"img_{n}_ms": round(img_ms, 2),
        "txt_per_item_ms": round(txt_ms / max(n, 1), 2),
        "img_per_item_ms": round(img_ms / max(n, 1), 2),
        "total_cold_embed_ms": round(txt_ms + img_ms + mm_ms, 2),
    }
    if include_mm:
        out[f"mm_{n}_ms"] = round(mm_ms, 2)
        out["mm_per_item_ms"] = round(mm_ms / max(n, 1), 2)
    return out
