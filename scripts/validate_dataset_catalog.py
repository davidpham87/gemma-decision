"""Strict validator for datasets.edn, schema.edn, schema.cljc, JSON parity, and math invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _catalog_edn import Kw, loads_edn  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
SCHEMA_PATH = REPO_ROOT / "data" / "catalog" / "schema.edn"
CLJC_PATH = REPO_ROOT / "data" / "catalog" / "schema.cljc"
EDN_PATH = REPO_ROOT / "data" / "catalog" / "datasets.edn"
JSON_PATH = REPO_ROOT / "webapp" / "public" / "data" / "datasets_catalog.json"
EX_PATH = REPO_ROOT / "webapp" / "public" / "data" / "dataset_examples.json"

ALLOWED_STATUS = {
    "trained-embedded", "benchmarked-external", "ready-image-text",
    "ready-image-only", "needs-wrapper-audio", "needs-wrapper-video",
    "excluded-trap",
}
ALLOWED_DOMAIN = {
    "trust-safety", "misinfo-fraud", "crisis",
    "general-mm", "text-baseline", "synthetic",
}
ALLOWED_MODALITY = {
    "image+text", "image-only", "text-only", "video+audio+text",
    "audio+text", "audio-only", "video+audio", "url+html", "omni-modal",
}
ALLOWED_ACCESS = {
    "local", "open-hf", "gated-auto", "gated-manual",
    "open-gh", "open-zenodo", "kaggle", "form-gated", "unavailable",
}
ALLOWED_TIER = {"short", "medium", "long", "none"}
REQUIRED_DS_KEYS = {
    "dataset/id", "dataset/name", "dataset/aliases", "dataset/status",
    "dataset/domain", "dataset/modality", "dataset/task-schema",
    "dataset/n-rows", "dataset/size-label", "dataset/text-length-tier",
    "dataset/n-images-per-row", "dataset/sources", "dataset/access",
    "dataset/license", "dataset/caveats", "dataset/embeddings",
    "dataset/linked-artifacts", "dataset/projections", "dataset/comments",
    "dataset/example-count",
}
REDACTED_IDS = {
    "beavertails_v", "toxictags", "mm_safetybench", "vlsbench",
    "memelens", "scaledf", "safesora",
}


def _check_delims(path: Path) -> None:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str = esc = in_cmt = False
    for ch in path.read_text(encoding="utf-8"):
        if in_cmt:
            in_cmt = ch != "\n"
        elif in_str:
            in_str, esc = not (ch == '"' and not esc), (ch == "\\" and not esc)
        elif ch == ";":
            in_cmt = True
        elif ch == '"':
            in_str = True
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}" and (not stack or stack.pop() != pairs[ch]):
            raise ValueError(f"Unbalanced delimiter {ch!r} in {path.name}")
    if stack or in_str:
        raise ValueError(f"Unclosed delimiter or string in {path.name}")


def _check_comments(comments: list[dict[Any, Any]], where: str) -> None:
    req = {Kw("comment/id"), Kw("comment/author"), Kw("comment/created-at"), Kw("comment/body")}
    for c in comments:
        missing = req - set(c.keys())
        if missing:
            raise ValueError(f"{where} comment missing keys: {missing}")
        tags = c.get(Kw("comment/tags"), [])
        if not all(isinstance(t, Kw) for t in tags):
            raise ValueError(f"{where} comment tags must be EDN keywords")


def _check_proj_bounds(proj: dict[str, Any], label: str) -> None:
    vals = [proj.get(k) for k in ("a100_8x_sec", "a100_5x_sec", "t4_sec", "cpu_sec")]
    if all(v is None for v in vals):
        return
    if any(v is None for v in vals):
        raise ValueError(f"{label}: mixed null/non-null projection values")
    a8, a5, t4, cpu = vals
    if not (0 <= a8 <= a5 <= t4 <= cpu):
        raise ValueError(f"{label}: monotonicity violated {vals}")


def _check_scaling(ds: dict[str, Any]) -> None:
    full = ds["projections"]["full"]
    s10k = ds["projections"]["sample_10k"]
    _check_proj_bounds(full, f"{ds['id']}.full")
    _check_proj_bounds(s10k, f"{ds['id']}.sample_10k")
    n_rows = ds["n_rows"]
    if n_rows is not None and n_rows >= 10000 and full["t4_sec"] is not None:
        ratio = full["cpu_sec"] / s10k["cpu_sec"]
        expected = n_rows / 10000.0
        if abs(ratio - expected) / expected > 0.02:
            raise ValueError(f"{ds['id']}: CPU scaling mismatch {ratio:.4f} vs {expected:.4f}")


def _check_edn_dataset(ds: dict[Any, Any]) -> str:
    keys = {k.name for k in ds.keys() if isinstance(k, Kw)}
    missing = REQUIRED_DS_KEYS - keys
    if missing:
        raise ValueError(f"EDN dataset missing keys: {missing}")
    ds_id = ds[Kw("dataset/id")]
    if ds[Kw("dataset/status")].name not in ALLOWED_STATUS:
        raise ValueError(f"{ds_id}: invalid status")
    if ds[Kw("dataset/domain")].name not in ALLOWED_DOMAIN:
        raise ValueError(f"{ds_id}: invalid domain")
    if ds[Kw("dataset/modality")].name not in ALLOWED_MODALITY:
        raise ValueError(f"{ds_id}: invalid modality")
    if ds[Kw("dataset/access")].name not in ALLOWED_ACCESS:
        raise ValueError(f"{ds_id}: invalid access")
    if ds[Kw("dataset/text-length-tier")].name not in ALLOWED_TIER:
        raise ValueError(f"{ds_id}: invalid text-length-tier")
    _check_comments(ds[Kw("dataset/comments")], ds_id)
    return ds_id


def _check_parity(edn_cat: dict[Any, Any], json_cat: dict[str, Any]) -> None:
    edn_ds = edn_cat[Kw("catalog/datasets")]
    json_ds = json_cat["datasets"]
    if len(edn_ds) != len(json_ds):
        raise ValueError(f"Count mismatch: EDN={len(edn_ds)} JSON={len(json_ds)}")
    for ed, jd in zip(edn_ds, json_ds):
        if ed[Kw("dataset/id")] != jd["id"]:
            raise ValueError(f"ID mismatch: {ed[Kw('dataset/id')]} vs {jd['id']}")
        if ed[Kw("dataset/status")].name != jd["status"]:
            raise ValueError(f"Status mismatch on {jd['id']}")
        if ed[Kw("dataset/n-rows")] != jd["n_rows"]:
            raise ValueError(f"n_rows mismatch on {jd['id']}")
        if ed[Kw("dataset/example-count")] != jd["example_count"]:
            raise ValueError(f"example_count mismatch on {jd['id']}")
        ep = ed[Kw("dataset/projections")][Kw("full")][Kw("t4-sec")]
        if ep != jd["projections"]["full"]["t4_sec"]:
            raise ValueError(f"t4_sec parity mismatch on {jd['id']}")


def _check_examples(json_cat: dict[str, Any]) -> int:
    size = EX_PATH.stat().st_size
    if size > 1_500_000:
        raise ValueError(f"dataset_examples.json exceeds 1.5MB ({size} bytes)")
    ex_data = json.loads(EX_PATH.read_text(encoding="utf-8"))
    by_id = ex_data["examples_by_dataset"]
    for ds in json_cat["datasets"]:
        ds_id = ds["id"]
        rows = by_id.get(ds_id, [])
        if len(rows) != ds["example_count"] or len(rows) == 0:
            raise ValueError(f"{ds_id}: example count mismatch ({len(rows)} vs {ds['example_count']})")
        if ds_id in REDACTED_IDS:
            for r in rows:
                if r.get("image_url"):
                    raise ValueError(f"SAFETY: unredacted image_url in {ds_id}")
    return size


def main() -> None:
    _check_delims(CLJC_PATH)
    loads_edn(SCHEMA_PATH.read_text(encoding="utf-8"))
    edn_cat = loads_edn(EDN_PATH.read_text(encoding="utf-8"))
    json_cat = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    _check_comments(edn_cat[Kw("catalog/comments")], "catalog")
    ids = [_check_edn_dataset(d) for d in edn_cat[Kw("catalog/datasets")]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate dataset IDs detected")
    _check_parity(edn_cat, json_cat)
    for jd in json_cat["datasets"]:
        _check_scaling(jd)
    ex_bytes = _check_examples(json_cat)
    print(f"PASS: schema.edn parsed, schema.cljc balanced, {len(ids)} unique datasets valid")
    print(f"PASS: EDN<->JSON parity, projection monotonicity & scaling verified")
    print(f"PASS: dataset_examples.json = {ex_bytes} bytes (<1.5MB), NSFW redaction clean")


if __name__ == "__main__":
    main()
