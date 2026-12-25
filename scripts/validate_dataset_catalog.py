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


REQUIRED_RK_KEYS = {
    "row-keys/path", "row-keys/bytes", "row-keys/n-rows",
    "row-keys/source-dataset", "row-keys/source-config",
    "row-keys/splits", "row-keys/source-keys", "row-keys/content-hashed?",
}


def _verify_npz_bijection(emb_full: Path, rk_full: Path, expected_rows: int) -> None:
    import build_row_keys as brk

    _, km = brk.load_embeddings_with_keys(emb_full, rk_full)
    if len(km) != expected_rows:
        raise ValueError(f"{rk_full.name}: n_rows {len(km)} != {expected_rows}")


def _check_one_doc_emb(ds_id: str, ds_n_rows: int | None, srcs: set[str], ed_emb: dict[Any, Any], jd_emb: dict[str, Any]) -> None:
    rk = ed_emb.get(Kw("emb/row-keys"))
    if not isinstance(rk, dict):
        raise ValueError(f"{ds_id}: doc_embeddings missing :emb/row-keys")
    missing = REQUIRED_RK_KEYS - {k.name for k in rk if isinstance(k, Kw)}
    if missing:
        raise ValueError(f"{ds_id}: :emb/row-keys missing {missing}")
    jrk = jd_emb.get("row_keys")
    if not isinstance(jrk, dict) or jrk.get("path") != rk[Kw("row-keys/path")]:
        raise ValueError(f"{ds_id}: EDN<->JSON row_keys parity mismatch")
    emb_full, rk_full = REPO_ROOT / ed_emb[Kw("emb/path")], REPO_ROOT / rk[Kw("row-keys/path")]
    if not emb_full.exists() or not rk_full.exists():
        raise ValueError(f"{ds_id}: missing {emb_full} or {rk_full}")
    if rk_full.stat().st_size != rk[Kw("row-keys/bytes")]:
        raise ValueError(f"{ds_id}: row_keys byte size drift")
    if rk[Kw("row-keys/source-dataset")] not in srcs:
        raise ValueError(f"{ds_id}: source-dataset not in :dataset/sources")
    if ds_n_rows is not None and rk[Kw("row-keys/n-rows")] != ds_n_rows:
        raise ValueError(f"{ds_id}: row_keys n-rows != dataset/n-rows")
    _verify_npz_bijection(emb_full, rk_full, rk[Kw("row-keys/n-rows")])


def _check_drive_parity(ds_id: str, ed_emb: dict[Any, Any], jd_emb: dict[str, Any]) -> None:
    for ek, jk in (
        ("emb/storage", "storage"), ("emb/status", "status"),
        ("emb/n-chunks", "n_chunks"), ("emb/drive-file-id", "drive_file_id"),
    ):
        ev = ed_emb.get(Kw(ek))
        ev_cmp = ev.name if isinstance(ev, Kw) else ev
        if ev_cmp != jd_emb.get(jk):
            raise ValueError(f"{ds_id}: EDN<->JSON {ek} mismatch ({ev_cmp!r} vs {jd_emb.get(jk)!r})")


def _check_drive_ratio(ds_id: str, drive_entry: dict[str, Any] | None) -> None:
    if not drive_entry or not drive_entry.get("merged_file"):
        return
    ratio = drive_entry["merged_file"]["bytes"] / max(drive_entry["chunks_bytes"], 1)
    # savez_compressed merged NPZs from raw savez chunks compress to ~0.30.
    if not (0.25 <= ratio <= 1.25):
        raise ValueError(f"{ds_id}: merged/chunks byte ratio {ratio:.3f} out of [0.25, 1.25]")


def _check_drive_doc_emb(ds_id: str, srcs: set[str], ed_emb: dict[Any, Any], jd_emb: dict[str, Any], drive_entry: dict[str, Any] | None = None) -> None:
    rk = ed_emb.get(Kw("emb/row-keys"))
    if not isinstance(rk, dict):
        raise ValueError(f"{ds_id}: doc_embeddings_vt140 missing :emb/row-keys")
    missing = REQUIRED_RK_KEYS - {k.name for k in rk if isinstance(k, Kw)}
    if missing:
        raise ValueError(f"{ds_id}: vt140 :emb/row-keys missing {missing}")
    jrk = jd_emb.get("row_keys")
    if not isinstance(jrk, dict) or jrk.get("n_rows") != rk[Kw("row-keys/n-rows")]:
        raise ValueError(f"{ds_id}: EDN<->JSON vt140 row_keys parity mismatch")
    _check_drive_parity(ds_id, ed_emb, jd_emb)
    if not rk.get(Kw("row-keys/drive-file-id")) or int(rk[Kw("row-keys/bytes")]) <= 0:
        raise ValueError(f"{ds_id}: vt140 missing uploaded row_keys.npz drive-file-id or bytes")
    if ed_emb.get(Kw("emb/storage")) != Kw("gdrive") or not ed_emb.get(Kw("emb/drive-folder-id")):
        raise ValueError(f"{ds_id}: vt140 missing :emb/storage :gdrive or :emb/drive-folder-id")
    if rk[Kw("row-keys/source-dataset")] not in srcs:
        raise ValueError(f"{ds_id}: vt140 source-dataset not in :dataset/sources")
    _check_drive_ratio(ds_id, drive_entry)


def _check_doc_embeddings_linkage(edn_cat: dict[Any, Any], json_cat: dict[str, Any]) -> tuple[int, int]:
    from _catalog_projections import load_drive_vt140_manifest

    drive_map = load_drive_vt140_manifest()
    n_local = n_drive = 0
    for ed, jd in zip(edn_cat[Kw("catalog/datasets")], json_cat["datasets"]):
        ds_id = ed[Kw("dataset/id")]
        srcs = {s[Kw("source/label")] for s in ed[Kw("dataset/sources")]}
        for ee, je in zip(ed[Kw("dataset/embeddings")], jd["embeddings"]):
            kind = ee[Kw("emb/kind")]
            if kind == "doc_embeddings":
                _check_one_doc_emb(ds_id, ed[Kw("dataset/n-rows")], srcs, ee, je)
                n_local += 1
            elif kind == "doc_embeddings_vt140":
                _check_drive_doc_emb(ds_id, srcs, ee, je, drive_map.get(ds_id))
                n_drive += 1
    return n_local, n_drive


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
    n_local, n_drive = _check_doc_embeddings_linkage(edn_cat, json_cat)
    print(f"PASS: schema.edn parsed, schema.cljc balanced, {len(ids)} unique datasets valid")
    print(f"PASS: EDN<->JSON parity, projection monotonicity & scaling verified")
    print(f"PASS: {n_local} local doc_embeddings (bijective row_keys.npz) + {n_drive} Drive vt140 exports verified")
    print(f"PASS: dataset_examples.json = {ex_bytes} bytes (<1.5MB), NSFW redaction clean")


if __name__ == "__main__":
    main()
