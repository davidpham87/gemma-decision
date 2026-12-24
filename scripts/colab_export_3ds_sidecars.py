"""Export aligned non-image text & sub-label sidecars for 3 unredacted datasets via Colab CPU.

Uses PyArrow column projection over HfFileSystem (skipping image columns) to keep
downloads tiny and fast. Always stops the Colab CPU session in `finally:`.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SESSION = "apo-sidecars-cpu"
REMOTE_SCRIPT = "/content/colab_export_3ds_sidecars.py"
REMOTE_DIR = Path("/content/sidecars")
LOCAL_ROOT = (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content")) / "data" / "embed_vt140"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"[REMOTE] Wrote {path} ({len(rows)} rows, {path.stat().st_size:,} bytes)", flush=True)


def _read_hf_parquet_non_img(fs: Any, pattern: str, split_name: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    files = sorted(fs.glob(pattern))
    rows: list[dict[str, Any]] = []
    for fp in files:
        with fs.open(fp, "rb") as f:
            pf = pq.ParquetFile(f)
            cols = [c for c in pf.schema_arrow.names if "image" not in c.lower() and "img" not in c.lower()]
            tbl = pf.read(columns=cols)
            for item in tbl.to_pylist():
                item["_split"] = split_name
                rows.append(item)
    return rows


def _export_thruvislies(fs: Any) -> None:
    rows = _read_hf_parquet_non_img(fs, "datasets/XAIber-lab/thruvislies-covid19/data/train-*.parquet", "train")
    for idx, r in enumerate(rows):
        r["row_idx"] = idx
    _write_jsonl_gz(REMOTE_DIR / "thruvislies_covid19_sidecar.jsonl.gz", rows)


def _load_crisismmd_split(sub: str, sp: str) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("QCRI/CrisisMMD", f"{sub}/{sp}.json", repo_type="dataset", token=False)
    raw = Path(p).read_text(encoding="utf-8").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return list(parsed.values()) if all(isinstance(v, dict) for v in parsed.values()) else [parsed]
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _export_crisismmd() -> None:
    hum_map, dmg_map = {}, {}
    for sp in ("train", "dev", "test"):
        for r in _load_crisismmd_split("humanitarian", sp):
            hum_map[(str(r.get("tweet_id", "")), str(r.get("image_id", "")))] = r.get("label") or r.get("label_text")
        for r in _load_crisismmd_split("damage", sp):
            dmg_map[(str(r.get("tweet_id", "")), str(r.get("image_id", "")))] = r.get("label") or r.get("label_image")
    rows: list[dict[str, Any]] = []
    for sp in ("train", "dev", "test"):
        for r in _load_crisismmd_split("informative", sp):
            key = (str(r.get("tweet_id", "")), str(r.get("image_id", "")))
            row = {k: v for k, v in r.items() if "image" not in k.lower() or k in ("image_id", "label_image")}
            row.update({"row_idx": len(rows), "_split": sp, "tweet_text": r.get("tweet_text") or r.get("text") or "",
                        "humanitarian_label": hum_map.get(key), "damage_label": dmg_map.get(key)})
            rows.append(row)
    _write_jsonl_gz(REMOTE_DIR / "crisismmd_sidecar.jsonl.gz", rows)


def _export_shopify(fs: Any) -> None:
    rows = (
        _read_hf_parquet_non_img(fs, "datasets/Shopify/product-catalogue/data/train-*.parquet", "train")
        + _read_hf_parquet_non_img(fs, "datasets/Shopify/product-catalogue/data/test-*.parquet", "test")
    )
    if rows:
        print("[REMOTE] shopify keys:", sorted(rows[0].keys()), flush=True)
    compact = []
    for idx, r in enumerate(rows):
        item = {"row_idx": idx}
        for k, v in r.items():
            item[k] = v[:400] if isinstance(v, str) else v
        compact.append(item)
    _write_jsonl_gz(REMOTE_DIR / "shopify_product_catalogue_sidecar.jsonl.gz", compact)


def run_remote() -> None:
    """Execute inside Colab CPU runtime to export requested non-image sidecars."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=False)
    only = os.environ.get("COLAB_ONLY", "").strip()
    targets = tuple(only.split(",")) if only else DATASETS
    if "thruvislies_covid19" in targets:
        _export_thruvislies(fs)
    if "crisismmd" in targets:
        _export_crisismmd()
    if "shopify_product_catalogue" in targets:
        _export_shopify(fs)


def _run_cmd(cmd: list[str], check: bool = True) -> None:
    print("[CMD]", " ".join(cmd[:5]), "...", flush=True)
    subprocess.run(cmd, check=check)


def run_local() -> None:
    """Start Colab CPU, export sidecars, download locally, and stop session."""
    only = os.environ.get("COLAB_ONLY", "").strip()
    targets = tuple(only.split(",")) if only else DATASETS
    _run_cmd(["colab", "start", "-s", SESSION])
    try:
        cmd = [
            "colab", "exec", "-s", SESSION, "--timeout", "0",
            "--env", "COLAB_EXPORT_REMOTE=1",
        ]
        if only:
            cmd.extend(["--env", f"COLAB_ONLY={only}"])
        cmd.extend(["-f", str(Path(__file__).resolve())])
        _run_cmd(cmd)
        for ds in targets:
            dst = LOCAL_ROOT / ds / "texts_and_sublabels.jsonl.gz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            _run_cmd(["colab", "download", "-s", SESSION, str(REMOTE_DIR / f"{ds}_sidecar.jsonl.gz"), str(dst)])
    finally:
        _run_cmd(["colab", "stop", "-s", SESSION], check=False)


if __name__ == "__main__":
    if os.environ.get("COLAB_EXPORT_REMOTE") == "1":
        run_remote()
    else:
        run_local()
