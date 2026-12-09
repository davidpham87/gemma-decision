#!/usr/bin/env python3
"""Download the EmbeddingGemma 2 Text 270M LiteRT-LM model for MediaPipe Decision Maker."""

import argparse
import os
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm"
    "/resolve/main/embeddinggemma-2-text-270m.litertlm"
)
DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "embeddinggemma-2-text-270m.litertlm"
)


def download_model(output_path: Path, force: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Model already exists at {output_path} ({size_mb:.1f} MiB). Use --force to re-download.")
        return output_path

    print(f"Downloading EmbeddingGemma 2 Text 270M from:\n  {MODEL_URL}")
    print(f"Destination:\n  {output_path}")

    tmp_path = output_path.with_suffix(".litertlm.part")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    os.replace(tmp_path, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Download complete: {output_path} ({size_mb:.1f} MiB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output .litertlm path")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()
    download_model(args.output, force=args.force)


if __name__ == "__main__":
    main()
