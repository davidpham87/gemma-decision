"""Atomic resumable checkpoint helpers for Evidence-Only Jigsaw benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import xgboost as xgb

from gemma_decision import ParameterizedCEL


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_or_compute_weights(
    cache_path: Path,
    names: list[str],
    compute_fn: Callable[[], np.ndarray],
) -> np.ndarray:
    """Load cached option weight matrix `W` or compute and save atomically."""
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if list(data["names"]) == names:
            print(f"  [ckpt] loaded weights from {cache_path.name}", flush=True)
            return np.asarray(data["W"], dtype=np.float32)
    W = np.asarray(compute_fn(), dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez(tmp, names=np.asarray(names), W=W)
    os.replace(tmp, cache_path)
    print(f"  [ckpt] saved weights to {cache_path.name}", flush=True)
    return W


def _safe_slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def load_model_ckpt(ckpt_dir: Path, name: str) -> dict[str, Any] | None:
    """Load a completed model checkpoint dict if present."""
    p = ckpt_dir / f"{_safe_slug(name)}.json"
    if not p.exists():
        return None
    print(f"  [ckpt] resumed {name}", flush=True)
    return json.loads(p.read_text(encoding="utf-8"))


def save_model_ckpt(
    ckpt_dir: Path,
    name: str,
    summary: dict[str, Any],
    bst: xgb.Booster | None = None,
) -> None:
    """Atomically save a model's JSON summary and optional XGBoost `.ubj`."""
    slug = _safe_slug(name)
    if bst is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_m = ckpt_dir / f"{slug}.tmp.{os.getpid()}.ubj"
        bst.save_model(str(tmp_m))
        os.replace(tmp_m, ckpt_dir / f"{slug}.ubj")
    atomic_write_text(ckpt_dir / f"{slug}.json", json.dumps(summary, indent=2))
    print(f"  [ckpt] saved {name}", flush=True)


def restore_booster_and_cel(
    ckpt_dir: Path, name: str, feature_names: list[str]
) -> tuple[xgb.Booster, ParameterizedCEL]:
    """Reload a checkpointed XGBoost booster and compile its C99 CEL."""
    from gemma_decision import xgboost_to_cel

    bst = xgb.Booster()
    bst.load_model(str(ckpt_dir / f"{_safe_slug(name)}.ubj"))
    cel_expr, _ = xgboost_to_cel(bst, feature_names)
    cel = ParameterizedCEL(cel_expr)
    cel.compile_c(use_openmp=False)
    return bst, cel
