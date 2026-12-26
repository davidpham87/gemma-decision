"""Content-addressed prompt cache, prefix-cache telemetry & async Vibe reviewer.

Pure data helpers stay cleanly separated from atomic disk I/O and the
single-flight `ThreadPoolExecutor` wrapper so both sync and async APO loops
benefit from:
- Layer 1: stable static prefix (`--system-prompt-file`) maximizing provider
  KV cache hits (`usage.cached_input_tokens` from Vibe's `export.json`).
- Layer 2: content-addressed local exact disk cache (0 ms hit, $0 cost).
- Single-flight deduplication + non-blocking submit/poll/wait overlap.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "apo_vibe_cache"


def _sha256_text(text: str, length: int = 32) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def build_cache_key(
    model: str, thinking: str, sys_prompt: str, user_prompt: str,
) -> str:
    """Return deterministic SHA-256 cache key over model, thinking, and prompts."""
    payload = {
        "model": str(model),
        "thinking": str(thinking),
        "sys_sha": _sha256_text(sys_prompt, 64),
        "usr_sha": _sha256_text(user_prompt, 64),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return _sha256_text(raw, 32)


def compute_prefix_hash(sys_prompt: str, policy_block: str) -> str:
    """Return SHA-256[:16] fingerprint of the stable prefix (system + policy)."""
    return _sha256_text(f"{sys_prompt}\n---\n{policy_block}", 16)


def extract_usage_telemetry(export_data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract normalized token/cache/cost telemetry from Vibe `export.json`."""
    data = export_data if isinstance(export_data, Mapping) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    inp = max(0, int(usage.get("input_tokens") or 0))
    cached = max(0, min(inp, int(usage.get("cached_input_tokens") or 0)))
    out = max(0, int(usage.get("output_tokens") or 0))
    total = max(inp + out, int(usage.get("total_tokens") or 0))
    pct = round(100.0 * cached / inp, 2) if inp > 0 else 0.0
    return {
        "input_tokens": inp, "cached_input_tokens": cached,
        "output_tokens": out, "total_tokens": total,
        "cost_usd": round(float(data.get("cost_usd") or 0.0), 6),
        "steps": int(data.get("steps") or 0),
        "provider_cache_hit_pct": pct,
    }


def empty_usage_telemetry() -> dict[str, Any]:
    """Return zeroed telemetry payload for local cache hits or disabled Vibe."""
    return extract_usage_telemetry(None)


def read_local_cache(cache_dir: Path, key: str) -> dict[str, Any] | None:
    """Load cached live Vibe response by exact SHA-256 key, or None if missing."""
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_local_cache(cache_dir: Path, key: str, entry: Mapping[str, Any]) -> Path:
    """Atomically persist a live Vibe response entry to the local cache dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.json"
    fd, tmp_name = tempfile.mkstemp(prefix=f"{key}_", suffix=".tmp", dir=str(cache_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dict(entry), fh, sort_keys=True)
        os.replace(tmp_name, target)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target


def write_static_prompt_file(cache_dir: Path, sys_prompt: str) -> Path:
    """Write invariant system prompt to a content-addressed file for KV caching."""
    prompt_dir = cache_dir / "prefixes"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    target = prompt_dir / f"sys_{_sha256_text(sys_prompt, 16)}.txt"
    if not target.exists():
        target.write_text(sys_prompt, encoding="utf-8")
    return target


def read_export_json(out_dir: Path) -> dict[str, Any] | None:
    """Read `export.json` emitted by `vibe --output-dir`, returning None on miss."""
    exp = out_dir / "export.json"
    if not exp.exists():
        return None
    try:
        raw = json.loads(exp.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _sum_tel(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return float(sum(float(r.get(key) or 0.0) for r in rows))


def _collect_telemetry_rows(iters: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    for rec in iters[1:]:
        an = rec.get("fp_fn_analysis")
        if not isinstance(an, Mapping):
            continue
        rr = an.get("round_reviews")
        if isinstance(rr, Sequence) and not isinstance(rr, (str, bytes)) and rr:
            rows.extend(r for r in rr if isinstance(r, Mapping))
        else:
            rows.append(an.get("vibe_telemetry") or {})
    return rows


def summarize_vibe_telemetry(iters: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Layer 1 (provider KV) + Layer 2 (local exact) cache metrics."""
    tels = _collect_telemetry_rows(iters)
    local_hits = sum(1 for t in tels if t.get("local_cache_hit"))
    dedup_hits = sum(1 for t in tels if t.get("dedup_hit"))
    live_calls = sum(1 for t in tels if t.get("cache_source") == "live_vibe")
    inp = int(_sum_tel(tels, "input_tokens"))
    cached = int(_sum_tel(tels, "cached_input_tokens"))
    return {
        "n_reviews": len(tels), "local_cache_hits": local_hits,
        "local_cache_hit_pct": round(100.0 * local_hits / max(len(tels), 1), 2),
        "dedup_hits": dedup_hits, "live_vibe_calls": live_calls,
        "provider_input_tokens": inp, "provider_cached_tokens": cached,
        "provider_cache_hit_pct": round(100.0 * cached / inp, 2) if inp > 0 else 0.0,
        "total_cost_usd": round(_sum_tel(tels, "cost_usd"), 6),
        "unique_prefixes": len({t.get("prefix_hash") for t in tels if t.get("prefix_hash")}),
    }


def _wrap_cache_hit(cached: Mapping[str, Any], key: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cache_key": key, "cache_source": "local_exact",
        "local_cache_hit": True, "dedup_hit": False,
        "raw": cached.get("raw"), "reason": "local_cache_hit",
        "usage": empty_usage_telemetry(), "meta": dict(meta),
        "elapsed_ms": 0.0, "saved_provider_tokens": int((cached.get("usage") or {}).get("input_tokens") or 0),
    }


class AsyncVibeReviewer:
    """Single-flight async Vibe reviewer with Layer 2 atomic exact disk cache."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, max_workers: int = 1) -> None:
        self.cache_dir = Path(cache_dir)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        self._lock = threading.Lock()
        self._in_flight: dict[str, Future[dict[str, Any]]] = {}
        self._ready: dict[str, dict[str, Any]] = {}
        self.stats = {"local_hits": 0, "dedup_hits": 0, "live_calls": 0}

    def __enter__(self) -> "AsyncVibeReviewer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Shutdown background worker pool gracefully."""
        self._pool.shutdown(wait=True)

    def _run_and_cache(
        self, key: str, runner_fn: Callable[[], tuple[dict[str, Any] | None, str, dict[str, Any]]],
        meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw, reason, usage = runner_fn()
        ok = isinstance(raw, Mapping) and isinstance(raw.get("proposed_refinement"), Mapping)
        if ok:
            write_local_cache(self.cache_dir, key, {"raw": dict(raw), "usage": usage, "meta": dict(meta)})
        return {
            "cache_key": key, "cache_source": "live_vibe" if ok else "fallback",
            "local_cache_hit": False, "dedup_hit": False, "raw": raw, "reason": reason,
            "usage": usage, "meta": dict(meta), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _dispatch_locked(
        self, key: str, meta: Mapping[str, Any],
        runner_fn: Callable[[], tuple[dict[str, Any] | None, str, dict[str, Any]]],
        max_pending: int | None,
    ) -> tuple[str, dict[str, Any] | None]:
        if key in self._ready:
            return "hit", self._ready.pop(key)
        if key in self._in_flight:
            self.stats["dedup_hits"] += 1
            return "dedup", None
        if max_pending is not None and len(self._in_flight) >= max_pending:
            return "busy", None
        self.stats["live_calls"] += 1
        self._in_flight[key] = self._pool.submit(self._run_and_cache, key, runner_fn, meta)
        return "pending", None

    def submit(
        self, key: str, meta: Mapping[str, Any],
        runner_fn: Callable[[], tuple[dict[str, Any] | None, str, dict[str, Any]]],
        max_pending: int | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Submit review non-blockingly; returns ('hit', res) or ('pending'|'dedup'|'busy', None)."""
        cached = read_local_cache(self.cache_dir, key)
        if cached is not None:
            with self._lock:
                self.stats["local_hits"] += 1
            return "hit", _wrap_cache_hit(cached, key, meta)
        with self._lock:
            return self._dispatch_locked(key, meta, runner_fn, max_pending)

    def collect_ready(self) -> list[dict[str, Any]]:
        """Non-blockingly harvest all completed background review results."""
        done_results: list[dict[str, Any]] = []
        with self._lock:
            done_keys = [k for k, fut in self._in_flight.items() if fut.done()]
            for k in done_keys:
                done_results.append(self._in_flight.pop(k).result())
            for item in self._ready.values():
                done_results.append(item)
            self._ready.clear()
        return done_results

    def pending_count(self) -> int:
        """Return count of currently in-flight background Vibe reviews."""
        with self._lock:
            return len(self._in_flight)

    def wait_one(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Wait for the oldest in-flight review to complete and return it."""
        with self._lock:
            if not self._in_flight:
                return None
            key, fut = next(iter(self._in_flight.items()))
        res = fut.result(timeout=timeout)
        with self._lock:
            self._in_flight.pop(key, None)
        return res
