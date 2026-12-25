"""Pluggable headless reviewer backend contract (`ReviewerSpec`).

Represents any headless CLI reviewer (Mistral Vibe, Claude, Gemini, Codex, or a
user-defined script/binary) as plain validated data with open dispatch tables
for stdout and usage parsing. Always executes with `shell=False`.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence

from scripts._apo_vibe_cache import (
    DEFAULT_CACHE_DIR, empty_usage_telemetry, extract_usage_telemetry,
    read_export_json, write_static_prompt_file,
)
from scripts._apo_vibe_judge import parse_vibe_json

VALID_INPUT_MODES = ("file", "stdin", "both")
VALID_PLACEHOLDERS = frozenset({
    "{sys_file}", "{prompt_file}", "{out_dir}",
    "{thinking}", "{timeout}", "{model}",
})

REVIEWER_PRESETS: dict[str, dict[str, Any]] = {
    "vibe": {
        "name": "vibe",
        "model": "mistral-5-flash",
        "thinking": "low",
        "input_mode": "file",
        "env_guard": "VIBE_SESSION",
        "timeout_grace_sec": 15,
        "usage_parser": "vibe_export",
        "stdout_parser": "json_object",
        "enabled": True,
        "argv_template": [
            "vibe", "--system-prompt-file", "{sys_file}",
            "--prompt-file", "{prompt_file}", "--thinking", "{thinking}",
            "--enabled-tools", "read_file", "--max-turns", "4",
            "--time-limit", "{timeout}", "--output", "text",
            "--output-dir", "{out_dir}", "--trust",
        ],
    },
    "stdin-json": {
        "name": "stdin-json",
        "model": "custom",
        "thinking": "",
        "input_mode": "stdin",
        "env_guard": None,
        "timeout_grace_sec": 15,
        "usage_parser": "stdout_usage",
        "stdout_parser": "json_object",
        "enabled": True,
        "argv_template": [],
    },
}


def _parse_stdout_usage(
    raw: Mapping[str, Any] | None, _out_dir: Path,
) -> dict[str, Any]:
    if isinstance(raw, Mapping) and isinstance(raw.get("usage"), Mapping):
        return extract_usage_telemetry(raw)
    return empty_usage_telemetry()


USAGE_PARSERS: dict[str, Callable[[Mapping[str, Any] | None, Path], dict[str, Any]]] = {
    "vibe_export": lambda _raw, out_dir: extract_usage_telemetry(read_export_json(out_dir)),
    "stdout_usage": _parse_stdout_usage,
    "none": lambda _raw, _out_dir: empty_usage_telemetry(),
}

STDOUT_PARSERS: dict[str, Callable[[str], dict[str, Any] | None]] = {
    "json_object": parse_vibe_json,
    "vibe_json": parse_vibe_json,
}


def _extract_placeholders(argv_template: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for tok in argv_template:
        for ph in VALID_PLACEHOLDERS:
            if ph in str(tok):
                found.add(ph)
    return found


def _has_unknown_brace(tok: str) -> bool:
    cleaned = tok
    for ph in VALID_PLACEHOLDERS:
        cleaned = cleaned.replace(ph, "")
    return "{" in cleaned or "}" in cleaned


def validate_reviewer_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a `ReviewerSpec` map and return `{'ok': bool, 'errors': [...]}`."""
    errs: list[str] = []
    argv = spec.get("argv_template")
    if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(x, str) and x for x in argv):
        errs.append("argv_template must be a non-empty list of non-empty strings")
    else:
        for tok in argv:
            if _has_unknown_brace(tok):
                errs.append(f"Unknown placeholder in argv token: {tok}")
    if spec.get("input_mode", "file") not in VALID_INPUT_MODES:
        errs.append(f"Invalid input_mode: {spec.get('input_mode')}")
    if spec.get("usage_parser", "none") not in USAGE_PARSERS:
        errs.append(f"Unknown usage_parser: {spec.get('usage_parser')}")
    if spec.get("stdout_parser", "json_object") not in STDOUT_PARSERS:
        errs.append(f"Unknown stdout_parser: {spec.get('stdout_parser')}")
    return {"ok": len(errs) == 0, "errors": errs}


def default_reviewer_spec(
    preset: str = "vibe", overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fresh `ReviewerSpec` copy from a named preset plus optional overrides."""
    if preset not in REVIEWER_PRESETS:
        raise ValueError(f"Unknown reviewer preset: {preset}")
    spec = copy.deepcopy(REVIEWER_PRESETS[preset])
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                spec[k] = copy.deepcopy(v)
    return spec


def reviewer_spec_from_cmd(
    cmd_str: str, name: str = "custom", model: str = "custom",
    thinking: str = "", input_mode: str | None = None,
    usage_parser: str = "stdout_usage",
) -> dict[str, Any]:
    """Parse a user-supplied command string into a safe `shell=False` `ReviewerSpec`."""
    argv = shlex.split(cmd_str)
    phs = _extract_placeholders(argv)
    mode = input_mode or ("file" if ({"{sys_file}", "{prompt_file}"} & phs) else "stdin")
    return {
        "name": name, "model": model, "thinking": thinking,
        "input_mode": mode, "env_guard": None, "timeout_grace_sec": 15,
        "usage_parser": usage_parser, "stdout_parser": "json_object",
        "enabled": True, "argv_template": argv,
    }


def render_reviewer_argv(
    spec: Mapping[str, Any], bindings: Mapping[str, Any],
) -> list[str]:
    """Substitute known placeholders into `spec['argv_template']` safely."""
    rendered: list[str] = []
    for tok in spec["argv_template"]:
        out = str(tok)
        for ph in VALID_PLACEHOLDERS:
            key = ph.strip("{}")
            if ph in out:
                out = out.replace(ph, str(bindings.get(key, "")))
        rendered.append(out)
    return rendered


def reviewer_label(spec: Mapping[str, Any]) -> str:
    """Return concise human-readable reviewer label for logs and audit bundles."""
    name = str(spec.get("name") or "custom")
    model = str(spec.get("model") or name)
    thinking = str(spec.get("thinking") or "").strip()
    think_part = f" --thinking {thinking}" if thinking else ""
    return f"{model} ({name}{think_part})"


def reviewer_cache_namespace(spec: Mapping[str, Any]) -> str:
    """Return cache namespace matching legacy Vibe keys for default `vibe` preset."""
    name = str(spec.get("name") or "custom")
    model = str(spec.get("model") or name)
    return model if name == "vibe" else f"{name}:{model}"


def reviewer_available(spec: Mapping[str, Any]) -> tuple[bool, str]:
    """Check whether a `ReviewerSpec` binary is enabled, unguarded, and resolvable."""
    if not spec.get("enabled", True):
        return False, "reviewer_disabled"
    guard = spec.get("env_guard")
    if guard and os.environ.get(str(guard)):
        return False, f"recursion_guard_{guard}"
    check = validate_reviewer_spec(spec)
    if not check["ok"]:
        return False, "invalid_reviewer_spec"
    binary = str(spec["argv_template"][0])
    if shutil.which(binary) or (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        return True, "ok"
    return False, f"binary_not_found_{Path(binary).name}"


def load_reviewer_spec(
    spec_path: Path | str | None = None, preset: str = "vibe",
    cmd_override: str | None = None, model_override: str | None = None,
    thinking_override: str | None = None,
) -> dict[str, Any]:
    """Load and validate a `ReviewerSpec` from JSON file, CLI cmd, or preset."""
    if spec_path:
        raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        spec = {**default_reviewer_spec("stdin-json"), **raw}
    elif cmd_override:
        spec = reviewer_spec_from_cmd(cmd_override)
    else:
        spec = default_reviewer_spec(preset)
    if model_override is not None:
        spec["model"] = str(model_override)
    if thinking_override is not None:
        spec["thinking"] = str(thinking_override)
    if spec.get("name") == "vibe" and thinking_override is None:
        spec["thinking"] = os.environ.get("VIBE_THINKING", str(spec.get("thinking") or "low"))
    return spec


def _stdin_payload(
    spec: Mapping[str, Any], sys_prompt: str, user_prompt: str,
) -> str | None:
    mode = spec.get("input_mode", "file")
    if mode not in ("stdin", "both"):
        return None
    phs = _extract_placeholders(spec["argv_template"])
    return user_prompt if "{sys_file}" in phs else f"{sys_prompt}\n\n{user_prompt}"


def run_reviewer_cmd(
    spec: Mapping[str, Any], sys_prompt: str, user_prompt: str,
    time_limit: int = 90, cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Execute any headless reviewer binary via `ReviewerSpec` (`shell=False`)."""
    sys_file, grace = write_static_prompt_file(cache_dir, sys_prompt), int(spec.get("timeout_grace_sec", 15))
    with tempfile.TemporaryDirectory(prefix="apo_rev_") as tmp_dir:
        usr_file, out_dir = Path(tmp_dir) / "prompt.txt", Path(tmp_dir) / "out"
        usr_file.write_text(user_prompt, encoding="utf-8")
        out_dir.mkdir()
        binds = {"sys_file": sys_file, "prompt_file": usr_file, "out_dir": out_dir,
                 "thinking": spec.get("thinking", ""), "timeout": time_limit, "model": spec.get("model", "")}
        cmd, payload = render_reviewer_argv(spec, binds), _stdin_payload(spec, sys_prompt, user_prompt)
        try:
            proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=time_limit + grace, check=False)
            raw = STDOUT_PARSERS[spec.get("stdout_parser", "json_object")](proc.stdout) if proc.returncode == 0 else None
            usage = USAGE_PARSERS[spec.get("usage_parser", "none")](raw, out_dir)
            return (raw, "malformed_json", usage) if proc.returncode == 0 else (None, f"reviewer_exit_{proc.returncode}", usage)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, str(exc)[:60], empty_usage_telemetry()


def reviewer_meta_summary(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact open-map summary for bundle `meta.reviewer`."""
    return {
        "name": str(spec.get("name") or "custom"),
        "model": str(spec.get("model") or "custom"),
        "thinking": str(spec.get("thinking") or ""),
        "input_mode": str(spec.get("input_mode") or "file"),
        "usage_parser": str(spec.get("usage_parser") or "none"),
        "binary": str((spec.get("argv_template") or [""])[0]),
    }
