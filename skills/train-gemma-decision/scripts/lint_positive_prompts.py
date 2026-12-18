"""Dataset-agnostic positive-terms prompt bank linter for APO schemas.

Checks a JSON prompt bank for:
  1. Negation tokens that leak into bi-encoder embeddings.
  2. Duplicate prompt names or duplicate prompt strings.
  3. Optional required-group coverage (ensuring every composite sub-label
     has at least one dedicated affirmative sub-question).

Input JSON schema (list of dicts or {"prompts": [...]}):
  [{"name": "...", "group": "...", "prompt": "..."}, ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

NEGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("no", re.compile(r"\bno\b", re.IGNORECASE)),
    ("not", re.compile(r"\bnot\b", re.IGNORECASE)),
    ("without", re.compile(r"\bwithout\b", re.IGNORECASE)),
    ("zero", re.compile(r"\bzero\b", re.IGNORECASE)),
    ("never", re.compile(r"\bnever\b", re.IGNORECASE)),
    ("non-", re.compile(r"\bnon-", re.IGNORECASE)),
    ("unironic", re.compile(r"\bunironic\b", re.IGNORECASE)),
    ("lack", re.compile(r"\black\b", re.IGNORECASE)),
    ("absent", re.compile(r"\babsent\b", re.IGNORECASE)),
    ("free of", re.compile(r"\bfree\s+of\b", re.IGNORECASE)),
    ("nothing", re.compile(r"\bnothing\b", re.IGNORECASE)),
    ("neither", re.compile(r"\bneither\b", re.IGNORECASE)),
    ("nor", re.compile(r"\bnor\b", re.IGNORECASE)),
    ("n't", re.compile(r"n't\b", re.IGNORECASE)),
    ("none", re.compile(r"\bnone\b", re.IGNORECASE)),
    ("nobody", re.compile(r"\bnobody\b", re.IGNORECASE)),
    ("cannot", re.compile(r"\bcannot\b", re.IGNORECASE)),
)


def lint_prompt_text(text: str) -> dict[str, Any]:
    """Return {'ok': bool, 'violations': list[str]} for one prompt string."""
    hits = [lbl for lbl, pat in NEGATION_PATTERNS if pat.search(text)]
    return {"ok": len(hits) == 0, "violations": hits}


def _find_duplicates(items: Sequence[str]) -> list[str]:
    """Return sorted list of duplicated non-empty strings."""
    seen: set[str] = set()
    dups: set[str] = set()
    for s in items:
        if s in seen:
            dups.add(s)
        seen.add(s)
    return sorted(dups)


def _normalize_entries(raw: Any) -> list[dict[str, str]]:
    """Normalize JSON list of strings or dicts into plain entry dicts."""
    items = raw["prompts"] if isinstance(raw, dict) else raw
    out: list[dict[str, str]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            out.append({"name": f"prompt_{idx}", "group": "", "prompt": item})
        else:
            out.append({
                "name": str(item.get("name", f"prompt_{idx}")),
                "group": str(item.get("group", "")),
                "prompt": str(item["prompt"]),
            })
    return out


def audit_prompt_bank(
    entries: Sequence[dict[str, str]],
    required_groups: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit a prompt bank for negations, duplicates, and group coverage."""
    neg_errors: list[dict[str, Any]] = []
    for e in entries:
        res = lint_prompt_text(e["prompt"])
        if not res["ok"]:
            neg_errors.append({"name": e["name"], "violations": res["violations"]})
    dup_names = _find_duplicates([e["name"] for e in entries])
    dup_prompts = _find_duplicates([e["prompt"].strip() for e in entries])
    present = {e["group"] for e in entries if e["group"]}
    missing = sorted(set(required_groups) - present)
    ok = not (neg_errors or dup_names or dup_prompts or missing)
    return {
        "ok": ok, "n_prompts": len(entries), "negation_errors": neg_errors,
        "duplicate_names": dup_names, "duplicate_prompts": dup_prompts,
        "missing_groups": missing,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lint positive-terms APO prompt bank.")
    p.add_argument("prompt_json", type=Path, help="Path to JSON prompt bank.")
    p.add_argument("--require-groups", nargs="*", default=(),
                   help="Required group names that must each have >=1 prompt.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    raw = json.loads(args.prompt_json.read_text(encoding="utf-8"))
    report = audit_prompt_bank(_normalize_entries(raw), args.require_groups)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
