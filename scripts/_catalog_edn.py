"""Pure stdlib EDN serializer and strict recursive-descent parser."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Kw:
    """EDN keyword value, e.g. Kw('dataset/id') -> ':dataset/id'."""

    name: str

    def __repr__(self) -> str:
        return f":{self.name}"


@dataclass(frozen=True)
class Sym:
    """EDN symbol value."""

    name: str

    def __repr__(self) -> str:
        return self.name


def _escape_str(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _format_scalar(val: Any) -> str:
    if val is None:
        return "nil"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, Kw):
        return f":{val.name}"
    if isinstance(val, Sym):
        return val.name
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    return f'"{_escape_str(str(val))}"'


def _is_simple_vec(items: list[Any]) -> bool:
    if not items:
        return True
    if len(items) > 4:
        return False
    return all(
        not isinstance(x, (dict, list, tuple, set))
        and not (isinstance(x, str) and len(x) > 40)
        for x in items
    )


def _dumps_seq(items: list[Any], indent: int) -> str:
    if _is_simple_vec(items):
        return "[" + " ".join(dumps_edn(x, indent) for x in items) + "]"
    pad = " " * (indent + 2)
    inner = [pad + dumps_edn(x, indent + 2) for x in items]
    return "[\n" + "\n".join(inner) + "\n" + (" " * indent) + "]"


def _dumps_map(mapping: dict[Any, Any], indent: int) -> str:
    if not mapping:
        return "{}"
    if len(mapping) <= 3 and all(
        not isinstance(v, (dict, list, tuple))
        and not (isinstance(v, str) and len(v) > 36)
        for v in mapping.values()
    ):
        pairs = [
            f"{dumps_edn(k, indent)} {dumps_edn(v, indent)}"
            for k, v in mapping.items()
        ]
        return "{" + " ".join(pairs) + "}"
    pad = " " * (indent + 1)
    lines = [
        f"{pad}{dumps_edn(k, indent + 1)} {dumps_edn(v, indent + 2)}"
        for k, v in mapping.items()
    ]
    return "{\n" + "\n".join(lines) + "}"


def dumps_edn(val: Any, indent: int = 0) -> str:
    """Serialize Python data with Kw/Sym markers into formatted EDN."""
    if isinstance(val, dict):
        return _dumps_map(val, indent)
    if isinstance(val, (list, tuple)):
        return _dumps_seq(list(val), indent)
    return _format_scalar(val)


def _skip_ws_and_comments(src: str, pos: int) -> int:
    n = len(src)
    while pos < n:
        ch = src[pos]
        if ch in " \t\r\n,":
            pos += 1
        elif ch == ";":
            end = src.find("\n", pos)
            pos = n if end == -1 else end + 1
        else:
            break
    return pos


def _read_string(src: str, pos: int) -> tuple[str, int]:
    pos += 1
    out: list[str] = []
    escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
    while pos < len(src):
        ch = src[pos]
        if ch == "\\":
            pos += 1
            if pos >= len(src):
                raise ValueError("Unterminated escape in EDN string")
            out.append(escapes.get(src[pos], src[pos]))
        elif ch == '"':
            return "".join(out), pos + 1
        else:
            out.append(ch)
        pos += 1
    raise ValueError("Unterminated EDN string")


_DELIMS = set(" \t\r\n,()[]{}\";")


def _read_token(src: str, pos: int) -> tuple[str, int]:
    start = pos
    while pos < len(src) and src[pos] not in _DELIMS:
        pos += 1
    if pos == start:
        raise ValueError(f"Unexpected char {src[pos]!r} at offset {pos}")
    return src[start:pos], pos


def _parse_atom(tok: str) -> Any:
    if tok == "nil":
        return None
    if tok == "true":
        return True
    if tok == "false":
        return False
    if tok.startswith(":"):
        return Kw(tok[1:])
    if tok[0].isdigit() or (len(tok) > 1 and tok[0] in "+-" and tok[1].isdigit()):
        try:
            return int(tok)
        except ValueError:
            return float(tok)
    return Sym(tok)


def _read_seq(src: str, pos: int, close_ch: str) -> tuple[list[Any], int]:
    pos += 1
    items: list[Any] = []
    while True:
        pos = _skip_ws_and_comments(src, pos)
        if pos >= len(src):
            raise ValueError(f"Unterminated collection expecting {close_ch!r}")
        if src[pos] == close_ch:
            return items, pos + 1
        item, pos = _read_form(src, pos)
        items.append(item)


def _read_map(src: str, pos: int) -> tuple[dict[Any, Any], int]:
    items, next_pos = _read_seq(src, pos, "}")
    if len(items) % 2 != 0:
        raise ValueError("EDN map literal has odd number of forms")
    result: dict[Any, Any] = {}
    for idx in range(0, len(items), 2):
        result[items[idx]] = items[idx + 1]
    return result, next_pos


def _read_form(src: str, pos: int) -> tuple[Any, int]:
    pos = _skip_ws_and_comments(src, pos)
    if pos >= len(src):
        raise ValueError("Unexpected EOF while parsing EDN")
    ch = src[pos]
    if ch == '"':
        return _read_string(src, pos)
    if ch == "[":
        return _read_seq(src, pos, "]")
    if ch == "(":
        items, nxt = _read_seq(src, pos, ")")
        return tuple(items), nxt
    if ch == "{":
        return _read_map(src, pos)
    if ch == "#" and pos + 1 < len(src) and src[pos + 1] == "{":
        items, nxt = _read_seq(src, pos + 1, "}")
        return frozenset(items), nxt
    tok, nxt = _read_token(src, pos)
    return _parse_atom(tok), nxt


def loads_edn(src: str) -> Any:
    """Parse a single top-level EDN form strictly, rejecting trailing junk."""
    form, pos = _read_form(src, 0)
    tail = _skip_ws_and_comments(src, pos)
    if tail != len(src):
        raise ValueError(f"Trailing EDN content at offset {tail}")
    return form
