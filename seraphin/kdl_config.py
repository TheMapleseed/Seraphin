"""Minimal KDL reader for Seraphin flat/nested configs (no external kdl dep).

Nav: ``README.rst`` · ``configs/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _parse_value(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1].encode("utf-8").decode("unicode_escape")
    if raw.startswith("'") and raw.endswith("'"):
        return raw[1:-1]
    lower = raw.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "null":
        return None
    try:
        if "." in raw or "e" in lower:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def load_kdl(path: str | Path) -> dict[str, Any]:
    """Parse a restricted KDL subset: `node { key value }` and `key value` children."""
    text = Path(path).read_text(encoding="utf-8")
    root: dict[str, Any] = {}
    stack: list[dict[str, Any]] = [root]
    pending_name: str | None = None

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("#"):
            continue
        if stripped == "{":
            if pending_name is None:
                raise ValueError(f"{path}:{line_no}: '{{' without node name")
            child: dict[str, Any] = {}
            stack[-1][pending_name] = child
            stack.append(child)
            pending_name = None
            continue
        if stripped == "}":
            if len(stack) == 1:
                raise ValueError(f"{path}:{line_no}: unmatched '}}'")
            stack.pop()
            continue
        if stripped.endswith("{"):
            name = stripped[:-1].strip()
            child = {}
            stack[-1][name] = child
            stack.append(child)
            pending_name = None
            continue
        # bare node name on its own line before `{` on next line
        if " " not in stripped and "\t" not in stripped:
            pending_name = stripped
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"{path}:{line_no}: expected `key value`, got {stripped!r}")
        key, val = parts
        stack[-1][key] = _parse_value(val)
        pending_name = None

    if len(stack) != 1:
        raise ValueError(f"{path}: unclosed block")
    return root


def deep_get(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur
