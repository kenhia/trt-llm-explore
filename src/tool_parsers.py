"""Architecture-specific tool call parsing for model outputs.

Each model family emits tool calls in a different syntax; these parsers extract
them into a common ``ToolCall`` shape. Parsers are intentionally tolerant of the
(messy) variations real models emit — see the per-parser docstrings.
"""

import json
import re
import uuid
from dataclasses import dataclass

# A JSON object with one level of nested braces (enough for {"name", "arguments"}).
_JSON_OBJ_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}")

# <tool_call>…</tool_call> or <function_call>…</function_call> matched pairs.
_TAG_RE = re.compile(r"<(tool_call|function_call)>\s*(.*?)\s*</\1>", re.DOTALL)


@dataclass
class ToolCall:
    """Parsed tool call from model output."""

    id: str
    name: str
    arguments: str  # JSON-encoded arguments string


def parse_tool_calls(text: str, architecture: str) -> list[ToolCall]:
    """Parse tool calls from model output based on architecture.

    Args:
        text: Raw text output from the model.
        architecture: Model architecture or tool_format override
                      (e.g., "llama", "qwen", "mistral").

    Returns:
        List of parsed ToolCall objects (exact duplicates removed), or empty
        list if none found or the architecture is unsupported.
    """
    if not text or not text.strip():
        return []

    parsers = {
        "llama": _parse_llama,
        "qwen": _parse_qwen,
        "mistral": _parse_mistral,
    }
    parser = parsers.get(architecture)
    if parser is None:
        return []

    try:
        return _dedup(parser(text))
    except Exception:
        return []


def _dedup(calls: list[ToolCall]) -> list[ToolCall]:
    """Drop exact-duplicate (name, arguments) calls, preserving order.

    Some models re-emit the same call (e.g. Llama 3.1 8B repeats the JSON when it
    doesn't stop cleanly). Identical name+arguments are almost always an artifact,
    not a real parallel call.
    """
    seen: set[tuple[str, str]] = set()
    out: list[ToolCall] = []
    for c in calls:
        key = (c.name, c.arguments)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _tool_call(obj: dict) -> ToolCall | None:
    """Build a ToolCall from a dict, accepting 'arguments' or 'parameters'."""
    name = obj.get("name")
    if not name:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    return ToolCall(
        id=obj.get("id") or f"call_{uuid.uuid4().hex[:12]}",
        name=name,
        arguments=json.dumps(args) if isinstance(args, dict | list) else str(args),
    )


def _parse_json_objects(text: str) -> list[ToolCall]:
    """Extract every ``{...}`` with a 'name' (+ arguments/parameters) as a call.

    Handles bare objects and code-fenced (```json) objects. Used by Llama
    directly and as the Qwen fallback when no tag wrappers are present.
    """
    cleaned = text.replace("<|eot_id|>", "").strip()
    results = []
    for match in _JSON_OBJ_RE.finditer(cleaned):
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (tc := _tool_call(obj)):
            results.append(tc)
    return results


def _first_json_array(text: str) -> list | None:
    """Decode the first JSON array in ``text``, tolerating trailing prose."""
    start = text.find("[")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:].strip())
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, list) else None


def _parse_llama(text: str) -> list[ToolCall]:
    """Parse Llama 3.1 tool calls.

    Format: ``{"name": "fn", "parameters": {...}}`` (one JSON object per call,
    possibly repeated or followed by commentary when it doesn't stop cleanly).
    """
    return _parse_json_objects(text)


def _parse_qwen(text: str) -> list[ToolCall]:
    """Parse Qwen 2.5 tool calls.

    Observed formats: ``<tool_call>{...}</tool_call>`` (instruct) and
    ``<function_call>{...}</function_call>`` or code-fenced/bare JSON
    (Qwen2.5-Coder). Tries the tag wrappers first, then falls back to any
    ``{"name":..., "arguments":...}`` object.
    """
    blocks = [m.group(2) for m in _TAG_RE.finditer(text)]
    results = []
    for block in blocks:
        try:
            obj = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (tc := _tool_call(obj)):
            results.append(tc)
    if results:
        return results
    # No tag wrappers — fall back to bare / code-fenced JSON objects.
    return _parse_json_objects(text)


def _parse_mistral(text: str) -> list[ToolCall]:
    """Parse Mistral v0.3 tool calls.

    Canonical: ``[TOOL_CALLS] [{"name":..., "arguments":..., "id":...}]``. Some
    builds emit a bare leading JSON array without the prefix, so fall back to that.
    """
    prefix = "[TOOL_CALLS]"
    idx = text.find(prefix)
    source = text[idx + len(prefix) :] if idx != -1 else text
    arr = _first_json_array(source)
    if not isinstance(arr, list):
        return []

    results = []
    for obj in arr:
        if isinstance(obj, dict) and (tc := _tool_call(obj)):
            results.append(tc)
    return results
