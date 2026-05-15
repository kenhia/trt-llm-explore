"""Architecture-specific tool call parsing for model outputs."""

import json
import re
import uuid
from dataclasses import dataclass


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
        List of parsed ToolCall objects, or empty list if none found
        or architecture is unsupported.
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
        return parser(text)
    except Exception:
        return []


def _parse_llama(text: str) -> list[ToolCall]:
    """Parse Llama 3.1 tool calls.

    Format: {"name": "fn", "parameters": {"key": "val"}}<|eot_id|>
    The model may output one JSON object per tool call.
    """
    # Strip trailing eot_id tokens
    cleaned = text.replace("<|eot_id|>", "").strip()
    if not cleaned:
        return []

    results = []
    # Try to find JSON objects in the text
    for match in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned):
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if not name:
            continue
        params = obj.get("parameters", {})
        results.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=name,
                arguments=json.dumps(params),
            )
        )

    return results


def _parse_qwen(text: str) -> list[ToolCall]:
    """Parse Qwen 2.5 tool calls.

    Format: <tool_call>{"name": "fn", "arguments": {"key": "val"}}</tool_call>
    Multiple <tool_call> blocks for multiple calls.
    """
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not blocks:
        return []

    results = []
    for block in blocks:
        try:
            obj = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if not name:
            continue
        args = obj.get("arguments", {})
        results.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=name,
                arguments=json.dumps(args) if isinstance(args, dict) else str(args),
            )
        )

    return results


def _parse_mistral(text: str) -> list[ToolCall]:
    """Parse Mistral v0.3 tool calls.

    Format: [TOOL_CALLS] [{"name": "fn", "arguments": {...},
                          "id": "abc123def"}]
    Tool call IDs from the model are preserved.
    """
    prefix = "[TOOL_CALLS]"
    idx = text.find(prefix)
    if idx == -1:
        return []

    json_text = text[idx + len(prefix) :].strip()
    try:
        arr = json.loads(json_text)
    except json.JSONDecodeError:
        return []

    if not isinstance(arr, list):
        return []

    results = []
    for obj in arr:
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if not name:
            continue
        call_id = obj.get("id", f"call_{uuid.uuid4().hex[:12]}")
        args = obj.get("arguments", {})
        results.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=json.dumps(args) if isinstance(args, dict) else str(args),
            )
        )

    return results
