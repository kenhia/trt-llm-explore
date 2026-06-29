"""Unit tests for architecture-specific tool call parsing."""

from src.tool_parsers import parse_tool_calls

# ---------------------------------------------------------------------------
# Llama
# ---------------------------------------------------------------------------


def test_llama_single_tool_call() -> None:
    text = '{"name": "get_weather", "parameters": {"location": "SF"}}<|eot_id|>'
    result = parse_tool_calls(text, "llama")
    assert len(result) == 1
    assert result[0].name == "get_weather"
    assert '"location"' in result[0].arguments
    assert result[0].id.startswith("call_")


def test_llama_multi_tool_call() -> None:
    text = (
        '{"name": "get_weather", "parameters": {"location": "SF"}}\n'
        '{"name": "get_time", "parameters": {"timezone": "PST"}}<|eot_id|>'
    )
    result = parse_tool_calls(text, "llama")
    assert len(result) == 2
    assert result[0].name == "get_weather"
    assert result[1].name == "get_time"


def test_llama_no_tool_call() -> None:
    text = "The weather in SF is sunny today."
    result = parse_tool_calls(text, "llama")
    assert result == []


# ---------------------------------------------------------------------------
# Qwen
# ---------------------------------------------------------------------------


def test_qwen_single_tool_call() -> None:
    text = (
        "<tool_call>\n"
        '{"name": "get_weather", "arguments": {"location": "SF"}}'
        "\n</tool_call>"
    )
    result = parse_tool_calls(text, "qwen")
    assert len(result) == 1
    assert result[0].name == "get_weather"
    assert '"location"' in result[0].arguments
    assert result[0].id.startswith("call_")


def test_qwen_multi_tool_call() -> None:
    text = (
        "<tool_call>\n"
        '{"name": "get_weather", '
        '"arguments": {"location": "SF"}}'
        "\n</tool_call>\n"
        "<tool_call>\n"
        '{"name": "get_time", '
        '"arguments": {"timezone": "PST"}}'
        "\n</tool_call>"
    )
    result = parse_tool_calls(text, "qwen")
    assert len(result) == 2
    assert result[0].name == "get_weather"
    assert result[1].name == "get_time"


def test_qwen_no_tool_call() -> None:
    text = "I can help you with that!"
    result = parse_tool_calls(text, "qwen")
    assert result == []


# ---------------------------------------------------------------------------
# Mistral
# ---------------------------------------------------------------------------


def test_mistral_single_tool_call() -> None:
    text = (
        '[TOOL_CALLS] [{"name": "get_weather", '
        '"arguments": {"location": "SF"}, '
        '"id": "abc123def"}]'
    )
    result = parse_tool_calls(text, "mistral")
    assert len(result) == 1
    assert result[0].name == "get_weather"
    assert result[0].id == "abc123def"
    assert '"location"' in result[0].arguments


def test_mistral_multi_tool_call() -> None:
    text = (
        "[TOOL_CALLS] ["
        '{"name": "get_weather", "arguments": {"location": "SF"}, "id": "abc123def"},'
        '{"name": "get_time", "arguments": {"timezone": "PST"}, "id": "def456ghi"}'
        "]"
    )
    result = parse_tool_calls(text, "mistral")
    assert len(result) == 2
    assert result[0].name == "get_weather"
    assert result[0].id == "abc123def"
    assert result[1].name == "get_time"
    assert result[1].id == "def456ghi"


def test_mistral_no_tool_call() -> None:
    text = "Let me answer that for you."
    result = parse_tool_calls(text, "mistral")
    assert result == []


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_unsupported_architecture() -> None:
    text = '{"name": "test", "parameters": {}}'
    result = parse_tool_calls(text, "phi")
    assert result == []


def test_malformed_json_llama() -> None:
    text = '{"name": "test", "parameters": {broken}<|eot_id|>'
    result = parse_tool_calls(text, "llama")
    assert result == []


def test_malformed_json_qwen() -> None:
    text = "<tool_call>\nnot valid json\n</tool_call>"
    result = parse_tool_calls(text, "qwen")
    assert result == []


def test_malformed_json_mistral() -> None:
    text = "[TOOL_CALLS] not a json array"
    result = parse_tool_calls(text, "mistral")
    assert result == []


def test_empty_string() -> None:
    assert parse_tool_calls("", "llama") == []
    assert parse_tool_calls("", "qwen") == []
    assert parse_tool_calls("", "mistral") == []


def test_whitespace_only() -> None:
    assert parse_tool_calls("   ", "llama") == []


# ---------------------------------------------------------------------------
# Sprint 007: real-model format robustness + dedup (validated across the registry)
# ---------------------------------------------------------------------------


def test_llama_dedup_repeated_call() -> None:
    # Llama 3.1 8B re-emits the JSON when it doesn't stop cleanly; dedup to one.
    text = (
        '{"name": "add", "parameters": {"a": 2, "b": 3}}assistant\n\n'
        '{"name": "add", "parameters": {"a": 2, "b": 3}}assistant\n\nresult is 5.'
    )
    result = parse_tool_calls(text, "llama")
    assert len(result) == 1
    assert result[0].name == "add"


def test_qwen_function_call_tag() -> None:
    # Qwen2.5-Coder emits <function_call> rather than <tool_call>.
    text = (
        '<function_call>\n  {"name": "add", "arguments": {"a": 2, "b": 3}}\n'
        "</function_call>"
    )
    result = parse_tool_calls(text, "qwen")
    assert len(result) == 1
    assert result[0].name == "add"
    assert '"a": 2' in result[0].arguments


def test_qwen_fenced_json_fallback() -> None:
    # Qwen2.5-Coder may emit a code-fenced JSON object with no tag wrapper.
    text = '```json\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n```'
    result = parse_tool_calls(text, "qwen")
    assert len(result) == 1
    assert result[0].name == "add"


def test_mistral_bare_array_fallback() -> None:
    # Some Mistral builds emit a bare JSON array (no [TOOL_CALLS] prefix), plus prose.
    text = '[{"name": "add", "arguments": {"a": 2, "b": 3}}]\n\nThe result is 5.'
    result = parse_tool_calls(text, "mistral")
    assert len(result) == 1
    assert result[0].name == "add"


def test_dedup_keeps_distinct_args() -> None:
    # Genuinely different argument sets are NOT deduped.
    text = (
        '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>'
        '<tool_call>{"name": "add", "arguments": {"a": 3, "b": 4}}</tool_call>'
    )
    result = parse_tool_calls(text, "qwen")
    assert len(result) == 2
