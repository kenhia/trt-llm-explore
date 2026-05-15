"""Unit tests for chat template rendering."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.chat_templates import (
    TokenizerConfig,
    clear_cache,
    load_tokenizer_config,
    render_prompt,
)


@pytest.fixture(autouse=True)
def _clear_template_cache() -> None:
    """Clear template cache before each test."""
    clear_cache()


# ---------------------------------------------------------------------------
# load_tokenizer_config
# ---------------------------------------------------------------------------


def test_load_valid_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "test-model"
    model_dir.mkdir()
    template_str = (
        "{{ bos_token }}"
        "{% for m in messages %}"
        "{{ m.role }}: {{ m.content }}\n"
        "{% endfor %}"
    )
    config = {
        "chat_template": template_str,
        "bos_token": "<s>",
        "eos_token": "</s>",
    }
    (model_dir / "tokenizer_config.json").write_text(json.dumps(config))

    with patch("src.chat_templates.MODELS_DIR", str(tmp_path)):
        result = load_tokenizer_config("test-model")

    assert result is not None
    assert result.chat_template == config["chat_template"]
    assert result.bos_token == "<s>"
    assert result.eos_token == "</s>"


def test_load_config_missing_file() -> None:
    with patch("src.chat_templates.MODELS_DIR", "/nonexistent"):
        result = load_tokenizer_config("no-such-model")
    assert result is None


def test_load_config_missing_template_field(tmp_path: Path) -> None:
    model_dir = tmp_path / "test-model"
    model_dir.mkdir()
    config = {"bos_token": "<s>", "eos_token": "</s>"}
    (model_dir / "tokenizer_config.json").write_text(json.dumps(config))

    with patch("src.chat_templates.MODELS_DIR", str(tmp_path)):
        result = load_tokenizer_config("test-model")

    assert result is not None
    assert result.chat_template is None


def test_load_config_dict_tokens(tmp_path: Path) -> None:
    """Tokens can be dicts with a 'content' key."""
    model_dir = tmp_path / "test-model"
    model_dir.mkdir()
    config = {
        "chat_template": "test",
        "bos_token": {"content": "<|begin_of_text|>", "lstrip": False},
        "eos_token": {"content": "<|end_of_text|>", "lstrip": False},
    }
    (model_dir / "tokenizer_config.json").write_text(json.dumps(config))

    with patch("src.chat_templates.MODELS_DIR", str(tmp_path)):
        result = load_tokenizer_config("test-model")

    assert result is not None
    assert result.bos_token == "<|begin_of_text|>"
    assert result.eos_token == "<|end_of_text|>"


def test_load_config_cache(tmp_path: Path) -> None:
    """Second call returns cached result without re-reading file."""
    model_dir = tmp_path / "test-model"
    model_dir.mkdir()
    config = {"chat_template": "cached", "bos_token": "<s>", "eos_token": "</s>"}
    (model_dir / "tokenizer_config.json").write_text(json.dumps(config))

    with patch("src.chat_templates.MODELS_DIR", str(tmp_path)):
        first = load_tokenizer_config("test-model")
        # Delete file — cache should still return result
        (model_dir / "tokenizer_config.json").unlink()
        second = load_tokenizer_config("test-model")

    assert first is second


# ---------------------------------------------------------------------------
# render_prompt
# ---------------------------------------------------------------------------

SIMPLE_TEMPLATE = (
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:"
)


def test_render_single_message() -> None:
    config = TokenizerConfig(chat_template=SIMPLE_TEMPLATE, bos_token="", eos_token="")
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt([{"role": "user", "content": "Hello"}], "test-model")
    assert "user: Hello" in result
    assert "assistant:" in result


def test_render_multi_turn() -> None:
    config = TokenizerConfig(chat_template=SIMPLE_TEMPLATE, bos_token="", eos_token="")
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Bye"},
    ]
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt(messages, "test-model")
    assert "system: You are helpful." in result
    assert "user: Hi" in result
    assert "assistant: Hello!" in result
    assert "user: Bye" in result


def test_render_with_tools() -> None:
    template_with_tools = (
        "{% if tools %}"
        "Tools: {{ tools | length }}\n"
        "{% endif %}"
        "{% for m in messages %}"
        "{{ m.role }}: {{ m.content }}\n"
        "{% endfor %}"
        "assistant:"
    )
    config = TokenizerConfig(
        chat_template=template_with_tools, bos_token="", eos_token=""
    )
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt(
            [{"role": "user", "content": "Weather?"}],
            "test-model",
            tools=tools,
        )
    assert "Tools: 1" in result


def test_render_fallback_no_config() -> None:
    with patch("src.chat_templates.load_tokenizer_config", return_value=None):
        result = render_prompt([{"role": "user", "content": "Hello"}], "test-model")
    assert "User: Hello" in result
    assert "Assistant:" in result


def test_render_fallback_no_template() -> None:
    config = TokenizerConfig(chat_template=None, bos_token="", eos_token="")
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt([{"role": "user", "content": "Hello"}], "test-model")
    assert "User: Hello" in result
    assert "Assistant:" in result


def test_render_empty_messages() -> None:
    config = TokenizerConfig(chat_template=SIMPLE_TEMPLATE, bos_token="", eos_token="")
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt([], "test-model")
    assert "assistant:" in result


def test_render_tool_choice_none_suppresses_tools() -> None:
    template_with_tools = (
        "{% if tools %}"
        "Tools: {{ tools | length }}\n"
        "{% endif %}"
        "{% for m in messages %}"
        "{{ m.role }}: {{ m.content }}\n"
        "{% endfor %}"
        "assistant:"
    )
    config = TokenizerConfig(
        chat_template=template_with_tools, bos_token="", eos_token=""
    )
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt(
            [{"role": "user", "content": "Weather?"}],
            "test-model",
            tools=tools,
            tool_choice="none",
        )
    assert "Tools:" not in result


# ---------------------------------------------------------------------------
# Tool result rendering (T025)
# ---------------------------------------------------------------------------

TOOL_RESULT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m.role == 'tool' %}"
    "tool_result({{ m.name }}): {{ m.content }}\n"
    "{% elif m.role == 'assistant' and m.tool_calls %}"
    "assistant_tool_call: {{ m.tool_calls[0].function.name }}\n"
    "{% else %}"
    "{{ m.role }}: {{ m.content }}\n"
    "{% endif %}"
    "{% endfor %}"
    "assistant:"
)


def test_render_tool_result_messages() -> None:
    """Multi-turn conversation with tool results renders correctly."""
    config = TokenizerConfig(
        chat_template=TOOL_RESULT_TEMPLATE, bos_token="", eos_token=""
    )
    messages = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "tool",
            "content": '{"temp": 72}',
            "tool_call_id": "call_abc",
            "name": "get_weather",
        },
    ]
    with patch("src.chat_templates.load_tokenizer_config", return_value=config):
        result = render_prompt(messages, "test-model")
    assert "user: What is the weather?" in result
    assert "tool_result(get_weather): " in result
    assert "assistant:" in result


def test_render_tool_result_fallback() -> None:
    """Tool result messages render via fallback when no template."""
    with patch("src.chat_templates.load_tokenizer_config", return_value=None):
        result = render_prompt(
            [
                {"role": "user", "content": "Hi"},
                {
                    "role": "tool",
                    "content": '{"result": 42}',
                    "tool_call_id": "call_abc",
                    "name": "calc",
                },
            ],
            "test-model",
        )
    assert "User: Hi" in result
    assert 'Tool: {"result": 42}' in result
