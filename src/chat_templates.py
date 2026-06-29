"""Jinja2 chat template loader and renderer for model-native prompt formatting."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import jinja2
from jinja2.sandbox import SandboxedEnvironment

# Base path for model tokenizer configs (mounted read-only in container)
MODELS_DIR = os.environ.get("MODELS_DIR", "/workspace/models")


@dataclass
class TokenizerConfig:
    """Cached tokenizer configuration for a model."""

    chat_template: str | None
    bos_token: str
    eos_token: str


# Module-level cache: model_key -> TokenizerConfig
_config_cache: dict[str, TokenizerConfig] = {}


def _extract_token(value: object) -> str:
    """Extract token string from tokenizer_config.json value.

    Tokens can be plain strings or dicts with a 'content' key.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("content", "")
    return ""


def load_tokenizer_config(model_key: str) -> TokenizerConfig | None:
    """Load and cache tokenizer config for a model.

    Returns None if the config file doesn't exist.
    """
    if model_key in _config_cache:
        return _config_cache[model_key]

    config_path = Path(MODELS_DIR) / model_key / "tokenizer_config.json"
    if not config_path.exists():
        return None

    with open(config_path) as f:
        data = json.load(f)

    config = TokenizerConfig(
        chat_template=data.get("chat_template"),
        bos_token=_extract_token(data.get("bos_token", "")),
        eos_token=_extract_token(data.get("eos_token", "")),
    )
    _config_cache[model_key] = config
    return config


def _fallback_format(messages: list[dict]) -> str:
    """Simple Role: content concatenation fallback."""
    parts = []
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "") or ""
        parts.append(f"{role}: {content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def render_prompt(
    messages: list[dict],
    model_key: str,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> str:
    """Render a chat prompt using the model's Jinja2 template.

    Falls back to simple Role: content concatenation if no template is available.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
        model_key: Registry model key for tokenizer config lookup.
        tools: Optional list of OpenAI-format tool definitions.
        tool_choice: Optional tool choice — a string ("auto"/"none"/"required")
            or an OpenAI object forcing a specific tool. Only "none" suppresses tools.

    Returns:
        Rendered prompt string.
    """
    config = load_tokenizer_config(model_key)
    if config is None or config.chat_template is None:
        return _fallback_format(messages)

    # Suppress tools when tool_choice is "none"
    effective_tools = None
    if tools and tool_choice != "none":
        effective_tools = tools

    try:
        env = SandboxedEnvironment(
            undefined=jinja2.Undefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        # raise_exception is used by some chat templates
        env.globals["raise_exception"] = _raise_template_error
        template = env.from_string(config.chat_template)
        rendered = template.render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=config.bos_token,
            eos_token=config.eos_token,
            tools=effective_tools,
        )
    except jinja2.TemplateError:
        return _fallback_format(messages)

    return rendered


def _raise_template_error(message: str) -> None:
    """Helper for chat templates that call raise_exception()."""
    raise jinja2.TemplateError(message)


def clear_cache() -> None:
    """Clear the tokenizer config cache (for testing)."""
    _config_cache.clear()
