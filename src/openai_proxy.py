"""Thin OpenAI-compatible proxy translating /v1/ requests to KServe v2 generate."""

import json
import os
import time
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, field_validator

try:
    from chat_templates import render_prompt
    from tool_parsers import parse_tool_calls
except ModuleNotFoundError:
    from src.chat_templates import render_prompt
    from src.tool_parsers import parse_tool_calls

# Triton KServe v2 backend
TRITON_URL = "http://triton:8000"

app = FastAPI(title="TRT-LLM OpenAI Proxy")

# ---------------------------------------------------------------------------
# Registry cache
# ---------------------------------------------------------------------------

_registry_cache: dict[str, dict[str, Any]] | None = None


def _load_registry() -> dict[str, dict[str, Any]]:
    """Load models.toml and return a dict keyed by model_key."""
    global _registry_cache
    if _registry_cache is not None:
        return _registry_cache

    import tomllib

    registry_path = Path(os.environ.get("REGISTRY_PATH", "/app/models.toml"))
    if not registry_path.exists():
        # Fallback for development (non-container)
        registry_path = Path(__file__).parent.parent / "models.toml"

    if not registry_path.exists():
        _registry_cache = {}
        return _registry_cache

    with open(registry_path, "rb") as f:
        data = tomllib.load(f)

    _registry_cache = data.get("models", {})
    return _registry_cache


def _get_model_config(model_key: str) -> dict[str, Any]:
    """Get model configuration from registry.

    Returns the model's config dict, or empty dict if not found.
    """
    registry = _load_registry()
    return registry.get(model_key, {})


def _get_tool_format(model_key: str) -> str:
    """Get the tool format for a model.

    Returns tool_format if set, otherwise falls back to architecture.
    Returns empty string if neither is available.
    """
    config = _get_model_config(model_key)
    return config.get("tool_format", config.get("architecture", ""))


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

MODELS_DIR = os.environ.get("MODELS_DIR", "/workspace/models")

_tokenizer_cache: dict[str, Any] = {}


def _load_tokenizer_vocab(model_key: str) -> dict | None:
    """Load tokenizer.json vocab for a model. Returns None if unavailable."""
    if model_key in _tokenizer_cache:
        return _tokenizer_cache[model_key]

    tokenizer_path = Path(MODELS_DIR) / model_key / "tokenizer.json"
    if not tokenizer_path.exists():
        _tokenizer_cache[model_key] = None
        return None

    try:
        with open(tokenizer_path) as f:
            data = json.load(f)
        _tokenizer_cache[model_key] = data
        return data
    except (json.JSONDecodeError, OSError):
        _tokenizer_cache[model_key] = None
        return None


def _count_prompt_tokens(text: str, model_key: str) -> int:
    """Estimate prompt token count. Returns -1 if tokenizer unavailable."""
    tokenizer = _load_tokenizer_vocab(model_key)
    if tokenizer is None:
        return -1

    # Simple whitespace-based estimation as fallback
    # A proper tokenizer would use the vocab/merges, but for usage reporting
    # a rough word-based count is sufficient without importing transformers
    return len(text.split())


def _count_completion_tokens(text: str) -> int:
    """Estimate completion token count from output text."""
    if not text:
        return 0
    return len(text.split())


def _build_usage(prompt: str, completion_text: str, model_key: str) -> dict[str, int]:
    """Build usage dict with token counts."""
    prompt_tokens = _count_prompt_tokens(prompt, model_key)
    completion_tokens = _count_completion_tokens(completion_text)
    total = prompt_tokens + completion_tokens if prompt_tokens >= 0 else -1
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
    }


# ---------------------------------------------------------------------------
# Pydantic models (minimal subset of OpenAI API)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @field_validator("content", mode="before")
    @classmethod
    def normalize_content(cls, v: Any) -> str | None:
        """Normalize array-of-parts content to a plain string."""
        if v is None:
            return None
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            text_parts = []
            for part in v:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
            return " ".join(text_parts) if text_parts else ""
        return str(v)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = 1024
    temperature: float = 0.7
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    # tool_choice may be a string ("auto"/"none"/"required") or an object forcing a
    # specific tool ({"type":"function",...}). Accept both so OpenAI clients (e.g.
    # LangChain with_structured_output) don't 422 on the object form.
    tool_choice: str | dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_loaded_model_keys() -> list[str]:
    """Query Triton repository index for loaded model keys."""
    pipeline_prefixes = [
        "multimodal_encoders_",
        "tensorrt_llm_bls_",
        "postprocessing_",
        "preprocessing_",
        "tensorrt_llm_",
        "ensemble_",
    ]
    try:
        resp = requests.post(f"{TRITON_URL}/v2/repository/index", json={}, timeout=5)
        resp.raise_for_status()
    except requests.RequestException:
        return []

    loaded_keys: set[str] = set()
    for entry in resp.json():
        if entry.get("state") != "READY":
            continue
        name = entry.get("name", "")
        for prefix in pipeline_prefixes:
            if name.startswith(prefix):
                loaded_keys.add(name[len(prefix) :])
                break
    return sorted(loaded_keys)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/v1/models")
def list_models() -> JSONResponse:
    """List loaded models in OpenAI format."""
    models = _get_loaded_model_keys()
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": key,
                    "object": "model",
                    "created": 0,
                    "owned_by": "trt-llm-explore",
                }
                for key in models
            ],
        }
    )


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    req: ChatCompletionRequest, request: Request
) -> JSONResponse | StreamingResponse:
    """Translate an OpenAI chat completion request to KServe v2 generate."""
    model_key = req.model
    ensemble_name = f"ensemble_{model_key}"

    # Convert Pydantic messages to dicts for template rendering
    messages_dicts = [msg.model_dump(exclude_none=True) for msg in req.messages]
    prompt = render_prompt(
        messages_dicts,
        model_key,
        tools=req.tools,
        tool_choice=req.tool_choice,
    )

    if req.stream:
        return StreamingResponse(
            _stream_chat_completions(prompt, model_key, ensemble_name, req, request),
            media_type="text/event-stream",
        )

    url = f"{TRITON_URL}/v2/models/{ensemble_name}/generate"
    payload = {
        "text_input": prompt,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stream": False,
    }

    try:
        resp = requests.post(url, json=payload, timeout=120)
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton request failed: {exc}",
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Triton returned HTTP {resp.status_code}: {resp.text}",
        )

    data = resp.json()
    text_output = data.get("text_output", "").strip()

    # Check for tool calls in the response
    tool_format = _get_tool_format(model_key)
    tool_calls_parsed = (
        parse_tool_calls(text_output, tool_format) if req.tools and tool_format else []
    )

    # Build OpenAI-shaped response
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if tool_calls_parsed:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    },
                }
                for tc in tool_calls_parsed
            ],
        }
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": text_output}
        finish_reason = "stop"

    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_key,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": _build_usage(prompt, text_output, model_key),
        }
    )


async def _stream_chat_completions(
    prompt: str,
    model_key: str,
    ensemble_name: str,
    req: ChatCompletionRequest,
    request: Request,
) -> AsyncGenerator[str, None]:
    """Stream chat completions via Triton's generate_stream SSE endpoint."""
    url = f"{TRITON_URL}/v2/models/{ensemble_name}/generate_stream"
    payload = {
        "text_input": prompt,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stream": True,
    }

    # Check Triton connectivity before starting stream
    try:
        resp = requests.post(url, json=payload, stream=True, timeout=120)
    except requests.RequestException as exc:
        error_chunk = {
            "error": {
                "message": f"Triton request failed: {exc}",
                "type": "server_error",
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"
        return

    if resp.status_code != 200:
        error_chunk = {
            "error": {
                "message": f"Triton returned HTTP {resp.status_code}",
                "type": "server_error",
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"
        resp.close()
        return

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    chunk_count = 0
    include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))

    try:
        # First chunk: role announcement
        first_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_key,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(first_chunk)}\n\n"

        # Parse SSE lines from Triton response
        for line in resp.iter_lines(decode_unicode=True):
            if await request.is_disconnected():
                break

            if not line or not line.startswith("data:"):
                continue

            data_str = line[len("data:") :].strip()
            if not data_str:
                continue

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            text_output = data.get("text_output", "")
            if not text_output:
                continue

            chunk_count += 1
            content_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_key,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text_output},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(content_chunk)}\n\n"

        # Final chunk: finish reason
        final_chunk: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_key,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        if include_usage:
            prompt_tokens = _count_prompt_tokens(prompt, model_key)
            total = prompt_tokens + chunk_count if prompt_tokens >= 0 else -1
            final_chunk["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": chunk_count,
                "total_tokens": total,
            }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    finally:
        resp.close()


@app.get("/health")
def health() -> JSONResponse:
    """Health check — verifies Triton is reachable."""
    try:
        resp = requests.get(f"{TRITON_URL}/v2/health/ready", timeout=5)
        if resp.status_code == 200:
            return JSONResponse({"status": "ok"})
    except requests.RequestException:
        pass
    raise HTTPException(status_code=503, detail="Triton backend not ready")
