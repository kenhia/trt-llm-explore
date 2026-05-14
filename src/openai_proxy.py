"""Thin OpenAI-compatible proxy translating /v1/ requests to KServe v2 generate."""

import time
import uuid

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Triton KServe v2 backend
TRITON_URL = "http://triton:8000"

app = FastAPI(title="TRT-LLM OpenAI Proxy")


# ---------------------------------------------------------------------------
# Pydantic models (minimal subset of OpenAI API)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = 1024
    temperature: float = 0.7
    stream: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_prompt(messages: list[ChatMessage]) -> str:
    """Format chat messages into a plain-text prompt.

    Uses the same simple format as src/chat.py so Triton sees a familiar layout.
    Models with proper chat templates in their tokenizer config will have the
    preprocessing pipeline apply them server-side.
    """
    parts = []
    for msg in messages:
        role = msg.role.capitalize()
        parts.append(f"{role}: {msg.content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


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


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest) -> JSONResponse:
    """Translate an OpenAI chat completion request to KServe v2 generate."""
    if req.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported by this proxy.",
        )

    model_key = req.model
    ensemble_name = f"ensemble_{model_key}"
    url = f"{TRITON_URL}/v2/models/{ensemble_name}/generate"

    prompt = _format_prompt(req.messages)
    stop = ["User:"]
    payload = {
        "text_input": prompt,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stop_words": stop,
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
    text_output = data.get("text_output", "")

    # Strip any trailing stop word leaked into the output
    for sw in stop:
        if text_output.endswith(sw):
            text_output = text_output[: -len(sw)]
    text_output = text_output.strip()

    # Build OpenAI-shaped response
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_key,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text_output},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": -1,
                "completion_tokens": -1,
                "total_tokens": -1,
            },
        }
    )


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
