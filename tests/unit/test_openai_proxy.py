"""Unit tests for the OpenAI-compatible proxy."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.openai_proxy import ChatMessage, app

client = TestClient(app)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


@patch("src.openai_proxy.requests.get")
def test_health_ok(mock_get: MagicMock) -> None:
    mock_get.return_value = MagicMock(status_code=200)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@patch("src.openai_proxy.requests.get")
def test_health_triton_down(mock_get: MagicMock) -> None:
    import requests as req_lib

    mock_get.side_effect = req_lib.ConnectionError("refused")
    resp = client.get("/health")
    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------------


@patch("src.openai_proxy.requests.post")
def test_list_models(mock_post: MagicMock) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value=[
                {"name": "ensemble_llama-3_1-8b-fp8", "state": "READY"},
                {"name": "tensorrt_llm_llama-3_1-8b-fp8", "state": "READY"},
                {"name": "preprocessing_llama-3_1-8b-fp8", "state": "READY"},
                {"name": "postprocessing_llama-3_1-8b-fp8", "state": "READY"},
                {"name": "tensorrt_llm_bls_llama-3_1-8b-fp8", "state": "READY"},
                {"name": "ensemble_qwen2_5-coder-7b-fp8", "state": "READY"},
                {"name": "tensorrt_llm_qwen2_5-coder-7b-fp8", "state": "READY"},
                {"name": "preprocessing_qwen2_5-coder-7b-fp8", "state": "READY"},
                {"name": "postprocessing_qwen2_5-coder-7b-fp8", "state": "READY"},
                {"name": "tensorrt_llm_bls_qwen2_5-coder-7b-fp8", "state": "READY"},
            ]
        ),
    )
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    ids = [m["id"] for m in data["data"]]
    assert ids == ["llama-3_1-8b-fp8", "qwen2_5-coder-7b-fp8"]


@patch("src.openai_proxy.requests.post")
def test_list_models_triton_down(mock_post: MagicMock) -> None:
    import requests as req_lib

    mock_post.side_effect = req_lib.ConnectionError("refused")
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    assert resp.json()["data"] == []


# ---------------------------------------------------------------------------
# /v1/chat/completions
# ---------------------------------------------------------------------------


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions(mock_post: MagicMock, mock_render: MagicMock) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hello! How can I help?"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "llama-3_1-8b-fp8"
    assert data["choices"][0]["message"]["content"] == "Hello! How can I help?"
    assert data["choices"][0]["finish_reason"] == "stop"

    # Verify render_prompt was called with message dicts
    mock_render.assert_called_once()
    render_args = mock_render.call_args
    assert render_args[0][1] == "llama-3_1-8b-fp8"

    # Verify the Triton request uses rendered prompt
    call_args = mock_post.call_args
    assert "ensemble_llama-3_1-8b-fp8" in call_args.args[0]
    payload = call_args.kwargs["json"]
    assert payload["text_input"] == "rendered prompt"
    assert payload["max_tokens"] == 1024
    assert payload["temperature"] == 0.7


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_strips_whitespace(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": " 2 + 2 = 4. \n\n"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
        },
    )
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert content == "2 + 2 = 4."


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_custom_params(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "response"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen2_5-coder-7b-fp8",
            "messages": [
                {"role": "system", "content": "You are a coder."},
                {"role": "user", "content": "Write hello world"},
            ],
            "max_tokens": 512,
            "temperature": 0.3,
        },
    )
    assert resp.status_code == 200

    payload = mock_post.call_args.kwargs["json"]
    assert payload["max_tokens"] == 512
    assert payload["temperature"] == 0.3
    assert payload["text_input"] == "rendered prompt"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_stream_accepted(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    """Streaming is now supported — verify it returns 200."""
    sse_body = _make_triton_sse("Hi")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_triton_error(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=500,
        text="Internal Server Error",
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 502


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_triton_unreachable(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    import requests as req_lib

    mock_post.side_effect = req_lib.ConnectionError("refused")
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 502


# ---------------------------------------------------------------------------
# Array content normalization (T009/T010/T011)
# ---------------------------------------------------------------------------


def test_content_string_passthrough() -> None:
    msg = ChatMessage(role="user", content="Hello")
    assert msg.content == "Hello"


def test_content_single_text_part() -> None:
    msg = ChatMessage(role="user", content=[{"type": "text", "text": "Hello"}])
    assert msg.content == "Hello"


def test_content_multiple_text_parts() -> None:
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "world"},
        ],
    )
    assert msg.content == "Hello world"


def test_content_empty_array() -> None:
    msg = ChatMessage(role="user", content=[])
    assert msg.content == ""


def test_content_non_text_parts_ignored() -> None:
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
        ],
    )
    assert msg.content == ""


def test_content_mixed_text_and_image() -> None:
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "Describe this:"},
            {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
        ],
    )
    assert msg.content == "Describe this:"


def test_content_null_accepted() -> None:
    msg = ChatMessage(role="assistant", content=None)
    assert msg.content is None


def test_tool_message_fields() -> None:
    msg = ChatMessage(
        role="tool",
        content='{"temp": 72}',
        tool_call_id="call_abc123",
        name="get_weather",
    )
    assert msg.tool_call_id == "call_abc123"
    assert msg.name == "get_weather"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_chat_completions_array_content(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hi there!"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello"}],
                }
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hi there!"


# ---------------------------------------------------------------------------
# Streaming (T015-T019)
# ---------------------------------------------------------------------------


def _make_triton_sse(*tokens: str) -> str:
    """Build a fake Triton SSE response body."""
    lines = []
    for token in tokens:
        import json

        lines.append(f"data: {json.dumps({'text_output': token})}\n")
    return "\n".join(lines)


def _iter_lines_from_text(text: str):
    """Return a callable that yields lines from text, for mock iter_lines."""
    return text.splitlines()


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_returns_sse_content_type(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    sse_body = _make_triton_sse("Hello", " world")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_first_chunk_has_role(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    sse_body = _make_triton_sse("Hello")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    import json

    events = [
        line[len("data: ") :]
        for line in resp.text.strip().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    first = json.loads(events[0])
    assert first["choices"][0]["delta"]["role"] == "assistant"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_content_chunks(mock_post: MagicMock, mock_render: MagicMock) -> None:
    sse_body = _make_triton_sse("Hello", " world")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    import json

    events = [
        json.loads(line[len("data: ") :])
        for line in resp.text.strip().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    # First chunk is role, then content chunks, then finish chunk
    content_chunks = [
        e for e in events if e["choices"][0]["delta"].get("content") is not None
    ]
    assert len(content_chunks) == 2
    assert content_chunks[0]["choices"][0]["delta"]["content"] == "Hello"
    assert content_chunks[1]["choices"][0]["delta"]["content"] == " world"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_final_chunk_has_finish_reason(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    sse_body = _make_triton_sse("Hello")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    import json

    events = [
        json.loads(line[len("data: ") :])
        for line in resp.text.strip().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    last = events[-1]
    assert last["choices"][0]["finish_reason"] == "stop"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_ends_with_done(mock_post: MagicMock, mock_render: MagicMock) -> None:
    sse_body = _make_triton_sse("Hello")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    lines = [line for line in resp.text.strip().split("\n") if line.strip()]
    assert lines[-1] == "data: [DONE]"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_include_usage(mock_post: MagicMock, mock_render: MagicMock) -> None:
    sse_body = _make_triton_sse("Hello", " world", "!")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    import json

    events = [
        json.loads(line[len("data: ") :])
        for line in resp.text.strip().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    last = events[-1]
    assert "usage" in last
    assert last["usage"]["completion_tokens"] == 3


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_triton_unreachable(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    import requests as req_lib

    mock_post.side_effect = req_lib.ConnectionError("refused")
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    # Streaming returns 200 with error in SSE body
    assert resp.status_code == 200
    assert "error" in resp.text


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_non_streaming_still_works(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hello!"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hello!"


# ---------------------------------------------------------------------------
# Tool calling (T020-T024)
# ---------------------------------------------------------------------------


@patch("src.openai_proxy._get_tool_format", return_value="llama")
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_tool_call_returns_tool_calls(
    mock_post: MagicMock, mock_render: MagicMock, mock_format: MagicMock
) -> None:
    # Simulate Llama tool call output
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "text_output": (
                    '{"name": "get_weather",'
                    ' "parameters": {"location": "SF"}}'
                    "<|eot_id|>"
                )
            }
        ),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = data["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert data["choices"][0]["message"]["content"] is None


@patch("src.openai_proxy._get_tool_format", return_value="llama")
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_tool_choice_none_suppresses_tools(
    mock_post: MagicMock, mock_render: MagicMock, mock_format: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "The weather is sunny."}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                }
            ],
            "tool_choice": "none",
        },
    )
    assert resp.status_code == 200
    # tool_choice=none → render_prompt got tool_choice="none"
    # so tools were suppressed
    mock_render.assert_called_once()
    assert mock_render.call_args.kwargs.get("tool_choice") == "none"


@patch("src.openai_proxy._get_tool_format", return_value="phi")
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_unsupported_architecture_returns_text(
    mock_post: MagicMock, mock_render: MagicMock, mock_format: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "I can help with weather."}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "phi-3_5-mini-fp16",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["message"]["content"] == "I can help with weather."


@patch("src.openai_proxy._get_tool_format", return_value="qwen")
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_multiple_tool_calls(
    mock_post: MagicMock, mock_render: MagicMock, mock_format: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "text_output": (
                    "<tool_call>\n"
                    '{"name": "get_weather", '
                    '"arguments": {"location": "SF"}}'
                    "\n</tool_call>\n"
                    "<tool_call>\n"
                    '{"name": "get_time", '
                    '"arguments": {"timezone": "PST"}}'
                    "\n</tool_call>"
                )
            }
        ),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen2_5-coder-7b-fp16",
            "messages": [{"role": "user", "content": "Weather and time?"}],
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {"type": "function", "function": {"name": "get_time"}},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = data["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert tool_calls[1]["function"]["name"] == "get_time"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_empty_tools_array(mock_post: MagicMock, mock_render: MagicMock) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hello!"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "stop"


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_tool_role_messages(mock_post: MagicMock, mock_render: MagicMock) -> None:
    """Multi-turn with role:tool messages works."""
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "The weather is 72F."}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [
                {"role": "user", "content": "What is the weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "SF"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": '{"temp": 72}',
                    "tool_call_id": "call_abc",
                    "name": "get_weather",
                },
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "The weather is 72F."


# ---------------------------------------------------------------------------
# Token usage (T026-T029)
# ---------------------------------------------------------------------------


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_usage_completion_tokens_positive(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={"text_output": "Hello world this is a test response"}
        ),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    assert usage["completion_tokens"] > 0


@patch("src.openai_proxy._count_prompt_tokens", return_value=5)
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_usage_prompt_tokens_with_tokenizer(
    mock_post: MagicMock, mock_render: MagicMock, mock_count: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hello world"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    assert usage["prompt_tokens"] == 5
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


@patch("src.openai_proxy._count_prompt_tokens", return_value=-1)
@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_usage_prompt_tokens_unavailable(
    mock_post: MagicMock, mock_render: MagicMock, mock_count: MagicMock
) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": "Hello world"}),
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    assert usage["prompt_tokens"] == -1
    assert usage["total_tokens"] == -1


@patch("src.openai_proxy.render_prompt", return_value="rendered prompt")
@patch("src.openai_proxy.requests.post")
def test_streaming_usage_completion_tokens(
    mock_post: MagicMock, mock_render: MagicMock
) -> None:
    sse_body = _make_triton_sse("Hello", " world", "!")
    mock_resp = MagicMock(status_code=200)
    mock_resp.iter_lines.return_value = _iter_lines_from_text(sse_body)
    mock_post.return_value = mock_resp

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    import json as json_mod

    events = [
        json_mod.loads(line[len("data: ") :])
        for line in resp.text.strip().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    last = events[-1]
    assert last["usage"]["completion_tokens"] == 3
