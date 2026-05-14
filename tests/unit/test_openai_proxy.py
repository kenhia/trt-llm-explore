"""Unit tests for the OpenAI-compatible proxy."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.openai_proxy import app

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


@patch("src.openai_proxy.requests.post")
def test_chat_completions(mock_post: MagicMock) -> None:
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

    # Verify the Triton request
    call_args = mock_post.call_args
    assert "ensemble_llama-3_1-8b-fp8" in call_args.args[0]
    payload = call_args.kwargs["json"]
    assert "User: Hi" in payload["text_input"]
    assert payload["max_tokens"] == 1024
    assert payload["temperature"] == 0.7
    assert payload["stop_words"] == ["User:"]


@patch("src.openai_proxy.requests.post")
def test_chat_completions_strips_stop_word(mock_post: MagicMock) -> None:
    mock_post.return_value = MagicMock(
        status_code=200,
        json=MagicMock(return_value={"text_output": " 2 + 2 = 4. \n\nUser:"}),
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
    assert "User:" not in content
    assert content == "2 + 2 = 4."


@patch("src.openai_proxy.requests.post")
def test_chat_completions_custom_params(mock_post: MagicMock) -> None:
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
    assert "System: You are a coder." in payload["text_input"]
    assert "User: Write hello world" in payload["text_input"]


def test_chat_completions_stream_rejected() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama-3_1-8b-fp8",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 400
    assert "Streaming" in resp.json()["detail"]


@patch("src.openai_proxy.requests.post")
def test_chat_completions_triton_error(mock_post: MagicMock) -> None:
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


@patch("src.openai_proxy.requests.post")
def test_chat_completions_triton_unreachable(mock_post: MagicMock) -> None:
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
