"""Integration tests for Triton pipeline — requires running Triton container.

These tests are NOT run in CI. They require:
- Triton container running (just up)
- A built engine at $TRTLLM_HOME/engines/<model-key>/
- Model repo set up at $TRTLLM_HOME/model_repo/

Run manually:
    uv run pytest tests/integration/ -v
"""

import os

import pytest

# Skip all integration tests if Triton is not available
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_TESTS") != "1",
    reason="Set RUN_INTEGRATION_TESTS=1 to run integration tests",
)

MODEL_KEY = "llama-3_1-8b-fp16"


class TestModelLoadUnload:
    """Test model load/unload cycle via KServe v2 API."""

    def test_server_healthy(self):
        from src.triton_client import is_server_healthy

        assert is_server_healthy(), "Triton server must be healthy"

    def test_load_model(self):
        from src.triton_client import is_model_ready, load_model

        load_model(MODEL_KEY)
        assert is_model_ready(f"ensemble_{MODEL_KEY}")

    def test_unload_model(self):
        from src.triton_client import is_model_ready, unload_model

        unload_model(MODEL_KEY)
        assert not is_model_ready(f"ensemble_{MODEL_KEY}")


class TestChatResponse:
    """Test chat response via OpenAI-compatible endpoint."""

    def test_single_chat_response(self):
        from openai import OpenAI

        from src.triton_client import load_model

        load_model(MODEL_KEY)

        client = OpenAI(base_url="http://localhost:9000/v1", api_key="unused")
        response = client.chat.completions.create(
            model=f"ensemble_{MODEL_KEY}",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            stream=False,
        )

        assert response.choices
        assert response.choices[0].message.content
        assert len(response.choices[0].message.content) > 0
