"""Tests for src/triton_client.py — loaded models, co-resident, registry status."""

from unittest.mock import MagicMock, patch

from src.triton_client import get_co_resident_models, get_loaded_models


class TestGetLoadedModels:
    """Tests for get_loaded_models()."""

    @patch("src.triton_client.requests.post")
    def test_returns_loaded_model_keys(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {"name": "ensemble_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "tensorrt_llm_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "preprocessing_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "postprocessing_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "tensorrt_llm_bls_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "ensemble_qwen2_5-coder-7b-fp8", "state": "READY"},
            {"name": "tensorrt_llm_qwen2_5-coder-7b-fp8", "state": "READY"},
        ]
        mock_post.return_value = mock_resp

        result = get_loaded_models()
        assert result == ["llama-3_1-8b-fp8", "qwen2_5-coder-7b-fp8"]

    @patch("src.triton_client.requests.post")
    def test_returns_empty_when_no_models(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = []
        mock_post.return_value = mock_resp

        result = get_loaded_models()
        assert result == []

    @patch("src.triton_client.requests.post")
    def test_filters_non_ready_models(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {"name": "ensemble_llama-3_1-8b-fp8", "state": "READY"},
            {"name": "ensemble_qwen2_5-coder-7b-fp8", "state": "UNAVAILABLE"},
        ]
        mock_post.return_value = mock_resp

        result = get_loaded_models()
        assert result == ["llama-3_1-8b-fp8"]

    @patch("src.triton_client.requests.post")
    def test_returns_none_on_connection_error(self, mock_post):
        import requests

        mock_post.side_effect = requests.ConnectionError()

        result = get_loaded_models()
        assert result is None

    @patch("src.triton_client.requests.post")
    def test_returns_none_on_http_error(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_post.return_value = mock_resp

        result = get_loaded_models()
        assert result is None


class TestGetCoResidentModels:
    """Tests for get_co_resident_models()."""

    @patch("src.triton_client.get_loaded_models")
    def test_excludes_target_model(self, mock_loaded):
        mock_loaded.return_value = [
            "llama-3_1-8b-fp8",
            "qwen2_5-coder-7b-fp8",
        ]

        result = get_co_resident_models("llama-3_1-8b-fp8")
        assert result == ["qwen2_5-coder-7b-fp8"]

    @patch("src.triton_client.get_loaded_models")
    def test_empty_when_solo(self, mock_loaded):
        mock_loaded.return_value = ["llama-3_1-8b-fp8"]

        result = get_co_resident_models("llama-3_1-8b-fp8")
        assert result == []

    @patch("src.triton_client.get_loaded_models")
    def test_returns_none_when_triton_unavailable(self, mock_loaded):
        mock_loaded.return_value = None

        result = get_co_resident_models("llama-3_1-8b-fp8")
        assert result is None


class TestRegistryStatus:
    """Tests for registry_status() output formatting."""

    @patch("src.triton_client.is_model_ready")
    @patch("src.triton_client.get_loaded_models")
    @patch("src.triton_client.is_server_healthy")
    @patch("src.common.resolve_trtllm_home")
    @patch("src.registry.load_registry")
    def test_triton_running_with_loaded_models(
        self,
        mock_registry,
        mock_home,
        mock_healthy,
        mock_loaded,
        mock_ready,
        capsys,
        tmp_path,
    ):
        # Set up engine and repo dirs
        engine_dir = tmp_path / "engines" / "model-a"
        engine_dir.mkdir(parents=True)
        (engine_dir / "rank0.engine").touch()
        repo_dir = tmp_path / "model_repo" / "ensemble_model-a"
        repo_dir.mkdir(parents=True)

        mock_registry.return_value = {
            "model-a": {"capabilities": ["chat"]},
        }
        mock_home.return_value = tmp_path
        mock_healthy.return_value = True
        mock_loaded.return_value = ["model-a"]
        mock_ready.return_value = True

        from src.triton_client import registry_status

        registry_status()
        captured = capsys.readouterr()

        assert "model-a" in captured.out
        assert "yes" in captured.out

    @patch("src.triton_client.get_loaded_models")
    @patch("src.triton_client.is_server_healthy")
    @patch("src.common.resolve_trtllm_home")
    @patch("src.registry.load_registry")
    def test_triton_not_running(
        self, mock_registry, mock_home, mock_healthy, mock_loaded, capsys, tmp_path
    ):
        mock_registry.return_value = {
            "model-a": {"capabilities": ["chat"]},
        }
        mock_home.return_value = tmp_path
        mock_healthy.return_value = False

        from src.triton_client import registry_status

        registry_status()
        captured = capsys.readouterr()

        assert "N/A" in captured.out
        assert "Triton server is not running" in captured.out
