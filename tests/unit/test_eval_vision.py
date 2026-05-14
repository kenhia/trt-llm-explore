"""Tests for src/eval_vision.py — vision model evaluation via Triton native protocol."""

import json
from unittest.mock import MagicMock, patch

import pytest


class TestLoadVisionSuite:
    """Tests for loading vision prompt suites."""

    def test_loads_valid_vision_suite(self, tmp_path):
        from src.eval_vision import load_vision_suite

        suite = {
            "name": "test-vision",
            "version": "001",
            "capability": "vision",
            "warmup_count": 1,
            "prompts": [
                {"image": "test.png", "text": "Describe this image."},
            ],
        }
        suite_file = tmp_path / "vision.001.json"
        suite_file.write_text(json.dumps(suite))
        result = load_vision_suite(suite_file)
        assert result["metadata"]["name"] == "test-vision"
        assert result["metadata"]["capability"] == "vision"
        assert len(result["prompts"]) == 1
        assert result["prompts"][0]["text"] == "Describe this image."

    def test_exits_on_missing_file(self, tmp_path):
        from src.eval_vision import load_vision_suite

        with pytest.raises(SystemExit):
            load_vision_suite(tmp_path / "nonexistent.json")


class TestSendVisionRequest:
    """Tests for send_vision_request() — single image+prompt request."""

    @patch("src.eval_vision.requests.post")
    @patch("src.eval_vision.preprocess_image")
    def test_successful_request(self, mock_preprocess, mock_post, tmp_path):
        import numpy as np

        from src.eval_vision import send_vision_request

        # Create a real image file so the file-exists check passes
        img_path = tmp_path / "test.png"
        img_path.write_bytes(b"\x89PNG\r\n")

        mock_preprocess.return_value = np.zeros((1, 1, 3, 336, 336), dtype=np.float16)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "outputs": [{"name": "text_output", "data": ["A cat sitting on a mat."]}]
        }
        mock_post.return_value = mock_resp

        result = send_vision_request(
            image_path=str(img_path),
            prompt="Describe this image.",
            url="http://localhost:8000/v2/models/m/infer",
        )
        assert result["status"] == 200
        assert result["response"] == "A cat sitting on a mat."
        assert result["latency_s"] > 0
        assert result["error"] is None

    @patch("src.eval_vision.requests.post")
    @patch("src.eval_vision.preprocess_image")
    def test_handles_error(self, mock_preprocess, mock_post, tmp_path):
        import numpy as np

        from src.eval_vision import send_vision_request

        img_path = tmp_path / "test.png"
        img_path.write_bytes(b"\x89PNG\r\n")

        mock_preprocess.return_value = np.zeros((1, 1, 3, 336, 336), dtype=np.float16)
        mock_post.side_effect = Exception("Connection refused")

        result = send_vision_request(
            image_path=str(img_path),
            prompt="Describe this image.",
            url="http://localhost:8000/v2/models/m/infer",
        )
        assert result["status"] == 0
        assert result["error"] is not None


class TestSendGenerateVisionRequest:
    """Tests for send_generate_vision_request() — generate endpoint."""

    @patch("src.eval_vision.requests.post")
    def test_successful_request(self, mock_post, tmp_path):
        from PIL import Image as PILImage

        from src.eval_vision import send_generate_vision_request

        img_path = tmp_path / "test.png"
        PILImage.new("RGB", (100, 100), color="red").save(str(img_path))

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"text_output": "A red square."}
        mock_post.return_value = mock_resp

        result = send_generate_vision_request(
            image_path=str(img_path),
            prompt="Describe this.",
            url="http://localhost:8000/v2/models/m/generate",
        )
        assert result["status"] == 200
        assert result["response"] == "A red square."
        assert result["error"] is None

        # Verify payload uses JPEG data URI
        call_kwargs = mock_post.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1]["json"]
        assert payload["image_url_input"].startswith("data:image/jpeg;base64,")

    @patch("src.eval_vision.requests.post")
    def test_handles_error(self, mock_post, tmp_path):
        from PIL import Image as PILImage

        from src.eval_vision import send_generate_vision_request

        img_path = tmp_path / "test.png"
        PILImage.new("RGB", (100, 100)).save(str(img_path))

        mock_post.side_effect = Exception("Connection refused")

        result = send_generate_vision_request(
            image_path=str(img_path),
            prompt="Describe this.",
            url="http://localhost:8000/v2/models/m/generate",
        )
        assert result["status"] == 0
        assert result["error"] is not None

    def test_missing_image(self, tmp_path):
        from src.eval_vision import send_generate_vision_request

        result = send_generate_vision_request(
            image_path=str(tmp_path / "nonexistent.png"),
            prompt="Describe this.",
            url="http://localhost:8000/v2/models/m/generate",
        )
        assert result["status"] == 0
        assert "not found" in result["error"].lower()


class TestRunVisionEval:
    """Tests for run_vision_eval() orchestrator."""

    @patch("src.eval_vision.load_registry", return_value={})
    @patch("src.eval_vision.get_vram_usage", return_value=(1000, 32768))
    @patch("src.eval_vision.send_vision_request")
    @patch("src.eval_vision.load_vision_suite")
    def test_writes_result_json(
        self, mock_suite, mock_send, mock_vram, mock_registry, tmp_path
    ):
        from src.eval_vision import run_vision_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "vision",
                "warmup_count": 0,
            },
            "prompts": [
                {"image": "img.png", "text": "Describe this."},
            ],
        }
        mock_send.return_value = {
            "latency_s": 0.5,
            "status": 200,
            "completion_tokens": 20,
            "response": "A test image",
            "error": None,
        }

        run_vision_eval("test-vision-model", results_dir=tmp_path)

        result_files = list((tmp_path / "test-vision-model").glob("*.json"))
        assert len(result_files) == 1

        data = json.loads(result_files[0].read_text())
        assert data["model_key"] == "test-vision-model"
        assert data["eval_type"] == "vision"
        assert len(data["prompt_results"]) == 1
        assert "vram_profile" in data

    @patch("src.eval_vision.load_registry", return_value={})
    @patch("src.eval_vision.get_vram_usage", return_value=(0, 0))
    @patch("src.eval_vision.send_vision_request")
    @patch("src.eval_vision.load_vision_suite")
    def test_records_per_image_latency(
        self, mock_suite, mock_send, mock_vram, mock_registry, tmp_path
    ):
        from src.eval_vision import run_vision_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "vision",
                "warmup_count": 0,
            },
            "prompts": [
                {"image": "img1.png", "text": "Describe this."},
                {"image": "img2.png", "text": "What is this?"},
            ],
        }
        mock_send.side_effect = [
            {
                "latency_s": 0.5,
                "status": 200,
                "completion_tokens": 20,
                "response": "Response 1",
                "error": None,
            },
            {
                "latency_s": 0.3,
                "status": 200,
                "completion_tokens": 15,
                "response": "Response 2",
                "error": None,
            },
        ]

        run_vision_eval("test-model", results_dir=tmp_path)

        result_files = list((tmp_path / "test-model").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        assert len(data["prompt_results"]) == 2
        assert data["prompt_results"][0]["latency_ms"] == pytest.approx(500.0)
        assert data["prompt_results"][1]["latency_ms"] == pytest.approx(300.0)

    @patch(
        "src.eval_vision.load_registry",
        return_value={"qwen-model": {"vision_type": "qwen2_vl"}},
    )
    @patch("src.eval_vision.get_vram_usage", return_value=(0, 0))
    @patch("src.eval_vision.send_generate_vision_request")
    @patch("src.eval_vision.load_vision_suite")
    def test_uses_generate_for_qwen2_vl(
        self, mock_suite, mock_send_gen, mock_vram, mock_registry, tmp_path
    ):
        from src.eval_vision import run_vision_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "vision",
                "warmup_count": 0,
            },
            "prompts": [
                {"image": "img.png", "text": "Describe this."},
            ],
        }
        mock_send_gen.return_value = {
            "latency_s": 1.0,
            "status": 200,
            "completion_tokens": 50,
            "response": "A qwen response",
            "error": None,
        }

        run_vision_eval("qwen-model", results_dir=tmp_path)

        mock_send_gen.assert_called_once()
        call_args = mock_send_gen.call_args
        assert "/generate" in call_args[0][2]


class TestCoResidentModelsInVision:
    """Tests for co_resident_models field in eval_vision output."""

    @patch("src.eval_vision.get_co_resident_models")
    @patch(
        "src.eval_vision.load_registry",
        return_value={"test-model": {"vision_type": "llava"}},
    )
    @patch("src.eval_vision.get_vram_usage", return_value=(0, 0))
    @patch("src.eval_vision.send_vision_request")
    @patch("src.eval_vision.load_vision_suite")
    def test_result_includes_co_resident_models(
        self,
        mock_suite,
        mock_send,
        mock_vram,
        mock_registry,
        mock_co_resident,
        tmp_path,
    ):
        from src.eval_vision import run_vision_eval

        mock_co_resident.return_value = ["qwen2_5-coder-7b-fp8"]
        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "vision",
                "warmup_count": 0,
            },
            "prompts": [
                {"image": "img.png", "text": "Describe this."},
            ],
        }
        mock_send.return_value = {
            "latency_s": 1.0,
            "status": 200,
            "completion_tokens": 50,
            "response": "A test response",
            "error": None,
        }

        run_vision_eval("test-model", results_dir=tmp_path)

        result_files = list((tmp_path / "test-model").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        assert data["co_resident_models"] == ["qwen2_5-coder-7b-fp8"]

    @patch("src.eval_vision.get_co_resident_models")
    @patch(
        "src.eval_vision.load_registry",
        return_value={"test-model": {"vision_type": "llava"}},
    )
    @patch("src.eval_vision.get_vram_usage", return_value=(0, 0))
    @patch("src.eval_vision.send_vision_request")
    @patch("src.eval_vision.load_vision_suite")
    def test_co_resident_omitted_when_triton_unreachable(
        self,
        mock_suite,
        mock_send,
        mock_vram,
        mock_registry,
        mock_co_resident,
        tmp_path,
    ):
        from src.eval_vision import run_vision_eval

        mock_co_resident.return_value = None
        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "vision",
                "warmup_count": 0,
            },
            "prompts": [
                {"image": "img.png", "text": "Describe this."},
            ],
        }
        mock_send.return_value = {
            "latency_s": 1.0,
            "status": 200,
            "completion_tokens": 50,
            "response": "A test response",
            "error": None,
        }

        run_vision_eval("test-model", results_dir=tmp_path)

        result_files = list((tmp_path / "test-model").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        assert "co_resident_models" not in data
