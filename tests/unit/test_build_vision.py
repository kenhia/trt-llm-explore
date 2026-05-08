"""Tests for vision model build pipeline in src/build.py — T029."""

from unittest.mock import patch

from src.build import build


class TestVisionBuildPipeline:
    """Tests for two-stage vision model build (LLM engine + vision encoder)."""

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_vision_encoder_build")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_vision_model_triggers_two_stage_build(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_vision,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        """Vision models should run converter + trtllm-build + vision encoder."""
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "llava-1_5-7b-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "llava-1_5-7b-fp16": {
                "hf_repo": "llava-hf/llava-1.5-7b-hf",
                "gated": False,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "none",
                "max_batch_size": 1,
                "max_input_len": 2048,
                "max_seq_len": 2560,
                "max_multimodal_len": 576,
                "expected_vram_gb": 15,
                "capabilities": ["vision"],
                "vision_type": "llava",
            }
        }

        build("llava-1_5-7b-fp16")

        mock_converter.assert_called_once()
        mock_vision.assert_called_once()

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_vision_encoder_build")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_non_vision_model_skips_vision_build(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_vision,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        """Non-vision models should not trigger vision encoder build."""
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "llama-3_1-8b-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "llama-3_1-8b-fp16": {
                "hf_repo": "meta-llama/Meta-Llama-3.1-8B-Instruct",
                "gated": True,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "none",
                "max_batch_size": 4,
                "max_input_len": 2048,
                "max_seq_len": 4096,
                "expected_vram_gb": 16,
                "capabilities": ["chat"],
            }
        }

        build("llama-3_1-8b-fp16")

        mock_converter.assert_called_once()
        mock_vision.assert_not_called()

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_vision_encoder_build")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_vision_build_receives_vision_type(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_vision,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        """Vision encoder build should receive the vision_type from config."""
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "llava-1_5-7b-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "llava-1_5-7b-fp16": {
                "hf_repo": "llava-hf/llava-1.5-7b-hf",
                "gated": False,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "none",
                "max_batch_size": 1,
                "max_input_len": 2048,
                "max_seq_len": 2560,
                "max_multimodal_len": 576,
                "expected_vram_gb": 15,
                "capabilities": ["vision"],
                "vision_type": "llava",
            }
        }

        build("llava-1_5-7b-fp16")

        # Verify vision_type was passed
        call_args = mock_vision.call_args
        assert call_args is not None
        # vision_type should be in the config dict or passed as arg
        config_arg = call_args[0][1]  # second positional arg is config
        assert config_arg.get("vision_type") == "llava"
