"""Tests for quantization build path selection in src/build.py."""

from unittest.mock import patch

import pytest

from src.build import build, run_quantize, run_trtllm_build


class TestQuantPathSelection:
    """Verify build() routes to correct converter based on quant field."""

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_quantize")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_quant_none_uses_converter(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_quantize,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "test-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "test-fp16": {
                "hf_repo": "org/model",
                "gated": False,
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

        build("test-fp16")

        mock_converter.assert_called_once()
        mock_quantize.assert_not_called()

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_quantize")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_quant_fp8_uses_quantize(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_quantize,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "test-fp8").mkdir(parents=True)
        mock_registry.return_value = {
            "test-fp8": {
                "hf_repo": "org/model",
                "gated": False,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "fp8",
                "calib_size": 512,
                "max_batch_size": 4,
                "max_input_len": 2048,
                "max_seq_len": 4096,
                "expected_vram_gb": 9,
                "capabilities": ["chat"],
            }
        }

        build("test-fp8")

        mock_quantize.assert_called_once()
        mock_converter.assert_not_called()

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_quantize")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_quant_int4_awq_uses_quantize(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_quantize,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "test-awq").mkdir(parents=True)
        mock_registry.return_value = {
            "test-awq": {
                "hf_repo": "org/model",
                "gated": False,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "int4_awq",
                "quantize_args": "--awq_block_size 128",
                "calib_size": 32,
                "max_batch_size": 4,
                "max_input_len": 2048,
                "max_seq_len": 4096,
                "expected_vram_gb": 6,
                "capabilities": ["chat"],
            }
        }

        build("test-awq")

        mock_quantize.assert_called_once()
        mock_converter.assert_not_called()


class TestDefaultCalibSize:
    """Verify default calib_size selection based on quant format."""

    @patch("subprocess.run")
    def test_fp8_default_calib_size_512(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "fp8",
            # No calib_size specified — should default to 512
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
            "expected_vram_gb": 9,
            "capabilities": ["chat"],
        }
        run_quantize("test-fp8", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--calib_size 512" in cmd_str

    @patch("subprocess.run")
    def test_awq_default_calib_size_32(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "int4_awq",
            # No calib_size specified — should default to 32
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
            "expected_vram_gb": 6,
            "capabilities": ["chat"],
        }
        run_quantize("test-awq", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--calib_size 32" in cmd_str


class TestQuantizeArgsPassthrough:
    """Verify quantize_args are correctly appended to Docker command."""

    @patch("subprocess.run")
    def test_quantize_args_appended(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "fp8",
            "quantize_args": "--smooth_quant_alpha 0.5",
            "calib_size": 256,
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
            "expected_vram_gb": 9,
            "capabilities": ["chat"],
        }
        run_quantize("test-fp8", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--smooth_quant_alpha 0.5" in cmd_str

    @patch("subprocess.run")
    def test_awq_block_size_appended(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "int4_awq",
            "quantize_args": "--awq_block_size 128",
            "calib_size": 32,
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
            "expected_vram_gb": 6,
            "capabilities": ["chat"],
        }
        run_quantize("test-awq", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--awq_block_size 128" in cmd_str


class TestQuantizeFailure:
    """Verify that quantize.py failure exits cleanly."""

    @patch("subprocess.run")
    def test_quantize_failure_exits(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 1})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "fp8",
            "calib_size": 512,
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
            "expected_vram_gb": 9,
            "capabilities": ["chat"],
        }
        with pytest.raises(SystemExit):
            run_quantize("test-fp8", config, tmp_path)


class TestBuildFlags:
    """Verify trtllm-build flags adapt to quantization format."""

    @patch("subprocess.run")
    def test_fp8_uses_gemm_plugin_auto(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "dtype": "float16",
            "quant": "fp8",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        flags = run_trtllm_build("test-fp8", config, tmp_path)
        assert "--gemm_plugin" in flags
        idx = flags.index("--gemm_plugin")
        assert flags[idx + 1] == "auto"

    @patch("subprocess.run")
    def test_fp8_no_kv_cache_dtype_in_build(self, mock_run, tmp_path):
        """kv_cache_dtype is a quantize.py flag, not trtllm-build."""
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "dtype": "float16",
            "quant": "fp8",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        flags = run_trtllm_build("test-fp8", config, tmp_path)
        assert "--kv_cache_dtype" not in flags

    @patch("subprocess.run")
    def test_fp8_kv_cache_dtype_in_quantize(self, mock_run, tmp_path):
        """FP8 builds automatically get --kv_cache_dtype fp8."""
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "fp8",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        run_quantize("test-fp8", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--kv_cache_dtype fp8" in cmd_str

    @patch("subprocess.run")
    def test_awq_no_kv_cache_dtype_in_quantize(self, mock_run, tmp_path):
        """AWQ builds should not get --kv_cache_dtype."""
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "int4_awq",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        run_quantize("test-awq", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "--kv_cache_dtype" not in cmd_str

    @patch("subprocess.run")
    def test_none_uses_gemm_plugin_dtype(self, mock_run, tmp_path):
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "dtype": "float16",
            "quant": "none",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        flags = run_trtllm_build("test-fp16", config, tmp_path)
        idx = flags.index("--gemm_plugin")
        assert flags[idx + 1] == "float16"

    @patch("subprocess.run")
    def test_quantize_installs_hf_xet(self, mock_run, tmp_path):
        """Container installs hf_xet for faster downloads."""
        mock_run.return_value = type("R", (), {"returncode": 0})()
        config = {
            "architecture": "llama",
            "dtype": "float16",
            "quant": "fp8",
            "max_batch_size": 4,
            "max_input_len": 2048,
            "max_seq_len": 4096,
        }
        run_quantize("test-fp8", config, tmp_path)
        cmd_str = mock_run.call_args[0][0][-1]
        assert "pip install" in cmd_str
        assert "hf_xet" in cmd_str


class TestMistralBuild:
    """Tests for Mistral architecture (uses llama converter) — T008."""

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_quantize")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_mistral_uses_llama_converter(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_quantize,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        """Mistral with architecture=llama should use the llama converter."""
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "mistral-7b-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "mistral-7b-fp16": {
                "hf_repo": "mistralai/Mistral-7B-Instruct-v0.3",
                "gated": False,
                "architecture": "llama",
                "dtype": "float16",
                "quant": "none",
                "max_batch_size": 4,
                "max_input_len": 2048,
                "max_seq_len": 4096,
                "expected_vram_gb": 14,
                "capabilities": ["chat"],
            }
        }

        build("mistral-7b-fp16")

        mock_converter.assert_called_once()
        mock_quantize.assert_not_called()

    @patch("src.build.is_serving_container_running", return_value=False)
    @patch("src.build.run_trtllm_build", return_value=["--flag", "value"])
    @patch("src.build.run_converter")
    @patch("src.build.run_quantize")
    @patch("src.build.download_weights")
    @patch("src.build._fix_ownership")
    @patch("src.build.write_build_metadata")
    @patch("src.build.resolve_trtllm_home")
    @patch("src.build.load_registry")
    def test_phi_uses_phi_converter(
        self,
        mock_registry,
        mock_home,
        mock_metadata,
        mock_fix,
        mock_download,
        mock_quantize,
        mock_converter,
        mock_build,
        mock_serving,
        tmp_path,
    ):
        """Phi with architecture=phi should use the phi converter."""
        mock_home.return_value = tmp_path
        (tmp_path / "engines" / "phi-3_5-mini-fp16").mkdir(parents=True)
        mock_registry.return_value = {
            "phi-3_5-mini-fp16": {
                "hf_repo": "microsoft/Phi-3.5-mini-instruct",
                "gated": False,
                "architecture": "phi",
                "dtype": "float16",
                "quant": "none",
                "max_batch_size": 4,
                "max_input_len": 2048,
                "max_seq_len": 4096,
                "expected_vram_gb": 8,
                "capabilities": ["chat"],
            }
        }

        build("phi-3_5-mini-fp16")

        mock_converter.assert_called_once()
        mock_quantize.assert_not_called()
