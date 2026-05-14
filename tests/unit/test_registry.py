"""Tests for src/registry.py — TOML model registry."""

import textwrap

import pytest

from src.registry import (
    list_models,
    load_registry,
    show_model,
    validate_model,
)

VALID_TOML = textwrap.dedent("""\
    [models.llama-3_1-8b-fp16]
    hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    gated = true
    architecture = "llama"
    dtype = "float16"
    quant = "none"
    max_batch_size = 4
    max_input_len = 2048
    max_seq_len = 4096
    expected_vram_gb = 16
    capabilities = ["chat"]

    [models.qwen2_5-coder-7b-fp16]
    hf_repo = "Qwen/Qwen2.5-Coder-7B-Instruct"
    gated = false
    architecture = "qwen"
    dtype = "float16"
    quant = "none"
    max_batch_size = 4
    max_input_len = 2048
    max_seq_len = 4096
    expected_vram_gb = 14
    capabilities = ["chat", "code"]
""")


@pytest.fixture()
def registry_file(tmp_path):
    """Create a valid registry TOML file."""
    path = tmp_path / "models.toml"
    path.write_text(VALID_TOML)
    return path


class TestLoadRegistry:
    """Tests for loading and parsing TOML registry."""

    def test_loads_valid_registry(self, registry_file):
        models = load_registry(registry_file)
        assert "llama-3_1-8b-fp16" in models
        assert "qwen2_5-coder-7b-fp16" in models

    def test_returns_all_fields(self, registry_file):
        models = load_registry(registry_file)
        llama = models["llama-3_1-8b-fp16"]
        assert llama["hf_repo"] == "meta-llama/Meta-Llama-3.1-8B-Instruct"
        assert llama["gated"] is True
        assert llama["architecture"] == "llama"
        assert llama["dtype"] == "float16"
        assert llama["quant"] == "none"
        assert llama["max_batch_size"] == 4
        assert llama["max_input_len"] == 2048
        assert llama["max_seq_len"] == 4096
        assert llama["expected_vram_gb"] == 16
        assert llama["capabilities"] == ["chat"]

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(SystemExit):
            load_registry(tmp_path / "nonexistent.toml")

    def test_raises_on_invalid_toml(self, tmp_path):
        path = tmp_path / "bad.toml"
        path.write_text("[invalid toml content\n")
        with pytest.raises(SystemExit):
            load_registry(path)

    def test_raises_on_no_models_section(self, tmp_path):
        path = tmp_path / "empty.toml"
        path.write_text("[settings]\nfoo = 1\n")
        with pytest.raises(SystemExit):
            load_registry(path)


class TestValidateModel:
    """Tests for ModelVariant field validation."""

    def test_valid_model_passes(self, registry_file):
        models = load_registry(registry_file)
        # Should not raise
        validate_model("llama-3_1-8b-fp16", models["llama-3_1-8b-fp16"])

    def test_missing_required_field(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.bad-model]
            hf_repo = "org/model"
            gated = false
            architecture = "llama"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 2048
            # max_seq_len is missing
            expected_vram_gb = 16
            capabilities = ["chat"]
        """)
        path = tmp_path / "missing.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        with pytest.raises(ValueError, match="max_seq_len"):
            validate_model("bad-model", models["bad-model"])

    def test_max_seq_len_less_than_max_input_len(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.bad-model]
            hf_repo = "org/model"
            gated = false
            architecture = "llama"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 4096
            max_seq_len = 2048
            expected_vram_gb = 16
            capabilities = ["chat"]
        """)
        path = tmp_path / "bad_seq.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        with pytest.raises(ValueError, match="max_seq_len"):
            validate_model("bad-model", models["bad-model"])

    def test_expected_vram_gb_out_of_range(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.bad-model]
            hf_repo = "org/model"
            gated = false
            architecture = "llama"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 2048
            max_seq_len = 4096
            expected_vram_gb = 64
            capabilities = ["chat"]
        """)
        path = tmp_path / "big_vram.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        with pytest.raises(ValueError, match="expected_vram_gb"):
            validate_model("bad-model", models["bad-model"])

    def test_empty_capabilities(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.bad-model]
            hf_repo = "org/model"
            gated = false
            architecture = "llama"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 2048
            max_seq_len = 4096
            expected_vram_gb = 16
            capabilities = []
        """)
        path = tmp_path / "no_caps.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        with pytest.raises(ValueError, match="capabilities"):
            validate_model("bad-model", models["bad-model"])

    def test_unknown_architecture(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.bad-model]
            hf_repo = "org/model"
            gated = false
            architecture = "unknown_arch"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 2048
            max_seq_len = 4096
            expected_vram_gb = 16
            capabilities = ["chat"]
        """)
        path = tmp_path / "bad_arch.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        with pytest.raises(ValueError, match="architecture"):
            validate_model("bad-model", models["bad-model"])


class TestListModels:
    """Tests for list_models table output."""

    def test_lists_all_models(self, registry_file, capsys):
        models = load_registry(registry_file)
        list_models(models)
        output = capsys.readouterr().out
        assert "llama-3_1-8b-fp16" in output
        assert "qwen2_5-coder-7b-fp16" in output

    def test_shows_architecture(self, registry_file, capsys):
        models = load_registry(registry_file)
        list_models(models)
        output = capsys.readouterr().out
        assert "llama" in output
        assert "qwen" in output

    def test_shows_vram(self, registry_file, capsys):
        models = load_registry(registry_file)
        list_models(models)
        output = capsys.readouterr().out
        assert "16" in output
        assert "14" in output


class TestShowModel:
    """Tests for show_model detail output."""

    def test_shows_all_fields(self, registry_file, capsys):
        models = load_registry(registry_file)
        show_model("llama-3_1-8b-fp16", models["llama-3_1-8b-fp16"])
        output = capsys.readouterr().out
        assert "meta-llama/Meta-Llama-3.1-8B-Instruct" in output
        assert "HF_TOKEN" in output  # gated=true should mention token
        assert "float16" in output
        assert "16" in output

    def test_shows_non_gated(self, registry_file, capsys):
        models = load_registry(registry_file)
        show_model("qwen2_5-coder-7b-fp16", models["qwen2_5-coder-7b-fp16"])
        output = capsys.readouterr().out
        assert "HF_TOKEN" not in output

    def test_raises_on_unknown_key(self, registry_file):
        load_registry(registry_file)
        with pytest.raises(SystemExit):
            show_model("nonexistent-model", None)


class TestQuantValidation:
    """Tests for quant field validation in validate_model()."""

    def _make_model(self, **overrides):
        """Create a valid model config dict with optional overrides."""
        base = {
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
        base.update(overrides)
        return base

    def test_valid_fp8_entry(self):
        config = self._make_model(
            quant="fp8",
            quantize_args="--kv_cache_dtype fp8",
            calib_size=512,
            expected_vram_gb=9,
        )
        validate_model("test-fp8", config)  # should not raise

    def test_valid_awq_entry(self):
        config = self._make_model(
            quant="int4_awq",
            quantize_args="--awq_block_size 128",
            calib_size=32,
            expected_vram_gb=6,
        )
        validate_model("test-awq", config)  # should not raise

    def test_invalid_quant_value(self):
        config = self._make_model(quant="int8_sq")
        with pytest.raises(ValueError, match="invalid quant value"):
            validate_model("bad-quant", config)

    def test_quantize_args_must_be_string(self):
        config = self._make_model(quant="fp8", quantize_args=123)
        with pytest.raises(ValueError, match="quantize_args must be a string"):
            validate_model("bad-args", config)

    def test_calib_size_must_be_positive_int(self):
        config = self._make_model(quant="fp8", calib_size=-1)
        with pytest.raises(ValueError, match="calib_size must be a positive"):
            validate_model("bad-calib", config)

    def test_calib_size_zero_invalid(self):
        config = self._make_model(quant="fp8", calib_size=0)
        with pytest.raises(ValueError, match="calib_size must be a positive"):
            validate_model("bad-calib", config)

    def test_kv_cache_tokens_valid(self):
        config = self._make_model(kv_cache_tokens=2048)
        validate_model("with-kv-tokens", config)

    def test_kv_cache_tokens_must_be_positive_int(self):
        config = self._make_model(kv_cache_tokens=-1)
        with pytest.raises(ValueError, match="kv_cache_tokens must be a positive"):
            validate_model("bad-kv", config)

    def test_kv_cache_tokens_zero_invalid(self):
        config = self._make_model(kv_cache_tokens=0)
        with pytest.raises(ValueError, match="kv_cache_tokens must be a positive"):
            validate_model("bad-kv", config)

    def test_kv_cache_tokens_float_invalid(self):
        config = self._make_model(kv_cache_tokens=2048.5)
        with pytest.raises(ValueError, match="kv_cache_tokens must be a positive"):
            validate_model("bad-kv", config)

    def test_optional_fields_not_required(self):
        config = self._make_model(quant="fp8")
        # No quantize_args or calib_size — should not raise
        validate_model("minimal-fp8", config)


class TestPhiArchitecture:
    """Tests for Phi architecture validation in registry (T007)."""

    def test_phi_architecture_validates(self):
        config = {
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
        # Should not raise — phi is now a known architecture
        validate_model("phi-3_5-mini-fp16", config)

    def test_phi_in_known_architectures(self):
        from src.registry import KNOWN_ARCHITECTURES

        assert "phi" in KNOWN_ARCHITECTURES

    def test_phi_converter_path_exists(self):
        from src.common import CONVERTER_PATHS

        assert "phi" in CONVERTER_PATHS
        assert "phi" in CONVERTER_PATHS["phi"]

    def test_phi_model_loads_from_toml(self, tmp_path):
        toml_text = textwrap.dedent("""\
            [models.phi-test]
            hf_repo = "microsoft/Phi-3.5-mini-instruct"
            gated = false
            architecture = "phi"
            dtype = "float16"
            quant = "none"
            max_batch_size = 4
            max_input_len = 2048
            max_seq_len = 4096
            expected_vram_gb = 8
            capabilities = ["chat"]
        """)
        path = tmp_path / "phi.toml"
        path.write_text(toml_text)
        models = load_registry(path)
        assert "phi-test" in models
        assert models["phi-test"]["architecture"] == "phi"
