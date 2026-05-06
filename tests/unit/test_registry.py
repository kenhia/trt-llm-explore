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
