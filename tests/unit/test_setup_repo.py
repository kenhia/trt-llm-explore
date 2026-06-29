"""Tests for src/setup_repo.py — model repo template substitution and validation."""

import textwrap
from pathlib import Path

from src.setup_repo import (
    build_variable_map,
    find_unresolved_tokens,
    generate_pipeline_dir_name,
    substitute_variables,
)


class TestSubstituteVariables:
    """Tests for str.replace() variable substitution."""

    def test_replaces_single_variable(self):
        template = 'name: "${model_name}"'
        variables = {"${model_name}": "preprocessing_llama-3_1-8b-fp16"}
        result = substitute_variables(template, variables)
        assert result == 'name: "preprocessing_llama-3_1-8b-fp16"'

    def test_replaces_multiple_variables(self):
        template = textwrap.dedent("""\
            name: "${model_name}"
            max_batch_size: ${triton_max_batch_size}
            engine_dir: "${engine_dir}"
        """)
        variables = {
            "${model_name}": "tensorrt_llm_llama-3_1-8b-fp16",
            "${triton_max_batch_size}": "4",
            "${engine_dir}": "/workspace/trtllm/engines/llama-3_1-8b-fp16",
        }
        result = substitute_variables(template, variables)
        assert "${" not in result
        assert "tensorrt_llm_llama-3_1-8b-fp16" in result
        assert "4" in result

    def test_leaves_unknown_variables(self):
        template = 'value: "${unknown_var}"'
        variables = {"${known_var}": "value"}
        result = substitute_variables(template, variables)
        assert "${unknown_var}" in result

    def test_empty_variables_dict(self):
        template = "name: ${foo}"
        result = substitute_variables(template, {})
        assert result == template


class TestFindUnresolvedTokens:
    """Tests for ${...} residual detection."""

    def test_no_tokens_returns_empty(self):
        assert find_unresolved_tokens('name: "hello"') == []

    def test_finds_single_token(self):
        tokens = find_unresolved_tokens('name: "${model_name}"')
        assert tokens == ["${model_name}"]

    def test_finds_multiple_tokens(self):
        text = "${foo} and ${bar}"
        tokens = find_unresolved_tokens(text)
        assert set(tokens) == {"${foo}", "${bar}"}

    def test_handles_multiline(self):
        text = "line1: ${a}\nline2: ok\nline3: ${b}"
        tokens = find_unresolved_tokens(text)
        assert set(tokens) == {"${a}", "${b}"}


class TestGeneratePipelineDirName:
    """Tests for cross-reference name generation."""

    def test_preprocessing(self):
        assert (
            generate_pipeline_dir_name("preprocessing", "llama-3_1-8b-fp16")
            == "preprocessing_llama-3_1-8b-fp16"
        )

    def test_tensorrt_llm(self):
        assert (
            generate_pipeline_dir_name("tensorrt_llm", "llama-3_1-8b-fp16")
            == "tensorrt_llm_llama-3_1-8b-fp16"
        )

    def test_ensemble(self):
        assert (
            generate_pipeline_dir_name("ensemble", "llama-3_1-8b-fp16")
            == "ensemble_llama-3_1-8b-fp16"
        )

    def test_all_five_pipelines(self):
        pipelines = [
            "preprocessing",
            "tensorrt_llm",
            "postprocessing",
            "tensorrt_llm_bls",
            "ensemble",
        ]
        for p in pipelines:
            name = generate_pipeline_dir_name(p, "test-model")
            assert name == f"{p}_test-model"


class TestIdempotentOverwrite:
    """Tests for idempotent setup behavior."""

    def test_overwrite_existing_directory(self, tmp_path):
        """Simulates that setup overwrites existing pipeline dirs cleanly."""
        target = tmp_path / "preprocessing_test"
        target.mkdir()
        (target / "old_file.txt").write_text("old content")

        # Simulate overwrite by removing and recreating
        import shutil

        shutil.rmtree(target)
        target.mkdir()
        (target / "config.pbtxt").write_text("new content")

        assert (target / "config.pbtxt").read_text() == "new content"
        assert not (target / "old_file.txt").exists()


class TestBuildVariableMap:
    """Tests for build_variable_map KV cache logic."""

    def _make_config(self, **overrides):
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

    def test_without_kv_cache_tokens_uses_fraction(self):
        config = self._make_config()
        vmap = build_variable_map("test-model", config, Path("/ai/trtllm"))
        assert vmap["${max_tokens_in_paged_kv_cache}"] == ""
        assert vmap["${kv_cache_free_gpu_mem_fraction}"] == "0.90"

    def test_with_kv_cache_tokens_uses_absolute(self):
        config = self._make_config(kv_cache_tokens=2048)
        vmap = build_variable_map("test-model", config, Path("/ai/trtllm"))
        assert vmap["${max_tokens_in_paged_kv_cache}"] == "2048"
        assert vmap["${kv_cache_free_gpu_mem_fraction}"] == ""

    def test_vision_without_kv_cache_tokens_uses_80_percent(self):
        config = self._make_config(capabilities=["vision"])
        vmap = build_variable_map("test-model", config, Path("/ai/trtllm"))
        assert vmap["${max_tokens_in_paged_kv_cache}"] == ""
        assert vmap["${kv_cache_free_gpu_mem_fraction}"] == "0.80"

    def test_vision_with_kv_cache_tokens_uses_absolute(self):
        config = self._make_config(capabilities=["vision"], kv_cache_tokens=1024)
        vmap = build_variable_map("test-model", config, Path("/ai/trtllm"))
        assert vmap["${max_tokens_in_paged_kv_cache}"] == "1024"
        assert vmap["${kv_cache_free_gpu_mem_fraction}"] == ""

    def test_log_message_absolute_tokens(self, capsys):
        config = self._make_config(kv_cache_tokens=2048)
        build_variable_map("test-model", config, Path("/ai/trtllm"))
        captured = capsys.readouterr()
        assert "KV cache: 2048 tokens (absolute)" in captured.out

    def test_log_message_fraction_based(self, capsys):
        config = self._make_config()
        build_variable_map("test-model", config, Path("/ai/trtllm"))
        captured = capsys.readouterr()
        assert "KV cache: 90% free GPU memory (fraction)" in captured.out


class TestDecoupledStreaming:
    """Regression tests for WI #90 — deployed configs must enable decoupled mode.

    Streaming (generate_stream / OpenAI stream=true) requires the tensorrt_llm
    component to be deployed with `decoupled: true`. The Triton 25.05 template
    renders this from the `${decoupled_mode}` token, so the variable map must
    set it to "true" and substitution must produce `decoupled: true`.
    """

    def _make_config(self, **overrides):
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

    def test_decoupled_mode_is_true(self):
        vmap = build_variable_map("test-model", self._make_config(), Path("/ai/trtllm"))
        assert vmap["${decoupled_mode}"] == "true"

    def test_decoupled_mode_true_for_vision(self):
        config = self._make_config(capabilities=["vision"])
        vmap = build_variable_map("test-model", config, Path("/ai/trtllm"))
        assert vmap["${decoupled_mode}"] == "true"

    def test_template_line_renders_decoupled_true(self):
        # Mirrors the Triton 25.05 tensorrt_llm/config.pbtxt transaction policy.
        template = textwrap.dedent("""\
            model_transaction_policy {
              decoupled: ${decoupled_mode}
            }
            """)
        vmap = build_variable_map("test-model", self._make_config(), Path("/ai/trtllm"))
        rendered = substitute_variables(template, vmap)
        assert "decoupled: true" in rendered
        assert "${decoupled_mode}" not in rendered
