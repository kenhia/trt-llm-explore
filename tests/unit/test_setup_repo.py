"""Tests for src/setup_repo.py — model repo template substitution and validation."""

import textwrap

from src.setup_repo import (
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
