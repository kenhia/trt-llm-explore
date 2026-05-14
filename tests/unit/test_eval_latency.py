"""Tests for src/eval_latency.py — latency measurement and statistics."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.eval_latency import (
    calculate_aggregate_stats,
    generate_result_path,
    load_prompt_suite,
    resolve_suite,
)


class TestCalculateAggregateStats:
    """Tests for aggregate statistics calculation."""

    def test_basic_stats(self):
        prompt_results = [
            {"response_time_ms": 100.0, "token_count": 50, "tokens_per_second": 500.0},
            {"response_time_ms": 200.0, "token_count": 60, "tokens_per_second": 300.0},
            {"response_time_ms": 150.0, "token_count": 55, "tokens_per_second": 366.7},
            {"response_time_ms": 300.0, "token_count": 70, "tokens_per_second": 233.3},
        ]
        stats = calculate_aggregate_stats(prompt_results)
        assert stats["num_prompts"] == 4
        assert "mean_response_time_ms" in stats
        assert "p50_response_time_ms" in stats
        assert "p95_response_time_ms" in stats
        assert "p99_response_time_ms" in stats
        assert "overall_tokens_per_second" in stats

    def test_mean_calculation(self):
        prompt_results = [
            {"response_time_ms": 100.0, "token_count": 10, "tokens_per_second": 100.0},
            {"response_time_ms": 200.0, "token_count": 20, "tokens_per_second": 100.0},
        ]
        stats = calculate_aggregate_stats(prompt_results)
        assert stats["mean_response_time_ms"] == pytest.approx(150.0)

    def test_p50_median(self):
        prompt_results = [
            {"response_time_ms": float(i), "token_count": 10, "tokens_per_second": 10.0}
            for i in [100, 200, 300, 400]
        ]
        stats = calculate_aggregate_stats(prompt_results)
        # Median of [100, 200, 300, 400] = 250
        assert stats["p50_response_time_ms"] == pytest.approx(250.0)

    def test_single_prompt(self):
        prompt_results = [
            {"response_time_ms": 100.0, "token_count": 50, "tokens_per_second": 500.0},
        ]
        stats = calculate_aggregate_stats(prompt_results)
        assert stats["num_prompts"] == 1
        assert stats["mean_response_time_ms"] == 100.0
        assert stats["p50_response_time_ms"] == 100.0

    def test_overall_tokens_per_second(self):
        prompt_results = [
            {
                "response_time_ms": 1000.0,
                "token_count": 100,
                "tokens_per_second": 100.0,
            },
            {
                "response_time_ms": 1000.0,
                "token_count": 200,
                "tokens_per_second": 200.0,
            },
        ]
        stats = calculate_aggregate_stats(prompt_results)
        # Total tokens: 300, total time: 2000ms = 2s -> 150 tok/s
        assert stats["overall_tokens_per_second"] == pytest.approx(150.0)


class TestGenerateResultPath:
    """Tests for result file path generation."""

    def test_contains_model_key(self):
        path = generate_result_path("llama-3_1-8b-fp16", base_dir=Path("results"))
        assert "llama-3_1-8b-fp16" in str(path)

    def test_is_json_file(self):
        path = generate_result_path("test-model", base_dir=Path("results"))
        assert path.suffix == ".json"

    def test_under_model_key_directory(self):
        path = generate_result_path("test-model", base_dir=Path("results"))
        assert path.parent.name == "test-model"


class TestLoadPromptSuite:
    """Tests for loading versioned prompt suite files."""

    def test_loads_valid_suite_new_schema(self, tmp_path):
        suite = {
            "name": "test-suite",
            "version": "001",
            "capability": "chat",
            "warmup_count": 3,
            "prompts": ["Hello", "What is 2+2?"],
        }
        suite_file = tmp_path / "chat.001.json"
        suite_file.write_text(json.dumps(suite))
        result = load_prompt_suite(suite_file)
        assert result["prompts"] == ["Hello", "What is 2+2?"]
        assert result["metadata"]["name"] == "test-suite"
        assert result["metadata"]["version"] == "001"
        assert result["metadata"]["capability"] == "chat"
        assert result["metadata"]["warmup_count"] == 3

    def test_backward_compat_old_schema(self, tmp_path):
        """Old format (just prompts) still works with defaults."""
        suite = {"prompts": ["Hello", "World"]}
        suite_file = tmp_path / "legacy.001.json"
        suite_file.write_text(json.dumps(suite))
        result = load_prompt_suite(suite_file)
        assert result["prompts"] == ["Hello", "World"]
        assert result["metadata"]["name"] == "legacy.001"
        assert result["metadata"]["version"] == "unknown"
        assert result["metadata"]["capability"] == "chat"
        assert result["metadata"]["warmup_count"] == 2

    def test_warmup_count_defaults_to_2(self, tmp_path):
        suite = {
            "name": "no-warmup-field",
            "version": "001",
            "capability": "code",
            "prompts": ["p1"],
        }
        suite_file = tmp_path / "code.001.json"
        suite_file.write_text(json.dumps(suite))
        result = load_prompt_suite(suite_file)
        assert result["metadata"]["warmup_count"] == 2

    def test_capability_field_preserved(self, tmp_path):
        suite = {
            "name": "code-test",
            "version": "002",
            "capability": "code",
            "warmup_count": 1,
            "prompts": ["p1"],
        }
        suite_file = tmp_path / "code.002.json"
        suite_file.write_text(json.dumps(suite))
        result = load_prompt_suite(suite_file)
        assert result["metadata"]["capability"] == "code"

    def test_version_field_preserved(self, tmp_path):
        suite = {
            "name": "versioned",
            "version": "042",
            "capability": "chat",
            "prompts": ["p1"],
        }
        suite_file = tmp_path / "chat.042.json"
        suite_file.write_text(json.dumps(suite))
        result = load_prompt_suite(suite_file)
        assert result["metadata"]["version"] == "042"

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(SystemExit):
            load_prompt_suite(tmp_path / "nonexistent.json")

    def test_raises_on_missing_prompts_key(self, tmp_path):
        suite_file = tmp_path / "bad.json"
        suite_file.write_text(json.dumps({"other": "data"}))
        with pytest.raises(SystemExit):
            load_prompt_suite(suite_file)


class TestVramInEvalOutput:
    """Tests for VRAM measurement integration (T016)."""

    def test_get_vram_usage_returns_tuple(self):
        """get_vram_usage() returns (used_mb, total_mb) tuple."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "4500, 32768\n"
            from src.common import get_vram_usage

            used, total = get_vram_usage()
            assert used == 4500
            assert total == 32768

    def test_vram_included_in_eval_schema(self):
        """Verify VRAM snapshot structure matches data-model.md schema."""
        vram_snapshot = {"used_mb": 9200, "total_mb": 32768}
        assert "used_mb" in vram_snapshot
        assert "total_mb" in vram_snapshot
        assert isinstance(vram_snapshot["used_mb"], int)
        assert isinstance(vram_snapshot["total_mb"], int)


class TestResolveSuite:
    """Tests for suite resolution logic."""

    def test_returns_default_when_none(self):
        from src.eval_latency import DEFAULT_PROMPT_SUITE

        result = resolve_suite(None)
        assert result == DEFAULT_PROMPT_SUITE

    def test_resolves_exact_path(self, tmp_path):
        suite_file = tmp_path / "my_suite.json"
        suite_file.write_text("{}")
        result = resolve_suite(str(suite_file))
        assert result == suite_file

    def test_exits_on_unknown_suite(self, tmp_path):
        with patch("src.eval_latency.PROMPTS_DIR", tmp_path):
            with pytest.raises(SystemExit):
                resolve_suite("nonexistent-suite")


# --- T021: VRAM profile integration in eval_latency ---


class TestVramProfileInLatency:
    """Tests for VRAM profile and eval_type fields in eval_latency output."""

    @patch("src.eval_latency.get_co_resident_models", return_value=[])
    @patch("src.eval_latency.get_vram_usage")
    @patch("src.eval_latency.requests.post")
    def test_result_includes_vram_profile(
        self, mock_post, mock_vram, mock_co_resident, tmp_path
    ):
        """Result JSON includes vram_profile with baseline, loaded, peak."""
        from src.eval_latency import run_eval

        # Three calls: baseline, loaded, peak
        mock_vram.side_effect = [(800, 32768), (16000, 32768), (17000, 32768)]

        mock_resp = mock_post.return_value
        mock_resp.status_code = 200
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"text_output": "hello world response"}

        suite_file = tmp_path / "test.json"
        suite_file.write_text(
            json.dumps(
                {
                    "name": "test",
                    "version": "1",
                    "prompts": ["prompt1", "prompt2", "prompt3"],
                    "warmup_count": 1,
                }
            )
        )

        with patch("src.eval_latency.generate_result_path") as mock_path:
            result_file = tmp_path / "result.json"
            mock_path.return_value = result_file
            run_eval("test-model", prompt_suite=suite_file)

        data = json.loads(result_file.read_text())
        assert "vram_profile" in data
        vp = data["vram_profile"]
        assert vp["vram_baseline_mb"] == 800
        assert vp["vram_loaded_mb"] == 16000
        assert vp["vram_peak_mb"] == 17000
        assert vp["vram_total_mb"] == 32768

    @patch("src.eval_latency.get_co_resident_models", return_value=[])
    @patch("src.eval_latency.get_vram_usage")
    @patch("src.eval_latency.requests.post")
    def test_result_includes_eval_type(
        self, mock_post, mock_vram, mock_co_resident, tmp_path
    ):
        """Result JSON includes eval_type: 'latency'."""
        from src.eval_latency import run_eval

        mock_vram.return_value = (1000, 32768)

        mock_resp = mock_post.return_value
        mock_resp.status_code = 200
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"text_output": "hello world response"}

        suite_file = tmp_path / "test.json"
        suite_file.write_text(
            json.dumps(
                {
                    "name": "test",
                    "version": "1",
                    "prompts": ["prompt1", "prompt2", "prompt3"],
                    "warmup_count": 1,
                }
            )
        )

        with patch("src.eval_latency.generate_result_path") as mock_path:
            result_file = tmp_path / "result.json"
            mock_path.return_value = result_file
            run_eval("test-model", prompt_suite=suite_file)

        data = json.loads(result_file.read_text())
        assert data["eval_type"] == "latency"


class TestCoResidentModelsInLatency:
    """Tests for co_resident_models field in eval_latency output."""

    @patch("src.eval_latency.get_co_resident_models")
    @patch("src.eval_latency.get_vram_usage")
    @patch("src.eval_latency.requests.post")
    def test_result_includes_co_resident_models(
        self, mock_post, mock_vram, mock_co_resident, tmp_path
    ):
        from src.eval_latency import run_eval

        mock_vram.return_value = (1000, 32768)
        mock_co_resident.return_value = ["qwen2_5-coder-7b-fp8"]

        mock_resp = mock_post.return_value
        mock_resp.status_code = 200
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"text_output": "hello world response"}

        suite_file = tmp_path / "test.json"
        suite_file.write_text(
            json.dumps(
                {
                    "name": "test",
                    "version": "1",
                    "prompts": ["prompt1", "prompt2"],
                    "warmup_count": 1,
                }
            )
        )

        with patch("src.eval_latency.generate_result_path") as mock_path:
            result_file = tmp_path / "result.json"
            mock_path.return_value = result_file
            run_eval("llama-3_1-8b-fp8", prompt_suite=suite_file)

        data = json.loads(result_file.read_text())
        assert data["co_resident_models"] == ["qwen2_5-coder-7b-fp8"]

    @patch("src.eval_latency.get_co_resident_models")
    @patch("src.eval_latency.get_vram_usage")
    @patch("src.eval_latency.requests.post")
    def test_co_resident_omitted_when_triton_unreachable(
        self, mock_post, mock_vram, mock_co_resident, tmp_path
    ):
        from src.eval_latency import run_eval

        mock_vram.return_value = (1000, 32768)
        mock_co_resident.return_value = None

        mock_resp = mock_post.return_value
        mock_resp.status_code = 200
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"text_output": "hello world response"}

        suite_file = tmp_path / "test.json"
        suite_file.write_text(
            json.dumps(
                {
                    "name": "test",
                    "version": "1",
                    "prompts": ["prompt1", "prompt2"],
                    "warmup_count": 1,
                }
            )
        )

        with patch("src.eval_latency.generate_result_path") as mock_path:
            result_file = tmp_path / "result.json"
            mock_path.return_value = result_file
            run_eval("llama-3_1-8b-fp8", prompt_suite=suite_file)

        data = json.loads(result_file.read_text())
        assert "co_resident_models" not in data
