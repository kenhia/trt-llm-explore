"""Tests for src/eval_latency.py — latency measurement and statistics."""

import json
from pathlib import Path

import pytest

from src.eval_latency import (
    calculate_aggregate_stats,
    generate_result_path,
    load_prompt_suite,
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

    def test_loads_valid_suite(self, tmp_path):
        suite = {"prompts": ["Hello", "What is 2+2?"]}
        suite_file = tmp_path / "latency.001.json"
        suite_file.write_text(json.dumps(suite))
        prompts = load_prompt_suite(suite_file)
        assert prompts == ["Hello", "What is 2+2?"]

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(SystemExit):
            load_prompt_suite(tmp_path / "nonexistent.json")

    def test_raises_on_missing_prompts_key(self, tmp_path):
        suite_file = tmp_path / "bad.json"
        suite_file.write_text(json.dumps({"other": "data"}))
        with pytest.raises(SystemExit):
            load_prompt_suite(suite_file)
