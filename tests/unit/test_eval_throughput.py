"""Tests for src/eval_throughput.py — throughput testing and percentile utilities."""

import json
from unittest.mock import patch

import pytest

from src.common import compute_percentiles

# --- T005: compute_percentiles tests ---


class TestComputePercentiles:
    """Tests for compute_percentiles() utility in common.py."""

    def test_basic_percentiles(self):
        values = [100.0, 200.0, 300.0, 400.0, 500.0]
        result = compute_percentiles(values)
        assert result["mean"] == pytest.approx(300.0)
        assert "p50" in result
        assert "p95" in result
        assert "p99" in result

    def test_single_value(self):
        result = compute_percentiles([42.0])
        assert result["mean"] == pytest.approx(42.0)
        assert result["p50"] == pytest.approx(42.0)
        assert result["p95"] == pytest.approx(42.0)
        assert result["p99"] == pytest.approx(42.0)

    def test_two_values(self):
        result = compute_percentiles([10.0, 20.0])
        assert result["mean"] == pytest.approx(15.0)
        assert result["p50"] == pytest.approx(15.0)

    def test_sorted_output(self):
        """p50 <= p95 <= p99 always holds."""
        values = [1.0, 2.0, 3.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
        result = compute_percentiles(values)
        assert result["p50"] <= result["p95"] <= result["p99"]

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_percentiles([])

    def test_large_dataset(self):
        values = list(range(1, 101))  # 1..100
        result = compute_percentiles([float(v) for v in values])
        assert result["mean"] == pytest.approx(50.5)
        assert result["p50"] == pytest.approx(50.5)
        assert result["p95"] >= 95.0
        assert result["p99"] >= 99.0


# --- T012: run_concurrency_level tests ---


class TestRunConcurrencyLevel:
    """Tests for run_concurrency_level() — concurrent request execution."""

    @patch("src.eval_throughput.send_request")
    def test_returns_results_and_wall_time(self, mock_send):
        from src.eval_throughput import run_concurrency_level

        mock_send.return_value = {
            "latency_s": 0.5,
            "status": 200,
            "completion_tokens": 50,
            "error": None,
        }
        prompts = ["Hello", "World", "Test"]
        results, wall_time = run_concurrency_level(
            prompts, concurrency=2, url="http://test/v2/models/m/generate"
        )
        assert len(results) == 3
        assert wall_time > 0
        assert all(r["status"] == 200 for r in results)

    @patch("src.eval_throughput.send_request")
    def test_concurrency_1_sequential(self, mock_send):
        from src.eval_throughput import run_concurrency_level

        mock_send.return_value = {
            "latency_s": 0.1,
            "status": 200,
            "completion_tokens": 10,
            "error": None,
        }
        results, wall_time = run_concurrency_level(
            ["a", "b"], concurrency=1, url="http://test/v2/models/m/generate"
        )
        assert len(results) == 2

    @patch("src.eval_throughput.send_request")
    def test_handles_errors_gracefully(self, mock_send):
        from src.eval_throughput import run_concurrency_level

        mock_send.return_value = {
            "latency_s": 0.1,
            "status": 500,
            "completion_tokens": 0,
            "error": "Server error",
        }
        results, wall_time = run_concurrency_level(
            ["a"], concurrency=1, url="http://test/v2/models/m/generate"
        )
        assert len(results) == 1
        assert results[0]["error"] == "Server error"


# --- T013: aggregate_throughput_results tests ---


class TestAggregateThroughputResults:
    """Tests for aggregate_throughput_results() — metric computation."""

    def test_basic_aggregation(self):
        from src.eval_throughput import aggregate_throughput_results

        results = [
            {"latency_s": 0.5, "status": 200, "completion_tokens": 50, "error": None},
            {"latency_s": 0.3, "status": 200, "completion_tokens": 30, "error": None},
            {"latency_s": 0.4, "status": 200, "completion_tokens": 40, "error": None},
        ]
        agg = aggregate_throughput_results(results, wall_time_s=1.2)
        assert agg["requests_per_second"] == pytest.approx(3.0 / 1.2)
        assert agg["tokens_per_second"] == pytest.approx(120.0 / 1.2)
        assert "latency_mean_ms" in agg
        assert "latency_p50_ms" in agg
        assert "latency_p95_ms" in agg
        assert "latency_p99_ms" in agg
        assert agg["error_count"] == 0

    def test_counts_errors(self):
        from src.eval_throughput import aggregate_throughput_results

        results = [
            {"latency_s": 0.5, "status": 200, "completion_tokens": 50, "error": None},
            {
                "latency_s": 0.1,
                "status": 500,
                "completion_tokens": 0,
                "error": "fail",
            },
        ]
        agg = aggregate_throughput_results(results, wall_time_s=0.6)
        assert agg["error_count"] == 1

    def test_latency_in_milliseconds(self):
        from src.eval_throughput import aggregate_throughput_results

        results = [
            {"latency_s": 1.0, "status": 200, "completion_tokens": 10, "error": None},
        ]
        agg = aggregate_throughput_results(results, wall_time_s=1.0)
        assert agg["latency_mean_ms"] == pytest.approx(1000.0)

    def test_zero_wall_time_safe(self):
        from src.eval_throughput import aggregate_throughput_results

        results = [
            {"latency_s": 0.0, "status": 200, "completion_tokens": 0, "error": None},
        ]
        agg = aggregate_throughput_results(results, wall_time_s=0.0)
        assert agg["requests_per_second"] == 0.0
        assert agg["tokens_per_second"] == 0.0


# --- T014: run_throughput_eval orchestrator tests ---


class TestRunThroughputEval:
    """Tests for run_throughput_eval() — full orchestrator."""

    @patch("src.eval_throughput.get_vram_usage", return_value=(1000, 32768))
    @patch("src.eval_throughput.run_concurrency_level")
    @patch("src.eval_throughput.load_prompt_suite")
    def test_writes_result_json(self, mock_suite, mock_run_level, mock_vram, tmp_path):
        from src.eval_throughput import run_throughput_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "chat",
                "warmup_count": 0,
            },
            "prompts": ["hello", "world"],
        }
        mock_run_level.return_value = (
            [
                {
                    "latency_s": 0.5,
                    "status": 200,
                    "completion_tokens": 50,
                    "error": None,
                },
                {
                    "latency_s": 0.3,
                    "status": 200,
                    "completion_tokens": 30,
                    "error": None,
                },
            ],
            1.0,
        )

        run_throughput_eval("test-model", results_dir=tmp_path)

        # Find the result file
        result_files = list((tmp_path / "test-model").glob("*.json"))
        assert len(result_files) == 1

        data = json.loads(result_files[0].read_text())
        assert data["model_key"] == "test-model"
        assert data["eval_type"] == "throughput"
        assert len(data["concurrency_levels"]) == 3  # levels 1, 2, 4
        assert "vram_profile" in data

    @patch("src.eval_throughput.get_vram_usage", return_value=(1000, 32768))
    @patch("src.eval_throughput.run_concurrency_level")
    @patch("src.eval_throughput.load_prompt_suite")
    def test_concurrency_levels_1_2_4(
        self, mock_suite, mock_run_level, mock_vram, tmp_path
    ):
        from src.eval_throughput import run_throughput_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "chat",
                "warmup_count": 0,
            },
            "prompts": ["hello"],
        }
        mock_run_level.return_value = (
            [
                {
                    "latency_s": 0.5,
                    "status": 200,
                    "completion_tokens": 50,
                    "error": None,
                }
            ],
            0.5,
        )

        run_throughput_eval("test-model", results_dir=tmp_path)

        # Should be called for concurrency 1, 2, 4
        assert mock_run_level.call_count == 3
        concurrencies = [
            call.kwargs["concurrency"] for call in mock_run_level.call_args_list
        ]
        assert concurrencies == [1, 2, 4]

    @patch("src.eval_throughput.get_vram_usage", return_value=(0, 0))
    @patch("src.eval_throughput.run_concurrency_level")
    @patch("src.eval_throughput.load_prompt_suite")
    def test_vram_profile_structure(
        self, mock_suite, mock_run_level, mock_vram, tmp_path
    ):
        from src.eval_throughput import run_throughput_eval

        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "chat",
                "warmup_count": 0,
            },
            "prompts": ["hello"],
        }
        mock_run_level.return_value = (
            [
                {
                    "latency_s": 0.5,
                    "status": 200,
                    "completion_tokens": 50,
                    "error": None,
                }
            ],
            0.5,
        )

        run_throughput_eval("test-model", results_dir=tmp_path)

        result_files = list((tmp_path / "test-model").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        vram = data["vram_profile"]
        assert "vram_baseline_mb" in vram
        assert "vram_loaded_mb" in vram
        assert "vram_peak_mb" in vram
        assert "vram_total_mb" in vram


class TestCoResidentModelsInThroughput:
    """Tests for co_resident_models field in eval_throughput output."""

    @patch("src.eval_throughput.get_co_resident_models")
    @patch("src.eval_throughput.get_vram_usage", return_value=(1000, 32768))
    @patch("src.eval_throughput.run_concurrency_level")
    @patch("src.eval_throughput.load_prompt_suite")
    def test_result_includes_co_resident_models(
        self, mock_suite, mock_run_level, mock_vram, mock_co_resident, tmp_path
    ):
        from src.eval_throughput import run_throughput_eval

        mock_co_resident.return_value = ["qwen2_5-coder-7b-fp8"]
        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "chat",
                "warmup_count": 0,
            },
            "prompts": ["hello"],
        }
        mock_run_level.return_value = (
            [
                {
                    "latency_s": 0.5,
                    "status": 200,
                    "completion_tokens": 50,
                    "error": None,
                }
            ],
            0.5,
        )

        run_throughput_eval("llama-3_1-8b-fp8", results_dir=tmp_path)

        result_files = list((tmp_path / "llama-3_1-8b-fp8").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        assert data["co_resident_models"] == ["qwen2_5-coder-7b-fp8"]

    @patch("src.eval_throughput.get_co_resident_models")
    @patch("src.eval_throughput.get_vram_usage", return_value=(1000, 32768))
    @patch("src.eval_throughput.run_concurrency_level")
    @patch("src.eval_throughput.load_prompt_suite")
    def test_co_resident_omitted_when_triton_unreachable(
        self, mock_suite, mock_run_level, mock_vram, mock_co_resident, tmp_path
    ):
        from src.eval_throughput import run_throughput_eval

        mock_co_resident.return_value = None
        mock_suite.return_value = {
            "metadata": {
                "name": "test",
                "version": "1",
                "capability": "chat",
                "warmup_count": 0,
            },
            "prompts": ["hello"],
        }
        mock_run_level.return_value = (
            [
                {
                    "latency_s": 0.5,
                    "status": 200,
                    "completion_tokens": 50,
                    "error": None,
                }
            ],
            0.5,
        )

        run_throughput_eval("llama-3_1-8b-fp8", results_dir=tmp_path)

        result_files = list((tmp_path / "llama-3_1-8b-fp8").glob("*.json"))
        data = json.loads(result_files[0].read_text())
        assert "co_resident_models" not in data
