"""Tests for src/eval_compare.py — comparison report generation."""

import json

import pytest

from src.eval_compare import (
    calculate_deltas,
    generate_report,
    load_latest_result,
)


def _make_result(
    model_key: str, mean_ms: float, tps: float, vram_used: int = 9000
) -> dict:
    """Create a minimal eval result fixture."""
    return {
        "model_key": model_key,
        "timestamp": "2026-05-06T21:30:00Z",
        "suite": {
            "name": "chat-general",
            "version": "001",
            "capability": "chat",
            "prompt_count": 30,
        },
        "vram": {
            "used_mb": vram_used,
            "total_mb": 32768,
        },
        "aggregate": {
            "num_prompts": 28,
            "mean_response_time_ms": mean_ms,
            "p50_response_time_ms": mean_ms * 0.9,
            "p95_response_time_ms": mean_ms * 1.5,
            "p99_response_time_ms": mean_ms * 1.8,
            "overall_tokens_per_second": tps,
        },
    }


class TestLoadLatestResult:
    """Tests for loading most recent result file."""

    def test_loads_latest_file(self, tmp_path):
        model_dir = tmp_path / "test-model"
        model_dir.mkdir()

        older = model_dir / "20260501T000000Z.json"
        older.write_text(json.dumps({"model_key": "test-model", "old": True}))

        newer = model_dir / "20260506T213000Z.json"
        newer.write_text(json.dumps({"model_key": "test-model", "old": False}))

        result = load_latest_result("test-model", base_dir=tmp_path)
        assert result["old"] is False

    def test_exits_on_missing_directory(self, tmp_path):
        with pytest.raises(SystemExit):
            load_latest_result("nonexistent", base_dir=tmp_path)

    def test_exits_on_empty_directory(self, tmp_path):
        model_dir = tmp_path / "empty-model"
        model_dir.mkdir()
        with pytest.raises(SystemExit):
            load_latest_result("empty-model", base_dir=tmp_path)


class TestCalculateDeltas:
    """Tests for percentage delta calculation."""

    def test_baseline_is_zero_delta(self):
        results = [
            _make_result("baseline", mean_ms=1000, tps=40),
            _make_result("variant", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        assert deltas[0]["mean_response_time_ms"] == 0.0
        assert deltas[0]["overall_tokens_per_second"] == 0.0

    def test_faster_variant_negative_latency_delta(self):
        results = [
            _make_result("baseline", mean_ms=1000, tps=40),
            _make_result("faster", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        assert deltas[1]["mean_response_time_ms"] == pytest.approx(-20.0)

    def test_higher_throughput_positive_delta(self):
        results = [
            _make_result("baseline", mean_ms=1000, tps=40),
            _make_result("faster", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        assert deltas[1]["overall_tokens_per_second"] == pytest.approx(25.0)

    def test_vram_delta_included(self):
        results = [
            _make_result("baseline", mean_ms=1000, tps=40, vram_used=10000),
            _make_result("smaller", mean_ms=1000, tps=40, vram_used=7000),
        ]
        deltas = calculate_deltas(results)
        assert deltas[1]["vram_used_mb"] == pytest.approx(-30.0)

    def test_three_models(self):
        results = [
            _make_result("fp16", mean_ms=1000, tps=40),
            _make_result("fp8", mean_ms=800, tps=50),
            _make_result("awq", mean_ms=900, tps=45),
        ]
        deltas = calculate_deltas(results)
        assert len(deltas) == 3
        assert deltas[0]["mean_response_time_ms"] == 0.0
        assert deltas[1]["mean_response_time_ms"] == pytest.approx(-20.0)
        assert deltas[2]["mean_response_time_ms"] == pytest.approx(-10.0)


class TestGenerateReport:
    """Tests for Markdown report generation."""

    def test_report_contains_model_keys(self):
        results = [
            _make_result("llama-fp16", mean_ms=1000, tps=40),
            _make_result("llama-fp8", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "llama-fp16" in report
        assert "llama-fp8" in report

    def test_report_contains_vram_section(self):
        results = [
            _make_result("a", mean_ms=1000, tps=40, vram_used=10000),
            _make_result("b", mean_ms=800, tps=50, vram_used=7000),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## VRAM Usage" in report
        assert "10000" in report
        assert "7000" in report

    def test_report_contains_recommendations(self):
        results = [
            _make_result("a", mean_ms=1000, tps=40),
            _make_result("b", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## Recommendations" in report

    def test_report_is_valid_markdown(self):
        results = [
            _make_result("a", mean_ms=1000, tps=40),
            _make_result("b", mean_ms=800, tps=50),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        # Should have proper heading structure
        assert report.startswith("# ")
        assert "## Summary" in report

    def test_mismatched_suites_handled(self, tmp_path):
        """run_compare exits if results use different suites."""
        from unittest.mock import patch

        from src.eval_compare import run_compare

        r1 = _make_result("a", 1000, 40)
        r1["suite"]["name"] = "chat-general"
        r2 = _make_result("b", 800, 50)
        r2["suite"]["name"] = "code-general"

        with patch("src.eval_compare.load_latest_result", side_effect=[r1, r2]):
            with pytest.raises(SystemExit):
                run_compare(["a", "b"])


# --- T024: VRAM profile comparison section tests ---


def _make_result_with_vram_profile(
    model_key: str,
    mean_ms: float,
    tps: float,
    *,
    baseline_mb: int = 800,
    loaded_mb: int = 16000,
    peak_mb: int = 17000,
    total_mb: int = 32768,
) -> dict:
    """Create a result fixture with vram_profile."""
    result = _make_result(model_key, mean_ms, tps, vram_used=peak_mb)
    result["vram_profile"] = {
        "vram_baseline_mb": baseline_mb,
        "vram_loaded_mb": loaded_mb,
        "vram_peak_mb": peak_mb,
        "vram_total_mb": total_mb,
    }
    return result


class TestVramProfileSection:
    """Tests for VRAM Profile section in comparison report (T024)."""

    def test_vram_profile_section_present_when_data_available(self):
        results = [
            _make_result_with_vram_profile(
                "a", 1000, 40, baseline_mb=800, loaded_mb=16000, peak_mb=17000
            ),
            _make_result_with_vram_profile(
                "b", 800, 50, baseline_mb=800, loaded_mb=8000, peak_mb=9000
            ),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## VRAM Profile" in report
        assert "Baseline" in report
        assert "Loaded" in report
        assert "Peak" in report

    def test_vram_profile_section_skipped_when_no_data(self):
        results = [
            _make_result("a", 1000, 40),
            _make_result("b", 800, 50),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## VRAM Profile" not in report

    def test_vram_profile_shows_delta_load_and_inference(self):
        results = [
            _make_result_with_vram_profile(
                "a", 1000, 40, baseline_mb=800, loaded_mb=16000, peak_mb=17000
            ),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        # Delta(Load) = loaded - baseline = 15200
        assert "15200" in report
        # Delta(Inference) = peak - loaded = 1000
        assert "1000" in report


# --- T026: Throughput comparison section tests ---


def _make_result_with_throughput(model_key: str) -> dict:
    """Create a result fixture with throughput concurrency_levels."""
    result = _make_result(model_key, 1000, 40)
    result["eval_type"] = "throughput"
    result["concurrency_levels"] = [
        {
            "concurrency": 1,
            "total_requests": 10,
            "wall_time_s": 10.0,
            "requests_per_second": 1.0,
            "tokens_per_second": 50.0,
            "latency_mean_ms": 1000.0,
            "latency_p50_ms": 980.0,
            "latency_p95_ms": 1200.0,
            "latency_p99_ms": 1300.0,
            "error_count": 0,
        },
        {
            "concurrency": 4,
            "total_requests": 10,
            "wall_time_s": 5.0,
            "requests_per_second": 2.0,
            "tokens_per_second": 100.0,
            "latency_mean_ms": 2000.0,
            "latency_p50_ms": 1900.0,
            "latency_p95_ms": 2500.0,
            "latency_p99_ms": 2700.0,
            "error_count": 1,
        },
    ]
    return result


class TestThroughputComparisonSection:
    """Tests for Throughput Comparison section in report (T026)."""

    def test_throughput_section_present_when_data_available(self):
        results = [
            _make_result_with_throughput("a"),
            _make_result_with_throughput("b"),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## Throughput Comparison" in report

    def test_throughput_section_skipped_when_no_data(self):
        results = [
            _make_result("a", 1000, 40),
            _make_result("b", 800, 50),
        ]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert "## Throughput Comparison" not in report

    def test_throughput_shows_concurrency_levels(self):
        results = [_make_result_with_throughput("a")]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        # Should show both concurrency levels
        assert "1" in report
        assert "4" in report

    def test_throughput_shows_req_per_second(self):
        results = [_make_result_with_throughput("a")]
        deltas = calculate_deltas(results)
        report = generate_report(results, deltas)
        assert (
            "Req/s" in report
            or "requests_per_second" in report.lower()
            or "1.0" in report
        )
