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
