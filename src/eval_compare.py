"""Comparison report generation — load eval results and produce Markdown diffs."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.common import format_error

RESULTS_DIR = Path("results")
COMPARISONS_DIR = RESULTS_DIR / "comparisons"


def load_latest_result(model_key: str, base_dir: Path = RESULTS_DIR) -> dict:
    """Find and load the most recent eval result JSON for a model key."""
    model_dir = base_dir / model_key
    if not model_dir.is_dir():
        print(
            format_error(
                f"No results directory for model: {model_key}",
                hint=f"Run 'just eval-latency {model_key}' first",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    result_files = sorted(model_dir.glob("*.json"), reverse=True)
    if not result_files:
        print(
            format_error(
                f"No result files found in {model_dir}",
                hint=f"Run 'just eval-latency {model_key}' first",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    latest = result_files[0]
    with open(latest) as f:
        return json.load(f)


def calculate_deltas(results: list[dict]) -> list[dict]:
    """Compute percentage differences between results.

    Uses the first result as the baseline. Returns a list of delta dicts
    (one per result) with percentage change from baseline for each metric.
    """
    baseline = results[0]["aggregate"]
    deltas = []

    for result in results:
        agg = result["aggregate"]
        delta = {}
        for key in [
            "mean_response_time_ms",
            "p50_response_time_ms",
            "p95_response_time_ms",
            "p99_response_time_ms",
            "overall_tokens_per_second",
        ]:
            base_val = baseline.get(key, 0)
            curr_val = agg.get(key, 0)
            if base_val != 0:
                delta[key] = ((curr_val - base_val) / base_val) * 100.0
            else:
                delta[key] = 0.0
        # VRAM delta
        base_vram = results[0].get("vram", {}).get("used_mb", 0)
        curr_vram = result.get("vram", {}).get("used_mb", 0)
        if base_vram != 0:
            delta["vram_used_mb"] = ((curr_vram - base_vram) / base_vram) * 100.0
        else:
            delta["vram_used_mb"] = 0.0

        deltas.append(delta)

    return deltas


def _format_delta(value: float, lower_is_better: bool = True) -> str:
    """Format a delta percentage with direction indicator."""
    if abs(value) < 0.1:
        return "—"
    sign = "+" if value > 0 else ""
    # For latency metrics, negative is better; for throughput, positive is better
    if lower_is_better:
        indicator = "✓" if value < 0 else "✗"
    else:
        indicator = "✓" if value > 0 else "✗"
    return f"{sign}{value:.1f}% {indicator}"


def generate_report(results: list[dict], deltas: list[dict]) -> str:
    """Generate a Markdown comparison report."""
    lines = []
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_keys = [r["model_key"] for r in results]

    # Header
    lines.append("# Quantization Comparison Report")
    lines.append("")
    lines.append(f"**Generated**: {timestamp}")
    lines.append(f"**Models**: {', '.join(model_keys)}")
    lines.append(f"**Baseline**: {model_keys[0]}")

    # Suite info
    suite = results[0].get("suite", {})
    if suite:
        lines.append(
            f"**Suite**: {suite.get('name', 'unknown')} v{suite.get('version', '?')}"
        )
    lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    header = "| Metric | " + " | ".join(model_keys) + " |"
    separator = "|--------|" + "|".join(["--------"] * len(model_keys)) + "|"
    lines.append(header)
    lines.append(separator)

    metrics = [
        ("Mean latency (ms)", "mean_response_time_ms", True),
        ("P50 latency (ms)", "p50_response_time_ms", True),
        ("P95 latency (ms)", "p95_response_time_ms", True),
        ("P99 latency (ms)", "p99_response_time_ms", True),
        ("Throughput (tok/s)", "overall_tokens_per_second", False),
    ]

    for label, key, lower_better in metrics:
        cells = []
        for i, result in enumerate(results):
            val = result["aggregate"].get(key, 0)
            delta_str = ""
            if i > 0:
                delta_str = f" ({_format_delta(deltas[i][key], lower_better)})"
            cells.append(f"{val:.1f}{delta_str}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.append("")

    # VRAM comparison
    lines.append("## VRAM Usage")
    lines.append("")
    lines.append("| Model | Used (MB) | Total (MB) | Delta from baseline |")
    lines.append("|-------|-----------|------------|---------------------|")
    for i, result in enumerate(results):
        vram = result.get("vram", {})
        used = vram.get("used_mb", 0)
        total = vram.get("total_mb", 0)
        delta_str = (
            "baseline" if i == 0 else _format_delta(deltas[i]["vram_used_mb"], True)
        )
        lines.append(f"| {model_keys[i]} | {used} | {total} | {delta_str} |")

    lines.append("")

    # Per-metric winner
    lines.append("## Recommendations")
    lines.append("")
    for label, key, lower_better in metrics:
        values = [r["aggregate"].get(key, 0) for r in results]
        if lower_better:
            winner_idx = values.index(min(values))
        else:
            winner_idx = values.index(max(values))
        lines.append(f"- **{label}**: {model_keys[winner_idx]}")

    # VRAM winner
    vram_values = [r.get("vram", {}).get("used_mb", 0) for r in results]
    non_zero = [v for v in vram_values if v > 0]
    if non_zero:
        winner_idx = vram_values.index(min(non_zero))
        lines.append(f"- **VRAM efficiency**: {model_keys[winner_idx]}")

    lines.append("")

    # VRAM Profile section (T025) — only if any model has vram_profile
    has_vram_profile = any(r.get("vram_profile") for r in results)
    if has_vram_profile:
        lines.append("## VRAM Profile")
        lines.append("")
        lines.append(
            "| Model | Baseline | Loaded | Peak | Delta (Load) | Delta (Inference) |"
        )
        lines.append(
            "|-------|----------|--------|------|---------------|-------------------|"
        )
        for result in results:
            vp = result.get("vram_profile", {})
            if vp:
                baseline = vp.get("vram_baseline_mb", 0)
                loaded = vp.get("vram_loaded_mb", 0)
                peak = vp.get("vram_peak_mb", 0)
                delta_load = loaded - baseline
                delta_inf = peak - loaded
                lines.append(
                    f"| {result['model_key']} | {baseline} MB | {loaded} MB "
                    f"| {peak} MB | +{delta_load} MB | +{delta_inf} MB |"
                )
            else:
                lines.append(f"| {result['model_key']} | — | — | — | — | — |")
        lines.append("")

    # Throughput Comparison section (T027) — only if any model has throughput data
    has_throughput = any(r.get("concurrency_levels") for r in results)
    if has_throughput:
        lines.append("## Throughput Comparison")
        lines.append("")
        lines.append(
            "| Model | Concurrency | Req/s | Latency p50 | Latency p95 | Errors |"
        )
        lines.append(
            "|-------|------------|-------|-------------|-------------|--------|"
        )
        for result in results:
            levels = result.get("concurrency_levels", [])
            for level in levels:
                lines.append(
                    f"| {result['model_key']} | {level['concurrency']} "
                    f"| {level['requests_per_second']} "
                    f"| {level['latency_p50_ms']:.0f}ms "
                    f"| {level['latency_p95_ms']:.0f}ms "
                    f"| {level['error_count']} |"
                )
        lines.append("")

    return "\n".join(lines)


def run_compare(model_keys: list[str]) -> None:
    """Load latest results for each model and generate comparison report."""
    if len(model_keys) < 2:
        print(
            format_error("Need at least 2 model keys to compare"),
            file=sys.stderr,
        )
        sys.exit(1)

    results = []
    for key in model_keys:
        results.append(load_latest_result(key))

    # Validate same suite used
    suites = [r.get("suite", {}).get("name") for r in results]
    unique_suites = set(s for s in suites if s is not None)
    if len(unique_suites) > 1:
        print(
            format_error(
                f"Results use different suites: {unique_suites}",
                hint="Compare models evaluated with the same prompt suite",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    deltas = calculate_deltas(results)
    report = generate_report(results, deltas)

    # Write report
    COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = COMPARISONS_DIR / f"{timestamp}.md"
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\nReport written to {report_path}")


def main() -> None:
    """CLI entry point for compare command."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate comparison report between model eval results"
    )
    parser.add_argument(
        "model_keys",
        nargs="+",
        help="Two or more model keys to compare (first is baseline)",
    )
    args = parser.parse_args()

    run_compare(args.model_keys)


if __name__ == "__main__":
    main()
