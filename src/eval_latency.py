"""Basic latency measurement — per-prompt timing with aggregate statistics."""

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.common import format_error
from src.triton_client import TRITON_URL

DEFAULT_PROMPT_SUITE = Path("prompts/latency.001.json")


def load_prompt_suite(path: Path) -> list[str]:
    """Load prompts from a versioned JSON prompt suite file."""
    if not path.is_file():
        print(
            format_error(
                f"Prompt suite not found: {path}",
                hint="Create a prompt suite JSON file with a 'prompts' array",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    if "prompts" not in data:
        print(
            format_error(
                f"Prompt suite {path} missing 'prompts' key",
                hint='File must contain: {"prompts": ["prompt1", ...]}',
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    return data["prompts"]


def calculate_aggregate_stats(prompt_results: list[dict]) -> dict:
    """Calculate aggregate statistics from per-prompt results."""
    times = [r["response_time_ms"] for r in prompt_results]
    total_tokens = sum(r["token_count"] for r in prompt_results)
    total_time_s = sum(times) / 1000.0

    return {
        "num_prompts": len(prompt_results),
        "mean_response_time_ms": statistics.mean(times),
        "p50_response_time_ms": statistics.median(times),
        "p95_response_time_ms": _percentile(times, 95),
        "p99_response_time_ms": _percentile(times, 99),
        "overall_tokens_per_second": (
            total_tokens / total_time_s if total_time_s > 0 else 0.0
        ),
    }


def _percentile(data: list[float], p: float) -> float:
    """Calculate the p-th percentile of a sorted dataset."""
    sorted_data = sorted(data)
    n = len(sorted_data)
    if n == 1:
        return sorted_data[0]
    k = (p / 100.0) * (n - 1)
    f = int(k)
    c = k - f
    if f + 1 < n:
        return sorted_data[f] + c * (sorted_data[f + 1] - sorted_data[f])
    return sorted_data[f]


def generate_result_path(model_key: str, base_dir: Path = Path("results")) -> Path:
    """Generate a timestamped result file path."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return base_dir / model_key / f"{timestamp}.json"


def run_eval(
    model_key: str,
    prompt_suite: Path = DEFAULT_PROMPT_SUITE,
) -> None:
    """Run latency evaluation against a loaded model."""
    prompts = load_prompt_suite(prompt_suite)
    model_name = f"ensemble_{model_key}"
    url = f"{TRITON_URL}/v2/models/{model_name}/generate"

    print(f"Running latency eval for {model_key} ({len(prompts)} prompts)...")

    prompt_results = []
    for i, prompt_text in enumerate(prompts, 1):
        print(f"  Prompt {i}/{len(prompts)}: {prompt_text[:60]}...")

        payload = {
            "text_input": prompt_text,
            "max_tokens": 1024,
            "temperature": 0.7,
            "stream": False,
        }

        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(
                format_error(f"Prompt {i} failed: {e}"),
                file=sys.stderr,
            )
            continue

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response_text = data.get("text_output", "")
        # Approximate token count from whitespace-split (Triton generate
        # doesn't return usage stats)
        token_count = len(response_text.split())
        tps = (token_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        prompt_results.append(
            {
                "prompt": prompt_text,
                "response": response_text,
                "response_time_ms": round(elapsed_ms, 2),
                "token_count": token_count,
                "tokens_per_second": round(tps, 2),
            }
        )

        print(f"    {elapsed_ms:.0f}ms, {token_count} tokens, {tps:.1f} tok/s")

    if not prompt_results:
        print(format_error("No prompts completed successfully"), file=sys.stderr)
        sys.exit(1)

    aggregate = calculate_aggregate_stats(prompt_results)

    # Load build metadata for traceability
    engine_metadata = {}
    try:
        from src.common import resolve_trtllm_home

        trtllm_home = resolve_trtllm_home()
        meta_path = trtllm_home / "engines" / model_key / "build_metadata.json"
        if meta_path.is_file():
            with open(meta_path) as f:
                engine_metadata = json.load(f)
    except (SystemExit, Exception):
        pass

    eval_result = {
        "model_key": model_key,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine_metadata": engine_metadata,
        "prompts": prompt_results,
        "aggregate": aggregate,
    }

    # Write results
    result_path = generate_result_path(model_key)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(eval_result, f, indent=2)

    print(f"\nResults written to {result_path}")
    print(f"\n{'Aggregate Statistics':}")
    print(f"  Prompts:    {aggregate['num_prompts']}")
    print(f"  Mean:       {aggregate['mean_response_time_ms']:.1f}ms")
    print(f"  P50:        {aggregate['p50_response_time_ms']:.1f}ms")
    print(f"  P95:        {aggregate['p95_response_time_ms']:.1f}ms")
    print(f"  P99:        {aggregate['p99_response_time_ms']:.1f}ms")
    print(f"  Throughput: {aggregate['overall_tokens_per_second']:.1f} tok/s")


def main() -> None:
    """CLI entry point for eval-latency command."""
    import argparse

    parser = argparse.ArgumentParser(description="Basic latency measurement")
    parser.add_argument("model_key", help="Model key to evaluate")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPT_SUITE,
        help="Path to prompt suite JSON file",
    )
    args = parser.parse_args()

    run_eval(args.model_key, prompt_suite=args.prompts)


if __name__ == "__main__":
    main()
