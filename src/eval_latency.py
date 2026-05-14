"""Latency evaluation with prompt suites and aggregate statistics."""

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.common import format_error, get_vram_usage
from src.triton_client import TRITON_URL, get_co_resident_models

DEFAULT_PROMPT_SUITE = Path("prompts/latency.001.json")
PROMPTS_DIR = Path("prompts")


def load_prompt_suite(path: Path) -> dict:
    """Load a versioned prompt suite file.

    Returns a dict with 'metadata' and 'prompts' keys.
    Maintains backward compatibility with old format (just prompts list).
    """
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

    metadata = {
        "name": data.get("name", path.stem),
        "version": data.get("version", "unknown"),
        "capability": data.get("capability", "chat"),
        "warmup_count": data.get("warmup_count", 2),
    }

    return {"metadata": metadata, "prompts": data["prompts"]}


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


def resolve_suite(suite_name: str | None) -> Path:
    """Resolve a suite name to its file path.

    If suite_name is given, looks for prompts/<suite_name>.json.
    If suite_name is None, returns DEFAULT_PROMPT_SUITE.
    """
    if suite_name is None:
        return DEFAULT_PROMPT_SUITE

    # Try exact path first
    path = Path(suite_name)
    if path.is_file():
        return path

    # Try prompts/<name>.json
    path = PROMPTS_DIR / f"{suite_name}.json"
    if path.is_file():
        return path

    # List available suites for guidance
    available = sorted(p.stem for p in PROMPTS_DIR.glob("*.json"))
    print(
        format_error(
            f"Suite not found: {suite_name}",
            hint=f"Available suites: {', '.join(available)}",
        ),
        file=sys.stderr,
    )
    sys.exit(1)


def run_eval(
    model_key: str,
    prompt_suite: Path = DEFAULT_PROMPT_SUITE,
) -> None:
    """Run latency evaluation against a loaded model."""
    suite_data = load_prompt_suite(prompt_suite)
    metadata = suite_data["metadata"]
    prompts = suite_data["prompts"]
    warmup_count = metadata["warmup_count"]

    model_name = f"ensemble_{model_key}"
    url = f"{TRITON_URL}/v2/models/{model_name}/generate"

    print(f"Running latency eval for {model_key}")
    print(
        f"  Suite: {metadata['name']} v{metadata['version']} ({metadata['capability']})"
    )
    scored = len(prompts) - warmup_count
    print(f"  Prompts: {len(prompts)} ({warmup_count} warmup, {scored} scored)")

    # VRAM baseline (before warmup)
    vram_baseline_used, vram_total = get_vram_usage()
    print(f"  VRAM baseline: {vram_baseline_used} MB / {vram_total} MB")

    prompt_results = []
    vram_loaded_used = 0
    for i, prompt_text in enumerate(prompts):
        is_warmup = i < warmup_count
        label = "warmup" if is_warmup else f"{i + 1}/{len(prompts)}"
        print(f"  [{label}] {prompt_text[:60]}...")

        # Measure VRAM after warmup, before scored prompts
        if i == warmup_count:
            vram_loaded_used, _ = get_vram_usage()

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
                format_error(f"Prompt {i + 1} failed: {e}"),
                file=sys.stderr,
            )
            continue

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response_text = data.get("text_output", "")
        token_count = len(response_text.split())
        tps = (token_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        prompt_results.append(
            {
                "prompt_index": i,
                "prompt": prompt_text,
                "response": response_text,
                "response_time_ms": round(elapsed_ms, 2),
                "token_count": token_count,
                "tokens_per_second": round(tps, 2),
                "is_warmup": is_warmup,
            }
        )

        print(f"    {elapsed_ms:.0f}ms, {token_count} tokens, {tps:.1f} tok/s")

    # If no warmup, loaded = baseline
    if warmup_count == 0:
        vram_loaded_used = vram_baseline_used

    # VRAM peak (after eval loop)
    vram_peak_used, _ = get_vram_usage()

    if not prompt_results:
        print(format_error("No prompts completed successfully"), file=sys.stderr)
        sys.exit(1)

    # Calculate aggregate stats excluding warmup
    scored_results = [r for r in prompt_results if not r["is_warmup"]]
    if not scored_results:
        print(
            format_error("No scored prompts completed (all were warmup)"),
            file=sys.stderr,
        )
        sys.exit(1)

    aggregate = calculate_aggregate_stats(scored_results)
    aggregate["warmup_discarded"] = warmup_count
    aggregate["scored_prompts"] = len(scored_results)
    aggregate["total_prompts"] = len(prompt_results)

    # Query co-resident models
    co_resident = get_co_resident_models(model_key)

    eval_result = {
        "model_key": model_key,
        "eval_type": "latency",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite": {
            "name": metadata["name"],
            "version": metadata["version"],
            "capability": metadata["capability"],
            "prompt_count": len(prompts),
        },
        "vram": {
            "used_mb": vram_peak_used,
            "total_mb": vram_total,
        },
        "vram_profile": {
            "vram_baseline_mb": vram_baseline_used,
            "vram_loaded_mb": vram_loaded_used,
            "vram_peak_mb": vram_peak_used,
            "vram_total_mb": vram_total,
        },
        "prompt_results": prompt_results,
        "aggregate": aggregate,
    }

    if co_resident is not None:
        eval_result["co_resident_models"] = co_resident

    # Write results
    result_path = generate_result_path(model_key)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(eval_result, f, indent=2)

    print(f"\nResults written to {result_path}")
    print(f"\n{'Aggregate Statistics':}")
    print(f"  Scored:     {aggregate['scored_prompts']} prompts")
    print(f"  Mean:       {aggregate['mean_response_time_ms']:.1f}ms")
    print(f"  P50:        {aggregate['p50_response_time_ms']:.1f}ms")
    print(f"  P95:        {aggregate['p95_response_time_ms']:.1f}ms")
    print(f"  P99:        {aggregate['p99_response_time_ms']:.1f}ms")
    print(f"  Throughput: {aggregate['overall_tokens_per_second']:.1f} tok/s")
    print(f"  VRAM baseline: {vram_baseline_used} MB")
    print(f"  VRAM loaded:   {vram_loaded_used} MB")
    print(f"  VRAM peak:     {vram_peak_used} MB")


def main() -> None:
    """CLI entry point for eval-latency command."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Latency evaluation with prompt suites"
    )
    parser.add_argument("model_key", help="Model key to evaluate")
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        help="Prompt suite name or path (resolves to prompts/<name>.json)",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="[deprecated] Path to prompt suite JSON file",
    )
    args = parser.parse_args()

    # Resolve suite: --suite takes priority, then --prompts, then default
    if args.suite:
        suite_path = resolve_suite(args.suite)
    elif args.prompts:
        suite_path = args.prompts
    else:
        suite_path = DEFAULT_PROMPT_SUITE

    run_eval(args.model_key, prompt_suite=suite_path)


if __name__ == "__main__":
    main()
