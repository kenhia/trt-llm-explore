"""Throughput evaluation — concurrent request testing at fixed concurrency levels."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.common import compute_percentiles, get_vram_usage
from src.eval_latency import load_prompt_suite, resolve_suite
from src.triton_client import TRITON_URL, get_co_resident_models

CONCURRENCY_LEVELS = [1, 2, 4]
DEFAULT_RESULTS_DIR = Path("results")


def send_request(prompt: str, url: str) -> dict:
    """Send a single chat completion request.

    Returns dict with latency_s, status, completion_tokens, error.
    """
    payload = {
        "text_input": prompt,
        "max_tokens": 1024,
        "temperature": 0.7,
        "stream": False,
    }

    start = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=120)
        elapsed = time.perf_counter() - start
        if resp.status_code == 200:
            data = resp.json()
            text = data.get("text_output", "")
            tokens = len(text.split())
            return {
                "latency_s": elapsed,
                "status": 200,
                "completion_tokens": tokens,
                "error": None,
            }
        return {
            "latency_s": elapsed,
            "status": resp.status_code,
            "completion_tokens": 0,
            "error": f"HTTP {resp.status_code}",
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "latency_s": elapsed,
            "status": 0,
            "completion_tokens": 0,
            "error": str(e),
        }


def run_concurrency_level(
    prompts: list[str], *, concurrency: int, url: str
) -> tuple[list[dict], float]:
    """Send prompts at a given concurrency level using ThreadPoolExecutor.

    Returns (list of per-request results, wall_time_s).
    """
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(send_request, p, url) for p in prompts]
        results = [f.result() for f in futures]
    wall_time = time.perf_counter() - start
    return results, wall_time


def aggregate_throughput_results(results: list[dict], wall_time_s: float) -> dict:
    """Compute aggregate metrics from per-request results.

    Returns dict with requests_per_second, tokens_per_second,
    latency percentiles, and error_count.
    """
    total_requests = len(results)
    total_tokens = sum(r["completion_tokens"] for r in results)
    error_count = sum(1 for r in results if r["error"] is not None)
    latencies_ms = [r["latency_s"] * 1000.0 for r in results]

    if wall_time_s > 0:
        req_per_s = total_requests / wall_time_s
        tok_per_s = total_tokens / wall_time_s
    else:
        req_per_s = 0.0
        tok_per_s = 0.0

    percentiles = compute_percentiles(latencies_ms)

    return {
        "requests_per_second": round(req_per_s, 2),
        "tokens_per_second": round(tok_per_s, 2),
        "latency_mean_ms": round(percentiles["mean"], 2),
        "latency_p50_ms": round(percentiles["p50"], 2),
        "latency_p95_ms": round(percentiles["p95"], 2),
        "latency_p99_ms": round(percentiles["p99"], 2),
        "error_count": error_count,
    }


def run_throughput_eval(
    model_key: str,
    prompt_suite: Path | None = None,
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> None:
    """Run throughput evaluation at concurrency levels 1, 2, 4."""
    suite_path = prompt_suite or resolve_suite(None)
    suite_data = load_prompt_suite(suite_path)
    metadata = suite_data["metadata"]
    prompts = suite_data["prompts"]

    model_name = f"ensemble_{model_key}"
    url = f"{TRITON_URL}/v2/models/{model_name}/generate"

    print(f"Running throughput eval for {model_key}")
    print(f"  Suite: {metadata['name']} v{metadata['version']}")
    print(f"  Prompts: {len(prompts)}")

    # VRAM baseline
    baseline_used, vram_total = get_vram_usage()

    # Measure loaded VRAM (same as baseline for throughput — model already loaded)
    loaded_used, _ = get_vram_usage()

    concurrency_results = []
    for level in CONCURRENCY_LEVELS:
        print(f"\n  Concurrency {level}:")
        results, wall_time = run_concurrency_level(prompts, concurrency=level, url=url)
        agg = aggregate_throughput_results(results, wall_time)
        agg["concurrency"] = level
        agg["total_requests"] = len(results)
        agg["wall_time_s"] = round(wall_time, 2)
        concurrency_results.append(agg)

        print(f"    Wall time: {wall_time:.1f}s")
        print(f"    Req/s: {agg['requests_per_second']}")
        print(f"    Tok/s: {agg['tokens_per_second']}")
        print(f"    Latency p50: {agg['latency_p50_ms']:.0f}ms")
        print(f"    Errors: {agg['error_count']}")

    # VRAM peak (after all inference)
    peak_used, _ = get_vram_usage()

    # Query co-resident models
    co_resident = get_co_resident_models(model_key)

    eval_result = {
        "model_key": model_key,
        "eval_type": "throughput",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite": metadata["name"],
        "concurrency_levels": concurrency_results,
        "vram_profile": {
            "vram_baseline_mb": baseline_used,
            "vram_loaded_mb": loaded_used,
            "vram_peak_mb": peak_used,
            "vram_total_mb": vram_total,
        },
    }

    if co_resident is not None:
        eval_result["co_resident_models"] = co_resident

    # Write results
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_path = results_dir / model_key / f"{timestamp}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(eval_result, f, indent=2)

    print(f"\nResults written to {result_path}")


def main() -> None:
    """CLI entry point for eval-throughput command."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Throughput evaluation with concurrent requests"
    )
    parser.add_argument("model_key", help="Model key to evaluate")
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        help="Prompt suite name or path (resolves to prompts/<name>.json)",
    )
    args = parser.parse_args()

    suite_path = resolve_suite(args.suite) if args.suite else None
    run_throughput_eval(args.model_key, prompt_suite=suite_path)


if __name__ == "__main__":
    main()
