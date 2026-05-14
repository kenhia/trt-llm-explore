"""Vision model evaluation — image+prompt pairs via Triton."""

import base64
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from src.common import format_error, get_vram_usage
from src.registry import load_registry
from src.triton_client import TRITON_URL, get_co_resident_models

DEFAULT_VISION_SUITE = Path("prompts/vision.001.json")
DEFAULT_RESULTS_DIR = Path("results")


def load_vision_suite(path: Path) -> dict:
    """Load a vision prompt suite file.

    Returns a dict with 'metadata' and 'prompts' keys.
    Each prompt has 'image' (file path) and 'text' (prompt text).
    """
    if not path.is_file():
        print(
            format_error(
                f"Vision suite not found: {path}",
                hint="Create a vision suite JSON with image+text prompt pairs",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    if "prompts" not in data:
        print(
            format_error(
                f"Vision suite {path} missing 'prompts' key",
                hint='File must contain: {"prompts": '
                '[{"image": "...", "text": "..."}]}',
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    metadata = {
        "name": data.get("name", path.stem),
        "version": data.get("version", "unknown"),
        "capability": data.get("capability", "vision"),
        "warmup_count": data.get("warmup_count", 1),
    }

    return {"metadata": metadata, "prompts": data["prompts"]}


def preprocess_image(image_path: str) -> np.ndarray:
    """Preprocess an image with CLIP parameters for LLaVA.

    Returns a float16 array of shape [1, 1, 3, 336, 336].
    """
    clip_size = 336
    clip_mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    clip_std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    img = Image.open(image_path).convert("RGB")
    img = img.resize((clip_size, clip_size), Image.BICUBIC)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - clip_mean) / clip_std
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return arr[np.newaxis, np.newaxis, :, :, :].astype(np.float16)


def send_vision_request(image_path: str, prompt: str, url: str) -> dict:
    """Send a single image+prompt request via Triton v2 infer protocol.

    Uses CLIP-preprocessed image tensors sent as binary data.
    Returns dict with latency_s, status, completion_tokens, response, error.
    """
    img = Path(image_path)
    if not img.is_file():
        return {
            "latency_s": 0,
            "status": 0,
            "completion_tokens": 0,
            "response": "",
            "error": f"Image not found: {image_path}",
        }

    pixel_values = preprocess_image(image_path)

    infer_payload: dict = {
        "inputs": [
            {
                "name": "text_input",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": [prompt],
            },
            {
                "name": "image_input",
                "shape": list(pixel_values.shape),
                "datatype": "FP16",
                "parameters": {"binary_data_size": int(pixel_values.nbytes)},
            },
            {
                "name": "max_tokens",
                "shape": [1, 1],
                "datatype": "INT32",
                "data": [512],
            },
        ],
        "outputs": [{"name": "text_output"}],
    }

    header_bytes = json.dumps(infer_payload).encode()
    body = header_bytes + pixel_values.tobytes()
    headers = {
        "Content-Type": "application/octet-stream",
        "Inference-Header-Content-Length": str(len(header_bytes)),
    }

    start = time.perf_counter()
    try:
        resp = requests.post(url, data=body, headers=headers, timeout=120)
        elapsed = time.perf_counter() - start
        if resp.status_code == 200:
            data = resp.json()
            text = ""
            for out in data.get("outputs", []):
                if out["name"] == "text_output":
                    text = out.get("data", [""])[0]
                    break
            tokens = len(text.split()) if text else 0
            return {
                "latency_s": elapsed,
                "status": 200,
                "completion_tokens": tokens,
                "response": text,
                "error": None,
            }
        return {
            "latency_s": elapsed,
            "status": resp.status_code,
            "completion_tokens": 0,
            "response": "",
            "error": f"HTTP {resp.status_code}",
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "latency_s": elapsed,
            "status": 0,
            "completion_tokens": 0,
            "response": "",
            "error": str(e),
        }


# Vision types where Triton preprocessing handles image decoding internally.
# These use the /generate endpoint with image_url_input (base64 data URI).
_NATIVE_IMAGE_TYPES = {"qwen2_vl", "llava_onevision", "mllama"}


def send_generate_vision_request(image_path: str, prompt: str, url: str) -> dict:
    """Send image+prompt via the /generate endpoint with a base64 data URI.

    Used for vision types that handle image preprocessing inside Triton
    (qwen2_vl, llava_onevision, mllama).
    """
    img = Path(image_path)
    if not img.is_file():
        return {
            "latency_s": 0,
            "status": 0,
            "completion_tokens": 0,
            "response": "",
            "error": f"Image not found: {image_path}",
        }

    # Triton's load_images_from_urls only handles data:image/jpeg;base64,
    # so we always convert to JPEG before encoding.
    pil_img = Image.open(str(img)).convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    image_data = base64.b64encode(buf.getvalue()).decode("utf-8")

    payload = {
        "text_input": prompt,
        "image_url_input": f"data:image/jpeg;base64,{image_data}",
        "max_tokens": 512,
    }

    start = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=120)
        elapsed = time.perf_counter() - start
        if resp.status_code == 200:
            data = resp.json()
            text = data.get("text_output", "")
            tokens = len(text.split()) if text else 0
            return {
                "latency_s": elapsed,
                "status": 200,
                "completion_tokens": tokens,
                "response": text,
                "error": None,
            }
        return {
            "latency_s": elapsed,
            "status": resp.status_code,
            "completion_tokens": 0,
            "response": "",
            "error": f"HTTP {resp.status_code}",
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "latency_s": elapsed,
            "status": 0,
            "completion_tokens": 0,
            "response": "",
            "error": str(e),
        }


def run_vision_eval(
    model_key: str,
    prompt_suite: Path | None = None,
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> None:
    """Run vision evaluation — send image+prompt pairs and record results."""
    suite_path = prompt_suite or DEFAULT_VISION_SUITE
    suite_data = load_vision_suite(suite_path)
    metadata = suite_data["metadata"]
    prompts = suite_data["prompts"]
    warmup_count = metadata["warmup_count"]

    models = load_registry()
    config = models.get(model_key, {})
    vision_type = config.get("vision_type", "llava")

    model_name = f"ensemble_{model_key}"

    # Vision types with native image preprocessing use the /generate endpoint;
    # others (e.g. original llava) need pre-processed tensors via /infer.
    if vision_type in _NATIVE_IMAGE_TYPES:
        url = f"{TRITON_URL}/v2/models/{model_name}/generate"
        request_fn = send_generate_vision_request
    else:
        url = f"{TRITON_URL}/v2/models/{model_name}/infer"
        request_fn = send_vision_request

    print(f"Running vision eval for {model_key}")
    print(f"  Suite: {metadata['name']} v{metadata['version']}")
    print(f"  Prompts: {len(prompts)} ({warmup_count} warmup)")

    # VRAM profile
    baseline_used, vram_total = get_vram_usage()
    loaded_used, _ = get_vram_usage()

    prompt_results = []
    for i, prompt_entry in enumerate(prompts):
        is_warmup = i < warmup_count
        label = "warmup" if is_warmup else f"{i + 1}/{len(prompts)}"
        image_path = prompt_entry["image"]
        prompt_text = prompt_entry["text"]
        print(f"  [{label}] {prompt_text[:60]}...")

        result = request_fn(image_path, prompt_text, url)

        prompt_results.append(
            {
                "prompt_index": i,
                "image": image_path,
                "prompt": prompt_text,
                "response": result["response"],
                "latency_ms": round(result["latency_s"] * 1000.0, 2),
                "completion_tokens": result["completion_tokens"],
                "status": result["status"],
                "error": result["error"],
                "is_warmup": is_warmup,
            }
        )

        latency_ms = result["latency_s"] * 1000
        tokens = result["completion_tokens"]
        print(f"    {latency_ms:.0f}ms, {tokens} tokens")

    # VRAM peak
    peak_used, _ = get_vram_usage()

    # Query co-resident models
    co_resident = get_co_resident_models(model_key)

    eval_result = {
        "model_key": model_key,
        "eval_type": "vision",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite": metadata["name"],
        "prompt_results": prompt_results,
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
    """CLI entry point for eval-vision command."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Vision model evaluation with image+prompt pairs"
    )
    parser.add_argument("model_key", help="Model key to evaluate")
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        help="Vision suite name or path (default: vision.001)",
    )
    args = parser.parse_args()

    suite_path = None
    if args.suite:
        path = Path(args.suite)
        if path.is_file():
            suite_path = path
        else:
            suite_path = Path("prompts") / f"{args.suite}.json"

    run_vision_eval(args.model_key, prompt_suite=suite_path)


if __name__ == "__main__":
    main()
