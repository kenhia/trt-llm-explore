# Research: Model Breadth

**Date**: 2026-05-08  
**Container**: `nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3` (TRT-LLM 0.19.0)  
**Sources**: TRT-LLM v0.19.0 GitHub examples, POC reference, existing harness code

---

## 1. Mistral Converter in TRT-LLM 0.19.0

### Decision

Use the Llama converter: `/app/examples/llama/convert_checkpoint.py`.
In `CONVERTER_PATHS`, Mistral maps to `"llama"` architecture.

### Rationale

The TRT-LLM v0.19.0 examples directory has **no** `examples/mistral/` directory.
The `examples/llama/README.md` explicitly documents Mistral as a sub-section:

> **Mistral v0.1**: "Mistral v0.1 is compatible with LLaMA interface and can be
> built and run using the same instructions."

The README includes full build examples for both Mistral v0.1 and Mistral Nemo,
all using `examples/llama/convert_checkpoint.py`. The llama converter handles
Mistral-specific features (sliding window attention via `--max_attention_window_size`,
different `rope_theta` values) automatically from the HuggingFace config.

### Build Pattern

```bash
# Convert checkpoint (same converter as Llama)
python /app/examples/llama/convert_checkpoint.py \
  --model_dir /workspace/trtllm/models/mistral-7b-instruct-v0.3 \
  --output_dir /workspace/trtllm/engines/mistral-7b-fp16/ckpt \
  --dtype float16

# Build engine (add sliding window support)
trtllm-build \
  --checkpoint_dir /workspace/trtllm/engines/mistral-7b-fp16/ckpt \
  --output_dir /workspace/trtllm/engines/mistral-7b-fp16 \
  --gemm_plugin float16 \
  --max_batch_size 4 \
  --max_input_len 2048 \
  --max_seq_len 4096
```

### HuggingFace Model ID

`mistralai/Mistral-7B-Instruct-v0.3`

### Alternatives Considered

- Separate Mistral converter: Does not exist in v0.19.0.
- `trtllm-serve` auto-converter: Not investigated; outside project scope.

### Caveats

- Sliding window attention config (`--max_attention_window_size`) is read from
  the HF config's `sliding_window` field. For inference, the `--max_attention_window_size`
  runtime flag must match if you want to limit the KV cache window.
- Mistral Nemo (12B) requires `transformers >= 4.43.0` and uses `bfloat16`.
  Sticking with Mistral-7B-Instruct-v0.3 avoids this complication.
- FP8 quantization for Mistral uses the same `quantize.py` path as Llama
  (documented in the LoRA + FP8 Mistral section of the README).

### Implementation Impact

In `common.py`, **do not** add a separate `"mistral"` key to `CONVERTER_PATHS`.
Instead, the `models.toml` entry for Mistral should use `architecture = "llama"`:

```toml
[mistral-7b-fp16]
hf_model_id = "mistralai/Mistral-7B-Instruct-v0.3"
architecture = "llama"
dtype = "float16"
quantization = "none"
expected_vram_gb = 14
```

---

## 2. Phi Converter in TRT-LLM 0.19.0

### Decision

Use `/app/examples/phi/convert_checkpoint.py`.
Add `"phi"` to `CONVERTER_PATHS` in `common.py`.

### Rationale

TRT-LLM v0.19.0 has a dedicated `examples/phi/` directory containing:
- `convert_checkpoint.py` — supports Phi-2, Phi-3 (mini/small/medium), Phi-3.5 (mini/MoE), and Phi-4
- `requirements.txt`
- `README.md`

The Phi converter covers both `tensorrt_llm/models/phi/model.py` (Phi-2) and
`tensorrt_llm/models/phi3/model.py` (Phi-3/3.5/4). A single `convert_checkpoint.py`
handles all variants via HF config auto-detection.

### Support Matrix (from README)

| Model | FP16/BF16 | INT8 SQ | FP8 | INT4 AWQ | TP |
|-------|-----------|---------|-----|----------|-----|
| Phi-3.5-mini-instruct | Y | Y | Y | Y | — |
| Phi-3-mini-4k-instruct | Y | Y | Y | Y | — |
| Phi-3-small-8k-instruct | Y | Y | Y | Y | Y |
| Phi-4 | Y | Y | Y | Y | — |

### HuggingFace Model ID

`microsoft/Phi-3.5-mini-instruct` — recommended for this project.

Alternatives: `microsoft/Phi-3-mini-4k-instruct`, `microsoft/Phi-4`

### Build Pattern

```bash
# Convert checkpoint
python /app/examples/phi/convert_checkpoint.py \
  --model_dir /workspace/trtllm/models/phi-3.5-mini-instruct \
  --output_dir /workspace/trtllm/engines/phi-3_5-mini-fp16/ckpt \
  --dtype float16

# Build engine
trtllm-build \
  --checkpoint_dir /workspace/trtllm/engines/phi-3_5-mini-fp16/ckpt \
  --output_dir /workspace/trtllm/engines/phi-3_5-mini-fp16 \
  --gemm_plugin auto \
  --max_batch_size 4 \
  --max_input_len 2048 \
  --max_seq_len 4096
```

### Alternatives Considered

- Using Llama converter for Phi: Not possible — Phi has a different architecture
  (partial rotary embeddings, different attention pattern in Phi-3-small).
- Phi-4-MM (multimodal): Supported in v0.19.0 but irrelevant for text-only
  benchmarks.

### Caveats

- Phi-3.5-mini is 3.8B parameters — noticeably smaller than the 7B/8B models
  in other architectures. Comparisons should note the parameter count difference.
- Phi-3.5 uses 128K context natively but we constrain `--max_seq_len 4096`
  for VRAM budget consistency.
- FP8 quantization uses the shared `quantize.py` script, same as Llama/Qwen.

### Implementation Impact

```python
# Addition to CONVERTER_PATHS in common.py
"phi": "/app/examples/phi/convert_checkpoint.py",
```

```toml
# models.toml entry
[phi-3_5-mini-fp16]
hf_model_id = "microsoft/Phi-3.5-mini-instruct"
architecture = "phi"
dtype = "float16"
quantization = "none"
expected_vram_gb = 8
```

---

## 3. Vision Model Pipeline in TRT-LLM 0.19.0

### Decision

Include vision model support in this sprint (P4 priority). LLaVA 1.5 7B is the
target model — proven in POC, uses familiar llama converter for the LLM component.
The two-stage build and native Triton protocol are the primary implementation challenges.

### Current State of Multimodal Support

TRT-LLM 0.19.0 has comprehensive multimodal support via `examples/multimodal/`.
The build process is a **two-stage pipeline**:

1. **Build LLM engine** — Using the architecture-specific converter
   (e.g., `llama/convert_checkpoint.py` for LLaVA, `qwen/convert_checkpoint.py`
   for Qwen2-VL) followed by `trtllm-build`
2. **Build vision encoder engine** — Using `build_multimodal_engine.py` with
   `--model_type` flag

### Supported Models (v0.19.0)

| Model | LLM Converter | Vision Type | C++ Runtime |
|-------|--------------|-------------|-------------|
| LLaVA 1.5 (7B/13B) | llama | `llava` | Partial |
| LLaVA-NeXT (Mistral-7B) | llama | `llava_next` | No (footnote 2) |
| LLaVA-OneVision | qwen | `llava_onevision` | No (footnote 2) |
| Qwen2-VL (2B/7B) | qwen | `qwen2_vl` | No (footnote 4) |
| Phi-3-vision / Phi-3.5-vision | phi | `phi-3-vision` | No (footnote 2) |
| MLLaMA (Llama-3.2-11B-Vision) | mllama | `mllama` | Yes |
| InternVL2 | varies | `internvl` | Yes |
| BLIP-2 | opt/enc_dec | `blip2` | Partial |

### Build Pattern (LLaVA example)

```bash
# Step 1: Convert LLM checkpoint
python /app/examples/llama/convert_checkpoint.py \
  --model_dir /workspace/trtllm/models/llava-1.5-7b-hf \
  --output_dir /tmp/trt_models/llava/fp16/1-gpu \
  --dtype float16

# Step 2: Build LLM engine
trtllm-build \
  --checkpoint_dir /tmp/trt_models/llava/fp16/1-gpu \
  --output_dir /tmp/trt_engines/llava/fp16/1-gpu/llm \
  --gemm_plugin float16 \
  --max_batch_size 1 \
  --max_input_len 2048 \
  --max_seq_len 2560 \
  --max_multimodal_len 576

# Step 3: Build vision encoder
python /app/examples/multimodal/build_multimodal_engine.py \
  --model_type llava \
  --model_path /workspace/trtllm/models/llava-1.5-7b-hf \
  --output_dir /tmp/trt_engines/llava/fp16/1-gpu/vision

# Step 4: Run inference
python /app/examples/multimodal/run.py \
  --hf_model_dir /workspace/trtllm/models/llava-1.5-7b-hf \
  --engine_dir /tmp/trt_engines/llava/fp16/1-gpu
```

### Key Constraints from POC Reference

- **No OpenAI-compatible endpoint**: The stock Triton OpenAI frontend does NOT
  pass `image_url` to the backend. Vision requires the native binary protocol
  (port 8000) or the `multimodal/run.py` script.
- **Separate Triton pipeline**: Vision models use `/app/all_models/multimodal/`
  templates instead of `/app/all_models/inflight_batcher_llm/`.
- **VRAM**: LLaVA 1.5 7B ≈ 15 GB in FP16 (from POC reference).
- **Separate engine directories**: Vision encoder and LLM engine live in
  sibling directories (`vision/` and `llm/`).

### Implementation Considerations

1. Cannot use OpenAI-compatible endpoint — requires native Triton protocol (port 8000)
2. Two-stage build pipeline requires harness changes to `build.py`
3. Separate Triton model repository template (`/app/all_models/multimodal/`)
4. Many models lack full C++ runtime support — LLaVA 1.5 is the safest choice
5. Evaluation requires image+text prompts — new `eval_vision.py` module with
   dedicated prompt suite format

### Caveats

- LLaVA 1.5 (not 1.6) was the only vision model tested in the POC
- Qwen2-VL is the most promising for future work (uses familiar qwen converter)
- `--max_multimodal_len` must be set correctly:
  `max_batch_size * num_visual_features`

---

## 4. Throughput Testing with Triton

### Decision

Use Python `asyncio` + `aiohttp` for concurrent requests against Triton's
OpenAI-compatible endpoint (`http://localhost:9000/v1/chat/completions`).

### Rationale

- The harness already uses `requests` for synchronous calls. `aiohttp` is the
  natural async counterpart.
- `asyncio` provides precise control over concurrency levels (semaphore-based).
- No external benchmark tool dependency (GenAI-Perf, locust, etc.).
- Output is JSON — consistent with existing eval result format.

### Approach

```python
import asyncio
import aiohttp
import time

async def send_request(session, url, payload):
    t0 = time.perf_counter()
    async with session.post(url, json=payload) as resp:
        result = await resp.json()
    elapsed = time.perf_counter() - t0
    return {"latency_s": elapsed, "status": resp.status, "result": result}

async def run_concurrency_level(url, payloads, concurrency):
    semaphore = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession() as session:
        async def bounded(payload):
            async with semaphore:
                return await send_request(session, url, payload)
        t0 = time.perf_counter()
        results = await asyncio.gather(*[bounded(p) for p in payloads])
        wall_time = time.perf_counter() - t0
    return results, wall_time
```

### Metrics to Capture

Per concurrency level (1, 2, 4):

| Metric | Unit | Description |
|--------|------|-------------|
| `concurrency` | int | Number of simultaneous requests |
| `total_requests` | int | Number of requests sent |
| `wall_time_s` | float | Total wall-clock time |
| `requests_per_second` | float | `total_requests / wall_time_s` |
| `latency_mean_ms` | float | Mean per-request latency |
| `latency_p50_ms` | float | Median latency |
| `latency_p95_ms` | float | 95th percentile |
| `latency_p99_ms` | float | 99th percentile |
| `error_count` | int | Non-200 responses |

### Alternatives Considered

| Approach | Pros | Cons |
|----------|------|------|
| `asyncio` + `aiohttp` | Precise control, no dependencies, JSON output | Must implement percentile math |
| `threading` + `requests` | Simpler mental model | GIL contention, less precise timing |
| GenAI-Perf | Industry standard, rich metrics | External tool, complex setup, output format mismatch |
| `locust` | Load testing framework | Overkill for 1-4 concurrency |

### Caveats

- At concurrency=4 on a single RTX 5090, the GPU is the bottleneck — Triton's
  inflight batching will serialize requests internally.
- Token generation rate (tokens/s) is more meaningful than requests/s for LLMs.
  We should also capture `completion_tokens` from each response and compute
  aggregate tokens/s.
- `aiohttp` is not in current dependencies — must be added to `pyproject.toml`.
  However, `requests` already supports what we need for low concurrency. An
  alternative is `concurrent.futures.ThreadPoolExecutor` + `requests` which
  avoids adding a dependency.
- **Recommended fallback**: Use `concurrent.futures.ThreadPoolExecutor` +
  `requests` to avoid adding `aiohttp`. At concurrency 1-4, the GIL is not a
  practical concern since threads are I/O-bound (waiting for HTTP responses).

### Revised Decision

Use `concurrent.futures.ThreadPoolExecutor` + `requests` (already a dependency).
This avoids adding `aiohttp` while providing sufficient concurrency for the
1–4 concurrent request range. Threads are I/O-bound, so GIL is not an issue.

---

## 5. nvidia-smi / VRAM Monitoring from Python

### Decision

Use `pynvml` (the `nvidia-ml-py` PyPI package) for VRAM monitoring.

### Rationale

`pynvml` provides direct bindings to the NVIDIA Management Library (NVML) — the
same library `nvidia-smi` uses internally. It avoids subprocess overhead and
gives structured data without XML parsing.

### Usage Pattern

```python
import pynvml

def get_vram_usage_mb(device_index: int = 0) -> dict:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlShutdown()
    return {
        "vram_used_mb": info.used // (1024 * 1024),
        "vram_total_mb": info.total // (1024 * 1024),
        "vram_free_mb": info.free // (1024 * 1024),
    }
```

### Measurement Points

| Phase | When | Field |
|-------|------|-------|
| Baseline | Before model load | `vram_baseline_mb` |
| Post-load | After model load, before inference | `vram_loaded_mb` |
| Peak | During/after inference batch | `vram_peak_mb` |

### Alternatives Considered

| Approach | Pros | Cons |
|----------|------|------|
| `pynvml` / `nvidia-ml-py` | Direct NVML bindings, fast, structured | Extra dependency |
| `subprocess` + `nvidia-smi` | No dependency | Subprocess overhead, stdout parsing fragile |
| `subprocess` + `nvidia-smi --query-gpu=... --format=csv` | Structured CSV output | Still subprocess, slower |
| `subprocess` + `nvidia-smi -x` | XML output, all fields | XML parsing overhead |
| `torch.cuda.memory_allocated()` | PyTorch-native | Only tracks PyTorch allocations, not Triton's VRAM |

### Caveats

- `pynvml` measures **system-wide** GPU memory, not per-process. Since we run
  one model at a time, this is acceptable. Other GPU processes (desktop, etc.)
  add a constant baseline offset.
- The `nvidia-ml-py` package must be added to `pyproject.toml`. It is typically
  pre-installed in NVIDIA containers but our harness runs on the host.
- **Alternative**: If adding a dependency is undesirable, `subprocess` with
  `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` is a
  clean one-liner that returns just the MB value. This is simpler and avoids
  the dependency entirely.
- VRAM measurement from the **host** sees the Triton container's GPU usage
  correctly — NVML reports device-level memory regardless of container boundaries.

### Revised Decision

Start with `subprocess` + `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`
for zero additional dependencies. Upgrade to `pynvml` only if subprocess overhead
becomes measurable (unlikely at 3 measurements per eval run).

```python
import subprocess

def get_vram_usage_mb(device_index: int = 0) -> dict:
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={device_index}",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True,
    )
    used, total = (int(x.strip()) for x in result.stdout.strip().split(","))
    return {
        "vram_used_mb": used,
        "vram_total_mb": total,
        "vram_free_mb": total - used,
    }
```

---

## Summary of Decisions

| # | Topic | Decision | Key Rationale |
|---|-------|----------|---------------|
| 1 | Mistral converter | Use llama converter (`architecture = "llama"`) | Officially documented as LLaMA-compatible; no separate mistral directory |
| 2 | Phi converter | Add `"phi"` to `CONVERTER_PATHS` | Dedicated `examples/phi/` exists with `convert_checkpoint.py` |
| 3 | Vision pipeline | LLaVA 1.5 7B (P4, this sprint) | Proven in POC, llama converter, native Triton protocol for eval |
| 4 | Throughput testing | `ThreadPoolExecutor` + `requests` | Zero new dependencies, sufficient for 1–4 concurrency |
| 5 | VRAM monitoring | `subprocess` + `nvidia-smi` | Zero new dependencies, 3 calls per eval run |
