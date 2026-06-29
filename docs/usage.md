# Usage Guide

## Adding a New Model

1. Add an entry to `models.toml`:

```toml
[models.your-model-key]
hf_repo = "org/model-name"
gated = false
architecture = "llama"    # or "qwen", "phi"
dtype = "float16"
quant = "none"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 16
capabilities = ["chat"]
```

2. Verify the entry:

```bash
just registry-show your-model-key
```

## Building an Engine

Engine builds run inside the Triton container and require the full GPU.

```bash
# Stop Triton if running
just down

# Build (downloads weights if needed)
just build your-model-key
```

The engine is produced at `$TRTLLM_HOME/engines/<model-key>/` with:
- `rank0.engine` — the compiled engine
- `config.json` — TRT-LLM engine config
- `build_metadata.json` — build provenance

## Setting Up Model Repository

Creates the five Triton pipeline directories with all template variables resolved:

```bash
just setup your-model-key
```

This is idempotent — safe to re-run. Validates that zero `${...}` tokens remain.

## Serving

```bash
# Start Triton
just up

# Wait for healthy
just healthy

# Load a model (5-component pipeline, dependency order)
just load your-model-key

# Unload when done
just unload your-model-key

# Stop Triton
just down
```

## Interactive Chat

```bash
just chat your-model-key
```

Chat commands:
- `/exit` — end session
- `/clear` — reset conversation history
- `/model` — show loaded model

Multi-line input: end a line with `\` to continue on the next line.

If the model is not loaded, `just chat` will auto-load it.

## Latency Evaluation

```bash
just eval-latency your-model-key
```

Results are written to `results/<model-key>/<timestamp>.json` with:

- Per-prompt timing (response time, token count, tokens/second)
- Aggregate statistics (mean, p50, p95, p99)
- VRAM profile (baseline, loaded, peak memory)
- `eval_type: "latency"` field for result identification
- Suite metadata for traceability

### Prompt Suites

Prompt suites live in `prompts/` with the naming convention `<capability>.<version>.json`:

```json
{
  "name": "chat-general",
  "version": "001",
  "capability": "chat",
  "warmup_count": 3,
  "prompts": [
    "Explain recursion in simple terms.",
    "What are the laws of thermodynamics?"
  ]
}
```

- **warmup_count**: First N prompts are executed but excluded from aggregate stats (default: 2)
- **capability**: Tags the suite as `chat` or `code`

Run with a specific suite:

```bash
just eval-latency your-model-key chat.001
```

Or by path:

```bash
just eval-latency your-model-key --suite prompts/custom.001.json
```

## Quantization Builds

Models can be built with FP8 or INT4 AWQ quantization. The registry entry controls the build path:

```toml
[models.llama-3_1-8b-fp8]
hf_repo = "meta-llama/Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 10
capabilities = ["chat", "code"]
```

When `quant != "none"`, the build pipeline uses `quantize.py` (with calibration)
instead of `convert_checkpoint.py`. Optional fields:

- `quantize_args` — extra flags for quantize.py (e.g., `"--awq_block_size 128"`)
- `calib_size` — override calibration sample count (default: 512 for FP8, 32 for AWQ)

## Comparison Reports

Compare eval results across model variants:

```bash
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8 llama-3_1-8b-awq
```

Generates a Markdown report in `results/comparisons/` with:

- Side-by-side latency metrics (mean, p50, p95, p99)
- Throughput comparison (tokens/second)
- VRAM usage comparison
- VRAM Profile section (baseline/loaded/peak per model, when available)
- Throughput Comparison section (per-concurrency req/s and latency, when available)
- Per-metric winner recommendations

The first model key is treated as the baseline for percentage deltas.

## Throughput Evaluation

Measure requests/second and latency under concurrent load at fixed concurrency
levels (1, 2, 4):

```bash
just eval-throughput your-model-key
```

Results are written to `results/<model-key>/<timestamp>.json` with:

- Per-concurrency-level metrics (req/s, tokens/s, latency percentiles)
- Error counts per level
- `eval_type: "throughput"` field
- VRAM profile

Use a specific suite:

```bash
just eval-throughput your-model-key chat.001
```

## Vision Model Evaluation

Evaluate vision-language models with image+prompt pairs:

```bash
just eval-vision your-vision-model
```

Results include per-image latency, model text responses, and VRAM profile.
Vision models use the native Triton protocol (port 8000) rather than the
OpenAI-compatible endpoint.

Vision prompt suites use a different format with image file paths:

```json
{
  "name": "vision-basic",
  "version": "001",
  "capability": "vision",
  "prompts": [
    {"image": "prompts/images/sample.png", "text": "Describe this image."}
  ]
}
```

### Vision Model Registry Entries

Vision models require additional fields:

```toml
[models.llava-1_5-7b-fp16]
hf_repo = "llava-hf/llava-1.5-7b-hf"
architecture = "llama"
capabilities = ["vision"]
vision_type = "llava"
max_multimodal_len = 576
```

```toml
[models.qwen2-vl-7b-fp16]
hf_repo = "Qwen/Qwen2-VL-7B-Instruct"
architecture = "qwen"
capabilities = ["vision"]
vision_type = "qwen2_vl"
max_multimodal_len = 4096
```

The `vision_type` determines the evaluation protocol:
- `llava` — uses CLIP-preprocessed tensors via v2 infer binary protocol
- `qwen2_vl` — uses base64 JPEG data URI via the `/generate` endpoint
  (Triton preprocessing handles image decoding internally)

Building a vision model triggers a two-stage pipeline:
1. LLM engine build (standard converter + trtllm-build)
2. Vision encoder build (`build_multimodal_engine.py`)

## VRAM Monitoring

```bash
just vram
```

Shows current GPU memory usage.

## Multi-Model Serving

Quantized models with `kv_cache_tokens` configured can be loaded simultaneously.
The `kv_cache_tokens` field sets a deterministic, absolute KV cache token budget
via `max_tokens_in_paged_kv_cache`, replacing the fraction-based allocation.

### Configure Token Budgets

Add `kv_cache_tokens` to model entries in `models.toml`:

```toml
[models.llama-3_1-8b-fp8]
# ... other fields ...
kv_cache_tokens = 8192
```

**Sizing rule of thumb**: set `kv_cache_tokens` to at least `2 × max_seq_len`
for chat models with `max_batch_size = 4`. This allows inflight batching to
schedule concurrent requests without falling back to serial execution.

#### Per-Token KV Cache Cost

The KV cache cost per token depends on model architecture (layers, KV heads,
head dimension) and data type:

| Model | KV heads | KB/token | 8192 tokens (MB) |
|-------|----------|----------|-------------------|
| llama-3_1-8b-fp16 | 8 (GQA) | 128 | 1024 |
| llama-3_1-8b-fp8 | 8 (GQA) | 64 | 512 |
| llama-3_1-8b-awq | 8 (GQA) | 128 | 1024 |
| qwen2_5-coder-7b-fp16 | 4 (GQA) | 56 | 448 |
| qwen2_5-coder-7b-fp8 | 4 (GQA) | 28 | 224 |
| mistral-7b-fp16 | 8 (GQA) | 128 | 1024 |
| phi-3_5-mini-fp16 | 32 (MHA) | 384 | 3072 |
| llava-1_5-7b-fp16 | 32 (MHA) | 512 | — |
| qwen2-vl-7b-fp16 | 4 (GQA) | 56 | — |

Vision models use `max_batch_size = 1`, so their budget is `1 × max_seq_len`.

#### Budget vs Throughput (llama-3_1-8b-fp8, chat.001 suite)

| kv_cache_tokens | KV VRAM (MB) | Tok/s (c=1) | Tok/s (c=4) | Scaling |
|-----------------|-------------|-------------|-------------|---------|
| 2,048 | 128 | 126 | 126 | 1.0x (serial) |
| 4,096 | 256 | 126 | 363 | 2.9x |
| 8,192 | 512 | 126 | 461 | 3.6x |
| 16,384 | 1024 | 126 | 461 | 3.6x |

At 8192 tokens, throughput scaling matches the 16384 result — extra budget beyond
`2 × max_seq_len` provides no benefit for typical chat workloads with shorter
prompts. Below `1 × max_seq_len` (4096), the `guaranteed_no_evict` scheduler
cannot guarantee space for full-length sequences, forcing serial execution.

#### Dual-Model Co-Residency (llama-3_1-8b-fp8 + qwen2_5-coder-7b-fp8, kv=8192)

| Model | Tok/s solo (c=4) | Tok/s co-resident (c=4) | Impact |
|-------|-----------------|------------------------|--------|
| llama-3_1-8b-fp8 | 461 | 445 | −3.5% |
| qwen2_5-coder-7b-fp8 | 510 | 510 | 0% |

Combined VRAM: ~22 GB of 32 GB, leaving ~10 GB free.

### Setup with Token Budgets

```bash
just setup llama-3_1-8b-fp8
# Output: KV cache: 8192 tokens (absolute)

just setup llama-3_1-8b-fp16
# Output: KV cache: 90% free GPU memory (fraction)
```

### Load Multiple Models

```bash
just up
just healthy
just load llama-3_1-8b-fp8
just load qwen2_5-coder-7b-fp8
# Both models are now serving concurrently
```

### Check Status

```bash
just registry-status
```

### Evaluate One Model

Run evaluation against a specific model while others are co-resident:

```bash
just eval-latency llama-3_1-8b-fp8
```

The result JSON includes a `co_resident_models` field listing other loaded models:

```json
{
  "model_key": "llama-3_1-8b-fp8",
  "co_resident_models": ["qwen2_5-coder-7b-fp8"],
  ...
}
```

### Unload

Unloading one model does not affect others:

```bash
just unload llama-3_1-8b-fp8
# qwen2_5-coder-7b-fp8 remains loaded
```

### Swap (reclaim VRAM)

Unloading a model does not return its VRAM to the GPU: the TRT-LLM executor
keeps it in an internal `cudaMallocAsync` pool. On a single GPU, the only
reliable way to fully reclaim VRAM is to restart Triton:

```bash
just restart            # restart Triton, freeing all pool VRAM
just swap <model-key>   # restart, then load the given model
```

See `specs/006-vram-swap-streaming/vram-reclaim-research.md` for details.

## Registry Status

View lifecycle state of all registered models:

```bash
just registry-status
```

Example output:

```
MODEL                          BUILT  SETUP  LOADED  RESPONSIVE
llama-3_1-8b-fp16              yes    yes    yes     yes
llama-3_1-8b-fp8               yes    yes    no      -
llama-3_1-8b-awq               yes    no     no      -
qwen2_5-coder-7b-fp16          yes    yes    yes     yes
mistral-7b-fp16                no     no     no      -
```

Columns:  
- **BUILT**: Engine directory exists with files  
- **SETUP**: Model repo pipeline directory exists  
- **LOADED**: Triton reports model as READY  
- **RESPONSIVE**: Model responds to health check  
- `-` means not applicable (not loaded)  
- `N/A` means Triton is not running

## OpenAI-Compatible API

A thin FastAPI proxy translates OpenAI `/v1/chat/completions` requests to
KServe v2 generate calls against Triton. It runs as a separate container.

### Start/Stop

```bash
just up-openai    # starts Triton + proxy (port 8003)
just down-openai  # stops both
```

Normal `just up` / `just down` continue to work without the proxy.

### Usage

```bash
# List loaded models
curl http://localhost:8003/v1/models

# Chat completion
curl http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"llama-3_1-8b-fp8","messages":[{"role":"user","content":"Hi"}]}'
```

Models must be loaded via `just load <model-key>` before they appear in
`/v1/models` or can serve requests.

### Streaming

Send `"stream": true` to receive SSE events:

```bash
curl -N http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

Add `"stream_options": {"include_usage": true}` to include token counts on the
final chunk.

### Tool Calling

Pass OpenAI-format tool definitions to enable model tool use:

```bash
curl http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [{"role": "user", "content": "What is the weather in SF?"}],
    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}],
    "tool_choice": "auto"
  }'
```

Tool calling support varies by model architecture. See
[docs/openai-proxy-handoff.md](openai-proxy-handoff.md) for details.

### Array Content

Both string and array-format content are accepted:

```json
{"role": "user", "content": "Hello"}
{"role": "user", "content": [{"type": "text", "text": "Hello"}]}
```

Array content is normalized to a plain string. Non-text parts are ignored.

### Proxy Limitations

- Token usage counts are approximate (word-split or chunk-count estimates)
- `tool_choice: {"type": "function", ...}` (force-specific-tool) is not supported
- Streaming tool call parsing is not supported
- Phi models do not support tool calling

## Batch Operations

### Setup All Models

Re-run setup for all registered models (useful after changing `kv_cache_tokens`):

```bash
just setup-all
```
