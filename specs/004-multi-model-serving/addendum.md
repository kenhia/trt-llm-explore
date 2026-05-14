# Addendum: Multi-Model Serving

**Sprint**: 004-multi-model-serving | **Date**: 2026-05-13

## OpenAI-Compatible API

### Motivation

The `/home/ken/src/ai/multae-viae` project requires an OpenAI-compatible API
endpoint (`/v1/chat/completions`) served by Triton. This sprint's multi-model
serving work is a prerequisite — models must be loadable and co-resident before
exposing them via a unified API.

### Findings

The `tritonserver:25.05-trtllm-python-py3` container ships an OpenAI-compatible
frontend at `/opt/tritonserver/python/openai/openai_frontend/main.py`. Key facts:

- It is a **standalone Python process**, not a tritonserver flag.
- It embeds its own tritonserver instance internally.
- It serves the OpenAI API on port 8003 (default) and optionally KServe on 8000.
- CLI: `python3 main.py --model-repository <path> --backend tensorrtllm [--openai-port 8003]`

### Incompatibility With Current Architecture

Our compose.yaml launches tritonserver directly with
`--model-control-mode=explicit`, allowing per-model load/unload via the KServe
repository API. The OpenAI frontend **replaces** this entry point entirely — it
manages its own embedded tritonserver, which conflicts with our explicit model
control workflow.

### Chosen Approach: Thin Proxy

A lightweight FastAPI service ([src/openai_proxy.py](../../src/openai_proxy.py))
translates OpenAI-format requests to KServe v2 calls against the existing
tritonserver. This preserves the current architecture entirely.

**Endpoints**:

- `GET /v1/models` — lists loaded models by querying Triton's repository index
- `POST /v1/chat/completions` — translates to `POST /v2/models/ensemble_<model>/generate`
- `GET /health` — verifies Triton backend is reachable

**Deployment**: Runs as a separate Docker service via compose profile:

```bash
just up-openai    # starts Triton + proxy (port 8003)
just down-openai  # stops both
```

The proxy is only started when the `openai` profile is activated. Normal
`just up` / `just down` continue to work without it.

**Limitations**:

- No streaming support (returns 400 for `stream: true`)
- Token usage counts not available from KServe v2 generate (returns -1)
- Prompt formatting uses simple role-prefixed text, not HuggingFace chat templates

### Options Considered

1. **Separate service** — Run the OpenAI frontend as a second container/service
   that proxies to the existing tritonserver. Requires the frontend to support
   connecting to an external Triton instance (not currently supported; it embeds
   its own).

2. **Switch entry point** — Replace `tritonserver` with `main.py` as the
   container command. This gives us the OpenAI API but changes model lifecycle
   management. Would need to verify `--model-control-mode=explicit` still works
   through the frontend's embedded server.

3. **Thin proxy** — Add a lightweight FastAPI service that translates
   OpenAI-format requests to KServe v2 calls against the existing tritonserver.
   Preserves current architecture, full control over model mapping, but requires
   implementing the translation layer.

### KV Cache Token Budget

During throughput testing, `kv_cache_tokens = 2048` caused serial request
processing despite `max_batch_size = 4` and inflight fused batching enabled.
The `guaranteed_no_evict` scheduler policy refuses to start new requests unless
KV cache space is guaranteed for the full sequence, and 2048 tokens could barely
fit one sequence.

Increasing to `kv_cache_tokens = 20480` resolved the issue:

| Concurrency | Tokens/sec (2048) | Tokens/sec (20480) | Latency (20480) |
|-------------|-------------------|--------------------|-----------------|
| 1 | 126 | 126 | 6,112 ms |
| 2 | 126 (serial) | 251 (~2x) | 6,100 ms |
| 4 | 126 (serial) | 461 (~3.6x) | 6,389 ms |

**Rule of thumb**: set `kv_cache_tokens >= max_seq_len × max_batch_size` to
allow full concurrency. For llama-3_1-8b-fp8 with FP8 KV cache, each token
costs ~64 KB (32 layers × 8 KV heads × 128 dim × 2 × 1 byte), so 20480 tokens
≈ 1.25 GB VRAM.
