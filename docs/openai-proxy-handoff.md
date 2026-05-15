# OpenAI Proxy Hand-Off Document

**Project**: trt-llm-explore  
**Sprint**: 005-openai-proxy-enhancements  
**Date**: 2026-05-15  
**Consumer**: multae-viae (Rig v0.35 client)

## Overview

The trt-llm-explore OpenAI proxy (`Dockerfile.proxy`) provides an
OpenAI-compatible `/v1/` API layer over Triton Inference Server's KServe v2
generate endpoints. It runs as a lightweight `python:3.12-slim` container on
port 8003, translating OpenAI chat completion requests into Triton generate
calls and relaying responses back in the OpenAI format.

This document covers the proxy's capabilities, configuration, and known
deviations from the OpenAI API spec to help integrate with the multae-viae
project.

## Capabilities

### Array-Format Message Content

The proxy accepts both string and array-format `content` in chat messages:

```json
{"role": "user", "content": "Hello"}
{"role": "user", "content": [{"type": "text", "text": "Hello"}]}
{"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]}
```

Array content is normalized to a plain string by extracting text parts and
joining with spaces. Non-text parts (e.g., `image_url`) are silently ignored.
`content: null` is accepted for assistant tool-call messages.

### SSE Streaming

Streaming is supported via `"stream": true`. The proxy relays Triton's
`generate_stream` SSE endpoint as OpenAI-format chunks:

```bash
curl -N http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Stream format:

- First chunk: `delta: {"role": "assistant"}`
- Content chunks: `delta: {"content": "<token>"}`
- Final chunk: `finish_reason: "stop"`, optional `usage` object
- Terminator: `data: [DONE]`

`stream_options.include_usage` adds a `usage` object on the final chunk with
completion token counts (one per SSE chunk).

### Tool Calling

The proxy accepts OpenAI-format tool definitions and produces structured
`tool_calls` in the response when the model triggers a tool call.

```json
{
  "model": "llama-3_1-8b-fp8",
  "messages": [{"role": "user", "content": "What is the weather in SF?"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get weather for a location",
      "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"]
      }
    }
  }],
  "tool_choice": "auto"
}
```

Response with tool calls:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_abc123def456",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"location\": \"SF\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

Multi-turn tool conversations are supported. Send tool results back as
`role: tool` messages:

```json
{
  "role": "tool",
  "content": "{\"temperature\": 72}",
  "tool_call_id": "call_abc123def456",
  "name": "get_weather"
}
```

### Model-Specific Tool Calling

Tool call parsing is architecture-specific. The proxy reads the model's
`architecture` field from `models.toml` to select the correct parser:

| Architecture | Tool Format | Tool Result Role | Notes |
|---|---|---|---|
| llama | JSON object `{"name":..., "parameters":...}` | `ipython` | 8B has limited multi-tool reliability |
| qwen | `<tool_call>{"name":..., "arguments":...}</tool_call>` | `tool` | Multiple `<tool_call>` blocks for multi-call |
| mistral | `[TOOL_CALLS] [{"name":..., "arguments":..., "id":"..."}]` | `tool` | Requires `tool_format = "mistral"` in registry |
| phi | No native support | N/A | Tools are ignored, plain text returned |

**Mistral special case**: Mistral uses `architecture = "llama"` in the registry
(TRT-LLM treats it as a llama variant), so it requires an explicit
`tool_format = "mistral"` field in `models.toml` to override the default parser.

### Token Usage Counts

The `usage` object in responses contains approximate token counts:

- **completion_tokens**: Word-split estimate for non-streaming; SSE chunk count
  for streaming (each chunk ≈ 1 token)
- **prompt_tokens**: Word-split estimate when `tokenizer.json` is available in
  the model directory; `-1` when unavailable
- **total_tokens**: Sum of prompt + completion when both are available; `-1`
  otherwise

## Endpoint URLs and Ports

| Endpoint | URL |
|---|---|
| List models | `GET http://localhost:8003/v1/models` |
| Chat completions | `POST http://localhost:8003/v1/chat/completions` |
| Health check | `GET http://localhost:8003/health` |

The proxy connects to Triton at `http://triton:8000` (Docker network name).

## Rig v0.35 Client Configuration

For the multae-viae project using Rig v0.35:

```rust
// Point Rig's OpenAI client at the proxy
let client = rig::providers::openai::Client::from_url("http://localhost:8003", "no-key-needed");
let model = client.agent("llama-3_1-8b-fp8")
    .build();
```

Key integration notes:

- **No API key required** — the proxy does not authenticate requests
- **Model IDs** match `models.toml` keys (e.g., `llama-3_1-8b-fp8`)
- **Models must be loaded** via `just load <model-key>` before serving
- **Array content** is handled transparently — Rig's default format works
- **Tool definitions** are passed through as-is to the model's chat template

## Deviations from OpenAI API Spec

| Feature | OpenAI | This Proxy | Impact |
|---|---|---|---|
| Authentication | API key required | None | No `Authorization` header needed |
| Token counts | Exact BPE counts | Approximate (word-split or chunk-count) | Usage is directional, not exact |
| `tool_choice: "required"` | Forces tool use | Passed to template but model may ignore | Not guaranteed to produce tool calls |
| `tool_choice: {"type": "function", "function": {"name": "..."}}` | Force specific tool | Not supported | Use `"auto"` or `"none"` only |
| `logprobs` | Supported | Not supported | Field is ignored |
| `top_p`, `frequency_penalty`, etc. | Supported | Not supported | Fields are ignored |
| `n` (multiple completions) | Supported | Not supported | Always returns 1 choice |
| `response_format` | Supported | Not supported | Field is ignored |
| Vision/image content | Supported | Text extracted, images ignored | Images in array content are dropped |
| Streaming tool calls | Streamed incrementally | Not supported in streaming | Tool parsing only on non-streaming |

## Known Limitations

1. **Single GPU**: The proxy serves models loaded on a single NVIDIA GPU.
   Concurrent requests are handled by Triton's inflight batching.
2. **No parallel tool calls in streaming**: Tool call parsing only works on
   non-streaming responses. Streaming always returns plain text.
3. **Token counts are approximate**: Without a full tokenizer implementation,
   counts are word-split estimates.
4. **Model must be pre-loaded**: The proxy cannot load/unload models. Use
   `just load <model-key>` before sending requests.
5. **No function calling for Phi models**: Phi 3.5 does not support native
   tool calling. Tool definitions are silently ignored.
6. **`add_special_tokens` tuning**: When using Jinja2 chat templates that
   include BOS/EOS tokens, the Triton preprocessing pipeline's
   `add_special_tokens` may need adjustment to avoid double-applying tokens.
   Run `just setup-all` after changes.

## Startup Procedure

```bash
# 1. Set environment
export TRTLLM_HOME=/ai/trtllm-explore

# 2. Ensure decoupled_mode is enabled (required for streaming)
just setup-all

# 3. Start Triton + proxy
just up-openai

# 4. Wait for healthy
just healthy

# 5. Load model(s)
just load llama-3_1-8b-fp8

# 6. Verify
curl http://localhost:8003/v1/models
curl http://localhost:8003/health
```
