# CLI & API Contract: OpenAI Proxy Enhancements

**Date**: 2026-05-14  
**Feature**: [spec.md](../spec.md)

## Justfile Recipes

Existing recipes unchanged. No new recipes required — the proxy is managed
by `just up-openai` / `just down-openai` (from sprint 004). After this sprint,
`just setup-all` must be re-run to enable `decoupled_mode = true`.

## Proxy HTTP Endpoints

Base URL: `http://localhost:8003`

### GET /v1/models

**Unchanged** from sprint 004.

Response:
```json
{
  "object": "list",
  "data": [
    {"id": "llama-3_1-8b-fp8", "object": "model", "created": 0, "owned_by": "trt-llm-explore"}
  ]
}
```

### POST /v1/chat/completions (non-streaming)

**Enhanced** — accepts array content, tools, tool_choice.

Request:
```json
{
  "model": "llama-3_1-8b-fp8",
  "messages": [
    {"role": "system", "content": [{"type": "text", "text": "You are helpful."}]},
    {"role": "user", "content": "What is 2+2?"}
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false,
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "calculate",
        "description": "Evaluate a math expression",
        "parameters": {
          "type": "object",
          "properties": {"expression": {"type": "string"}},
          "required": ["expression"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

Response (plain text):
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1715000000,
  "model": "llama-3_1-8b-fp8",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "4"},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 42, "completion_tokens": 1, "total_tokens": 43}
}
```

Response (tool call):
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1715000000,
  "model": "llama-3_1-8b-fp8",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "id": "call_abc123def",
            "type": "function",
            "function": {
              "name": "calculate",
              "arguments": "{\"expression\": \"2+2\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ],
  "usage": {"prompt_tokens": 42, "completion_tokens": 15, "total_tokens": 57}
}
```

### POST /v1/chat/completions (streaming)

**New** — SSE event stream.

Request: same as non-streaming with `"stream": true`.

Response (`Content-Type: text/event-stream`):
```text
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1715000000,"model":"llama-3_1-8b-fp8","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1715000000,"model":"llama-3_1-8b-fp8","choices":[{"index":0,"delta":{"content":"4"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1715000000,"model":"llama-3_1-8b-fp8","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":42,"completion_tokens":1,"total_tokens":43}}

data: [DONE]
```

Notes:
- `usage` appears on the final chunk only when request includes
  `"stream_options": {"include_usage": true}`
- If Triton is unreachable, returns HTTP 502 before stream starts
- Each `data:` line followed by `\n\n`

### GET /health

**Unchanged** from sprint 004.

## Error Responses

| Status | Condition |
|--------|-----------|
| 400 | Invalid request (missing model, invalid tool format) |
| 422 | Request body validation failure |
| 502 | Triton unreachable or returned error |
| 503 | Triton health check failed |

## Deviations from OpenAI API

| Feature | OpenAI Spec | Proxy Behavior |
|---|---|---|
| `n` parameter | Multiple completions | Not supported (always 1) |
| `logprobs` | Token log probabilities | Not supported |
| `top_logprobs` | Top-k log probs | Not supported |
| `presence_penalty` / `frequency_penalty` | Repetition control | Not supported |
| `response_format` | JSON mode, structured output | Not supported |
| `seed` | Deterministic sampling | Not supported |
| Vision content parts | Image URLs/base64 in content | Ignored (text extracted only) |
| `prompt_tokens` | Exact count | Best-effort; `-1` if tokenizer unavailable |
| Tool call streaming | Incremental tool call deltas | Tool calls returned in non-streaming response only |
