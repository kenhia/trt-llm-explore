# Quickstart: OpenAI Proxy Enhancements

**Date**: 2026-05-14  
**Feature**: [spec.md](spec.md)

## Prerequisites

- Triton container running with at least one model loaded (`just up && just load <model>`)
- Models set up with `decoupled_mode = true` (run `just setup-all` after this sprint's config change)
- OpenAI proxy running (`just up-openai`)

## 1. Basic Chat (Array Content)

```bash
curl http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [
      {"role": "system", "content": [{"type": "text", "text": "You are helpful."}]},
      {"role": "user", "content": "What is 2+2?"}
    ]
  }'
```

Both string and array `content` formats are accepted.

## 2. Streaming

```bash
curl -N http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [{"role": "user", "content": "Tell me a joke"}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Tokens arrive as SSE events. The final event is `data: [DONE]`.

## 3. Tool Calling

```bash
curl http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather for a city",
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
          }
        }
      }
    ]
  }'
```

If the model decides to call a tool, the response includes `tool_calls` in the
assistant message with `finish_reason: "tool_calls"`.

## 4. Tool Result Follow-Up

```bash
curl http://localhost:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3_1-8b-fp8",
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"},
      {"role": "assistant", "content": null, "tool_calls": [
        {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
      ]},
      {"role": "tool", "tool_call_id": "call_abc", "name": "get_weather", "content": "{\"temp\": 18, \"condition\": \"sunny\"}"}
    ]
  }'
```

## 5. Using with Rig / multae-viae

```bash
cd ~/src/ai/multae-viae
cargo run -p mv-cli -- -m llama-fp8 "What is 2+2?"
```

The `llama-fp8` model should be configured in multae-viae's `models.yaml` with
`endpoint: http://localhost:8003/v1`.

## Verification Checklist

- [ X ] `curl http://localhost:8003/v1/models` lists loaded models
- [ X ] Non-streaming chat with string content returns 200
- [ X ] Non-streaming chat with array content returns 200
- [ X ] Streaming chat produces SSE events ending with `[DONE]`
- [ X ] Tool call request returns `tool_calls` in response
- [ X ] Token usage shows positive integers (not `-1`)
- [ X ] `mv-cli -m llama-fp8 "test"` works end-to-end
