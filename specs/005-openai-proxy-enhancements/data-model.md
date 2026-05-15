# Data Model: OpenAI Proxy Enhancements

**Date**: 2026-05-14  
**Feature**: [spec.md](spec.md)

## Entities

### ChatMessage (enhanced)

Existing entity, extended to support array content, tool calls, and tool results.

| Field | Type | Required | Description |
|---|---|---|---|
| `role` | string | Yes | `system`, `user`, `assistant`, or `tool` |
| `content` | string \| list[ContentPart] \| null | Yes | Message text; array normalized to string; null for tool-call-only assistant messages |
| `tool_calls` | list[ToolCall] \| None | No | Present on assistant messages that invoke tools |
| `tool_call_id` | string \| None | No | Present on `role: tool` messages to link result to call |
| `name` | string \| None | No | Function name on `role: tool` messages |

**Validation rules**:
- `content` as array: extract `text` from parts where `type == "text"`, concatenate with spaces, ignore non-text parts
- `content` as empty array `[]`: normalize to empty string `""`
- `content` as null: valid only when `tool_calls` is present (assistant tool-call message)

### ContentPart

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | `"text"` or other (non-text types ignored) |
| `text` | string | Conditional | Required when `type == "text"` |

### ChatCompletionRequest (enhanced)

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `model` | string | Yes | — | Model key from registry |
| `messages` | list[ChatMessage] | Yes | — | Conversation messages |
| `max_tokens` | int | No | 1024 | Maximum tokens to generate |
| `temperature` | float | No | 0.7 | Sampling temperature |
| `stream` | bool | No | false | Enable SSE streaming |
| `stream_options` | StreamOptions \| None | No | None | Streaming configuration |
| `tools` | list[ToolDefinition] \| None | No | None | Available tool definitions |
| `tool_choice` | string \| None | No | None | `"auto"`, `"none"`, or `"required"` |

### StreamOptions

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `include_usage` | bool | No | false | Include usage in final streaming chunk |

### ToolDefinition

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Always `"function"` |
| `function` | FunctionDefinition | Yes | Function details |

### FunctionDefinition

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | Yes | Function name |
| `description` | string | No | Human-readable description |
| `parameters` | dict (JSON Schema) | No | Parameter schema |

### ToolCall (response)

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Unique call ID (e.g., `call_<hex>`) |
| `type` | string | Yes | Always `"function"` |
| `function` | FunctionCallResult | Yes | Function name + arguments |

### FunctionCallResult

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | Yes | Function name called |
| `arguments` | string | Yes | JSON-encoded arguments string |

### StreamChunk

SSE event payload for streaming responses.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Completion ID (consistent across chunks) |
| `object` | string | Yes | `"chat.completion.chunk"` |
| `created` | int | Yes | Unix timestamp |
| `model` | string | Yes | Model key |
| `choices` | list[ChunkChoice] | Yes | Single-element list |
| `usage` | Usage \| None | No | Present on final chunk when `include_usage` is true |

### ChunkChoice

| Field | Type | Required | Description |
|---|---|---|---|
| `index` | int | Yes | Always `0` |
| `delta` | Delta | Yes | Incremental content |
| `finish_reason` | string \| null | Yes | `null` during generation, `"stop"` or `"tool_calls"` at end |

### Delta

| Field | Type | Description |
|---|---|---|
| `role` | string \| None | `"assistant"` on first chunk only |
| `content` | string \| None | Token text (absent on first/last chunks) |
| `tool_calls` | list[ToolCallDelta] \| None | Tool call fragments (streaming tool calls) |

### Usage

| Field | Type | Description |
|---|---|---|
| `prompt_tokens` | int | Input token count (`-1` if unavailable) |
| `completion_tokens` | int | Output token count (from chunk count) |
| `total_tokens` | int | Sum of prompt + completion tokens |

### TokenizerConfig (internal)

Loaded from `tokenizer_config.json` per model; cached after first load.

| Field | Type | Description |
|---|---|---|
| `chat_template` | string \| None | Jinja2 template string |
| `bos_token` | string | Beginning-of-sequence token |
| `eos_token` | string | End-of-sequence token |
| `model_key` | string | Registry model key (derived from path) |

## Relationships

```text
ChatCompletionRequest 1──* ChatMessage
ChatCompletionRequest 0──* ToolDefinition
ChatMessage           0──* ToolCall          (assistant messages)
ChatMessage           0──1 tool_call_id      (tool result messages)
ToolDefinition        1──1 FunctionDefinition
ToolCall              1──1 FunctionCallResult
StreamChunk           1──1 ChunkChoice
ChunkChoice           1──1 Delta

TokenizerConfig ← loaded from filesystem, keyed by model_key
ToolParser      ← selected by model architecture from registry
```

## State Transitions

### Request Flow

```text
Request received
  → Validate ChatCompletionRequest (normalize array content)
  → Look up model architecture from registry
  → Load TokenizerConfig (cached)
  → Render prompt via Jinja2 template (with tools if provided)
  → stream=true?
    YES → POST generate_stream → relay SSE chunks as StreamChunks → [DONE]
    NO  → POST generate → parse tool calls if present → return completion
```

### Tool Call Flow

```text
1. Client sends request with tools[]
2. Proxy renders prompt with tool definitions via chat template
3. Model generates response (may contain tool call markers)
4. Proxy parses response for architecture-specific tool call format
5. If tool calls found:
   → Return assistant message with tool_calls[], finish_reason="tool_calls"
6. Client sends follow-up with role:tool messages containing results
7. Proxy renders full conversation (including tool results) via template
8. Model generates final response
9. Proxy returns assistant message with content, finish_reason="stop"
```
