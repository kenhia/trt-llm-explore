# Research: OpenAI Proxy Enhancements

**Date**: 2026-05-14  
**Feature**: [spec.md](spec.md)

## R1: Triton Streaming via `generate_stream`

**Decision**: Use `/v2/models/{model}/generate_stream` with `decoupled_mode = true`  
**Rationale**: Triton's KServe v2 extension provides a native SSE endpoint that
emits `data:` chunks with `text_output` per token. This is the simplest path to
OpenAI-compatible streaming — the proxy relays SSE chunks, wrapping each
`text_output` in an OpenAI `delta` object.  
**Alternatives considered**:
- gRPC streaming (decoupled mode via port 8001) — adds grpcio dependency, more
  complex client code, no benefit for our HTTP-only proxy
- Polling non-streaming endpoint — defeats the purpose of streaming

### Key Details

- **Content-Type**: `text/event-stream; charset=utf-8`
- **Chunk format**: `data: {"text_output": "...", "model_name": "...", ...}\n\n`
- **Config requirement**: `decoupled_mode: true` in both `tensorrt_llm` and
  `tensorrt_llm_bls` model configs
- **Error handling**: HTTP status set on first chunk; later errors arrive as
  JSON with `"error"` field — proxy must check each chunk
- **Setup impact**: `just setup-all` required after changing `decoupled_mode`;
  no engine rebuild needed

## R2: Token-Delta vs Accumulated Mode

**Decision**: Use `accumulate_tokens = false` (Triton default)  
**Rationale**: With `accumulate_tokens=false`, each chunk's `text_output` is a
single token delta, mapping directly to OpenAI's `delta.content` without any
diffing logic. This is simpler and produces the expected token-by-token
streaming behavior.  
**Alternatives considered**:
- `accumulate_tokens = true` — each chunk has full text so far, requires
  diffing consecutive chunks; only needed for tokenizers with multi-byte
  decoding issues (unlikely for our model set)

## R3: Jinja2 Chat Template Rendering

**Decision**: Use pure `jinja2` library to render model chat templates  
**Rationale**: HuggingFace `tokenizer_config.json` contains a `chat_template`
field with a Jinja2 template string. This can be rendered with the standard
`jinja2` library without importing `transformers` (3+ GB). The template expects
`messages`, `add_generation_prompt`, `bos_token`, `eos_token`, and optionally
`tools`.  
**Alternatives considered**:
- `transformers.AutoTokenizer.apply_chat_template()` — correct but pulls in
  the entire transformers library (~3 GB), unacceptable for a slim proxy
  container
- Handcrafted per-model formatters — fragile, doesn't benefit from upstream
  template updates, high maintenance

### Template Input Variables

| Variable | Type | Required | Description |
|---|---|---|---|
| `messages` | list[dict] | Yes | `[{"role": "...", "content": "..."}]` |
| `add_generation_prompt` | bool | Yes | Append assistant turn start tokens |
| `tools` | list[dict] | No | OpenAI-format tool definitions |
| `bos_token` | str | Yes | From `tokenizer_config.json` |
| `eos_token` | str | Yes | From `tokenizer_config.json` |

### Template Differences by Architecture

| Model | Format Style | Tool Support |
|---|---|---|
| Llama 3.1 | `<\|start_header_id\|>role<\|end_header_id\|>` | Yes — JSON object or `<\|python_tag\|>` |
| Qwen 2.5 | ChatML: `<\|im_start\|>role\n...<\|im_end\|>` | Yes — Hermes-style `<tool_call>` tags |
| Mistral v0.3 | `[INST]...[/INST]` | Yes — `[TOOL_CALLS]` prefix + JSON array |
| Phi 3.5 | `<\|system\|>\n...<\|end\|>` | No native support |

## R4: Tool Call Output Parsing

**Decision**: Implement per-architecture parsers dispatched by model registry `architecture` field  
**Rationale**: Each model architecture emits tool calls in a different format.
A parser registry keyed by architecture keeps parsing logic isolated and
testable. Models without tool support (phi, vision models) pass through as
plain text.  
**Alternatives considered**:
- Single regex-based parser — too brittle across formats
- Require all models to use a single tool format — not possible without
  retraining

### Architecture-Specific Formats

**Llama 3.1**:
```text
{"name": "get_weather", "parameters": {"location": "SF"}}<|eot_id|>
```
- Tool result messages use role `ipython`
- 8B model has limited multi-tool reliability

**Qwen 2.5**:
```text
<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call>
```
- Multiple `<tool_call>` blocks for multiple calls
- Tool results wrapped in `<tool_response>...</tool_response>` tags

**Mistral v0.3**:
```text
[TOOL_CALLS] [{"name": "get_weather", "arguments": {"location": "SF"}, "id": "abc123def"}]
```
- Tool call IDs are mandatory (9 alphanumeric characters)
- Available tools declared in `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`

**Phi 3.5**: No native tool calling support. Tool requests produce plain text.

## R5: Token Usage Counts

**Decision**: Count completion tokens via streaming chunk count; prompt tokens
via tokenizer when available, else `-1`  
**Rationale**: Triton's generate endpoint does not include token counts in the
response JSON. The `output_ids` tensor is only available via low-level gRPC, not
the HTTP generate endpoint. Counting streaming chunks (with
`accumulate_tokens=false`, each chunk ≈ one token) gives accurate completion
counts. Prompt token counting requires tokenizer vocabulary access.  
**Alternatives considered**:
- Prometheus metrics endpoint (`localhost:8002/metrics`) — aggregate counters,
  not per-request
- gRPC `output_ids` tensor — adds grpcio dependency, complexity
- `return_perf_metrics=true` — provides timing but not token counts

## R6: Proxy Container Tokenizer Access

**Decision**: Mount `$TRTLLM_HOME/models/` read-only into proxy container  
**Rationale**: Model directories on the host already contain
`tokenizer_config.json` downloaded during `just build`. Mounting the directory
read-only keeps the proxy in sync with the host and avoids file duplication.  
**Alternatives considered**:
- Copy tokenizer configs into the image at build time — stale after model
  changes, larger image
- Download from HuggingFace at runtime — network dependency, auth complexity
  for gated models

## R7: Special Token Handling

**Decision**: Set `add_special_tokens = false` in Triton preprocessing when
proxy provides template-rendered prompts  
**Rationale**: When the proxy renders the prompt using the model's Jinja2 chat
template, the output already contains BOS/EOS and role tokens. The Triton
preprocessing pipeline must not add them again. Setting
`add_special_tokens = false` in the preprocessing config prevents double BOS.
This may need to be validated per-model during integration testing.  
**Alternatives considered**:
- Keep `add_special_tokens = true` and strip special tokens from template
  output — fragile and model-dependent
- Send raw messages and let preprocessing handle everything — preprocessing
  doesn't support tools or complex multi-turn formatting
