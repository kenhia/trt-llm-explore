# Feature Specification: OpenAI Proxy Enhancements

**Feature Branch**: `005-openai-proxy-enhancements`  
**Created**: 2026-05-14  
**Status**: Draft  
**Input**: Enhance the OpenAI-compatible proxy to support the full subset of the OpenAI Chat Completions API needed by external agent frameworks (Rig v0.35 / multae-viae project).

## User Scenarios & Testing

### User Story 1 — Array-Format Message Content (Priority: P1)

As an external agent framework user, I want to send chat messages with array-format `content` fields (e.g. `[{"type":"text","text":"..."}]`) so that my framework's standard request format is accepted without errors.

**Why this priority**: This is a blocking issue — the proxy currently returns 422 for requests from Rig and other OpenAI-spec-compliant clients. Fixing this unblocks all other interaction.

**Independent Test**: Send a chat completion request where one or more messages have `content` as an array of content-part objects. The proxy should accept it and return a valid completion, identical in behavior to a plain-string content request.

**Acceptance Scenarios**:

1. **Given** a chat completion request with `"content": [{"type":"text","text":"Hello"}]`, **When** the request is submitted, **Then** the proxy returns a 200 response with a valid completion.
2. **Given** a chat completion request with `"content": "Hello"` (plain string), **When** the request is submitted, **Then** the proxy continues to return a 200 response as before.
3. **Given** a message with multiple content parts `[{"type":"text","text":"Part 1"},{"type":"text","text":"Part 2"}]`, **When** the request is submitted, **Then** the parts are concatenated with spaces and the proxy returns a valid completion.
4. **Given** a message with an empty content array `[]`, **When** the request is submitted, **Then** the proxy accepts it and treats the content as an empty string.

---

### User Story 2 — Streaming Chat Completions (Priority: P1)

As an interactive user of an agent framework, I want to receive streamed token-by-token responses so that I see output progressively rather than waiting for the full response.

**Why this priority**: Streaming is the expected path for interactive use in agent frameworks. Without it, long responses appear to hang until complete.

**Independent Test**: Send a chat completion request with `"stream": true` and verify that the response is an SSE event stream with properly formatted OpenAI-spec chunks, ending with `data: [DONE]`.

**Acceptance Scenarios**:

1. **Given** a chat completion request with `"stream": true`, **When** the request is submitted, **Then** the response has `Content-Type: text/event-stream` and emits SSE-formatted chunks.
2. **Given** a streaming request, **When** tokens are generated, **Then** each chunk contains a `delta` object with incremental content, and the first chunk includes `"role": "assistant"` in the delta.
3. **Given** a streaming request, **When** generation completes, **Then** the final content chunk has `"finish_reason": "stop"` and the stream ends with `data: [DONE]\n\n`.
4. **Given** a streaming request with `"stream_options": {"include_usage": true}`, **When** the stream completes, **Then** the final chunk includes a `usage` object with token counts.
5. **Given** a streaming request, **When** the upstream Triton service is unreachable, **Then** the proxy returns an appropriate error (not a partial stream).
6. **Given** a non-streaming request (`"stream": false`), **When** submitted, **Then** the proxy continues to return a standard JSON response as before.

---

### User Story 3 — Jinja2 Chat Template Rendering (Priority: P1)

As a proxy operator, I want all chat prompt formatting to use model-native Jinja2 chat templates so that prompts are rendered correctly for each model architecture, improving response quality for all requests.

**Why this priority**: Switching from simple `Role: content` concatenation to model-native templates is an architectural improvement that benefits all requests. It is also a prerequisite for tool calling since tool definitions must be embedded in the prompt using the model's template format.

**Independent Test**: Send a multi-turn conversation to a model and verify that the prompt sent to Triton uses the model's native chat template format (e.g. Llama's `<|begin_of_text|>` markers, Qwen's `<|im_start|>` markers) rather than `Role: content` concatenation.

**Acceptance Scenarios**:

1. **Given** a chat completion request for any model, **When** the proxy formats the prompt, **Then** it uses the model's Jinja2 chat template from `tokenizer_config.json`.
2. **Given** a model whose tokenizer config contains a `chat_template` field, **When** a request is processed, **Then** the rendered prompt matches what the model's own tokenizer would produce.
3. **Given** a model without a chat template available, **When** a request is processed, **Then** the proxy falls back to the existing simple text concatenation format.
4. **Given** that the proxy container needs access to tokenizer configs, **When** the proxy starts, **Then** it can locate and load `tokenizer_config.json` for each registered model.

---

### User Story 4 — Tool Calling (Priority: P2)

As an agent framework user, I want the proxy to support tool/function calling so that my agent can invoke external tools through the standard OpenAI tool-calling protocol.

**Why this priority**: Tool calling enables agentic workflows, which is the primary use case for the multae-viae project. It depends on Jinja2 template rendering being in place.

**Independent Test**: Send a chat completion request with a `tools` array defining one or more functions. Verify the response includes `tool_calls` in the assistant message when the model decides to call a tool.

**Acceptance Scenarios**:

1. **Given** a request with a `tools` array and a prompt that should trigger tool use, **When** submitted to a model that supports tool calling, **Then** the response includes `choices[].message.tool_calls` with properly structured tool call objects.
2. **Given** a tool call response from the model, **When** the proxy parses it, **Then** each tool call has an `id`, `type: "function"`, and a `function` object with `name` and `arguments` (as a JSON string).
3. **Given** a multi-turn conversation with `role: tool` messages containing tool results, **When** submitted, **Then** the proxy correctly includes tool results in the prompt and the model generates a final response.
4. **Given** a request with `tools` sent to a model that does not support tool calling, **When** submitted, **Then** the model responds with a plain text completion (no tool calls) and the proxy returns it normally.
5. **Given** different model architectures (Llama, Qwen), **When** a tool call response is generated, **Then** the proxy correctly parses the architecture-specific tool call format (e.g. `<|python_tag|>` for Llama, `<tool_call>` for Qwen).
6. **Given** a request with `"tool_choice": "none"`, **When** submitted, **Then** the model does not produce tool calls.

---

### User Story 5 — Token Usage Counts (Priority: P2)

As an agent framework user, I want accurate token usage counts in the completion response so that my framework can report telemetry and track costs.

**Why this priority**: Accurate usage data improves observability. The proxy currently returns `-1` for all counts, which breaks telemetry in downstream frameworks.

**Independent Test**: Send a chat completion request and verify the `usage` object in the response contains actual positive integer token counts rather than `-1`.

**Acceptance Scenarios**:

1. **Given** a non-streaming chat completion request, **When** the response is returned, **Then** the `usage` object contains `prompt_tokens`, `completion_tokens`, and `total_tokens` as positive integers.
2. **Given** a streaming request with `"stream_options": {"include_usage": true}`, **When** the stream completes, **Then** the final chunk's `usage` object contains accurate token counts.
3. **Given** that token counts are extracted from Triton response metadata, **When** Triton does not provide count metadata, **Then** the proxy falls back to returning `-1` values.
4. **Given** a valid completion, **When** token counts are reported, **Then** `total_tokens` equals `prompt_tokens` plus `completion_tokens`.

---

### User Story 6 — Hand-Off Documentation (Priority: P2)

As a developer integrating the multae-viae project with this proxy, I want a comprehensive hand-off document so that I can configure my client correctly and understand the proxy's capabilities.

**Why this priority**: Documentation is essential for the consuming project to integrate correctly. It captures capabilities, limitations, and configuration requirements.

**Independent Test**: Review the hand-off document at `docs/openai-proxy-handoff.md` and verify it covers all required sections: capabilities, endpoints, request/response format, model-specific tool calling details, client configuration, and known limitations.

**Acceptance Scenarios**:

1. **Given** the proxy enhancements are complete, **When** the hand-off document is produced, **Then** it describes all proxy capabilities (array content, streaming, tool calling, token usage).
2. **Given** a developer reading the hand-off document, **When** they follow the configuration instructions, **Then** they can successfully connect their agent framework to the proxy.
3. **Given** model-specific behaviors exist (e.g. tool call parsing differences), **When** documented, **Then** each supported model's capabilities and quirks are listed.
4. **Given** any deviations from the OpenAI spec, **When** documented, **Then** they are clearly called out with workaround guidance.

---

### Edge Cases

- What happens when `content` is an array containing non-text parts (e.g. `{"type":"image_url",...}`)? The proxy should extract only text parts and ignore unsupported types.
- What happens when a streaming connection is interrupted mid-stream by the client? The proxy should clean up the upstream Triton connection.
- What happens when the model produces malformed tool call output (invalid JSON, missing fields)? The proxy should return a plain text response rather than erroring.
- What happens when `tools` is an empty array? The proxy should treat it as no tools defined.
- What happens when multiple tool calls appear in a single model response? The proxy should parse and return all of them.
- What happens when the Triton response metadata lacks token count fields? The proxy should fall back gracefully to `-1` values.

## Requirements

### Functional Requirements

- **FR-001**: The proxy MUST accept `content` as either a plain string or an array of content-part objects in chat messages, normalizing array format to a string.
- **FR-002**: The proxy MUST support SSE streaming for chat completions when `"stream": true` is set, emitting tokens as OpenAI-format `data: {...}\n\n` chunks with `delta` objects.
- **FR-003**: The proxy MUST terminate streaming responses with `data: [DONE]\n\n`.
- **FR-004**: The proxy MUST support `stream_options.include_usage` to include token usage in the final streaming chunk.
- **FR-005**: The proxy MUST use model-native Jinja2 chat templates from `tokenizer_config.json` for prompt formatting for all requests.
- **FR-006**: The proxy MUST fall back to simple text concatenation if no chat template is available for a model.
- **FR-007**: The proxy MUST accept `tools` and `tool_choice` fields in chat completion requests.
- **FR-008**: The proxy MUST embed tool definitions in the prompt using the model's chat template when `tools` are provided.
- **FR-009**: The proxy MUST parse model-specific tool call response formats (Llama `<|python_tag|>`, Qwen `<tool_call>`, etc.) and return them as `choices[].message.tool_calls` per the OpenAI spec.
- **FR-010**: The proxy MUST handle multi-turn tool-calling conversations where `role: tool` messages carry tool results.
- **FR-011**: The proxy MUST return actual token counts (`prompt_tokens`, `completion_tokens`, `total_tokens`) in the `usage` object — completion tokens derived from streaming chunk counts, prompt tokens from tokenizer-based input counting when available.
- **FR-012**: The proxy MUST fall back to `-1` token counts when Triton metadata does not provide them.
- **FR-013**: A hand-off document MUST be produced at `docs/openai-proxy-handoff.md` covering proxy capabilities, endpoints, request/response format, model-specific tool calling, client configuration, and known limitations.
- **FR-014**: The proxy MUST continue to support non-streaming requests without regression.
- **FR-015**: The proxy container MUST have access to model tokenizer configuration files (`tokenizer_config.json`) for each registered model.
- **FR-016**: The streaming first chunk's delta MUST include `"role": "assistant"`.
- **FR-017**: Non-text content parts in array-format messages (e.g. `image_url`) MUST be ignored gracefully, extracting only text parts.

### Key Entities

- **ChatMessage**: A message in a conversation, with `role` and `content` (string or array of content parts). May include `tool_calls` (for assistant messages) or `tool_call_id` (for tool result messages).
- **Tool Definition**: A function definition provided in the `tools` array, containing `type: "function"` and a `function` object with `name`, `description`, and `parameters` (JSON Schema).
- **Tool Call**: A structured invocation in the model's response, containing `id`, `type: "function"`, and a `function` object with `name` and `arguments`.
- **StreamChunk**: An SSE event containing a partial completion with `delta` object, `finish_reason`, and optional `usage`.
- **Tokenizer Config**: A model-specific JSON file (`tokenizer_config.json`) containing the Jinja2 `chat_template` string and model metadata.

## Success Criteria

### Measurable Outcomes

- **SC-001**: External agent frameworks (Rig v0.35) can send standard OpenAI-format requests and receive valid responses without 4xx errors.
- **SC-002**: Streaming responses deliver the first token to the client within 2 seconds of request submission (excluding model load time).
- **SC-003**: Tool-calling round trips (request → tool call response → tool result → final response) complete successfully for models that support tool calling.
- **SC-004**: Token usage counts are positive integers for completion tokens (via chunk count) and prompt tokens (when tokenizer is available); `-1` fallback otherwise.
- **SC-005**: All existing proxy tests continue to pass without modification (no regressions).
- **SC-006**: The hand-off document enables a developer unfamiliar with the proxy to configure and use it within 15 minutes.
- **SC-007**: The proxy handles all 9 registered models across 3 registry architectures (llama, qwen, phi) for basic chat completions using native templates, with architecture-specific tool call parsing for llama, qwen, and mistral variants.

## Assumptions

- The Triton Inference Server's `/v2/models/{model}/generate_stream` endpoint is available and produces SSE output when `decoupled_mode` is enabled.
- Setting `decoupled_mode = true` in `setup_repo.py` requires re-running model setup but does not require an engine rebuild.
- HuggingFace `tokenizer_config.json` files for registered models are available on the host and can be mounted into the proxy container.
- Jinja2 chat templates in `tokenizer_config.json` follow the HuggingFace standard format and are renderable with the Jinja2 Python library.
- Tool calling quality depends on the underlying model's capability — the proxy faithfully translates tool call protocol but does not guarantee model behavior.
- The proxy targets text-only models for tool calling; vision models (llava, qwen2-vl) are out of scope for tool call support.
- All models share the same Triton KServe v2 API interface regardless of architecture differences.
- The `multae-viae` project uses Rig v0.35's standard OpenAI client, which sends `stream_options.include_usage` for streaming requests.
