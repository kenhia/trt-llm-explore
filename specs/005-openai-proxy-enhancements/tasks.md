# Tasks: OpenAI Proxy Enhancements

**Input**: Design documents from `specs/005-openai-proxy-enhancements/`  
**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup

**Purpose**: Dependencies, container config, and infrastructure changes needed
before any user story work.

- [X] T001 Add `jinja2` to dependencies in pyproject.toml and install with `uv sync`
- [X] T002 Add `jinja2` to `pip install` in Dockerfile.proxy; also COPY `models.toml` into the image (already added) and any new source modules (`chat_templates.py`, `tool_parsers.py`)
- [X] T003 Add `$TRTLLM_HOME/models/` read-only volume mount to `openai-proxy` service in compose.yaml
- [X] T004 Set `${decoupled_mode}` to `"true"` in `build_variable_map()` in src/setup_repo.py

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared modules that multiple user stories depend on. Must complete
before user story implementation begins.

**⚠️ CRITICAL**: US2 (streaming), US3 (templates), US4 (tools) all depend on
the chat template module. US4 and US5 depend on the tool parser module.

- [X] T005 Create `src/chat_templates.py` — Jinja2 template loader with caching: `load_tokenizer_config(model_key)` reads `/workspace/models/{model_key}/tokenizer_config.json`, extracts `chat_template`, `bos_token`, `eos_token`; `render_prompt(messages, model_key, tools=None)` renders via Jinja2 with `add_generation_prompt=True`; falls back to simple `Role: content` concatenation when no template available
- [X] T006 Create `tests/unit/test_chat_templates.py` — tests for `load_tokenizer_config()` (valid config, missing file, missing template field), `render_prompt()` (single message, multi-turn, with tools, fallback mode, empty messages), cache behavior
- [X] T007 Create `src/tool_parsers.py` — architecture-dispatched tool call parser: `parse_tool_calls(text, architecture)` returns `list[ToolCall]` or empty list; parsers for `llama` (JSON object before `<|eot_id|>`), `qwen` (`<tool_call>...</tool_call>` tags), `mistral` (`[TOOL_CALLS]` prefix + JSON array); unsupported architectures return empty list; malformed output returns empty list (graceful fallback)
- [X] T008 Create `tests/unit/test_tool_parsers.py` — tests for each parser: llama single/multi tool call, qwen single/multi tool call, mistral single/multi tool call with IDs, unsupported architecture returns empty, malformed JSON returns empty, empty string returns empty

**Checkpoint**: Foundation modules ready — user story implementation can begin.

---

## Phase 3: User Story 1 — Array-Format Message Content (Priority: P1) 🎯 MVP

**Goal**: Accept both string and array-format `content` in chat messages so Rig
and other OpenAI-compliant clients work without 422 errors.

**Independent Test**: Send request with `"content": [{"type":"text","text":"Hello"}]`
and verify 200 response.

- [X] T009 [US1] Add `field_validator` to `ChatMessage.content` in src/openai_proxy.py — normalize array-of-parts to string (extract `text` from parts where `type == "text"`, concatenate with spaces, ignore non-text parts, empty array → empty string); also accept `content: null` for tool-call-only assistant messages
- [X] T010 [US1] Add `tool_calls`, `tool_call_id`, and `name` optional fields to `ChatMessage` in src/openai_proxy.py per data-model.md
- [X] T011 [US1] Add tests for array content normalization in tests/unit/test_openai_proxy.py — string passthrough, single text part, multiple text parts concatenated, empty array → empty string, non-text parts ignored, null content accepted, mixed text and image_url parts

**Checkpoint**: Rig's `prompt()` path works end-to-end. `mv-cli -m llama-fp8 "test"` returns a valid response.

---

## Phase 4: User Story 3 — Jinja2 Chat Template Rendering (Priority: P1)

**Goal**: Replace simple `Role: content` prompt formatting with model-native
Jinja2 chat templates for all requests.

**Independent Test**: Verify prompt sent to Triton uses model-native format
(e.g., `<|begin_of_text|>` for Llama) instead of `Role: content` concatenation.

- [X] T012 [US3] Wire `render_prompt()` from `src/chat_templates.py` into `chat_completions()` in src/openai_proxy.py — replace `_format_prompt()` call with `render_prompt(messages, model_key)`, look up model architecture from registry for tool parser dispatch; validate that Triton preprocessing does not double-apply special tokens when template-rendered prompts already contain BOS/EOS — adjust `add_special_tokens` in setup_repo.py if needed
- [X] T013 [US3] Add model registry lookup helper to src/openai_proxy.py — `_get_model_config(model_key)` reads `models.toml` to get architecture and tool_format fields; tool parser dispatch uses `tool_format` if present, otherwise falls back to `architecture`; cache the registry on first load
- [X] T014 [US3] Update existing chat completion tests in tests/unit/test_openai_proxy.py — mock `render_prompt` in template-aware tests, verify fallback to simple format when template unavailable

**Checkpoint**: All chat requests use model-native templates. Existing tests pass.

---

## Phase 5: User Story 2 — Streaming Chat Completions (Priority: P1)

**Goal**: SSE streaming for chat completions via Triton's `generate_stream` endpoint.

**Independent Test**: Send `"stream": true` request and verify SSE event stream
with `Content-Type: text/event-stream`, delta chunks, and `data: [DONE]` terminator.

- [X] T015 [US2] Add `StreamOptions` model and `stream_options` field to `ChatCompletionRequest` in src/openai_proxy.py per data-model.md
- [X] T016 [US2] Implement `_stream_chat_completions()` async generator in src/openai_proxy.py — POST to `/v2/models/{ensemble}/generate_stream` with `stream: true`, parse SSE `data:` lines from Triton response, yield OpenAI-format chunks with `delta` objects, first chunk includes `{"role": "assistant"}`, final chunk includes `finish_reason: "stop"`, emit `data: [DONE]\n\n`; strip stop words from final token; handle `stream_options.include_usage` on final chunk
- [X] T017 [US2] Update `chat_completions()` endpoint in src/openai_proxy.py — when `stream=True`, return `StreamingResponse(media_type="text/event-stream")` wrapping `_stream_chat_completions()`; remove the existing 400 error for streaming; verify non-streaming path unchanged
- [X] T018 [US2] Handle upstream errors in streaming in src/openai_proxy.py — check for Triton unreachable before starting stream (return 502); check each SSE chunk for `error` field; clean up connection on client disconnect
- [X] T019 [US2] Add streaming tests in tests/unit/test_openai_proxy.py — streaming returns SSE content type, first chunk has role delta, content chunks have delta.content, final chunk has finish_reason stop, stream ends with [DONE], include_usage on final chunk, Triton unreachable returns 502 before stream, non-streaming still works, client disconnect mid-stream cleans up upstream Triton connection

**Checkpoint**: Streaming works end-to-end. Both streaming and non-streaming paths functional.

---

## Phase 6: User Story 4 — Tool Calling (Priority: P2)

**Goal**: Accept tool definitions, embed them in prompts via chat template,
parse model-specific tool call responses, return structured `tool_calls`.

**Independent Test**: Send request with `tools` array, verify response includes
`tool_calls` in assistant message with correct structure.

- [X] T020 [US4] Add `tools`, `tool_choice` fields to `ChatCompletionRequest` and tool-related Pydantic models (`ToolDefinition`, `FunctionDefinition`, `ToolCall`, `FunctionCallResult`) to src/openai_proxy.py per data-model.md
- [X] T021 [US4] Wire tools into prompt rendering in src/openai_proxy.py — pass `tools` and `tool_choice` to `render_prompt()` when present; `render_prompt` passes them to the Jinja2 template; when `tool_choice == "none"`, omit tools from template
- [X] T022 [US4] Add tool call response parsing to `chat_completions()` in src/openai_proxy.py — after getting `text_output` from Triton, call `parse_tool_calls(text_output, architecture)`; if tool calls found, return response with `tool_calls` in message, `content: null`, `finish_reason: "tool_calls"`; if no tool calls, return normal text response
- [X] T023 [US4] Handle `role: tool` messages in template rendering in src/chat_templates.py — ensure `tool_call_id` and `name` fields are passed through to the Jinja2 template for multi-turn tool conversations; handle architecture-specific tool result wrapping (Qwen `<tool_response>` tags)
- [X] T024 [US4] Add tool calling tests in tests/unit/test_openai_proxy.py — request with tools returns tool_calls when model triggers, tool_calls have id/type/function structure, tool_choice none suppresses tools, multi-turn with role:tool messages works, empty tools array treated as no tools, unsupported architecture returns plain text, response with multiple tool_calls returns all of them
- [X] T025 [US4] Add tool result rendering tests in tests/unit/test_chat_templates.py — multi-turn conversation with tool results renders correctly for llama (role: ipython), qwen (tool_response tags), mistral (tool role)

**Checkpoint**: Tool calling round-trip works: request → tool_calls → tool result → final response.

---

## Phase 7: User Story 5 — Token Usage Counts (Priority: P2)

**Goal**: Return actual token counts instead of `-1` in the `usage` object.

**Independent Test**: Send chat completion request and verify `usage` contains
positive integers.

- [X] T026 [US5] Implement completion token counting in src/openai_proxy.py — for non-streaming: count by splitting `text_output` on tokens or using tokenizer if available; for streaming: count SSE chunks emitted (each chunk ≈ 1 token with `accumulate_tokens=false`); update `_stream_chat_completions` to track chunk count
- [X] T027 [US5] Implement prompt token counting in src/openai_proxy.py — attempt to load tokenizer vocab from `/workspace/models/{model_key}/tokenizer.json` and count input tokens; fall back to `-1` if tokenizer unavailable; cache tokenizer on first load
- [X] T028 [US5] Update `usage` construction in both streaming and non-streaming paths in src/openai_proxy.py — replace hardcoded `-1` with actual counts; ensure `total_tokens = prompt_tokens + completion_tokens`; `-1` fallback when counts unavailable
- [X] T029 [US5] Add token counting tests in tests/unit/test_openai_proxy.py — completion tokens are positive integers, prompt tokens positive when tokenizer available, prompt tokens -1 when tokenizer unavailable, total equals sum, streaming final chunk has usage when include_usage true

**Checkpoint**: Usage object returns real counts. Fallback to -1 when tokenizer unavailable.

---

## Phase 8: User Story 6 — Hand-Off Documentation (Priority: P2)

**Goal**: Produce a comprehensive hand-off document for the multae-viae project.

**Independent Test**: Review document covers all required sections.

- [X] T030 [US6] Create `docs/openai-proxy-handoff.md` — sections: overview, capabilities (array content, streaming, tool calling, token usage), endpoint URLs and ports, request/response format with examples, model-specific tool calling details (llama/qwen/mistral/phi), client configuration for Rig v0.35, deviations from OpenAI spec (per contracts/cli-contract.md), known limitations and workarounds
- [X] T031 [US6] Update `docs/usage.md` — add streaming usage section, tool calling usage section, update proxy limitations line to reflect new capabilities, add note about `just setup-all` for decoupled_mode
- [X] T032 [US6] Update `docs/setup.md` — add note that `decoupled_mode = true` requires `just setup-all` after config change (no engine rebuild needed)

**Checkpoint**: Hand-off document is complete and actionable.

---

## Phase 9: Polish & Cross-Cutting Concerns

**Purpose**: Final validation, cleanup, and cross-cutting improvements.

- [X] T033 [P] Run `just check` — verify all tests pass (ruff format, ruff check, pytest)
- [X] T034 Run quickstart.md verification checklist against live Triton instance
- [X] T035 [P] Remove `_format_prompt()` from src/openai_proxy.py — fallback logic now lives in `render_prompt()` in chat_templates.py; `_format_prompt()` is no longer referenced

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately
- **Foundational (Phase 2)**: Depends on Phase 1 (jinja2 installed)
- **US1 (Phase 3)**: Depends on Phase 1 only — can start in parallel with Phase 2
- **US3 (Phase 4)**: Depends on Phase 2 (chat_templates.py module)
- **US2 (Phase 5)**: Depends on Phase 2 (chat_templates.py) + Phase 1 (decoupled_mode)
- **US4 (Phase 6)**: Depends on Phase 2 (both modules) + Phase 4 (template wiring)
- **US5 (Phase 7)**: Depends on Phase 5 (streaming chunk counting)
- **US6 (Phase 8)**: Depends on all feature phases complete
- **Polish (Phase 9)**: Depends on Phase 8

### User Story Dependencies

- **US1 (Array Content)**: Independent — no dependency on other stories
- **US3 (Chat Templates)**: Independent — foundational modules only
- **US2 (Streaming)**: Depends on US3 (template rendering for stream prompts)
- **US4 (Tool Calling)**: Depends on US3 (template rendering for tool prompts)
- **US5 (Token Usage)**: Depends on US2 (streaming chunk counting)
- **US6 (Hand-Off Doc)**: Depends on all feature stories complete

### Within Each User Story

- Models/schemas before endpoint logic
- Endpoint logic before tests (TDD: tests written alongside implementation)
- Core path before edge cases

### Parallel Opportunities

**Phase 1**: T001, T002, T003 can run in parallel; T004 independent  
**Phase 2**: T005+T006 (templates) parallel with T007+T008 (parsers)  
**Phase 3**: Can run in parallel with Phase 2 (US1 doesn't need templates)  
**Phase 4+5**: US3 and US2 are sequential (US2 needs US3's template wiring)  
**Phase 6**: Starts after US3 complete (needs template + parser modules)  
**Phase 8**: T030, T031, T032 can run in parallel  

---

## Implementation Strategy

### MVP (Minimum Viable)

**Phases 1 + 3** (Setup + US1: Array Content) — unblocks `mv-cli` immediately.
This is the smallest change that delivers value to the consuming project.

### Incremental Delivery

1. **MVP**: Phase 1 + Phase 3 (array content) — Rig works for basic chat
2. **+Templates**: Phase 2 + Phase 4 (chat templates) — better prompt quality
3. **+Streaming**: Phase 5 (streaming) — interactive use enabled
4. **+Tools**: Phase 6 (tool calling) — agentic workflows
5. **+Usage**: Phase 7 (token counts) — observability
6. **+Docs**: Phase 8 + Phase 9 (hand-off + polish) — sprint complete
