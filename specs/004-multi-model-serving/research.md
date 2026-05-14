# Research: Multi-Model Serving

**Sprint**: 004-multi-model-serving  
**Date**: 2026-05-09

## Research Tasks

### 1. TRT-LLM `max_tokens_in_paged_kv_cache` Parameter Behavior

**Context**: The spec requires replacing fraction-based KV cache allocation with
absolute token budgets via `max_tokens_in_paged_kv_cache` in config.pbtxt.

**Decision**: Use `max_tokens_in_paged_kv_cache` as a string parameter in the
`tensorrt_llm` model config.pbtxt to specify absolute token count. When set,
clear `kv_cache_free_gpu_mem_fraction` to prevent conflict.

**Rationale**: The TRT-LLM inflight batcher uses two mutually exclusive KV cache
sizing strategies:  
1. **Fraction-based** (`kv_cache_free_gpu_mem_fraction`): Allocates a fraction of
   *currently free* GPU memory. Non-deterministic — depends on what else is loaded.  
2. **Absolute token count** (`max_tokens_in_paged_kv_cache`): Allocates exactly
   enough pages for N tokens. Deterministic — same allocation regardless of GPU state.

When `max_tokens_in_paged_kv_cache` is set to a non-empty value, the batcher uses
it and ignores the fraction parameter. To be explicit and avoid ambiguity, we clear
the fraction to an empty string when token count is configured.

**Alternatives considered**:
- Keep fraction-based and calculate fractions from token counts: Rejected — still
  non-deterministic because available memory changes between loads.
- Use `kv_cache_host_memory_bytes` for overflow: Rejected — adds complexity and
  latency from host-device transfers. Not needed for our 7B-class workloads.

### 2. Config.pbtxt Variable Substitution for New Parameter

**Context**: `build_variable_map()` in `setup_repo.py` already maps
`${max_tokens_in_paged_kv_cache}` to an empty string (line ~91). Need to
conditionally populate it from registry config.

**Decision**: When `kv_cache_tokens` is present in the model's registry entry,
set `${max_tokens_in_paged_kv_cache}` to its string value and set
`${kv_cache_free_gpu_mem_fraction}` to empty string. When absent, keep current
behavior (fraction-based).

**Rationale**: The variable substitution infrastructure already exists. The
`${max_tokens_in_paged_kv_cache}` key is already in the variable map (set to
empty). This is a minimal change — just read one optional field and adjust
two existing map entries.

**Alternatives considered**:
- Add a separate config.pbtxt template for token-based allocation: Rejected —
  unnecessary duplication when variable substitution handles it.
- Always require `kv_cache_tokens` (no fallback): Rejected — breaks backward
  compatibility for existing model entries and single-model workflows.

### 3. Triton Model Repository API for Multi-Model Queries

**Context**: Need `get_loaded_models()` for registry-status and co-resident
metadata in eval results.

**Decision**: Use the Triton `GET /v2/repository/index` endpoint to list all
loaded models. Filter for `tensorrt_llm_bls_*` or `ensemble_*` pipeline
components to identify loaded model keys. The endpoint returns an array of
`{name, version, state, reason}` objects.

**Rationale**: This is a standard KServe v2 repository API endpoint. It returns
all models known to the server with their state (READY, LOADING, UNLOADING,
UNAVAILABLE). Filtering for top-level pipeline names (BLS or ensemble) avoids
counting sub-components as separate models.

**Alternatives considered**:
- Track loaded models in a local state file: Rejected — would drift if Triton
  is restarted or models are loaded outside the harness.
- Query each model individually via `/v2/models/{name}/ready`: Rejected —
  requires knowing all model keys upfront, O(N) HTTP calls.

### 4. Registry Status Implementation Approach

**Context**: `just registry-status` needs to show built/setup/loaded/responsive
states for each registered model.

**Decision**: Implement as a new CLI command in `triton_client.py` (since it
queries Triton). States determined as follows:

| State | Detection Method |
|-------|-----------------|
| Built | `$TRTLLM_HOME/engines/{model_key}/` directory exists and contains engine files |
| Setup | `$TRTLLM_HOME/model_repo/tensorrt_llm_{model_key}/` directory exists |
| Loaded | Triton repository index shows `tensorrt_llm_{model_key}` in READY state |
| Responsive | A lightweight inference request to the model succeeds (or health-check if available) |

**Rationale**: Filesystem checks for built/setup are fast and work without Triton
running. Server queries for loaded/responsive gracefully handle the Triton-down
case by showing "N/A" or "server unavailable".

**Alternatives considered**:
- Implement in `registry.py`: Rejected — registry is pure TOML parsing, adding
  Triton HTTP calls would violate its single responsibility.
- Use `nvidia-smi` for loaded state: Rejected — doesn't map GPU processes to
  specific models.

### 5. Co-Resident Model Metadata in Eval Results

**Context**: FR-010 requires eval result JSON to include metadata about other
models loaded during evaluation.

**Decision**: Add a `co_resident_models` field to the eval result JSON containing
a list of model keys that were loaded (besides the eval target) at the time of
evaluation. Use `get_loaded_models()` minus the target model key.

**Rationale**: Simple list of model keys is sufficient for reproducibility. Full
config details would be redundant (available via registry).

**Alternatives considered**:
- Include full model configs for co-resident models: Rejected — bloats result
  files, info is in models.toml.
- Skip co-resident tracking: Rejected — spec explicitly requires it (FR-010).

### 6. Constitution Principle III Amendment

**Context**: Principle III states "Only one FP16 engine may be loaded at a time."
This sprint enables multi-model serving.

**Decision**: Amend Principle III to replace the single-model constraint with a
deterministic VRAM budget requirement. The intent (prevent OOM) is preserved via
token budgets. Proposed wording change:

Current: "Only one FP16 engine may be loaded at a time. Loading a second model
MUST first unload the current one."

Proposed: "Multiple models may be co-resident when each declares a
`kv_cache_tokens` budget ensuring total VRAM fits within 32 GB. Fraction-based
allocation (without token budgets) still implies single-model operation."

**Rationale**: The single-model rule was a safety guard adopted during sprint 001
when there was no mechanism for deterministic multi-model allocation. Token
budgets provide equivalent safety with greater capability.

**Alternatives considered**:
- Keep constitution unchanged and document the exception: Rejected — would be a
  permanent known violation, undermining the constitution's authority.
- Remove VRAM discipline entirely: Rejected — OOM protection remains critical.

### 7. Appropriate KV Cache Token Budgets for 7B Models

**Context**: Need starting-point token budget values for models.toml entries to
enable multi-model serving.

**Decision**: Initial values will be determined empirically (P5 research story).
For planning purposes, reasonable starting estimates based on KV cache memory
formula:

- Per-token KV cache size ≈ `2 × num_layers × num_kv_heads × head_dim × dtype_bytes`
- For Llama 3.1 8B FP16: `2 × 32 × 8 × 128 × 2 = 128 KB/token`
- For FP8 quantized: roughly half, `~64 KB/token`
- 2048 tokens ≈ 256 MB (FP16) or 128 MB (FP8) — very conservative, leaves
  plenty of headroom for two models

These are estimates. Actual values depend on TRT-LLM's paging implementation
and overhead. The P5 story will benchmark systematically.

**Rationale**: Starting conservative (2048 tokens for batch_size=1) ensures
stability. Can be tuned upward based on benchmarks.

**Alternatives considered**:
- Use large token counts (32K+): Rejected — risks OOM with two models loaded.
- Calculate exact values from model architecture: Rejected — TRT-LLM's internal
  overhead makes theoretical calculations unreliable. Empirical testing needed.
