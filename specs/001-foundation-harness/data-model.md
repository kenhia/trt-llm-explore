# Data Model: Foundation Harness

**Feature**: 001-foundation-harness  
**Date**: 2026-05-05

## Entities

### ModelVariant

A specific configuration of a model for engine building and serving. Defined in `models.toml` under `[models.<key>]`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `key` | string | Yes (implicit from TOML key) | Unique identifier, e.g., `llama-3.1-8b-fp16` |
| `hf_repo` | string | Yes | HuggingFace repository ID, e.g., `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `gated` | boolean | Yes | Whether model requires `HF_TOKEN` for download |
| `architecture` | string | Yes | Architecture key selecting converter script. Values: `llama`, `qwen`, `llava` |
| `dtype` | string | Yes | Data type for conversion. Values: `float16` |
| `quant` | string | Yes | Quantization method. Values: `none`, `fp8`, `int8_sq`, `int4_awq` |
| `quantize_args` | string | No | Extra args for quantization (only when `quant != "none"`) |
| `max_batch_size` | integer | Yes | Max batch size for engine build |
| `max_input_len` | integer | Yes | Max input token length |
| `max_seq_len` | integer | Yes | Max total sequence length (input + output) |
| `expected_vram_gb` | integer | Yes | Expected VRAM usage in GB when loaded |
| `capabilities` | array of string | Yes | Capability tags: `chat`, `code`, `vision` |

**Validation rules**:
- `key` must be non-empty, contain only `[a-z0-9._-]`
- `architecture` must be one of the known values
- `max_seq_len >= max_input_len`
- `expected_vram_gb > 0 and <= 32`
- `quant = "none"` implies `quantize_args` is absent or empty
- `capabilities` must be non-empty

**Relationships**: A ModelVariant produces one Engine and one set of ModelRepo pipeline directories.

### Engine

A compiled TRT-LLM engine binary produced from a ModelVariant.

| Field | Type | Location |
|-------|------|----------|
| `rank0.engine` | binary file | `$TRTLLM_HOME/engines/<model-key>/rank0.engine` |
| `config.json` | JSON file | `$TRTLLM_HOME/engines/<model-key>/config.json` (TRT-LLM generated) |
| `ckpt/` | directory | `$TRTLLM_HOME/engines/<model-key>/ckpt/` (intermediate, deletable) |

**State transitions**: Not built → Building → Built / Build failed

### BuildMetadata

Provenance record for a built engine. JSON sidecar file.

| Field | Type | Description |
|-------|------|-------------|
| `model_key` | string | Registry key this engine was built from |
| `container_image` | string | Full Docker image tag used for build |
| `build_timestamp` | string | ISO 8601 timestamp |
| `trtllm_build_flags` | array of string | Flags passed to `trtllm-build` |
| `converter_script` | string | Container path to converter script used |
| `source_checkpoint` | string | Path to HF weights used |
| `registry_snapshot` | object | Copy of the registry entry at build time |

**Location**: `$TRTLLM_HOME/engines/<model-key>/build_metadata.json`

### ModelRepo

A set of five Triton pipeline directories for a specific model variant.

| Directory | Purpose |
|-----------|---------|
| `preprocessing_{key}` | Tokenization |
| `tensorrt_llm_{key}` | Engine inference |
| `postprocessing_{key}` | Detokenization |
| `tensorrt_llm_bls_{key}` | Business logic sequencing |
| `ensemble_{key}` | End-to-end pipeline orchestration |

**Location**: `$TRTLLM_HOME/model_repo/`

Each directory contains:
- `config.pbtxt` — Triton model configuration
- `1/` — Model version directory (with `model.py` for BLS)

**State transitions**: Not set up → Setting up → Ready / Setup failed

**Validation**: Post-setup scan confirms zero `${...}` tokens remain.

### EvalResult

Per-run latency measurement output.

| Field | Type | Description |
|-------|------|-------------|
| `model_key` | string | Which model was evaluated |
| `timestamp` | string | ISO 8601 timestamp of eval run |
| `engine_metadata` | object | Subset of BuildMetadata for traceability |
| `prompts` | array of PromptResult | Per-prompt results |
| `aggregate` | AggregateStats | Summary statistics |

**Location**: `results/<model-key>/<timestamp>.json`

### PromptResult

Per-prompt timing record within an EvalResult.

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | string | The input prompt text |
| `response` | string | Model's response text |
| `response_time_ms` | float | Total response time in milliseconds |
| `token_count` | integer | Number of tokens in the response |
| `tokens_per_second` | float | Response tokens / response time |

### AggregateStats

Summary statistics across all prompts in an eval run.

| Field | Type | Description |
|-------|------|-------------|
| `num_prompts` | integer | Total prompts evaluated |
| `mean_response_time_ms` | float | Mean response time |
| `p50_response_time_ms` | float | Median response time |
| `p95_response_time_ms` | float | 95th percentile |
| `p99_response_time_ms` | float | 99th percentile |
| `overall_tokens_per_second` | float | Total tokens / total time |
