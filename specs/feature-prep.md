# Feature Prep: TRT-LLM Model Exploration Harness

**Project**: trt-llm-explore  
**Hardware**: NVIDIA RTX 5090, 32 GB VRAM (fixed)  
**Prior art**: [kenhia/trt-llm-poc](https://github.com/kenhia/trt-llm-poc) — see [poc-reference.md](poc-reference.md)

---

## Purpose

A reusable test harness for downloading, building, and evaluating TRT-LLM
models on a single RTX 5090. The primary goal is to compare output quality,
latency, and VRAM usage across different models and quantization levels to
inform production model selection.

Unlike the POC (which proved TRT-LLM works end-to-end), this project is
designed for longevity — it will continue to be useful as new models are
released and need to be evaluated against existing baselines.

---

## Core Capabilities

### 1. Model Registry (config-driven)

A declarative registry (TOML or YAML) defines each model variant the harness
can build and test. Each entry specifies everything needed to go from
HuggingFace weights to a running TRT-LLM engine:

```toml
[models.llama-3.1-8b-fp16]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true                        # requires HF_TOKEN
architecture = "llama"              # selects converter script
dtype = "float16"
quant = "none"                      # none | fp8 | int8_sq | int4_awq
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 16               # for budget planning
capabilities = ["chat"]             # chat | code | vision

[models.llama-3.1-8b-fp8]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
quantize_args = "--qformat fp8 --kv_cache_dtype fp8"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 9
capabilities = ["chat"]
```

**Key design points**:
- Same HF model can appear multiple times with different quant settings
- `architecture` selects the converter script path
- `capabilities` tag enables filtering ("show me all chat models")
- `expected_vram_gb` enables budget planning before building

### 2. Build Pipeline

Parameterized engine builds driven by the registry:

```
just build llama-3.1-8b-fp16    # build a specific variant
just build-all                   # build everything in registry
```

Directory layout:
```
$TRTLLM_HOME/engines/<model-key>/
├── ckpt/
├── rank0.engine
└── config.json
```

The build pipeline should:
- Download HF weights if not already present
- Convert checkpoint using the architecture-appropriate script
- Run `trtllm-build` with registry-specified flags
- Record build metadata (image tag, build time, flags used)
- Handle quantization calibration when `quant != "none"`

### 3. Model Repository Auto-Setup

Automated Triton pipeline directory creation from templates:

```
just setup <model-key>    # create model_repo dirs for one variant
```

This replaces the manual `setup-model-repo.sh` from the POC. Key
improvements over the POC approach:
- All template variables handled in one pass (no more undocumented vars)
- Cross-references updated programmatically
- Idempotent — safe to re-run
- Validation step confirms no unresolved `${...}` remain

### 4. Interactive CLI Chat

A simple terminal-based prompt-response loop for ad-hoc testing against
any loaded model:

```
just chat                        # chat with the currently loaded model
just chat llama-3.1-8b-fp16     # load model (if needed) and chat
```

Features:
- Prompt → response loop with conversation history
- System commands: `/exit`, `/clear` (reset history), `/model` (show current)
- Multi-line input support (for pasting code/prompts)
- Configurable system prompt
- Response timing displayed per turn
- Clean output (no JSON wrapping or template artifacts)

**Implementation language**: Python is the most practical choice here — the
Triton container already has Python, `requests`, and tokenizers available.
A standalone script with no external deps beyond `requests`.

### 5. Evaluation Framework

Standardized benchmarks for cross-model comparison:

```
just eval llama-3.1-8b-fp16     # run eval suite against one model
just eval-compare fp16 fp8      # compare two quantization levels
```

**Evaluation dimensions**:

| Dimension | Method |
|-----------|--------|
| Latency | Time-to-first-token (TTFT), tokens/second, total response time |
| Throughput | Requests/second at various batch sizes |
| VRAM | Peak usage during inference (`nvidia-smi`) |
| Quality | Standardized prompt suite with expected-output scoring |
| Accuracy | Perplexity on reference text (optional, stretch goal) |

**Prompt suites** (per capability):

- **Chat**: multi-turn conversations, instruction following, reasoning
- **Code**: function generation, bug fixing, code explanation
- **Vision**: image description accuracy (requires reference images)

### 6. Result Storage & Comparison

Structured result output for tracking across models and runs:

```
results/
├── llama-3.1-8b-fp16/
│   ├── 2026-05-05T12:00:00.json   # eval run
│   └── 2026-05-06T09:30:00.json   # re-run after config change
├── llama-3.1-8b-fp8/
│   └── ...
└── comparison-2026-05-05.md        # generated comparison report
```

Each result file records:
- Model key, build metadata, engine config
- Per-prompt results (response text, latency, tokens)
- Aggregate statistics (mean/p50/p95/p99 latency, throughput)
- VRAM snapshot

Comparison report: side-by-side table of metrics across selected models.

---

## Shared Infrastructure

Both this project and the POC share `$TRTLLM_HOME` (`/ai/trtllm-poc` or
renamed). The new project does NOT need to rebuild engines that already exist
— it can reference them from the shared directory.

| Resource | Shared? | Notes |
|----------|---------|-------|
| `$TRTLLM_HOME/models/` | Yes | HF weights, reused across projects |
| `$TRTLLM_HOME/engines/` | Yes | Built engines, keyed by model name |
| `$TRTLLM_HOME/model_repo/` | Yes | Triton pipeline dirs |
| Docker images | Yes | Same NGC images |
| `compose.yaml` | No | New project has its own |
| Scripts | No | Rewritten for the harness |

---

## Technology Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Engine builds | `just` recipes → Docker | Same pattern as POC, proven |
| Model registry | TOML | Simple, human-readable, easy to diff |
| CLI chat | Python | Available in container, no deps needed |
| Eval framework | Python | Timing, HTTP calls, JSON output |
| Result storage | JSON files | Simple, git-trackable, scriptable |
| Comparison reports | Generated Markdown | Readable, diffable |
| Serving | Triton 25.05 (same image) | Proven in POC |
| Build container | Triton 25.05 (same image) | Engines must match serving container |

---

## Scope Boundaries

**In scope**:
- Config-driven model registry
- Parameterized engine builds with quantization support
- Automated model_repo setup
- Interactive CLI chat for ad-hoc testing
- Evaluation framework with latency/VRAM/quality metrics
- Result storage and comparison reporting
- Text models (chat, code) at minimum

**Likely in scope (but not required for initial sprint)**:
- Vision model support (LLaVA, Qwen2-VL when supported)
- FP8 quantization calibration
- Batch throughput testing
- Automated model download

**Out of scope**:
- Production serving infrastructure
- Multi-GPU / multi-node
- Fine-tuning or training
- Web UI (terminal only)

---

## Open Questions

1. **Registry format**: TOML vs YAML? TOML is simpler and more explicit;
   YAML allows more complex structures. Leaning TOML.

2. **Quantization calibration**: FP8 requires a calibration dataset and
   `quantize.py`. How much infrastructure do we need for this in sprint 1?
   Recommendation: defer to sprint 2, build FP16-only first.

3. **Result scoring**: How to score output quality beyond manual review?
   Options: reference-match (exact/fuzzy), LLM-as-judge (use a loaded model
   to score another model's output), human rating. Recommend starting with
   manual review + latency metrics.

4. **Model repo naming**: The POC used `_qwen`, `_llama`, `_vision` suffixes.
   With many model variants, should we use the full model key as suffix
   (e.g., `ensemble_llama-3.1-8b-fp16`)? Or use a short hash?

5. **Shared `$TRTLLM_HOME`**: Should the new project use the same
   `$TRTLLM_HOME` as the POC, or create a new one? Using the same one avoids
   re-downloading ~50 GB of weights. Recommendation: share it, use distinct
   engine directory names.

---

## Suggested Sprint Plan

### Sprint 1: Foundation
- Project structure, model registry, justfile
- Build pipeline for one model (Llama 3.1 8B FP16 — already built)
- Model repo auto-setup
- CLI chat (prompt-response loop with `/exit`, `/clear`, `/model`)
- Basic eval: latency timing per request

### Sprint 2: Quantization & Comparison
- FP8 quantization support in build pipeline
- INT4 AWQ support (if available in TRT-LLM 0.19.0)
- Eval framework with prompt suites
- Result storage (JSON)
- Comparison report generation

### Sprint 3: Breadth
- Additional models (Qwen, Mistral, Phi, etc.)
- Vision model support
- Throughput testing (concurrent requests)
- VRAM profiling integration
