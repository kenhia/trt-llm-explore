# Quickstart: Model Breadth

**Date**: 2026-05-08  
**Prerequisites**: Sprint 1 (foundation) and Sprint 2 (quantization) complete.
Triton container available. `$TRTLLM_HOME` set. `just` installed.

---

## 1. Add a New Model Architecture

Edit `models.toml` to add a new model entry:

```toml
[models.mistral-7b-fp16]
hf_repo = "mistralai/Mistral-7B-Instruct-v0.3"
gated = false
architecture = "llama"      # Mistral uses the llama converter
dtype = "float16"
quant = "none"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 14
capabilities = ["chat"]
```

Verify it parses:

```bash
just list
```

## 2. Build an Engine

```bash
just build mistral-7b-fp16
```

This downloads weights (if needed), converts the checkpoint, and builds
the TRT-LLM engine — all inside the Triton container.

## 3. Set Up Model Repository

```bash
just setup mistral-7b-fp16
```

## 4. Load and Test

```bash
just up
just load mistral-7b-fp16
just chat mistral-7b-fp16
```

## 5. Run Latency Eval (with VRAM profiling)

```bash
just eval-latency mistral-7b-fp16
```

The result JSON now includes `vram_profile` with baseline, loaded, and peak
measurements.

## 6. Run Throughput Eval

```bash
just eval-throughput mistral-7b-fp16
```

This sends concurrent requests at concurrency levels 1, 2, and 4, recording
requests/second and latency percentiles at each level.

## 7. Compare Across Architectures

```bash
just compare llama-3_1-8b-fp16 mistral-7b-fp16 phi-3_5-mini-fp16
```

Generates a Markdown comparison report with latency, throughput, and VRAM
sections.

---

## New Model Entries (Sprint 3)

| Key | Architecture | Notes |
|-----|-------------|-------|
| `mistral-7b-fp16` | llama | Mistral uses llama converter |
| `phi-3_5-mini-fp16` | phi | New converter path added |
| `qwen2_5-coder-7b-fp8` | qwen | FP8 variant of existing Qwen |

All three can be added by editing `models.toml` — no code changes for
Mistral or Qwen FP8. Phi requires adding `"phi"` to `CONVERTER_PATHS`
in `src/common.py`.
