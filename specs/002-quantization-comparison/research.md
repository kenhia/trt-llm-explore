# Research: Quantization & Comparison

**Feature**: 002-quantization-comparison  
**Date**: 2026-05-06  
**Status**: Complete

## R1: FP8 Quantization Workflow in TRT-LLM 0.19.0

**Decision**: Use unified `/app/examples/quantization/quantize.py` with
CNN DailyMail calibration dataset.

**Rationale**: The Triton 25.05 container includes a single, architecture-
agnostic `quantize.py` that uses NVIDIA ModelOpt internally. It replaces
the per-architecture `convert_checkpoint.py` entirely for quantized builds.
Calibration is required (512 samples by default) to determine per-tensor
activation scaling factors.

**Workflow**:

1. Download HF weights → `$TRTLLM_HOME/models/<model>/`
2. Run `quantize.py` → produces quantized checkpoint (`.safetensors` + `config.json`)
3. Run `trtllm-build --checkpoint_dir <quantized_ckpt>` → produces `rank0.engine`

**Key arguments**:

```bash
python /app/examples/quantization/quantize.py \
    --model_dir /workspace/trtllm/models/<model> \
    --dtype float16 \
    --qformat fp8 \
    --kv_cache_dtype fp8 \
    --output_dir /workspace/trtllm/engines/<key>/ckpt \
    --calib_size 512 \
    --tp_size 1
```

**Important**: `quantize.py` replaces `convert_checkpoint.py` for quantized
models. Do NOT run both — `quantize.py` handles conversion + quantization in
one step.

**Alternatives considered**:
- Per-architecture quantize scripts: Don't exist; unified script only
- Pre-quantized HF checkpoints: Available but less flexible; we want to
  control quantization parameters from the registry

---

## R2: INT4 AWQ Support

**Decision**: Fully supported via the same `quantize.py` with
`--qformat int4_awq`.

**Rationale**: AWQ ("Activation-aware Weight Quantization") IS supported
in TRT-LLM 0.19.0 for Llama and Qwen architectures. Contrary to the
original spec assumption, AWQ **does require calibration data** — it uses
a small dataset (32 samples typical) to compute per-channel re-scaling
factors that minimize quantization error.

**Key arguments**:

```bash
python /app/examples/quantization/quantize.py \
    --model_dir /workspace/trtllm/models/<model> \
    --dtype float16 \
    --qformat int4_awq \
    --awq_block_size 128 \
    --output_dir /workspace/trtllm/engines/<key>/ckpt \
    --calib_size 32
```

**VRAM expectations** (7-8B models):

| Format | Weight Size | Expected Loaded VRAM |
|--------|-------------|---------------------|
| FP16 | ~14-16 GB | ~14-16 GB |
| FP8 | ~7-8 GB | ~8-9 GB (with FP8 KV cache) |
| INT4 AWQ | ~3.5-4 GB | ~5-6 GB (with FP16 KV cache) |

**Correction to spec**: FR-002 and FR-009 stated AWQ is "weight-only without
calibration data." Both FP8 and AWQ use `quantize.py` with calibration; AWQ
just uses fewer samples (32 vs 512).

**Alternatives considered**:
- Pre-quantized AutoAWQ HF models: Supported via `convert_checkpoint.py` but
  inconsistent with registry-driven approach
- GPTQ: Also supported (`--qformat int4_gptq`) but AWQ is generally faster
  for inference

---

## R3: Evaluation Metrics & Measurement

**Decision**: Measure total response time, approximate token throughput,
and VRAM delta. Use 30-50 prompts per suite with 2-3 warmup prompts.

**Rationale**:

| Metric | Method | Notes |
|--------|--------|-------|
| Total response time | `time.perf_counter()` around HTTP request | Already implemented in Sprint 1 |
| Tokens/second | response_tokens / response_time | Approximate token count |
| p50/p95/p99 latency | `statistics` module over prompt results | Need ≥30 prompts for stable p95 |
| VRAM usage | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` | Measure before/after model load |
| TTFT | Not measurable without streaming | KServe `/generate` is non-streaming |

**Token counting**: Use whitespace split (existing approach). Adding
`transformers` dependency for exact tokenization adds complexity for ~25%
accuracy improvement — not worth it per Principle VII (Simplicity).

**Warmup**: Discard first 2-3 prompts from statistics. LLM inference has
warm-up effects (CUDA kernel compilation, KV cache allocation).

**Prompt count**: 30 prompts minimum per suite for meaningful p95 values.
Current `latency.001.json` has 10 prompts — new suites should target 30+.

**Alternatives considered**:
- pynvml for VRAM: More accurate but adds a dependency and complexity
- Streaming for TTFT: Would require switching to SSE — future enhancement
- transformers tokenizer: Exact but heavyweight; whitespace split is adequate

---

## R4: Container Path Verification

**Decision**: Paths confirmed for implementation.

| Resource | Path |
|----------|------|
| Unified quantize script | `/app/examples/quantization/quantize.py` |
| Llama converter (FP16 only) | `/app/examples/llama/convert_checkpoint.py` |
| Qwen converter (FP16 only) | `/app/examples/qwen/convert_checkpoint.py` |
| ModelOpt toolkit | `/usr/local/lib/python3.12/dist-packages/modelopt/` |
| Calibration dataset | Downloaded from HF at runtime (`cnn_dailymail`) |

**Unknowns requiring container inspection at implementation time**:
- Whether `quantize.py`'s `requirements.txt` is pre-satisfied in the
  Triton container (likely yes, since ModelOpt is installed)
- RTX 5090 (Blackwell SM100) FP8 support validation (should work — SM100
  supports FP8 natively)
- Qwen + AWQ combination (likely works since quantize.py is arch-agnostic)

---

## R5: Build Pipeline Design

**Decision**: Extend `src/build.py` with a quantization step that runs
between download and `trtllm-build`. The registry `quant` field determines
which path to take.

**Flow**:

```
quant == "none":
  download → convert_checkpoint.py → trtllm-build

quant == "fp8" or "int4_awq":
  download → quantize.py (replaces converter) → trtllm-build
```

**Registry fields needed**:
- `quant`: `"none"` | `"fp8"` | `"int4_awq"` (already exists)
- `quantize_args`: Extra flags for quantize.py (already exists)
- `calib_size`: Optional override for calibration sample count (NEW)

**Alternatives considered**:
- Separate build scripts per quant type: Violates DRY; the unified
  quantize.py already handles all types
- Running converter then quantizer: Wrong — quantize.py replaces converter
