# POC Reference — Lessons Learned from trt-llm-poc

**Source**: [kenhia/trt-llm-poc](https://github.com/kenhia/trt-llm-poc)  
**Hardware**: NVIDIA RTX 5090, 32 GB VRAM, Ubuntu 24.04, Driver 595.58.03  
**TRT-LLM**: 0.19.0 (Triton 25.05 container)

---

## 1. Critical Architecture Lessons

### Build engines inside the Triton container, not the dev container

The TRT-LLM dev image (`release:1.3.0rc13`) bundles TRT-LLM 1.3.0rc13. The
Triton serving image (`25.05-trtllm-python-py3`) bundles TRT-LLM 0.19.0.
Engines built in the dev container **will not load** in the Triton serving
container. The "Failed to deserialize cuda engine" error is the symptom — it's
misleading because it also appears on OOM.

**Rule**: Always build engines inside the same container image that will serve
them.

### One engine at a time on 32 GB

FP16 engines are ~14–16 GB each. The RTX 5090's 32 GB can hold only one at a
time. The POC used EXPLICIT model-control mode with `just models-load/unload`
to swap pipelines at runtime.

FP8 quantization was originally planned to fit multiple engines (~8 GB each)
but was not implemented in the POC — all engines were FP16 for simplicity.

### Engine builds also need the full GPU

Stop the serving container (`docker compose down`) before building an engine.
Both the build and serving processes claim the full GPU.

---

## 2. Docker Configuration

### Images (pinned tags)

| Image | Purpose |
|-------|---------|
| `nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3` | Serving AND engine builds |
| `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` | Interactive dev only (NOT for builds) |

### Container Run Flags

| Flag | Value | Why |
|------|-------|-----|
| `--gpus all` | Required | GPU access |
| `--ipc=host` | Required | Shared-memory for tensor transfers |
| `--ulimit memlock=-1` | Required | Lock all GPU memory pages |
| `--ulimit stack=67108864` | 64 MB stack | Prevents deep call-chain overflows |
| `--shm-size=2g` | Compose alternative to `--ipc=host` | Increase if IPC errors |

### Ports

| Port | Protocol | Purpose |
|------|----------|---------|
| 8000 | HTTP | KServe v2 API — model load/unload, health, native inference |
| 8001 | gRPC | Not used in POC |
| 8002 | HTTP | Prometheus metrics |
| 9000 | HTTP | OpenAI-compatible `/v1/chat/completions` |

### Host Directory Layout

```
$TRTLLM_HOME/               # e.g. /ai/trtllm-poc
├── models/                  # downloaded HuggingFace weights
├── engines/                 # built TRT-LLM engine files
│   └── <model>/
│       ├── ckpt/            # intermediate checkpoint (deletable after build)
│       ├── rank0.engine     # engine binary
│       └── config.json      # engine metadata
├── model_repo/              # Triton pipeline dirs (config.pbtxt)
├── cache/                   # HF cache
├── logs/
├── scripts/                 # installed from repo
└── compose.yaml             # installed from repo
```

---

## 3. Engine Build Patterns

### Common trtllm-build Flags

```bash
trtllm-build \
  --checkpoint_dir <ckpt_dir> \
  --output_dir <engine_dir> \
  --gemm_plugin float16 \    # Required for correct operation
  --max_batch_size 4 \       # 1 for minimal, 4 for reasonable throughput
  --max_input_len 2048 \     # Conservative for 32 GB
  --max_seq_len 4096          # input + output tokens
```

### Converter Script Paths (inside Triton 25.05)

| Architecture | Converter |
|-------------|-----------|
| Qwen | `/app/examples/qwen/convert_checkpoint.py` |
| Llama | `/app/examples/llama/convert_checkpoint.py` |
| LLaVA vision | `/app/examples/multimodal/build_multimodal_engine.py` |

All converters take `--model_dir`, `--output_dir`, `--dtype float16`.

### HF Download Pattern

```bash
pip install -q 'huggingface_hub[hf_xet]'   # fast download support
huggingface-cli download <model-id> \
  --local-dir /workspace/trtllm/models/<local-name> \
  --token $HF_TOKEN                          # only for gated models
```

### VRAM Budget (FP16)

| Model | Engine Size | VRAM Loaded |
|-------|------------|-------------|
| Qwen2.5-Coder 7B | ~14 GB | ~14 GB |
| Llama 3.1 8B | ~16 GB | ~16 GB |
| LLaVA 1.5 7B (vision+LLM) | ~15 GB | ~15 GB |

---

## 4. Model Repository (Triton Pipeline Setup)

### Template Source Inside Container

```
/app/all_models/inflight_batcher_llm/  → text pipelines (preprocessing, tensorrt_llm,
                                          postprocessing, tensorrt_llm_bls, ensemble)
/app/all_models/multimodal/            → vision pipelines (multimodal_encoders, ensemble)
```

### Template Extraction

```bash
docker run --rm -v "${TMP}:/out" "${IMAGE}" \
  bash -c "cp -r /app/all_models/inflight_batcher_llm/. /out/"
```

### Template Variables — Full List

**Common variables** (apply to all configs):

| Variable | Default |
|----------|---------|
| `${triton_max_batch_size}` | `4` |
| `${max_queue_delay_microseconds}` | `0` |
| `${max_queue_size}` | `0` |
| `${decoupled_mode}` | `false` |
| `${triton_backend}` | `tensorrtllm` |
| `${logits_datatype}` | `TYPE_FP32` |
| `${encoder_input_features_data_type}` | `TYPE_FP16` |
| `${skip_special_tokens}` | `true` |
| `${postprocessing_instance_count}` | `1` |
| `${preprocessing_instance_count}` | `1` |
| `${batching_strategy}` | `inflight_fused_batching` |
| `${bls_instance_count}` | `1` |
| `${accumulate_tokens}` | `false` |
| `${tensorrt_llm_draft_model_name}` | *(empty)* |
| `${multimodal_encoders_name}` | *(empty)* |

**Per-pipeline variables**:

| Variable | Notes |
|----------|-------|
| `${engine_dir}` | Container path to engine dir |
| `${tokenizer_dir}` | Container path to HF model dir |
| `${multimodal_model_path}` | Vision engine dir (empty for text) |
| `${max_num_images}` | `1` |
| `${add_special_tokens}` | `true` |
| `${enable_kv_cache_reuse}` | `false` |
| `${tensorrt_llm_model_name}` | e.g., `tensorrt_llm_llama` |
| `${vision_engine_dir}` | Vision encoder path (vision only) |
| `${hf_model_path}` | HF model dir (vision only) |

> **Bug note**: The last four common variables (`bls_instance_count`,
> `accumulate_tokens`, `tensorrt_llm_draft_model_name`,
> `multimodal_encoders_name`) are NOT documented by NVIDIA. They were
> discovered by trial-and-error when Triton refused to parse the configs.

### Cross-References to Update Per Pipeline

1. `config.pbtxt` `name:` field → must match directory name
2. `ensemble_{X}/config.pbtxt` → `model_name:` refs need `_{X}` suffix
3. `tensorrt_llm_bls_{X}/config.pbtxt` → `tensorrt_llm_model_name` param
4. `tensorrt_llm_bls_{X}/1/model.py` → three hardcoded default model names
5. `tensorrt_llm_bls_{X}/1/lib/triton_decoder.py` → three hardcoded model names

---

## 5. Triton Serving

### EXPLICIT Model-Control Mode

Triton starts with NO models loaded. Models are loaded/unloaded via KServe v2
API on port 8000. This enables runtime VRAM management without container
restarts.

The stock `main.py` OpenAI frontend does NOT support EXPLICIT mode. The POC
used `triton_wrapper.py` to monkey-patch it in. Key patches:
- Inject `model_control_mode=EXPLICIT` into `tritonserver.Server.__init__`
- Catch `NotFoundError` for unloaded models so the frontend doesn't crash
- Refresh model metadata when models are loaded dynamically

### OpenAI Frontend Gotchas

1. **Chat template contamination**: `OPENAI_TOKENIZER` is global — one
   tokenizer/template for ALL models. Setting it to Qwen causes Qwen-style
   formatting in Llama responses.

2. **No per-model tokenizer**: The stock frontend has no way to switch
   chat templates based on which model is being called.

3. **No dynamic model discovery**: Model metadata is cached at init. Without
   the wrapper patches, newly loaded models are invisible.

4. **No vision support**: The stock frontend does not pass `image_url` to
   the Triton backend. LLaVA requires the native binary protocol.

### Model Load/Unload Order

**Load** (dependency order):
`preprocessing → tensorrt_llm → postprocessing → tensorrt_llm_bls → ensemble`

**Unload** (reverse):
`ensemble → tensorrt_llm_bls → postprocessing → tensorrt_llm → preprocessing`

---

## 6. Known Gotchas

| Issue | Symptom | Fix |
|-------|---------|-----|
| Engine built in wrong container | "Failed to deserialize cuda engine" | Build inside Triton container |
| OOM loading second model | Same error as above | Unload first model, check `nvidia-smi` |
| Unresolved `${...}` in config.pbtxt | "failed to poll from model repository" (HTTP 500) | Fill ALL template variables |
| Chat template contamination | Qwen formatting in Llama output | Per-model tokenizer needed (not in stock) |
| Vision via OpenAI endpoint | Triton drops image data | Use native binary protocol (port 8000) |
| Engine build + serving concurrently | OOM | `docker compose down` before builds |
| VRAM not freed after unload | `nvidia-smi` still shows usage | Wait ~10s for async release |

---

## 7. Decisions

| ADR | Decision | Rationale |
|-----|----------|-----------|
| 001 | Docker Compose over systemd | Lifecycle via `just` recipes, no files outside repo |
| 002 | OpenAI API over Triton native | Well-known JSON schema, simple `reqwest` + `serde` |
| 003 | Llama 3.1 8B + Qwen 7B + LLaVA 1.5 7B | LLaVA 1.6 unsupported; FP16 with explicit load/unload |
