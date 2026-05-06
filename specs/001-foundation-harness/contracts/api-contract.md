# External API Contracts

**Feature**: 001-foundation-harness

The harness consumes (not exposes) these external APIs. Documented here for contract testing and reference.

## Triton KServe v2 API (port 8000)

Used for model load/unload and health checks.

### Load Model

```
POST http://localhost:8000/v2/repository/models/{model_name}/load
Content-Type: application/json
{}
```

**Response**: 200 OK (empty body on success), 400/404 on error

### Unload Model

```
POST http://localhost:8000/v2/repository/models/{model_name}/unload
Content-Type: application/json
{}
```

**Response**: 200 OK (empty body on success)

### Model Ready Check

```
GET http://localhost:8000/v2/models/{model_name}/ready
```

**Response**: 200 OK if ready, 404 if not loaded

### Server Health

```
GET http://localhost:8000/v2/health/ready
```

**Response**: 200 OK if server is ready

## OpenAI-Compatible Chat API (port 9000)

Used by CLI chat and latency evaluation.

### Chat Completion

```
POST http://localhost:9000/v1/chat/completions
Content-Type: application/json

{
  "model": "ensemble_llama-3.1-8b-fp16",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello"}
  ],
  "stream": true,
  "temperature": 0.7
}
```

**Streaming response**: SSE stream of `ChatCompletionChunk` objects.  
**Non-streaming response**: Single `ChatCompletion` JSON object.

### Model Naming Convention

The `model` field in chat requests uses the **ensemble** pipeline name:
`ensemble_{model-key}` (e.g., `ensemble_llama-3.1-8b-fp16`).

## Load/Unload Order Contract

**Load** (dependency order — each must be READY before the next):
1. `preprocessing_{key}`
2. `tensorrt_llm_{key}`
3. `postprocessing_{key}`
4. `tensorrt_llm_bls_{key}`
5. `ensemble_{key}`

**Unload** (reverse order):
1. `ensemble_{key}`
2. `tensorrt_llm_bls_{key}`
3. `postprocessing_{key}`
4. `tensorrt_llm_{key}`
5. `preprocessing_{key}`
