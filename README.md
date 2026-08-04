# Paper Summarizer - Redesign (Separate llama.cpp Services)

Redesign of the paper summarization application that runs **DeepSeek-OCR-2 GGUF** (OCR)
and **Gemma 3/4 GGUF** (summarization) as two independent `llama-server` containers using
the official `ghcr.io/ggml-org/llama.cpp:server-cuda` image. The application image no
longer compiles `llama.cpp`; it is a small FastAPI service that talks to the two inference
servers over HTTP.

## Architecture

```
                      +-------------------------------+
                      |   llama-server (CUDA)         |
   +-----------+      |   DeepSeek-OCR-2 + mmproj    |      +----------------------+
   |  Frontend |      |   host 8080 -> 8080          |      |  FastAPI app         |
   |  (browser)| <--+ |   /v1/chat/completions       |      |  - PDF upload        |
   +-----------+    |  +-------------------------------+     |  - PDF -> page images|
                    |                                       |  - OCR call per page  |
                    |  http://deepseek:8080                 |  - Gemma summary call |
                    +------------------------------------>  |  - JSON response      |
                                                            +----------------------+
                                                              |        |
                                                              | http://gemma:8080
                                                              v
                                                    +-------------------------------+
                                                    |   llama-server (CUDA)         |
                                                    |   Gemma 3/4B Q8_0            |
                                                    |   host 8081 -> 8080           |
                                                    |   /v1/chat/completions        |
                                                    +-------------------------------+
```

Two separate `llama-server` containers share a read-only mount of the model directory.
The FastAPI app never touches CUDA or model weights.

## Project Structure

```
redesign/
    app.py               # FastAPI service (PDF -> images -> OCR -> summarization)
    Dockerfile           # App image (Python, no llama.cpp build)
    entrypoint.sh        # Waits for model servers, then starts uvicorn
    requirements.txt
    docker-compose.yml   # deepseek + gemma + app
    .dockerignore
    README.md
models/                  # shared model dir (relative to repo root)
    deepseek-ocr-2/
        deepseek-ocr-2-bf16.gguf
        mmproj-deepseek-ocr-2-bf16.gguf
    gemma/
        gemma-3-4b-it-Q8_0.gguf
```

## Prerequisites

- NVIDIA driver that supports the CUDA version in the `server-cuda` image (CUDA 12).
- Docker with GPU support: install `nvidia-container-toolkit`, then
  `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
- `docker compose` (v2 plugin).
- Model weights downloaded into `models/`:

```bash
mkdir -p models/deepseek-ocr-2 models/gemma
hf download sabafallah/DeepSeek-OCR-2-GGUF \
  --include "deepseek-ocr-2-bf16.gguf" \
  --include "mmproj-deepseek-ocr-2-bf16.gguf" \
  --local-dir models/deepseek-ocr-2
hf download unsloth/gemma-3-4b-it-GGUF \
  --include "gemma-3-4b-it-Q8_0.gguf" \
  --local-dir models/gemma
```

## Startup

```bash
cd redesign
docker compose build
docker compose up -d
docker compose logs -f
```

Startup order: the app container's `entrypoint.sh` polls `/health` on both model servers
until they respond, then starts uvicorn. There is no need for the app to be up before the
servers have finished loading the models.

## Services and Networking

| Service    | Image                                      | Host port | Container port | Internal URL                |
|------------|--------------------------------------------|-----------|----------------|-----------------------------|
| `deepseek` | `ghcr.io/ggml-org/llama.cpp:server-cuda`   | 8080      | 8080           | `http://deepseek:8080`      |
| `gemma`    | `ghcr.io/ggml-org/llama.cpp:server-cuda`   | 8081      | 8080           | `http://gemma:8080`         |
| `app`      | built from `./Dockerfile`                  | 8000      | 8000           | `http://app:8000`           |

The FastAPI service resolves the OCR server at `http://deepseek:8080` and the Gemma server
at `http://gemma:8080` via Docker's default bridge network (DNS resolves service names).
Host ports 8080/8081/8000 are only for debugging from the host; the internal network is
used between containers.

### Model server flags

- DeepSeek-OCR-2: `-m deepseek-ocr-2-bf16.gguf --mmproj mmproj-deepseek-ocr-2-bf16.gguf --chat-template deepseek-ocr --no-jinja`
- Gemma: plain `-m gemma-3-4b-it-Q8_0.gguf`
- `-ngl 99` offloads all layers to GPU; adjust if VRAM is insufficient.

## Environment Variables (app service)

| Variable                 | Default                | Description                          |
|--------------------------|------------------------|--------------------------------------|
| `DEEPSEEK_OCR_BASE_URL`  | `http://deepseek:8080` | OCR llama-server base URL            |
| `GEMMA_BASE_URL`         | `http://gemma:8080`    | Gemma llama-server base URL          |
| `OCR_MAX_TOKENS`         | `2048`                 | Max tokens per OCR page              |
| `GEMMA_MAX_TOKENS`       | `4096`                 | Max tokens for the summary           |
| `OCR_TIMEOUT`            | `600`                  | Per-page OCR request timeout (s)     |
| `GEMMA_TIMEOUT`          | `600`                  | Summary request timeout (s)          |
| `PDF_DPI`                | `200`                  | Rasterization DPI for PDF pages      |
| `APP_HOST` / `APP_PORT`  | `0.0.0.0` / `8000`     | uvicorn bind address / port          |

## API

### GET /health

Reports app status and whether each model server is reachable.

### POST /summarize

Multipart upload with a `file` field (PDF). Returns JSON:

```json
{
  "pages": 12,
  "page_images": ["data:image/png;base64,..."],
  "ocr_markdown": "...",
  "summary": "..."
}
```

```bash
curl -X POST -F "file=@paper.pdf" http://localhost:8000/summarize
```

## Calling the OCR server directly (OpenAI-compatible)

The OCR server exposes `/v1/chat/completions`. A multimodal request with the image before
the text prompt:

```bash
IMG=$(base64 -w0 page.png)
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$IMG\"}},
        {\"type\": \"text\", \"text\": \"<|grounding|>Convert the document to markdown.\"}
      ]
    }],
    \"temperature\": 0,
    \"max_tokens\": 2048
  }"
```

llama.cpp accepts the `data:image/png;base64,` data-URI prefix (shown above) or a plain
`<base64-image>` string for the `url` field.

## Deployment Best Practices

- Keep model servers on separate GPU reservations (`deploy.resources`) so one OOM does not
  take down the other; `count: all` gives each its own GPU on multi-GPU hosts.
- Run `deepseek` and `gemma` on a GPU, `app` on CPU only; the app image has no CUDA
  runtime, so it can run on any node or a cluster scheduler.
- Put models on a fast local NVMe mount and bind them read-only (`:ro`) so servers cannot
  modify weights.
- Pre-download images and models before going to production; pin the `server-cuda` image
  to a specific build tag (e.g. `bXXXX-server-cuda`) for reproducible inference behavior.
- Add an ingress/reverse proxy in front of the app for TLS and rate limiting; do not expose
  ports 8080/8081 to the public internet.
- Use the entrypoint health-gate instead of `depends_on` alone so the app starts only when
  models are actually loaded (`/health` returns 503 while the model is loading).
- Log and alert on llama-server restarts; VRAM allocation failures are the most common
  cause of instability.
- Tune `-c` (context) and `--flash-attn` to the smallest values your documents require to
  keep VRAM headroom for the OCR batch and the Gemma context window.

## Why separate services instead of compiling llama.cpp in the app image

- **Independent model updates**: swap DeepSeek-OCR-2 or Gemma weights (or the llama.cpp
  image itself) without rebuilding, redeploying, or restarting the application.
- **Smaller application image**: the app image is a slim Python base with the FastAPI
  dependencies; model weights and CUDA runtimes are not baked in, so image builds are fast
  and CI cycles are short.
- **Easier maintenance**: each container has a single responsibility and matches the
  upstream llama.cpp image conventions; scaling or replacing the Gemma model later does not
  touch OCR code paths.
- **No CUDA build/linker issues**: the official image ships tested CUDA binaries. You avoid
  `nvcc`/CMake version drift, missing `libcuda.so` stubs, cuBLAS/link errors, long compile
  times, and GPU-architecture mismatches that plague in-image builds.
- **Resource isolation and independent scaling**: an OCR job exhausting VRAM does not
  crash the summarizer; you can also run multiple Gemma replicas behind a load balancer.
