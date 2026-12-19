# AI Fine-Tuning Studio — External Cloud GPU Worker

Standalone CUDA GPU FastAPI service for real **Qwen/Qwen2.5-1.5B-Instruct** 4-bit NF4 QLoRA training (`bitsandbytes` + `peft` + `transformers`), held-out evaluation (NLL, perplexity, ROUGE-1/2/L), and live base vs. fine-tuned inference.

## Files

- `gpu_worker.py` — FastAPI server implementing `/health`, `/jobs/train`, `/jobs/{job_id}`, `/jobs/{job_id}/logs`, `/jobs/{job_id}/cancel`, and `/generate` with constant-time Bearer token auth.
- `train.py` — 4-bit NF4 QLoRA & LoRA training loop with cooperative cancellation and per-step loss reporting.
- `evaluate.py` — Held-out response-only NLL, perplexity, and ROUGE-1/2/L evaluation comparing base vs. tuned models.
- `inference.py` — Thread-safe cached model + LoRA adapter inference.
- `common.py` — ChatML / Alpaca prompt builders, `-100` response-only label masking, padding collator.
- `rouge.py` — Dependency-free ROUGE-1/2/L scoring.
- `requirements.txt` — Python ML & FastAPI dependencies.
- `Dockerfile` — CUDA 12.4 container image for cloud GPU deployment (RunPod, Lambda, Vast.ai, GCP L4/A100, AWS g5/g6).

## Environment Variables

### On the GPU Worker Host

| Variable | Required | Description |
| --- | --- | --- |
| `GPU_WORKER_API_KEY` | Yes (prod) | Secret Bearer token required in `Authorization: Bearer <token>` on every endpoint. |
| `WORKER_OUTPUT_DIR` | No | Directory for persisted job state and LoRA adapters (default: `/data/outputs` in Docker, `worker/outputs` locally). |
| `HF_HOME` | No | Hugging Face model cache directory (mount persistent volume so Qwen2.5-1.5B weights aren't re-downloaded). |
| `HF_TOKEN` | No | Hugging Face access token if pulling gated models. |
| `GPU_WORKER_ALLOW_UNAUTHENTICATED` | No | Set to `true` **only** for local trusted testing without `GPU_WORKER_API_KEY`. |

### On the AI Fine-Tuning Studio Web App (`server.ts`)

| Variable | Required | Description |
| --- | --- | --- |
| `GPU_WORKER_URL` | Yes (for training) | Public HTTPS URL of this FastAPI GPU worker (e.g. `https://gpu-worker.yourdomain.com`). |
| `GPU_WORKER_API_KEY` | Yes (when key set on worker) | Must match `GPU_WORKER_API_KEY` on the GPU worker. |
| `INFERENCE_BASE_URL` | No | Optional fallback OpenAI-compatible `/chat/completions` base URL used **only** when `GPU_WORKER_URL` is unset. |
| `INFERENCE_API_KEY` | No | Bearer key for `INFERENCE_BASE_URL`. |
| `JUDGE_API_KEY` / `JUDGE_BASE_URL` / `JUDGE_MODEL` | No | Optional LLM-as-judge evaluation credentials. |

## Deployment

### Option 1: Docker on Cloud GPU Server (Recommended)

```bash
cd worker
docker build -t studio-gpu-worker:latest .

docker run -d \
  --name studio-gpu-worker \
  --gpus all \
  -p 8000:8000 \
  -e GPU_WORKER_API_KEY="replace-with-strong-random-secret" \
  -v $(pwd)/worker-data:/data \
  studio-gpu-worker:latest
```

Verify health from the GPU host:

```bash
curl -H "Authorization: Bearer replace-with-strong-random-secret" http://127.0.0.1:8000/health
```

### Option 2: Direct Uvicorn on a CUDA VM

```bash
cd worker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GPU_WORKER_API_KEY="replace-with-strong-random-secret"
uvicorn gpu_worker:app --host 0.0.0.0 --port 8000
```

Place an HTTPS reverse proxy (Caddy, Nginx, Cloudflare Tunnel, or RunPod proxy) in front of port `8000`, then set `GPU_WORKER_URL` and `GPU_WORKER_API_KEY` in the AI Fine-Tuning Studio web server environment and restart the app.
