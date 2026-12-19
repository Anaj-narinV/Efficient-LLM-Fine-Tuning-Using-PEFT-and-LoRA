"""External Cloud GPU Worker for AI Fine-Tuning Studio (FastAPI + PEFT + Transformers).

Integrates the modular ML scripts in this directory (`train.py`, `evaluate.py`,
`inference.py`, `common.py`, `rouge.py`) and exposes the exact HTTP contract consumed
by the AI Fine-Tuning Studio backend (`src/lib/gpuWorker.ts`).
"""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

# Ensure local modules (common.py, rouge.py, train.py, evaluate.py, inference.py) resolve
# whether launched via `uvicorn gpu_worker:app` or `uvicorn worker.gpu_worker:app`.
WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

import torch
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from evaluate import evaluate_adapter
from inference import AdapterValidationError, generate_comparison, validate_adapter_dir
from train import JobCancelledError, run_lora_training

app = FastAPI(
    title="AI Fine-Tuning Studio GPU Worker",
    version="1.0.0",
    description="External CUDA GPU worker executing Qwen2.5-1.5B-Instruct 4-bit NF4 QLoRA training, held-out evaluation, and inference.",
)

OUTPUT_ROOT = Path(os.environ.get("WORKER_OUTPUT_DIR", str(WORKER_DIR / "outputs"))).resolve()
JOBS_DIR = OUTPUT_ROOT / "jobs"
ADAPTERS_DIR = OUTPUT_ROOT / "adapters"
API_KEY = os.environ.get("GPU_WORKER_API_KEY", "").strip()
ALLOW_UNAUTH = os.environ.get("GPU_WORKER_ALLOW_UNAUTHENTICATED", "false").lower() == "true"

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
CANCEL_EVENTS: dict[str, threading.Event] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_auth(authorization: str | None) -> None:
    if not API_KEY:
        if ALLOW_UNAUTH:
            return
        raise HTTPException(
            status_code=503,
            detail="GPU_WORKER_API_KEY is not configured on the worker (set GPU_WORKER_API_KEY or GPU_WORKER_ALLOW_UNAUTHENTICATED=true for local dev).",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authorization token")
    token = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid worker API key")


def _persist_job(job_id: str) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        snapshot = dict(job)
    (JOBS_DIR / f"{job_id}.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )


def _load_persisted_jobs() -> None:
    if not JOBS_DIR.exists():
        return
    for path in JOBS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            job_id = data.get("job_id") or path.stem
            if data.get("status") in ("queued", "running"):
                data["status"] = "failed"
                data["error_message"] = "Worker restarted before job finished."
                data["completed_at"] = data.get("completed_at") or _now_iso()
                data.setdefault("logs", []).append(
                    "Worker process restarted while job was active; marked as failed."
                )
            JOBS[job_id] = data
        except Exception:
            continue


_load_persisted_jobs()


class TaskItem(BaseModel):
    instruction: str = Field(..., min_length=1)
    input: str = ""
    response: str = Field(..., min_length=1)


class TrainConfigPayload(BaseModel):
    loraR: int = Field(default=16, ge=1, le=256)
    loraAlpha: int = Field(default=32, ge=1, le=512)
    loraDropout: float = Field(default=0.05, ge=0.0, le=0.5)
    lr: float = Field(default=2e-4, gt=0.0, le=1.0)
    epochs: int = Field(default=3, ge=1, le=50)
    batchSize: int = Field(default=2, ge=1, le=64)
    maxSeqLength: int = Field(default=1024, ge=64, le=8192)
    gradAccum: int = Field(default=8, ge=1, le=128)
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    quantization: Literal["4bit-nf4", "8bit", "none"] = "4bit-nf4"
    promptTemplate: Literal["alpaca", "chatml"] = "chatml"


class TrainJobRequest(BaseModel):
    projectId: str = Field(..., min_length=1)
    projectName: str = Field(..., min_length=1)
    modelId: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", min_length=1)
    trainTasks: list[TaskItem] = Field(..., min_length=1)
    testTasks: list[TaskItem] = Field(default_factory=list)
    config: TrainConfigPayload


class GenerateRequest(BaseModel):
    instruction: str = Field(..., min_length=1)
    model_id: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", min_length=1)
    adapter_dir: str | None = None
    prompt_template: Literal["alpaca", "chatml"] = "chatml"
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    compare_base: bool = False


def _append_log(job_id: str, line: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["logs"].append(f"[{stamp}] {line}")
    _persist_job(job_id)


def _record_step_loss(job_id: str, step: int, total_steps: int, loss: float) -> None:
    loss_val = round(float(loss), 4)
    pct = min(90, max(1, int((step / max(1, total_steps)) * 90)))
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["loss_history"].append({"step": step, "loss": loss_val})
        job["progress_pct"] = pct
        job["logs"].append(f"[{stamp}] Step {step}/{total_steps} — train_loss: {loss_val}")
    _persist_job(job_id)


def _execute_job(job_id: str, req: TrainJobRequest, cancel_event: threading.Event) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = _now_iso()
    _persist_job(job_id)

    adapter_dir = ADAPTERS_DIR / f"{req.projectId}-{job_id}"

    try:
        train_dicts = [t.model_dump() for t in req.trainTasks]
        test_dicts = [t.model_dump() for t in req.testTasks]

        run_lora_training(
            model_id=req.modelId,
            train_tasks=train_dicts,
            test_tasks=test_dicts,
            output_dir=adapter_dir,
            lora_r=req.config.loraR,
            lora_alpha=req.config.loraAlpha,
            lora_dropout=req.config.loraDropout,
            lr=req.config.lr,
            epochs=req.config.epochs,
            batch_size=req.config.batchSize,
            max_seq_length=req.config.maxSeqLength,
            grad_accum=req.config.gradAccum,
            precision=req.config.precision,
            quantization=req.config.quantization,
            prompt_template=req.config.promptTemplate,
            cancel_event=cancel_event,
            on_log=lambda msg: _append_log(job_id, msg),
            on_step_loss=lambda step, total, loss: _record_step_loss(
                job_id, step, total, loss
            ),
        )

        if cancel_event.is_set():
            raise JobCancelledError("Training cancelled before evaluation.")

        eval_metrics: dict[str, Any] = {}
        if test_dicts:
            _append_log(
                job_id,
                f"Running held-out evaluation on {len(test_dicts)} test records (Base vs. Tuned NLL/PPL & ROUGE)...",
            )
            with JOBS_LOCK:
                JOBS[job_id]["progress_pct"] = 94
            _persist_job(job_id)

            eval_metrics = evaluate_adapter(
                model_id=req.modelId,
                adapter_dir=adapter_dir,
                test_tasks=test_dicts,
                max_seq_length=req.config.maxSeqLength,
                prompt_template=req.config.promptTemplate,
                precision=req.config.precision,
                quantization=req.config.quantization,
            )
            _append_log(job_id, f"Held-out evaluation complete: {json.dumps(eval_metrics)}")

        with JOBS_LOCK:
            job = JOBS[job_id]
            job["eval_metrics"] = eval_metrics or None
            job["adapter_id"] = str(adapter_dir)
            job["progress_pct"] = 100
            job["status"] = "completed"
            job["completed_at"] = _now_iso()
        _append_log(job_id, f"Job completed successfully. Adapter ID: {adapter_dir}")
    except JobCancelledError as exc:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "cancelled"
            job["error_message"] = str(exc)
            job["completed_at"] = _now_iso()
        _append_log(job_id, f"Job cancelled: {exc}")
    except Exception as exc:  # noqa: BLE001
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "failed"
            job["error_message"] = str(exc)
            job["completed_at"] = _now_iso()
        _append_log(job_id, f"ERROR: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/health")
def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    has_cuda = torch.cuda.is_available()
    device_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None

    if has_cuda:
        device_name = torch.cuda.get_device_name(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        vram_total_gb = round(total_bytes / (1024**3), 2)
        vram_free_gb = round(free_bytes / (1024**3), 2)

    with JOBS_LOCK:
        active_jobs = sum(
            1 for j in JOBS.values() if j.get("status") in ("queued", "running")
        )

    return {
        "status": "ok",
        "cuda": has_cuda,
        "device_name": device_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "active_jobs": active_jobs,
        "auth_required": bool(API_KEY),
    }


@app.post("/jobs/train")
def start_job(
    req: TrainJobRequest, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    job_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    initial_log = (
        f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
        f"Queued real training job {job_id} for {req.modelId} "
        f"({len(req.trainTasks)} train / {len(req.testTasks)} test records)."
    )

    with JOBS_LOCK:
        CANCEL_EVENTS[job_id] = cancel_event
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress_pct": 0,
            "loss_history": [],
            "eval_metrics": None,
            "logs": [initial_log],
            "error_message": None,
            "started_at": None,
            "completed_at": None,
            "adapter_id": None,
        }
    _persist_job(job_id)

    thread = threading.Thread(
        target=_execute_job, args=(job_id, req, cancel_event), daemon=True
    )
    thread.start()
    return {
        "job_id": job_id,
        "status": "queued",
        "logs": [initial_log],
    }


@app.get("/jobs/{job_id}")
def get_job(
    job_id: str, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.get("/jobs/{job_id}/logs")
def get_job_logs(
    job_id: str,
    offset: int = Query(default=0, ge=0),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        all_logs: list[str] = job.get("logs", [])
        return {
            "job_id": job_id,
            "status": job.get("status", "unknown"),
            "logs": all_logs[offset:],
            "total": len(all_logs),
        }


@app.post("/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        current_status = job.get("status")
        if current_status in ("completed", "failed", "cancelled"):
            return {
                "job_id": job_id,
                "status": current_status,
                "message": f"Job is already {current_status}.",
            }
        ev = CANCEL_EVENTS.get(job_id)
        if ev:
            ev.set()
        if current_status == "queued":
            job["status"] = "cancelled"
            job["error_message"] = "Cancelled while queued."
            job["completed_at"] = _now_iso()
            message = "Queued job cancelled immediately."
        else:
            message = "Cancellation signal sent; worker will stop after current step."
    _append_log(job_id, message)
    return {
        "job_id": job_id,
        "status": JOBS[job_id]["status"],
        "message": message,
    }


@app.post("/generate")
def generate(
    req: GenerateRequest, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    try:
        adapter_path: str | None = None
        if req.adapter_dir:
            validated = validate_adapter_dir(req.adapter_dir, req.model_id)
            adapter_path = str(validated)

        tuned_resp, base_resp = generate_comparison(
            model_id=req.model_id,
            adapter_dir=adapter_path,
            instruction=req.instruction,
            prompt_template=req.prompt_template,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            compare_base=req.compare_base,
        )

        return {
            "response": tuned_resp,
            "base_response": base_resp,
            "model_id": req.model_id,
            "adapter_dir": adapter_path,
            "prompt_template": req.prompt_template,
        }
    except AdapterValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
