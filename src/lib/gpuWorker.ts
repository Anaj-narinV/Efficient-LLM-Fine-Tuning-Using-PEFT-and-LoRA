import type { GpuWorkerHealthDetails, WorkerStatusSummary } from '../types/studio.ts';
import type { SeedTask } from './prepareData.ts';

export type { GpuWorkerHealthDetails, WorkerStatusSummary };

export class GpuWorkerRequestError extends Error {
  public readonly statusCode: number;

  constructor(statusCode: number, message: string) {
    super(message);
    this.name = 'GpuWorkerRequestError';
    this.statusCode = statusCode;
  }
}

export interface RemoteTrainPayload {
  projectId: string;
  projectName: string;
  modelId: string;
  trainTasks: SeedTask[];
  testTasks: SeedTask[];
  config: {
    loraR: number;
    loraAlpha: number;
    loraDropout: number;
    lr: number;
    epochs: number;
    batchSize: number;
    maxSeqLength: number;
    gradAccum: number;
    precision: 'bf16' | 'fp16' | 'fp32';
    quantization: '4bit-nf4' | '8bit' | 'none';
    promptTemplate: 'alpaca' | 'chatml';
  };
}

export interface RemoteJobSnapshot {
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  progressPct: number | null;
  lossHistory: Array<{ step: number; loss: number }>;
  evalMetrics: {
    baseNll?: number;
    basePpl?: number;
    tunedNll?: number;
    tunedPpl?: number;
    rouge1?: number;
    rouge2?: number;
    rougeL?: number;
  } | null;
  logs: string[];
  errorMessage: string | null;
  startedAt: string | null;
  completedAt: string | null;
  adapterId?: string | null;
}

function getWorkerConfig() {
  const url = process.env.GPU_WORKER_URL?.trim() || '';
  const apiKey = process.env.GPU_WORKER_API_KEY?.trim() || '';
  return { url: url.replace(/\/$/, ''), apiKey };
}

function buildAuthHeaders(apiKey: string, includeJson = false): Record<string, string> {
  const headers: Record<string, string> = {};
  if (includeJson) headers['Content-Type'] = 'application/json';
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
  return headers;
}

function maskUrl(url: string): string {
  try {
    const parsed = new URL(url);
    return `${parsed.protocol}//${parsed.host}`;
  } catch {
    return 'configured';
  }
}

async function readWorkerErrorDetail(res: Response): Promise<string> {
  const text = await res.text().catch(() => '');
  if (!text) return res.statusText || `HTTP ${res.status}`;
  try {
    const parsed = JSON.parse(text) as { detail?: unknown; error?: unknown; message?: unknown };
    const candidate = parsed.detail ?? parsed.error ?? parsed.message;
    if (typeof candidate === 'string' && candidate.trim()) return candidate.trim();
  } catch {
    // plain text fallback
  }
  if (/<!doctype\s+html|<html[\s>]/i.test(text)) {
    const titleMatch = text.match(/<title[^>]*>([^<]+)<\/title>/i);
    const title = titleMatch?.[1]?.replace(/\s+/g, ' ').trim();
    if (res.status === 530) {
      return 'Cloudflare tunnel returned HTTP 530 (external GPU worker offline or unreachable).';
    }
    return title
      ? `External GPU worker returned an HTML error page (HTTP ${res.status}: ${title}).`
      : `External GPU worker returned an HTML error page (HTTP ${res.status}).`;
  }
  return text.replace(/\s+/g, ' ').trim().slice(0, 300);
}

function toWorkerRequestError(err: unknown, action: string): GpuWorkerRequestError {
  if (err instanceof GpuWorkerRequestError) return err;
  const name = err instanceof Error ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err);
  if (name === 'TimeoutError' || name === 'AbortError' || /timed out|timeout/i.test(msg)) {
    return new GpuWorkerRequestError(504, `GPU worker request timed out while ${action}.`);
  }
  return new GpuWorkerRequestError(
    502,
    `Unable to reach external GPU worker while ${action} (${msg}).`
  );
}

export async function getWorkerStatus(): Promise<WorkerStatusSummary> {
  const { url, apiKey } = getWorkerConfig();
  const inferenceConfigured = Boolean(
    url || (process.env.INFERENCE_BASE_URL?.trim() && process.env.INFERENCE_API_KEY?.trim())
  );
  const judgeConfigured = Boolean(process.env.JUDGE_API_KEY?.trim());

  if (!url) {
    return {
      gpuWorkerConfigured: false,
      gpuWorkerReachable: false,
      gpuWorkerUrlMasked: null,
      gpuWorkerMessage:
        'External cloud GPU worker is not connected yet. Set GPU_WORKER_URL and GPU_WORKER_API_KEY on the server to run real Qwen2.5-1.5B LoRA training.',
      gpuDetails: null,
      inferenceConfigured,
      judgeConfigured,
    };
  }

  try {
    const res = await fetch(`${url}/health`, {
      headers: buildAuthHeaders(apiKey),
      signal: AbortSignal.timeout(4000),
    });

    if (!res.ok) {
      const detail = await readWorkerErrorDetail(res);
      const authHint =
        res.status === 401
          ? 'Verify GPU_WORKER_API_KEY matches the worker Bearer token.'
          : res.status === 503
            ? 'Check GPU_WORKER_API_KEY configuration on the GPU worker.'
            : 'Check worker logs or GPU_WORKER_URL.';
      return {
        gpuWorkerConfigured: true,
        gpuWorkerReachable: false,
        gpuWorkerUrlMasked: maskUrl(url),
        gpuWorkerMessage: `GPU worker /health returned HTTP ${res.status} (${detail}). ${authHint}`,
        gpuDetails: null,
        inferenceConfigured,
        judgeConfigured,
      };
    }

    const payload = (await res.json().catch(() => ({}))) as {
      status?: string;
      cuda?: boolean;
      device_name?: string | null;
      vram_total_gb?: number | null;
      vram_free_gb?: number | null;
      active_jobs?: number;
      auth_required?: boolean;
    };

    const gpuDetails: GpuWorkerHealthDetails = {
      status: typeof payload.status === 'string' ? payload.status : 'ok',
      cuda: Boolean(payload.cuda),
      deviceName: typeof payload.device_name === 'string' ? payload.device_name : null,
      vramTotalGb: typeof payload.vram_total_gb === 'number' ? payload.vram_total_gb : null,
      vramFreeGb: typeof payload.vram_free_gb === 'number' ? payload.vram_free_gb : null,
      activeJobs: typeof payload.active_jobs === 'number' ? payload.active_jobs : 0,
      authRequired: Boolean(payload.auth_required),
    };

    const hardwareSummary = gpuDetails.cuda
      ? `Connected to ${gpuDetails.deviceName ?? 'CUDA GPU'}${
          gpuDetails.vramFreeGb !== null && gpuDetails.vramTotalGb !== null
            ? ` (${gpuDetails.vramFreeGb} / ${gpuDetails.vramTotalGb} GB VRAM free)`
            : ''
        } · ${gpuDetails.activeJobs} active job(s).`
      : `Connected to GPU worker (${gpuDetails.activeJobs} active job(s); CUDA unavailable — CPU fallback).`;

    return {
      gpuWorkerConfigured: true,
      gpuWorkerReachable: true,
      gpuWorkerUrlMasked: maskUrl(url),
      gpuWorkerMessage: hardwareSummary,
      gpuDetails,
      inferenceConfigured,
      judgeConfigured,
    };
  } catch (err) {
    const reqErr = toWorkerRequestError(err, 'checking GPU worker health');
    return {
      gpuWorkerConfigured: true,
      gpuWorkerReachable: false,
      gpuWorkerUrlMasked: maskUrl(url),
      gpuWorkerMessage: reqErr.message,
      gpuDetails: null,
      inferenceConfigured,
      judgeConfigured,
    };
  }
}

export async function dispatchRemoteTraining(
  payload: RemoteTrainPayload
): Promise<
  | { connected: true; remoteJobId: string; initialSnapshot: RemoteJobSnapshot }
  | { connected: false; message: string }
> {
  const { url, apiKey } = getWorkerConfig();
  if (!url) {
    return {
      connected: false,
      message:
        'External cloud GPU worker is not connected (GPU_WORKER_URL is unset). Real Qwen2.5-1.5B LoRA training requires a GPU worker; no fake metrics or simulated progress were generated.',
    };
  }

  try {
    const res = await fetch(`${url}/jobs/train`, {
      method: 'POST',
      headers: buildAuthHeaders(apiKey, true),
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(15000),
    });

    if (!res.ok) {
      const detail = await readWorkerErrorDetail(res);
      const mappedStatus = res.status >= 500 ? 502 : res.status;
      throw new GpuWorkerRequestError(
        mappedStatus,
        `GPU worker rejected training job (HTTP ${res.status}): ${detail}`
      );
    }

    const data = (await res.json()) as {
      job_id?: string;
      status?: 'queued' | 'running' | 'completed' | 'failed';
      logs?: string[];
      started_at?: string | null;
    };

    if (!data.job_id) {
      throw new GpuWorkerRequestError(
        502,
        'GPU worker returned an invalid response without a job_id.'
      );
    }

    return {
      connected: true,
      remoteJobId: data.job_id,
      initialSnapshot: {
        status: data.status ?? 'queued',
        progressPct: 0,
        lossHistory: [],
        evalMetrics: null,
        logs: data.logs ?? [`Dispatched job ${data.job_id} to cloud GPU worker (${maskUrl(url)}).`],
        errorMessage: null,
        startedAt: data.started_at ?? new Date().toISOString(),
        completedAt: null,
      },
    };
  } catch (err) {
    throw toWorkerRequestError(err, 'submitting training job');
  }
}

export async function fetchRemoteJobStatus(remoteJobId: string): Promise<RemoteJobSnapshot | null> {
  const { url, apiKey } = getWorkerConfig();
  if (!url) return null;

  try {
    const res = await fetch(`${url}/jobs/${encodeURIComponent(remoteJobId)}`, {
      headers: buildAuthHeaders(apiKey),
      signal: AbortSignal.timeout(8000),
    });

    if (!res.ok) {
      const detail = await readWorkerErrorDetail(res);
      throw new GpuWorkerRequestError(
        res.status >= 500 ? 502 : res.status,
        `GPU worker status check failed (HTTP ${res.status}): ${detail}`
      );
    }

    const data = (await res.json()) as {
      status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
      progress_pct?: number | null;
      loss_history?: Array<{ step: number; loss: number }>;
      eval_metrics?: RemoteJobSnapshot['evalMetrics'];
      logs?: string[];
      error_message?: string | null;
      started_at?: string | null;
      completed_at?: string | null;
      adapter_id?: string | null;
    };

    return {
      status: data.status,
      progressPct: data.progress_pct ?? null,
      lossHistory: data.loss_history ?? [],
      evalMetrics: data.eval_metrics ?? null,
      logs: data.logs ?? [],
      errorMessage: data.error_message ?? null,
      startedAt: data.started_at ?? null,
      completedAt: data.completed_at ?? null,
      adapterId: data.adapter_id ?? null,
    };
  } catch (err) {
    throw toWorkerRequestError(err, 'fetching training job status');
  }
}

export async function fetchRemoteJobLogs(
  remoteJobId: string,
  offset = 0
): Promise<{ logs: string[]; total: number; status: string } | null> {
  const { url, apiKey } = getWorkerConfig();
  if (!url) return null;

  try {
    const res = await fetch(
      `${url}/jobs/${encodeURIComponent(remoteJobId)}/logs?offset=${Math.max(0, offset)}`,
      {
        headers: buildAuthHeaders(apiKey),
        signal: AbortSignal.timeout(8000),
      }
    );

    if (!res.ok) {
      const detail = await readWorkerErrorDetail(res);
      throw new GpuWorkerRequestError(
        res.status >= 500 ? 502 : res.status,
        `GPU worker log fetch failed (HTTP ${res.status}): ${detail}`
      );
    }
    return (await res.json()) as { logs: string[]; total: number; status: string };
  } catch (err) {
    throw toWorkerRequestError(err, 'fetching training logs');
  }
}

export async function cancelRemoteJob(
  remoteJobId: string
): Promise<{ cancelled: boolean; status: string; message?: string }> {
  const { url, apiKey } = getWorkerConfig();
  if (!url) {
    return {
      cancelled: false,
      status: 'worker_not_configured',
      message: 'External GPU worker is not connected (GPU_WORKER_URL unset).',
    };
  }

  try {
    const res = await fetch(`${url}/jobs/${encodeURIComponent(remoteJobId)}/cancel`, {
      method: 'POST',
      headers: buildAuthHeaders(apiKey),
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) {
      const detail = await readWorkerErrorDetail(res);
      throw new GpuWorkerRequestError(
        res.status >= 500 ? 502 : res.status,
        `GPU worker cancel failed (HTTP ${res.status}): ${detail}`
      );
    }
    const data = (await res.json()) as { status: string; message?: string };
    return {
      cancelled: true,
      status: data.status,
      message: data.message,
    };
  } catch (err) {
    throw toWorkerRequestError(err, 'cancelling training job');
  }
}

export async function callInferenceBackend(params: {
  instruction: string;
  modelId: string;
  adapterId: string | null;
  promptTemplate: 'alpaca' | 'chatml';
  maxNewTokens: number;
  temperature: number;
  topP: number;
  repetitionPenalty?: number;
  compareBase?: boolean;
}): Promise<
  | {
      available: true;
      response: string;
      baseResponse?: string | null;
      adapterDir?: string | null;
      promptTemplate?: 'alpaca' | 'chatml';
      source: string;
    }
  | { available: false; reason: string; statusCode?: number }
> {
  const repetitionPenalty = params.repetitionPenalty ?? 1.1;
  const compareBase = params.compareBase ?? true;
  const { url, apiKey } = getWorkerConfig();

  if (url) {
    try {
      const res = await fetch(`${url}/generate`, {
        method: 'POST',
        headers: buildAuthHeaders(apiKey, true),
        body: JSON.stringify({
          instruction: params.instruction,
          model_id: params.modelId,
          adapter_dir: params.adapterId,
          prompt_template: params.promptTemplate,
          max_new_tokens: params.maxNewTokens,
          temperature: params.temperature,
          top_p: params.topP,
          repetition_penalty: repetitionPenalty,
          compare_base: compareBase,
        }),
        signal: AbortSignal.timeout(90000),
      });
      if (!res.ok) {
        const detail = await readWorkerErrorDetail(res);
        return {
          available: false,
          statusCode: res.status >= 500 ? 502 : res.status,
          reason: `GPU worker inference returned HTTP ${res.status}: ${detail}`,
        };
      }
      const data = (await res.json()) as {
        response: string;
        base_response?: string | null;
        adapter_dir?: string | null;
        prompt_template?: 'alpaca' | 'chatml';
      };
      return {
        available: true,
        response: data.response,
        baseResponse: data.base_response ?? null,
        adapterDir: data.adapter_dir ?? params.adapterId,
        promptTemplate: data.prompt_template ?? params.promptTemplate,
        source: 'gpu-worker',
      };
    } catch (err) {
      const reqErr = toWorkerRequestError(err, 'running model inference');
      return {
        available: false,
        statusCode: reqErr.statusCode,
        reason: reqErr.message,
      };
    }
  }

  const infBase = process.env.INFERENCE_BASE_URL?.trim();
  const infKey = process.env.INFERENCE_API_KEY?.trim();
  if (infBase && infKey) {
    if (params.adapterId) {
      return {
        available: false,
        statusCode: 503,
        reason:
          'GPU_WORKER_URL is unset. Fallback INFERENCE_BASE_URL cannot load local LoRA adapters; connect the external GPU worker to run fine-tuned adapter inference.',
      };
    }
    try {
      const res = await fetch(`${infBase.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${infKey}`,
        },
        body: JSON.stringify({
          model: params.modelId,
          messages: [{ role: 'user', content: params.instruction }],
          max_tokens: params.maxNewTokens,
          temperature: params.temperature,
          top_p: params.topP,
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!res.ok) {
        return {
          available: false,
          statusCode: res.status >= 500 ? 502 : res.status,
          reason: `Inference endpoint returned HTTP ${res.status}.`,
        };
      }
      const data = (await res.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      const content = data.choices?.[0]?.message?.content?.trim();
      if (!content) {
        return {
          available: false,
          statusCode: 502,
          reason: 'Inference endpoint returned an empty response.',
        };
      }
      return {
        available: true,
        response: content,
        baseResponse: null,
        adapterDir: null,
        promptTemplate: params.promptTemplate,
        source: 'openai-compatible-endpoint',
      };
    } catch (err) {
      return {
        available: false,
        statusCode: 502,
        reason: `Inference request failed: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  return {
    available: false,
    statusCode: 503,
    reason:
      'No live GPU worker or inference endpoint is connected yet (GPU_WORKER_URL / INFERENCE_BASE_URL unset). Connect a GPU worker in Advanced Settings to run real model inference.',
  };
}
