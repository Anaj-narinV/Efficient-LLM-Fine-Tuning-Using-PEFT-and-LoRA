import { useEffect, useMemo, useState } from 'react';
import { AlertCircle, MessageSquare, Send } from 'lucide-react';
import { readJsonResponse } from '../lib/api.ts';
import { formatDomainLabel } from '../lib/domains.ts';
import type {
  EvalSnapshot,
  PromptTemplateName,
  TrainingJobRecord,
  WorkerStatusSummary,
} from '../types/studio.ts';

interface ChatTurn {
  id: string;
  prompt: string;
  tunedResponse: string;
  baseResponse: string | null;
  modelId: string;
  adapterId: string | null;
  promptTemplate: PromptTemplateName;
  source: string;
}

interface PlaygroundViewProps {
  jobs: TrainingJobRecord[];
  workerStatus: WorkerStatusSummary;
  evalSnapshot: EvalSnapshot;
  onOpenSettings: () => void;
}

export function PlaygroundView({
  jobs,
  workerStatus,
  evalSnapshot,
  onOpenSettings,
}: PlaygroundViewProps) {
  // Only live GPU-trained jobs with a persisted remote LoRA adapter can run in the Playground.
  // Excludes historical GPT-2 smoke-test snapshots (eval/results.md) to prevent adapter confusion.
  const runnableJobs = useMemo(() => {
    const live = jobs.filter(
      (j) =>
        j.status === 'completed' &&
        j.backendMode === 'remote_gpu_worker' &&
        Boolean(j.adapterId) &&
        j.adapterId !== 'outputs/smoke-test'
    );
    const qwenFirst = live.filter((j) => j.modelId === 'Qwen/Qwen2.5-1.5B-Instruct');
    const others = live.filter((j) => j.modelId !== 'Qwen/Qwen2.5-1.5B-Instruct');
    return [...qwenFirst, ...others];
  }, [jobs]);

  const [selectedJobId, setSelectedJobId] = useState<string>(runnableJobs[0]?.id ?? '');
  const [prompt, setPrompt] = useState('');
  const [compareBase, setCompareBase] = useState(true);
  const [maxNewTokens, setMaxNewTokens] = useState(256);
  const [temperature, setTemperature] = useState(0.7);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.1);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [selectedBaselineId, setSelectedBaselineId] = useState<number>(
    evalSnapshot.samples[0]?.id ?? 1
  );

  useEffect(() => {
    if (runnableJobs.length === 0) {
      if (selectedJobId !== '') setSelectedJobId('');
      return;
    }
    if (!runnableJobs.some((j) => j.id === selectedJobId)) {
      setSelectedJobId(runnableJobs[0].id);
    }
  }, [runnableJobs, selectedJobId]);

  const selectedJob = runnableJobs.find((j) => j.id === selectedJobId) ?? runnableJobs[0] ?? null;
  const activeSample =
    evalSnapshot.samples.find((s) => s.id === selectedBaselineId) ?? evalSnapshot.samples[0];

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    if (!prompt.trim()) return;
    if (!selectedJob) {
      setError(
        'No completed GPU fine-tuning job with a LoRA adapter is available yet. Complete a Qwen/Qwen2.5-1.5B-Instruct training job first.'
      );
      return;
    }

    setSending(true);
    setError(null);
    try {
      const res = await fetch('/api/studio/playground/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          instruction: prompt.trim(),
          jobId: selectedJob.id,
          modelId: selectedJob.modelId,
          promptTemplate: selectedJob.config.promptTemplate,
          compareBase,
          maxNewTokens,
          temperature,
          repetitionPenalty,
        }),
      });
      const data = await readJsonResponse<{
        available?: boolean;
        response?: string;
        baseResponse?: string | null;
        modelId?: string;
        adapterId?: string | null;
        promptTemplate?: 'alpaca' | 'chatml';
        source?: string;
        error?: string;
      }>(res, 'Unable to run inference with the selected LoRA adapter.');
      if (!res.ok || !data.available) {
        setError(
          data.error ||
            'Unable to run inference with the selected LoRA adapter. Check GPU worker status.'
        );
        return;
      }
      setTurns((prev) => [
        ...prev,
        {
          id: `${Date.now()}`,
          prompt: prompt.trim(),
          tunedResponse: data.response ?? '',
          baseResponse: data.baseResponse ?? null,
          modelId: data.modelId ?? selectedJob.modelId,
          adapterId: data.adapterId ?? selectedJob.adapterId,
          promptTemplate: data.promptTemplate ?? selectedJob.config.promptTemplate,
          source: data.source ?? 'gpu-worker',
        },
      ]);
      setPrompt('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference request failed');
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="glass-panel rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-xl font-semibold text-slate-50 tracking-tight">
              Model Playground
            </h2>
            <p className="text-xs text-slate-400">
              Select a completed GPU fine-tuned model to compare its LoRA adapter against the base model using the exact same prompt.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={selectedJob?.id ?? ''}
              onChange={(e) => setSelectedJobId(e.target.value)}
              aria-label="Select completed fine-tuned model"
              className="input-dark rounded-lg px-3 py-2 text-xs font-medium max-w-xs cursor-pointer"
            >
              {runnableJobs.length === 0 ? (
                <option value="">No live fine-tuned LoRA adapters yet</option>
              ) : (
                runnableJobs.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.projectName} · {formatDomainLabel(j.domain, j.customDomain)} ({j.modelId})
                  </option>
                ))
              )}
            </select>
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer whitespace-nowrap">
              <input
                type="checkbox"
                checked={compareBase}
                onChange={(e) => setCompareBase(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900"
              />
              Compare with base model
            </label>
          </div>
        </div>

        <div className="pt-4 border-t border-slate-800/70 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="text-slate-400">
            {selectedJob ? (
              <span className="font-mono text-slate-300">
                Domain: {formatDomainLabel(selectedJob.domain, selectedJob.customDomain)} · Adapter:{' '}
                {selectedJob.adapterId} · Template: {selectedJob.config.promptTemplate}
              </span>
            ) : (
              <span>
                No GPU-trained adapter selected (GPT-2 historical smoke baseline is excluded from live inference).
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-4 text-slate-300">
            <label className="inline-flex items-center gap-1.5">
              <span className="text-slate-400">Max tokens</span>
              <input
                type="number"
                min={16}
                max={2048}
                step={16}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value) || 256)}
                className="input-dark w-20 rounded-md px-2 py-1 text-xs font-mono tabular-nums"
              />
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span className="text-slate-400">Temperature</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="input-dark w-16 rounded-md px-2 py-1 text-xs font-mono tabular-nums"
              />
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span className="text-slate-400">Repetition penalty</span>
              <input
                type="number"
                min={1}
                max={2}
                step={0.05}
                value={repetitionPenalty}
                onChange={(e) => setRepetitionPenalty(Number(e.target.value) || 1.1)}
                className="input-dark w-16 rounded-md px-2 py-1 text-xs font-mono tabular-nums"
              />
            </label>
          </div>
        </div>
      </section>

      {!workerStatus.inferenceConfigured && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-100 p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 text-xs">
          <div className="flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold">Live inference backend not connected yet.</span>{' '}
              Configure an external GPU worker to generate live responses for your fine-tuned Qwen model.
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="btn-secondary text-xs font-medium px-3.5 py-1.5 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
          >
            Check Connection Settings
          </button>
        </div>
      )}

      {runnableJobs.length === 0 && (
        <div className="glass-subsurface rounded-xl p-4 text-xs text-slate-300 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-slate-100">
              No completed Qwen LoRA adapter available yet.
            </span>{' '}
            Launch and finish a training job on the external GPU worker first. The Repository Smoke Baseline (GPT-2) samples shown below are offline reference outputs from{' '}
            <span className="font-mono text-slate-200">eval/results.md</span> and are not confused with your Qwen2.5-1.5B-Instruct adapter.
          </div>
        </div>
      )}

      <section className="glass-panel rounded-2xl overflow-hidden flex flex-col">
        <div className="p-5 min-h-[260px] max-h-[440px] overflow-y-auto space-y-5 bg-[#060912]/45">
          {turns.length === 0 ? (
            <div className="h-52 flex flex-col items-center justify-center text-center space-y-2.5">
              <span className="w-11 h-11 rounded-xl bg-indigo-500/10 border border-indigo-400/20 flex items-center justify-center text-indigo-300">
                <MessageSquare className="w-5 h-5" />
              </span>
              <p className="text-sm font-medium text-slate-200">Ask your fine-tuned model anything</p>
              <p className="text-xs text-slate-400 max-w-md leading-relaxed">
                Enter an instruction below to query the live GPU worker. Fine-tuned and base responses share the exact same prompt template and generation settings.
              </p>
            </div>
          ) : (
            turns.map((turn) => (
              <div key={turn.id} className="space-y-3 view-enter">
                <div className="flex justify-end">
                  <div className="bg-gradient-to-br from-indigo-600 to-violet-600 text-white rounded-2xl rounded-tr-sm px-4 py-2.5 text-sm max-w-2xl shadow-lg">
                    {turn.prompt}
                  </div>
                </div>
                <div
                  className={`grid gap-3 ${
                    compareBase && turn.baseResponse !== null
                      ? 'grid-cols-1 md:grid-cols-2'
                      : 'grid-cols-1'
                  }`}
                >
                  <div className="rounded-xl border border-indigo-400/25 bg-indigo-500/[0.06] p-4 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-indigo-200">
                        Fine-Tuned Model ({turn.modelId})
                      </span>
                      <span className="font-mono text-[11px] text-slate-400 truncate max-w-[220px]">
                        {turn.promptTemplate} · {turn.adapterId ?? 'no adapter'}
                      </span>
                    </div>
                    <p className="text-sm text-slate-100 whitespace-pre-wrap leading-relaxed">
                      {turn.tunedResponse}
                    </p>
                  </div>
                  {compareBase && turn.baseResponse !== null && (
                    <div className="glass-subsurface rounded-xl p-4 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-semibold text-slate-300">
                          Base Model ({turn.modelId})
                        </span>
                        <span className="font-mono text-[11px] text-slate-400">
                          {turn.promptTemplate} · no LoRA
                        </span>
                      </div>
                      <p className="text-sm text-slate-300 whitespace-pre-wrap leading-relaxed">
                        {turn.baseResponse}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        {error && (
          <div className="mx-5 my-3 rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-200 p-3 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <form
          onSubmit={handleSend}
          className="p-4 border-t border-slate-800/70 bg-[#0A0F1D]/70 flex gap-3"
        >
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={
              selectedJob
                ? 'Type a prompt to test your fine-tuned model…'
                : 'Complete a GPU training job first to enable Playground inference…'
            }
            className="input-dark flex-1 rounded-lg px-3.5 py-2.5 text-sm"
          />
          <button
            type="submit"
            disabled={sending || !prompt.trim() || !selectedJob}
            className="btn-primary inline-flex items-center gap-2 disabled:opacity-40 text-sm font-medium px-4 py-2.5 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Send className="w-4 h-4" />
            {sending ? 'Generating…' : 'Send'}
          </button>
        </form>
      </section>

      <section className="glass-panel rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Verified Repository Comparison Samples (Held-Out Set)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Actual base vs. LoRA-tuned outputs recorded in the repository evaluation report ({evalSnapshot.generatedMeta})
            </p>
          </div>
          <select
            value={activeSample?.id ?? 1}
            onChange={(e) => setSelectedBaselineId(Number(e.target.value))}
            aria-label="Select held-out sample"
            className="input-dark rounded-lg px-3 py-1.5 text-xs max-w-xs cursor-pointer"
          >
            {evalSnapshot.samples.map((s) => (
              <option key={s.id} value={s.id}>
                Sample {s.id}: {s.instruction.slice(0, 56)}
              </option>
            ))}
          </select>
        </div>

        {activeSample && (
          <div className="space-y-3">
            <div className="glass-subsurface text-xs font-medium text-slate-200 rounded-lg p-3.5">
              Prompt: {activeSample.instruction}
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div className="glass-subsurface rounded-xl p-4 space-y-1.5">
                <div className="font-semibold text-slate-300">Base Model Output</div>
                <p className="text-slate-400 whitespace-pre-wrap leading-relaxed">
                  {activeSample.base}
                </p>
              </div>
              <div className="rounded-xl border border-indigo-400/25 bg-indigo-500/[0.06] p-4 space-y-1.5">
                <div className="font-semibold text-indigo-300">LoRA-Tuned Output</div>
                <p className="text-slate-100 whitespace-pre-wrap leading-relaxed">
                  {activeSample.tuned}
                </p>
              </div>
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.05] p-4 space-y-1.5">
                <div className="font-semibold text-emerald-300">Reference Answer</div>
                <p className="text-slate-200 whitespace-pre-wrap leading-relaxed">
                  {activeSample.reference}
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
