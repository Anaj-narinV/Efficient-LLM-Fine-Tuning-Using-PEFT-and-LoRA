import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Clock,
  Cpu,
  RefreshCw,
  Server,
  XCircle,
} from 'lucide-react';
import { computeMovingAverage, parseJobLogTelemetry } from '../lib/analytics.ts';
import { formatDomainLabel } from '../lib/domains.ts';
import {
  formatDateTime,
  formatJobStatusLabel,
  type TrainingJobRecord,
  type WorkerStatusSummary,
} from '../types/studio.ts';
import { LossLineChart } from './InteractiveCharts.tsx';

interface MonitorViewProps {
  jobs: TrainingJobRecord[];
  selectedJobId: string | null;
  workerStatus: WorkerStatusSummary;
  onSelectJob: (jobId: string) => void;
  onRefreshJob: (jobId: string) => Promise<void>;
  onRefreshLogs: (jobId: string, offset: number) => Promise<void>;
  onCancelJob: (jobId: string) => Promise<void>;
  onRefreshWorkerHealth: () => Promise<void>;
  onStartNewProject: () => void;
}

export function MonitorView({
  jobs,
  selectedJobId,
  workerStatus,
  onSelectJob,
  onRefreshJob,
  onRefreshLogs,
  onCancelJob,
  onRefreshWorkerHealth,
  onStartNewProject,
}: MonitorViewProps) {
  const activeJob = jobs.find((j) => j.id === selectedJobId) ?? jobs[0] ?? null;
  const [pollError, setPollError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [showMovingAvg, setShowMovingAvg] = useState(true);

  const parsedLog = useMemo(
    () => (activeJob ? parseJobLogTelemetry(activeJob) : null),
    [activeJob]
  );

  const smoothedLoss = useMemo(
    () => (activeJob ? computeMovingAverage(activeJob.lossHistory, 5) : []),
    [activeJob]
  );

  const syncActiveJob = useCallback(
    async (job: TrainingJobRecord) => {
      try {
        await Promise.all([onRefreshJob(job.id), onRefreshLogs(job.id, job.logs.length)]);
        setPollError(null);
      } catch (err) {
        setPollError(err instanceof Error ? err.message : 'Unable to reach GPU worker');
      }
    },
    [onRefreshJob, onRefreshLogs]
  );

  useEffect(() => {
    setPollError(null);
  }, [activeJob?.id]);

  useEffect(() => {
    if (!activeJob) return;
    if (activeJob.status !== 'queued' && activeJob.status !== 'running') return;
    const timer = setInterval(() => {
      void syncActiveJob(activeJob);
    }, 3000);
    return () => clearInterval(timer);
  }, [activeJob, syncActiveJob]);

  async function handleManualRefresh() {
    if (!activeJob) return;
    setRefreshing(true);
    try {
      await Promise.all([syncActiveJob(activeJob), onRefreshWorkerHealth()]);
    } catch (err) {
      setPollError(err instanceof Error ? err.message : 'Refresh failed');
    } finally {
      setRefreshing(false);
    }
  }

  async function handleHealthCheck() {
    setCheckingHealth(true);
    try {
      await onRefreshWorkerHealth();
      setPollError(null);
    } catch (err) {
      setPollError(err instanceof Error ? err.message : 'GPU worker health check failed');
    } finally {
      setCheckingHealth(false);
    }
  }

  async function handleCancel() {
    if (!activeJob) return;
    setCancelling(true);
    try {
      await onCancelJob(activeJob.id);
      setPollError(null);
    } catch (err) {
      setPollError(err instanceof Error ? err.message : 'Failed to cancel training job');
    } finally {
      setCancelling(false);
    }
  }

  const workerStatusBanner = (
    <div className="glass-panel rounded-2xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
      <div className="flex items-start gap-3.5">
        <span
          className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 border ${
            workerStatus.gpuWorkerReachable
              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/25'
              : 'bg-amber-500/10 text-amber-300 border-amber-500/25'
          }`}
        >
          <Server className="w-4 h-4" />
        </span>
        <div className="space-y-0.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-slate-100">
              External GPU Worker:{' '}
              <span
                className={
                  workerStatus.gpuWorkerReachable ? 'text-emerald-300' : 'text-amber-300'
                }
              >
                {workerStatus.gpuWorkerReachable
                  ? `Connected${workerStatus.gpuWorkerUrlMasked ? ` (${workerStatus.gpuWorkerUrlMasked})` : ''}`
                  : workerStatus.gpuWorkerConfigured
                    ? 'Configured (Unreachable)'
                    : 'Not Connected'}
              </span>
            </span>
            {workerStatus.gpuDetails?.cuda && workerStatus.gpuDetails.deviceName && (
              <span className="font-mono text-[11px] text-emerald-300">
                · {workerStatus.gpuDetails.deviceName}
              </span>
            )}
          </div>
          <p className="text-slate-400">{workerStatus.gpuWorkerMessage}</p>
        </div>
      </div>

      <button
        type="button"
        onClick={handleHealthCheck}
        disabled={checkingHealth}
        className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
      >
        <RefreshCw className={`w-3.5 h-3.5 ${checkingHealth ? 'animate-spin' : ''}`} />
        Check GPU Health
      </button>
    </div>
  );

  if (!activeJob) {
    return (
      <div className="space-y-6">
        {workerStatusBanner}
        <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
          <Cpu className="w-8 h-8 text-slate-500 mx-auto" />
          <h2 className="text-base font-semibold text-slate-100">No training jobs yet</h2>
          <p className="text-sm text-slate-400 max-w-md mx-auto">
            Create a project, upload a dataset, and start a fine-tuning run to monitor real progress and metrics here.
          </p>
          <button
            type="button"
            onClick={onStartNewProject}
            className="btn-primary inline-flex items-center text-sm font-medium px-4 py-2 rounded-lg cursor-pointer"
          >
            Create New Project
          </button>
        </div>
      </div>
    );
  }

  const lossPoints = activeJob.lossHistory;
  const hasChart = lossPoints.length >= 2;
  const isActiveRun = activeJob.status === 'queued' || activeJob.status === 'running';

  return (
    <div className="space-y-6">
      {workerStatusBanner}

      <div className="glass-panel rounded-2xl p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="space-y-1.5 min-w-0">
          <div className="text-xs text-slate-400">Selected Training Job</div>
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={activeJob.id}
              onChange={(e) => onSelectJob(e.target.value)}
              className="input-dark rounded-lg px-3 py-1.5 text-sm font-medium cursor-pointer"
            >
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.projectName} ({formatJobStatusLabel(j.status)})
                </option>
              ))}
            </select>
            <span className="text-xs text-slate-400 tabular-nums">
              <span className="font-medium text-indigo-300">
                {formatDomainLabel(activeJob.domain, activeJob.customDomain)}
              </span>{' '}
              · <span className="font-mono text-slate-300">{activeJob.modelId}</span> ·{' '}
              {activeJob.datasetName}
              {activeJob.remoteJobId ? ` · Worker Job ${activeJob.remoteJobId}` : ''}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isActiveRun && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={cancelling}
              className="inline-flex items-center gap-1.5 border border-rose-500/35 hover:border-rose-400/50 bg-rose-500/10 text-rose-300 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50 transition-colors"
            >
              <Ban className="w-3.5 h-3.5" />
              {cancelling ? 'Cancelling…' : 'Cancel Training'}
            </button>
          )}
          <button
            type="button"
            onClick={handleManualRefresh}
            disabled={refreshing}
            className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            Refresh Status
          </button>
        </div>
      </div>

      {pollError && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-100 p-4 flex items-start gap-3 text-xs">
          <AlertTriangle className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
          <div className="space-y-0.5">
            <div className="font-semibold">GPU Worker Connection Warning</div>
            <p className="text-amber-200/85">{pollError}</p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card rounded-xl p-4 space-y-1.5">
          <div className="text-xs text-slate-400">Status</div>
          <div className="flex items-center gap-2 text-sm font-semibold">
            {activeJob.status === 'completed' && (
              <>
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                <span className="text-emerald-300">Completed</span>
              </>
            )}
            {(activeJob.status === 'running' || activeJob.status === 'queued') && (
              <>
                <Clock className="w-4 h-4 text-indigo-300" />
                <span className="text-indigo-200">{formatJobStatusLabel(activeJob.status)}</span>
              </>
            )}
            {activeJob.status === 'worker_not_configured' && (
              <>
                <AlertTriangle className="w-4 h-4 text-amber-300" />
                <span className="text-amber-200">Awaiting GPU worker</span>
              </>
            )}
            {activeJob.status === 'cancelled' && (
              <>
                <Ban className="w-4 h-4 text-slate-400" />
                <span className="text-slate-300">Cancelled</span>
              </>
            )}
            {activeJob.status === 'failed' && (
              <>
                <XCircle className="w-4 h-4 text-rose-400" />
                <span className="text-rose-300">Failed</span>
              </>
            )}
          </div>
          <div className="text-xs text-slate-400">
            {activeJob.backendMode === 'historical_baseline'
              ? 'Verified repository baseline'
              : activeJob.backendMode === 'remote_gpu_worker'
                ? 'External cloud GPU worker'
                : 'No worker connected'}
          </div>
        </div>

        <div className="glass-card rounded-xl p-4 space-y-2">
          <div className="text-xs text-slate-400">Actual Progress</div>
          {activeJob.progressPct !== null ? (
            <>
              <div className="font-display text-xl font-semibold text-slate-50 tabular-nums">
                {activeJob.progressPct}%
              </div>
              <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                <div
                  className={`h-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-[width] duration-500 ease-out ${
                    isActiveRun ? 'progress-animated' : ''
                  }`}
                  style={{ width: `${activeJob.progressPct}%` }}
                />
              </div>
            </>
          ) : (
            <div className="text-sm font-medium text-slate-400">Unavailable (not started)</div>
          )}
        </div>

        <div className="glass-card rounded-xl p-4 space-y-1.5">
          <div className="text-xs text-slate-400">Started At</div>
          <div className="text-sm font-semibold font-mono text-slate-100 tabular-nums">
            {formatDateTime(activeJob.startedAt)}
          </div>
          <div className="text-xs text-slate-400 font-mono tabular-nums">
            Created {formatDateTime(activeJob.createdAt)}
          </div>
        </div>

        <div className="glass-card rounded-xl p-4 space-y-1.5">
          <div className="text-xs text-slate-400">Completed At</div>
          <div className="text-sm font-semibold font-mono text-slate-100 tabular-nums">
            {formatDateTime(activeJob.completedAt)}
          </div>
          <div
            className="text-xs text-slate-400 font-mono truncate"
            title={activeJob.adapterId ?? undefined}
          >
            {activeJob.adapterId ? `Adapter: ${activeJob.adapterId}` : 'No adapter artifact yet'}
          </div>
        </div>
      </div>

      {activeJob.errorMessage && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-100 p-4 flex items-start gap-3 text-sm">
          <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold">
              {activeJob.status === 'worker_not_configured'
                ? 'Cloud GPU Worker Required'
                : activeJob.status === 'cancelled'
                  ? 'Training Cancelled'
                  : 'Training Error'}
            </div>
            <p className="text-xs text-rose-200/85 leading-relaxed">{activeJob.errorMessage}</p>
            {!workerStatus.gpuWorkerReachable && (
              <p className="text-xs text-rose-200/75">
                Worker status: {workerStatus.gpuWorkerMessage}
              </p>
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-100">Training Loss Curve</h3>
            {hasChart && (
              <div className="flex items-center gap-3">
                <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={showMovingAvg}
                    onChange={(e) => setShowMovingAvg(e.target.checked)}
                    className="accent-indigo-500 rounded"
                  />
                  Moving avg
                </label>
                <span className="text-xs text-slate-400 tabular-nums">
                  {lossPoints.length} step(s)
                </span>
              </div>
            )}
          </div>

          {hasChart ? (
            <div className="glass-subsurface rounded-xl p-3">
              <LossLineChart
                id={`monitor-${activeJob.id}`}
                trainSeries={lossPoints}
                smoothedSeries={smoothedLoss}
                valSeries={parsedLog?.evalLossSeries ?? []}
                epochs={activeJob.config.epochs}
                showMovingAvg={showMovingAvg}
                height={220}
              />
            </div>
          ) : (
            <div className="py-12 text-center border border-dashed border-slate-700/70 rounded-xl px-4">
              <p className="text-sm font-medium text-slate-200">No training loss data recorded</p>
              <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto leading-relaxed">
                {activeJob.backendMode === 'historical_baseline'
                  ? 'The repository baseline report (eval/results.md) recorded final held-out perplexity rather than per-step training loss.'
                  : 'Real per-step loss points will appear here as soon as an external cloud GPU worker begins training.'}
              </p>
            </div>
          )}
        </section>

        <section className="glass-panel rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-slate-100">Evaluation Metrics</h3>
          {activeJob.evalMetrics ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs tabular-nums">
                <thead>
                  <tr className="border-b border-slate-800/80 text-slate-400">
                    <th className="text-left py-2.5 font-medium">Metric</th>
                    <th className="text-right py-2.5 font-medium">Base Model</th>
                    <th className="text-right py-2.5 font-medium">Fine-Tuned</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  <tr>
                    <td className="py-3 text-slate-300">Held-out Mean NLL</td>
                    <td className="py-3 text-right font-mono text-slate-400">
                      {activeJob.evalMetrics.baseNll?.toFixed(4) ?? '—'}
                    </td>
                    <td className="py-3 text-right font-mono font-semibold text-emerald-400">
                      {activeJob.evalMetrics.tunedNll?.toFixed(4) ?? '—'}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 text-slate-300">Held-out Perplexity</td>
                    <td className="py-3 text-right font-mono text-slate-400">
                      {activeJob.evalMetrics.basePpl?.toFixed(2) ?? '—'}
                    </td>
                    <td className="py-3 text-right font-mono font-semibold text-emerald-400">
                      {activeJob.evalMetrics.tunedPpl?.toFixed(2) ?? '—'}
                    </td>
                  </tr>
                  {activeJob.evalMetrics.rouge1 !== undefined && (
                    <tr>
                      <td className="py-3 text-slate-300">Summarization ROUGE-1 F1</td>
                      <td className="py-3 text-right font-mono text-slate-500">—</td>
                      <td className="py-3 text-right font-mono text-slate-100">
                        {activeJob.evalMetrics.rouge1.toFixed(3)}
                      </td>
                    </tr>
                  )}
                  {activeJob.evalMetrics.rouge2 !== undefined && (
                    <tr>
                      <td className="py-3 text-slate-300">Summarization ROUGE-2 F1</td>
                      <td className="py-3 text-right font-mono text-slate-500">—</td>
                      <td className="py-3 text-right font-mono text-slate-100">
                        {activeJob.evalMetrics.rouge2.toFixed(3)}
                      </td>
                    </tr>
                  )}
                  {activeJob.evalMetrics.rougeL !== undefined && (
                    <tr>
                      <td className="py-3 text-slate-300">Summarization ROUGE-L F1</td>
                      <td className="py-3 text-right font-mono text-slate-500">—</td>
                      <td className="py-3 text-right font-mono text-slate-100">
                        {activeJob.evalMetrics.rougeL.toFixed(3)}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-12 text-center border border-dashed border-slate-700/70 rounded-xl px-4">
              <p className="text-sm font-medium text-slate-200">No evaluation metrics yet</p>
              <p className="text-xs text-slate-400 mt-1">
                Held-out perplexity and accuracy checks run automatically when training finishes on the GPU worker.
              </p>
            </div>
          )}
        </section>
      </div>

      <section className="glass-panel rounded-2xl p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">Training Logs</h3>
          <span className="text-xs text-slate-400 tabular-nums font-mono">
            {activeJob.logs.length} line(s)
          </span>
        </div>
        {activeJob.logs.length > 0 ? (
          <div className="bg-[#050811] border border-slate-800/80 text-slate-300 rounded-xl p-4 text-xs font-mono space-y-1.5 max-h-72 overflow-y-auto">
            {activeJob.logs.map((line, i) => (
              <div key={i} className="leading-relaxed break-words">
                <span className="text-slate-600 select-none mr-3 tabular-nums">
                  {String(i + 1).padStart(3, '0')}
                </span>
                {line}
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-slate-400">No log entries recorded.</p>
        )}
      </section>
    </div>
  );
}
