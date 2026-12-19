import { useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  Filter,
  GitCompare,
  RefreshCw,
  Server,
  ShieldCheck,
  Thermometer,
  Zap,
} from 'lucide-react';
import {
  buildDomainDistribution,
  computeEpochSummaries,
  computeMovingAverage,
  formatDuration,
  parseJobLogTelemetry,
} from '../lib/analytics.ts';
import { formatDomainLabel, PREDEFINED_DOMAINS } from '../lib/domains.ts';
import {
  formatDateTime,
  formatJobStatusLabel,
  type NavSection,
  type ProjectDomain,
  type StudioOverview,
} from '../types/studio.ts';
import { AnimatedNumber } from './AnimatedNumber.tsx';
import {
  GroupedComparisonBarChart,
  HorizontalDistributionChart,
  LossLineChart,
  SplitDonutChart,
} from './InteractiveCharts.tsx';

interface AnalyticsViewProps {
  overview: StudioOverview;
  onRefreshWorkerHealth: () => Promise<void>;
  onNavigate: (section: NavSection, jobId?: string) => void;
}

type AnalyticsTab = 'training' | 'performance' | 'datasets' | 'gpu' | 'experiments';

const TABS: Array<{ id: AnalyticsTab; label: string; icon: typeof Activity }> = [
  { id: 'training', label: 'Training Analytics', icon: Activity },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'datasets', label: 'Dataset Analytics', icon: Database },
  { id: 'gpu', label: 'GPU Analytics', icon: Server },
  { id: 'experiments', label: 'Experiment Compare', icon: GitCompare },
];

export function AnalyticsView({
  overview,
  onRefreshWorkerHealth,
  onNavigate,
}: AnalyticsViewProps) {
  const [activeTab, setActiveTab] = useState<AnalyticsTab>('training');
  const [selectedJobId, setSelectedJobId] = useState<string>(
    overview.jobs.find((j) => j.lossHistory.length > 0)?.id ?? overview.jobs[0]?.id ?? ''
  );
  const [showMovingAvg, setShowMovingAvg] = useState(true);
  const [selectedDatasetProjectId, setSelectedDatasetProjectId] = useState<string>(
    overview.projects.find((p) => p.dataset)?.id ?? overview.projects[0]?.id ?? ''
  );
  const [checkingGpu, setCheckingGpu] = useState(false);

  // Experiment compare filters
  const [expDomain, setExpDomain] = useState<'all' | ProjectDomain>('all');
  const [expModel, setExpModel] = useState<string>('all');
  const [expProject, setExpProject] = useState<string>('all');
  const [expRange, setExpRange] = useState<'all' | '24h' | '7d' | '30d'>('all');

  const selectedJob =
    overview.jobs.find((j) => j.id === selectedJobId) ?? overview.jobs[0] ?? null;

  const parsedLog = useMemo(
    () => (selectedJob ? parseJobLogTelemetry(selectedJob) : null),
    [selectedJob]
  );

  const smoothedLoss = useMemo(
    () => (selectedJob ? computeMovingAverage(selectedJob.lossHistory, 5) : []),
    [selectedJob]
  );

  const epochSummaries = useMemo(
    () =>
      selectedJob
        ? computeEpochSummaries(selectedJob.lossHistory, selectedJob.config.epochs)
        : [],
    [selectedJob]
  );

  const domainDistribution = useMemo(
    () => buildDomainDistribution(overview.projects, overview.jobs),
    [overview.projects, overview.jobs]
  );

  const datasetProject =
    overview.projects.find((p) => p.id === selectedDatasetProjectId) ??
    overview.projects.find((p) => p.dataset) ??
    null;

  const classificationInv = useMemo(
    () =>
      overview.investigations.find(
        (inv) => inv.detectedFacts.classificationMetrics !== null
      ) ?? null,
    [overview.investigations]
  );

  const uniqueModels = useMemo(
    () => Array.from(new Set(overview.jobs.map((j) => j.modelId))),
    [overview.jobs]
  );

  const filteredExperiments = useMemo(() => {
    const now = Date.now();
    const cutoff =
      expRange === '24h'
        ? now - 24 * 3600 * 1000
        : expRange === '7d'
          ? now - 7 * 24 * 3600 * 1000
          : expRange === '30d'
            ? now - 30 * 24 * 3600 * 1000
            : 0;

    return overview.jobs.filter((job) => {
      const dom = job.domain ?? 'general_qa';
      if (expDomain !== 'all' && dom !== expDomain) return false;
      if (expModel !== 'all' && job.modelId !== expModel) return false;
      if (expProject !== 'all' && job.projectId !== expProject) return false;
      if (cutoff > 0) {
        const ts = new Date(job.createdAt).getTime();
        if (!Number.isNaN(ts) && ts < cutoff) return false;
      }
      return true;
    });
  }, [overview.jobs, expDomain, expModel, expProject, expRange]);

  const gpu = overview.workerStatus.gpuDetails;
  const vramUsedGb =
    gpu && gpu.vramTotalGb !== null && gpu.vramFreeGb !== null
      ? Math.max(0, Number((gpu.vramTotalGb - gpu.vramFreeGb).toFixed(2)))
      : null;

  async function handleRefreshGpu() {
    setCheckingGpu(true);
    try {
      await onRefreshWorkerHealth();
    } finally {
      setCheckingGpu(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="glass-panel rounded-2xl p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl sm:text-2xl font-semibold text-slate-50 tracking-tight">
              Analytics Center
            </h1>
            <p className="text-xs sm:text-sm text-slate-400">
              Real training telemetry, evaluation benchmarks, dataset quality, and experiment comparisons sourced directly from persisted backend records.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-400 tabular-nums shrink-0">
            <span>
              <strong className="text-slate-100">{overview.jobs.length}</strong> run(s)
            </span>
            <span aria-hidden="true">·</span>
            <span>
              <strong className="text-slate-100">{overview.projects.length}</strong> workspace(s)
            </span>
            <span aria-hidden="true">·</span>
            <span>
              <strong className="text-slate-100">
                {overview.jobs.reduce((acc, j) => acc + j.lossHistory.length, 0)}
              </strong>{' '}
              logged steps
            </span>
          </div>
        </div>

        {/* Animated Segmented Navigation Tabs */}
        <div className="segmented-dark flex flex-wrap items-center gap-1 p-1 rounded-xl w-fit">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`relative inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg whitespace-nowrap cursor-pointer transition-colors ${
                  active ? 'text-indigo-100' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="analytics-active-tab"
                    transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-lg bg-gradient-to-r from-indigo-500/30 to-violet-500/25 border border-indigo-400/30"
                  />
                )}
                <Icon className="w-3.5 h-3.5 relative z-10" />
                <span className="relative z-10">{tab.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      <AnimatePresence mode="wait">
        {/* TAB 1: TRAINING ANALYTICS */}
        {activeTab === 'training' && (
          <motion.div
            key="tab-training"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            {!selectedJob ? (
              <div className="glass-panel rounded-2xl p-12 text-center space-y-2">
                <Activity className="w-8 h-8 text-slate-500 mx-auto" />
                <p className="text-sm text-slate-200 font-medium">No training runs recorded yet</p>
                <p className="text-xs text-slate-400">
                  Run a fine-tuning job to visualize per-step loss curves, epoch stats, and LoRA efficiency.
                </p>
              </div>
            ) : (
              <>
                <div className="glass-panel rounded-2xl p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                  <div className="space-y-1">
                    <div className="text-xs text-slate-400">
                      Source Run ·{' '}
                      <span className="text-indigo-300 font-medium">
                        {selectedJob.backendMode === 'remote_gpu_worker'
                          ? selectedJob.status === 'running'
                            ? 'Live GPU metrics'
                            : 'Historical GPU worker run'
                          : selectedJob.backendMode === 'historical_baseline'
                            ? 'Historical repository baseline'
                            : 'Unconnected run'}
                      </span>
                    </div>
                    <select
                      value={selectedJob.id}
                      onChange={(e) => setSelectedJobId(e.target.value)}
                      className="input-dark rounded-lg px-3 py-2 text-sm font-medium cursor-pointer"
                    >
                      {overview.jobs.map((j) => (
                        <option key={j.id} value={j.id}>
                          {j.projectName} ({j.lossHistory.length} steps · {formatJobStatusLabel(j.status)})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <label className="inline-flex items-center gap-2 text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showMovingAvg}
                        onChange={(e) => setShowMovingAvg(e.target.checked)}
                        className="rounded"
                      />
                      5-step moving average
                    </label>
                    <button
                      type="button"
                      onClick={() => onNavigate('monitor', selectedJob.id)}
                      className="btn-secondary px-3 py-1.5 rounded-lg cursor-pointer"
                    >
                      Open in Monitor
                    </button>
                  </div>
                </div>

                {/* Real Metric Strip */}
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="glass-card rounded-xl p-4 space-y-1">
                    <div className="text-xs text-slate-400">Training Duration</div>
                    <div className="font-display text-2xl font-semibold text-slate-50 tabular-nums">
                      {formatDuration(parsedLog?.durationSeconds ?? null)}
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {selectedJob.config.epochs} epoch(s)
                    </div>
                  </div>
                  <div className="glass-card rounded-xl p-4 space-y-1">
                    <div className="text-xs text-slate-400">Optimizer Steps</div>
                    <div className="font-display text-2xl font-semibold text-slate-50 tabular-nums">
                      <AnimatedNumber value={parsedLog?.totalSteps ?? 0} />
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {selectedJob.lossHistory.length} loss points logged
                    </div>
                  </div>
                  <div className="glass-card rounded-xl p-4 space-y-1">
                    <div className="text-xs text-slate-400">Target Learning Rate</div>
                    <div className="font-display text-2xl font-semibold text-indigo-300 font-mono tabular-nums">
                      {selectedJob.config.lr}
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {parsedLog && parsedLog.lrSeries.length > 0
                        ? `${parsedLog.lrSeries.length} step LR logs`
                        : 'Configured LR (schedule not logged)'}
                    </div>
                  </div>
                  <div className="glass-card rounded-xl p-4 space-y-1">
                    <div className="text-xs text-slate-400">Trainable LoRA Ratio</div>
                    <div className="font-display text-2xl font-semibold text-emerald-300 tabular-nums">
                      {parsedLog?.trainablePct !== null && parsedLog?.trainablePct !== undefined
                        ? `${parsedLog.trainablePct.toFixed(2)}%`
                        : '—'}
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono truncate">
                      {parsedLog?.trainableParams && parsedLog?.totalParams
                        ? `${(parsedLog.trainableParams / 1e6).toFixed(2)}M / ${(parsedLog.totalParams / 1e9).toFixed(2)}B`
                        : `LoRA r=${selectedJob.config.loraR} · α=${selectedJob.config.loraAlpha}`}
                    </div>
                  </div>
                </div>

                {/* Loss Curve */}
                <section className="glass-panel rounded-2xl p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-100">
                        Training &amp; Validation Loss Curve
                      </h2>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Hover to inspect exact step values or zoom into any training window.
                        {parsedLog && parsedLog.evalLossSeries.length < 2
                          ? ' Validation loss was not logged per step for this run (final held-out NLL/PPL is in Model Performance).'
                          : ''}
                      </p>
                    </div>
                  </div>

                  <LossLineChart
                    id={selectedJob.id}
                    trainSeries={selectedJob.lossHistory}
                    smoothedSeries={smoothedLoss}
                    valSeries={parsedLog?.evalLossSeries ?? []}
                    epochs={selectedJob.config.epochs}
                    showMovingAvg={showMovingAvg}
                  />
                </section>

                {/* Epoch-wise Progress + Adapter Details */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <section className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-4">
                    <h2 className="text-sm font-semibold text-slate-100">
                      Epoch-Wise Loss Progression
                    </h2>
                    {epochSummaries.length === 0 ? (
                      <p className="text-xs text-slate-400 py-6">
                        Per-step training loss logs are unavailable for this run.
                      </p>
                    ) : (
                      <div className="overflow-x-auto">
                        <table className="w-full text-xs tabular-nums">
                          <thead>
                            <tr className="border-b border-slate-800/80 text-slate-400">
                              <th className="text-left py-2.5 font-medium">Epoch</th>
                              <th className="text-left py-2.5 font-medium">Steps</th>
                              <th className="text-right py-2.5 font-medium">Mean Loss</th>
                              <th className="text-right py-2.5 font-medium">Min</th>
                              <th className="text-right py-2.5 font-medium">Max</th>
                              <th className="text-right py-2.5 font-medium">Final</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 font-mono">
                            {epochSummaries.map((ep) => (
                              <tr key={ep.epoch} className="hover:bg-indigo-500/[0.05]">
                                <td className="py-3 text-indigo-300 font-semibold font-sans">
                                  Epoch {ep.epoch}
                                </td>
                                <td className="py-3 text-slate-400">
                                  {ep.startStep}–{ep.endStep}
                                </td>
                                <td className="py-3 text-right text-slate-100">
                                  {ep.avgLoss.toFixed(4)}
                                </td>
                                <td className="py-3 text-right text-emerald-400">
                                  {ep.minLoss.toFixed(4)}
                                </td>
                                <td className="py-3 text-right text-slate-400">
                                  {ep.maxLoss.toFixed(4)}
                                </td>
                                <td className="py-3 text-right text-slate-100">
                                  {ep.endLoss.toFixed(4)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>

                  <section className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
                    <h2 className="text-sm font-semibold text-slate-100">
                      PEFT / LoRA Configuration &amp; Targets
                    </h2>
                    <div className="grid grid-cols-2 gap-3 text-xs tabular-nums">
                      <div className="glass-subsurface rounded-lg p-3">
                        <div className="text-slate-400">Rank / Alpha</div>
                        <div className="font-mono font-semibold text-slate-100 mt-0.5">
                          r={selectedJob.config.loraR} / α={selectedJob.config.loraAlpha}
                        </div>
                      </div>
                      <div className="glass-subsurface rounded-lg p-3">
                        <div className="text-slate-400">Dropout</div>
                        <div className="font-mono font-semibold text-slate-100 mt-0.5">
                          {selectedJob.config.loraDropout}
                        </div>
                      </div>
                      <div className="glass-subsurface rounded-lg p-3">
                        <div className="text-slate-400">Precision</div>
                        <div className="font-mono font-semibold text-slate-100 mt-0.5">
                          {selectedJob.config.precision}
                        </div>
                      </div>
                      <div className="glass-subsurface rounded-lg p-3">
                        <div className="text-slate-400">Quantization</div>
                        <div className="font-mono font-semibold text-slate-100 mt-0.5">
                          {selectedJob.config.quantization}
                        </div>
                      </div>
                    </div>
                    {parsedLog && parsedLog.targetModules.length > 0 && (
                      <div className="space-y-1.5 text-xs">
                        <div className="text-slate-400">Target Transformer Modules</div>
                        <div className="font-mono text-indigo-200 leading-relaxed glass-subsurface rounded-lg p-3">
                          {parsedLog.targetModules.join(' · ')}
                        </div>
                      </div>
                    )}
                    <div className="text-[11px] text-slate-400 font-mono">
                      Batch {selectedJob.config.batchSize} × GradAccum {selectedJob.config.gradAccum} ={' '}
                      {selectedJob.config.batchSize * selectedJob.config.gradAccum} effective batch · Max seq{' '}
                      {selectedJob.config.maxSeqLength}
                    </div>
                  </section>
                </div>
              </>
            )}
          </motion.div>
        )}

        {/* TAB 2: MODEL PERFORMANCE */}
        {activeTab === 'performance' && (
          <motion.div
            key="tab-performance"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {overview.jobs
                .filter((j) => j.evalMetrics)
                .map((job) => {
                  const m = job.evalMetrics!;
                  const items = [
                    ...(m.basePpl !== undefined && m.tunedPpl !== undefined
                      ? [
                          {
                            label: 'Held-out Perplexity (lower is better)',
                            baseValue: m.basePpl,
                            tunedValue: m.tunedPpl,
                            lowerIsBetter: true,
                          },
                        ]
                      : []),
                    ...(m.baseNll !== undefined && m.tunedNll !== undefined
                      ? [
                          {
                            label: 'Held-out Mean NLL (lower is better)',
                            baseValue: m.baseNll,
                            tunedValue: m.tunedNll,
                            lowerIsBetter: true,
                          },
                        ]
                      : []),
                  ];
                  return (
                    <section key={job.id} className="glass-panel rounded-2xl p-6 space-y-4">
                      <div className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-medium text-indigo-300">
                            {job.backendMode === 'remote_gpu_worker'
                              ? 'GPU Worker Run'
                              : 'Historical Baseline'}
                          </span>
                          <span className="font-mono text-slate-400">{job.modelId}</span>
                        </div>
                        <h2 className="text-sm font-semibold text-slate-100">{job.projectName}</h2>
                      </div>

                      <GroupedComparisonBarChart items={items} />

                      {(m.rouge1 !== undefined ||
                        m.rouge2 !== undefined ||
                        m.rougeL !== undefined) && (
                        <div className="pt-3 border-t border-slate-800/70 grid grid-cols-3 gap-3 text-xs tabular-nums">
                          <div className="glass-subsurface rounded-lg p-3">
                            <div className="text-slate-400">ROUGE-1 F1</div>
                            <div className="font-mono font-semibold text-slate-100 mt-0.5">
                              {m.rouge1 !== undefined ? (m.rouge1 * 100).toFixed(1) + '%' : '—'}
                            </div>
                          </div>
                          <div className="glass-subsurface rounded-lg p-3">
                            <div className="text-slate-400">ROUGE-2 F1</div>
                            <div className="font-mono font-semibold text-slate-100 mt-0.5">
                              {m.rouge2 !== undefined ? (m.rouge2 * 100).toFixed(1) + '%' : '—'}
                            </div>
                          </div>
                          <div className="glass-subsurface rounded-lg p-3">
                            <div className="text-slate-400">ROUGE-L F1</div>
                            <div className="font-mono font-semibold text-indigo-300 mt-0.5">
                              {m.rougeL !== undefined ? (m.rougeL * 100).toFixed(1) + '%' : '—'}
                            </div>
                          </div>
                        </div>
                      )}
                    </section>
                  );
                })}
            </div>

            {/* Classification Performance from Saved Incident Evaluations */}
            <section className="glass-panel rounded-2xl p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-indigo-300" />
                    Classification Metrics &amp; Confusion Matrix
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Sourced from saved ground-truth incident evaluations (Cybersecurity Domain Module)
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate('cyber')}
                  className="btn-secondary text-xs font-medium px-3.5 py-1.5 rounded-lg cursor-pointer"
                >
                  Open Cyber Evaluation
                </button>
              </div>

              {!classificationInv?.detectedFacts.classificationMetrics ? (
                <div className="py-10 text-center border border-dashed border-slate-700/70 rounded-xl space-y-1.5 px-4">
                  <p className="text-sm font-medium text-slate-200">
                    No classification confusion matrix saved yet
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Upload labeled CIC-IDS2017 CSV or labeled security records in the Cybersecurity Investigation module to record real Accuracy, Precision, Recall, Macro F1, and a confusion matrix.
                  </p>
                </div>
              ) : (
                (() => {
                  const cm = classificationInv.detectedFacts.classificationMetrics;
                  return (
                    <div className="space-y-5">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums">
                        <div className="glass-subsurface rounded-lg p-3">
                          <div className="text-slate-400">Accuracy</div>
                          <div className="font-display text-xl font-semibold text-slate-50 mt-0.5">
                            {(cm.accuracy * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="glass-subsurface rounded-lg p-3">
                          <div className="text-slate-400">Macro Precision</div>
                          <div className="font-display text-xl font-semibold text-slate-50 mt-0.5">
                            {(cm.macroPrecision * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="glass-subsurface rounded-lg p-3">
                          <div className="text-slate-400">Macro Recall</div>
                          <div className="font-display text-xl font-semibold text-slate-50 mt-0.5">
                            {(cm.macroRecall * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="glass-subsurface rounded-lg p-3">
                          <div className="text-slate-400">Macro F1</div>
                          <div className="font-display text-xl font-semibold text-indigo-300 mt-0.5">
                            {(cm.macroF1 * 100).toFixed(2)}%
                          </div>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        <div className="space-y-3">
                          <h3 className="text-xs font-semibold text-slate-200">
                            Per-Class F1 Score
                          </h3>
                          <HorizontalDistributionChart
                            items={cm.perClass.map((c) => ({
                              label: c.label,
                              value: Number((c.f1 * 100).toFixed(1)),
                              suffix: '%',
                              sublabel: `n=${c.support}`,
                            }))}
                          />
                        </div>

                        <div className="overflow-x-auto border border-slate-800/80 rounded-xl bg-[#060912]/50">
                          <table className="w-full text-xs tabular-nums">
                            <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                              <tr>
                                <th className="text-left px-3 py-2 font-medium">Actual \ Pred</th>
                                {cm.labels.map((l) => (
                                  <th key={l} className="text-right px-2.5 py-2 font-medium whitespace-nowrap">
                                    {l}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/60">
                              {cm.labels.map((rowLabel, rIdx) => (
                                <tr key={rowLabel}>
                                  <td className="px-3 py-2 font-medium text-slate-200 whitespace-nowrap">
                                    {rowLabel}
                                  </td>
                                  {cm.confusionMatrix[rIdx].map((val, cIdx) => (
                                    <td
                                      key={cIdx}
                                      className={`px-2.5 py-2 text-right font-mono ${
                                        rIdx === cIdx && val > 0
                                          ? 'text-emerald-300 bg-emerald-500/10 font-semibold'
                                          : val > 0
                                            ? 'text-rose-400 bg-rose-500/[0.06]'
                                            : 'text-slate-600'
                                      }`}
                                    >
                                      {val}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  );
                })()
              )}
            </section>
          </motion.div>
        )}

        {/* TAB 3: DATASET ANALYTICS */}
        {activeTab === 'datasets' && (
          <motion.div
            key="tab-datasets"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <section className="glass-panel rounded-2xl p-6 space-y-4">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Domain Distribution (Projects + Runs)
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Real workspace allocation across supported domains
                  </p>
                </div>
                <HorizontalDistributionChart
                  items={domainDistribution.map((d) => ({
                    label: d.label,
                    value: d.projects + d.jobs,
                    sublabel: `${d.projects} proj · ${d.jobs} run`,
                  }))}
                />
              </section>

              <section className="glass-panel rounded-2xl p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Dataset Split Overview
                    </h2>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Train / Validation / Test split proportions
                    </p>
                  </div>
                  <select
                    value={datasetProject?.id ?? ''}
                    onChange={(e) => setSelectedDatasetProjectId(e.target.value)}
                    className="input-dark rounded-lg px-2.5 py-1.5 text-xs cursor-pointer"
                  >
                    {overview.projects
                      .filter((p) => p.dataset)
                      .map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                  </select>
                </div>

                {!datasetProject?.dataset ? (
                  <p className="text-xs text-slate-400 py-8">
                    No project has a validated dataset uploaded yet.
                  </p>
                ) : (
                  <SplitDonutChart
                    centerValue={String(datasetProject.dataset.recordCount)}
                    centerLabel="Valid rows"
                    segments={[
                      {
                        label: 'Train split',
                        value: datasetProject.dataset.trainCount,
                        color: '#6366F1',
                      },
                      {
                        label: 'Validation split',
                        value: datasetProject.dataset.valCount ?? 0,
                        color: '#A78BFA',
                      },
                      {
                        label: 'Test split',
                        value: datasetProject.dataset.testCount,
                        color: '#38BDF8',
                      },
                    ]}
                  />
                )}
              </section>
            </div>

            {datasetProject?.dataset && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <section className="glass-panel rounded-2xl p-6 space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Data Quality &amp; Deduplication ({datasetProject.dataset.filename})
                    </h2>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Measured validation filter counts from the latest upload
                    </p>
                  </div>
                  <HorizontalDistributionChart
                    items={[
                      {
                        label: 'Raw input rows',
                        value: datasetProject.dataset.filterReport.input_rows,
                        colorClass: 'bg-slate-400',
                      },
                      {
                        label: 'Kept for training',
                        value: datasetProject.dataset.filterReport.kept_rows,
                        colorClass: 'bg-gradient-to-r from-emerald-500 to-teal-400',
                      },
                      {
                        label: 'Duplicates removed',
                        value: datasetProject.dataset.filterReport.duplicate,
                        colorClass: 'bg-amber-400',
                      },
                      {
                        label: 'Missing values (total across cols)',
                        value: datasetProject.dataset.missingCounts
                          ? Object.values(datasetProject.dataset.missingCounts).reduce(
                              (a, b) => a + b,
                              0
                            )
                          : 0,
                        colorClass: 'bg-rose-400',
                      },
                      {
                        label: 'Quality-filtered (short/long/degenerate)',
                        value:
                          datasetProject.dataset.filterReport.instruction_too_short +
                          datasetProject.dataset.filterReport.response_too_short +
                          datasetProject.dataset.filterReport.response_too_long +
                          datasetProject.dataset.filterReport.response_echoes_instruction +
                          datasetProject.dataset.filterReport.response_degenerate,
                        colorClass: 'bg-violet-400',
                      },
                    ]}
                  />
                </section>

                <section className="glass-panel rounded-2xl p-6 space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Class / Label Distribution
                    </h2>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Populated automatically when a dataset maps a label or category column
                    </p>
                  </div>
                  {datasetProject.dataset.labelDistribution &&
                  Object.keys(datasetProject.dataset.labelDistribution).length > 0 ? (
                    <HorizontalDistributionChart
                      items={Object.entries(datasetProject.dataset.labelDistribution)
                        .sort((a, b) => b[1] - a[1])
                        .slice(0, 12)
                        .map(([label, value]) => ({
                          label,
                          value,
                        }))}
                    />
                  ) : (
                    <div className="py-10 text-center border border-dashed border-slate-700/70 rounded-xl px-4 text-xs text-slate-400">
                      No label column was mapped for <span className="font-mono text-slate-200">{datasetProject.dataset.filename}</span>. Re-upload a dataset with a mapped Label/Category column to see class balance.
                    </div>
                  )}
                </section>
              </div>
            )}
          </motion.div>
        )}

        {/* TAB 4: GPU ANALYTICS */}
        {activeTab === 'gpu' && (
          <motion.div
            key="tab-gpu"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            <section className="glass-panel rounded-2xl p-6 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
              <div className="flex items-start gap-3.5">
                <span
                  className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 border ${
                    overview.workerStatus.gpuWorkerReachable
                      ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                      : overview.workerStatus.gpuWorkerConfigured
                        ? 'bg-amber-500/15 border-amber-500/30 text-amber-300'
                        : 'bg-slate-800/80 border-slate-700/70 text-slate-400'
                  }`}
                >
                  <Server className="w-5 h-5" />
                </span>
                <div className="space-y-1">
                  <div className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                    <span
                      aria-hidden="true"
                      className={`w-2 h-2 rounded-full ${
                        overview.workerStatus.gpuWorkerReachable
                          ? 'bg-emerald-400 live-pulse-ring'
                          : overview.workerStatus.gpuWorkerConfigured
                            ? 'bg-amber-400'
                            : 'bg-slate-500'
                      }`}
                    />
                    {overview.workerStatus.gpuWorkerReachable
                      ? `Connected · ${gpu?.deviceName ?? 'CUDA Worker'}`
                      : overview.workerStatus.gpuWorkerConfigured
                        ? 'Configured (Unreachable)'
                        : 'Not Connected'}
                  </div>
                  <p className="text-xs text-slate-400">{overview.workerStatus.gpuWorkerMessage}</p>
                </div>
              </div>

              <button
                type="button"
                onClick={handleRefreshGpu}
                disabled={checkingGpu}
                className="btn-secondary inline-flex items-center gap-2 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${checkingGpu ? 'animate-spin' : ''}`} />
                Refresh GPU Health
              </button>
            </section>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="glass-card rounded-xl p-5 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Active Jobs</span>
                  <Cpu className="w-4 h-4 text-indigo-300" />
                </div>
                <div className="font-display text-2xl font-semibold text-slate-50 tabular-nums">
                  {overview.workerStatus.gpuWorkerReachable && gpu ? gpu.activeJobs : '—'}
                </div>
                <div className="text-[11px] text-slate-400">
                  {overview.workerStatus.gpuWorkerReachable
                    ? 'Reported by live worker'
                    : 'Worker unreachable'}
                </div>
              </div>

              <div className="glass-card rounded-xl p-5 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>VRAM Capacity</span>
                  <Zap className="w-4 h-4 text-violet-300" />
                </div>
                <div className="font-display text-2xl font-semibold text-slate-50 tabular-nums">
                  {overview.workerStatus.gpuWorkerReachable && gpu?.vramTotalGb !== null && gpu?.vramTotalGb !== undefined
                    ? `${gpu.vramTotalGb.toFixed(1)} GB`
                    : '—'}
                </div>
                <div className="text-[11px] text-slate-400">
                  {overview.workerStatus.gpuWorkerReachable && gpu?.vramFreeGb !== null && gpu?.vramFreeGb !== undefined
                    ? `${gpu.vramFreeGb.toFixed(1)} GB free`
                    : 'Unavailable offline'}
                </div>
              </div>

              <div className="glass-card rounded-xl p-5 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>GPU Utilization</span>
                  <Activity className="w-4 h-4 text-sky-300" />
                </div>
                <div className="font-display text-lg font-medium text-slate-400">
                  Not reported
                </div>
                <div className="text-[11px] text-slate-500">
                  Not exposed by worker `/health`
                </div>
              </div>

              <div className="glass-card rounded-xl p-5 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>GPU Temperature</span>
                  <Thermometer className="w-4 h-4 text-amber-300" />
                </div>
                <div className="font-display text-lg font-medium text-slate-400">
                  Not reported
                </div>
                <div className="text-[11px] text-slate-500">
                  Not exposed by worker `/health`
                </div>
              </div>
            </div>

            <section className="glass-panel rounded-2xl p-6 space-y-4">
              <h2 className="text-sm font-semibold text-slate-100">VRAM Memory Breakdown</h2>
              {overview.workerStatus.gpuWorkerReachable &&
              gpu?.vramTotalGb &&
              gpu.vramFreeGb !== null &&
              vramUsedGb !== null ? (
                <SplitDonutChart
                  centerValue={`${gpu.vramTotalGb.toFixed(1)}G`}
                  centerLabel="Total VRAM"
                  segments={[
                    { label: 'Allocated VRAM', value: vramUsedGb, color: '#6366F1' },
                    { label: 'Free VRAM', value: Number(gpu.vramFreeGb.toFixed(2)), color: '#34D399' },
                  ]}
                />
              ) : (
                <div className="py-10 text-center border border-dashed border-slate-700/70 rounded-xl px-4 text-xs text-slate-400">
                  Connect and start your external Colab GPU worker (`GPU_WORKER_URL`) to display live CUDA VRAM allocation. No simulated GPU metrics are shown.
                </div>
              )}
            </section>
          </motion.div>
        )}

        {/* TAB 5: EXPERIMENT COMPARE */}
        {activeTab === 'experiments' && (
          <motion.div
            key="tab-experiments"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            className="space-y-6"
          >
            <section className="glass-panel rounded-2xl p-5 flex flex-wrap items-center gap-3 text-xs">
              <span className="inline-flex items-center gap-1.5 text-slate-300 font-medium mr-1">
                <Filter className="w-3.5 h-3.5 text-indigo-300" />
                Filters
              </span>

              <select
                value={expProject}
                onChange={(e) => setExpProject(e.target.value)}
                aria-label="Filter by project"
                className="input-dark rounded-lg px-2.5 py-1.5 cursor-pointer"
              >
                <option value="all">All Projects</option>
                {overview.projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>

              <select
                value={expModel}
                onChange={(e) => setExpModel(e.target.value)}
                aria-label="Filter by model"
                className="input-dark rounded-lg px-2.5 py-1.5 cursor-pointer"
              >
                <option value="all">All Models</option>
                {uniqueModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>

              <select
                value={expDomain}
                onChange={(e) => setExpDomain(e.target.value as 'all' | ProjectDomain)}
                aria-label="Filter by domain"
                className="input-dark rounded-lg px-2.5 py-1.5 cursor-pointer"
              >
                <option value="all">All Domains</option>
                {PREDEFINED_DOMAINS.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>

              <div className="segmented-dark inline-flex items-center p-0.5 rounded-lg">
                {(
                  [
                    { id: 'all', label: 'All Time' },
                    { id: '30d', label: '30d' },
                    { id: '7d', label: '7d' },
                    { id: '24h', label: '24h' },
                  ] as const
                ).map((r) => (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => setExpRange(r.id)}
                    className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                      expRange === r.id ? 'segmented-btn-active' : 'segmented-btn-idle'
                    }`}
                  >
                    {r.label}
                  </button>
                ))}
              </div>
            </section>

            <section className="glass-panel rounded-2xl p-6 space-y-4">
              <h2 className="text-sm font-semibold text-slate-100">
                Historical Tuned Perplexity Trend (Lower is Better)
              </h2>
              {filteredExperiments.filter((j) => j.evalMetrics?.tunedPpl !== undefined).length === 0 ? (
                <p className="text-xs text-slate-400 py-6">
                  No runs matching the current filters have recorded perplexity metrics.
                </p>
              ) : (
                <HorizontalDistributionChart
                  items={filteredExperiments
                    .filter((j) => j.evalMetrics?.tunedPpl !== undefined)
                    .map((j) => ({
                      label: `${j.projectName} (${j.modelId})`,
                      value: Number(j.evalMetrics!.tunedPpl!.toFixed(2)),
                      sublabel:
                        j.evalMetrics!.basePpl !== undefined
                          ? `base ${j.evalMetrics!.basePpl.toFixed(2)}`
                          : undefined,
                    }))}
                />
              )}
            </section>

            <section className="glass-panel rounded-2xl overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-xs tabular-nums">
                  <thead className="bg-slate-950/45 border-b border-slate-800/80 text-slate-400">
                    <tr>
                      <th className="text-left px-4 py-3 font-medium">Project</th>
                      <th className="text-left px-3 py-3 font-medium">Domain</th>
                      <th className="text-left px-3 py-3 font-medium">Model</th>
                      <th className="text-left px-3 py-3 font-medium">Source</th>
                      <th className="text-right px-3 py-3 font-medium">Base PPL</th>
                      <th className="text-right px-3 py-3 font-medium">Tuned PPL</th>
                      <th className="text-right px-3 py-3 font-medium">Δ PPL</th>
                      <th className="text-right px-4 py-3 font-medium">Created</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {filteredExperiments.map((job) => {
                      const base = job.evalMetrics?.basePpl;
                      const tuned = job.evalMetrics?.tunedPpl;
                      const delta =
                        base !== undefined && tuned !== undefined && base > 0
                          ? ((tuned - base) / base) * 100
                          : null;
                      return (
                        <tr
                          key={job.id}
                          onClick={() => onNavigate('monitor', job.id)}
                          className="hover:bg-indigo-500/[0.06] cursor-pointer transition-colors"
                        >
                          <td className="px-4 py-3 font-medium text-slate-100 whitespace-nowrap">
                            {job.projectName}
                          </td>
                          <td className="px-3 py-3 text-indigo-300 whitespace-nowrap">
                            {formatDomainLabel(job.domain, job.customDomain)}
                          </td>
                          <td className="px-3 py-3 font-mono text-slate-300 whitespace-nowrap">
                            {job.modelId}
                          </td>
                          <td className="px-3 py-3 text-slate-400 whitespace-nowrap">
                            {job.backendMode === 'remote_gpu_worker'
                              ? 'GPU Worker'
                              : job.backendMode === 'historical_baseline'
                                ? 'Historical'
                                : 'Unconnected'}
                          </td>
                          <td className="px-3 py-3 text-right font-mono text-slate-400">
                            {base !== undefined ? base.toFixed(2) : '—'}
                          </td>
                          <td className="px-3 py-3 text-right font-mono font-semibold text-slate-100">
                            {tuned !== undefined ? tuned.toFixed(2) : '—'}
                          </td>
                          <td
                            className={`px-3 py-3 text-right font-mono ${
                              delta !== null && delta < 0
                                ? 'text-emerald-400'
                                : delta !== null
                                  ? 'text-amber-300'
                                  : 'text-slate-500'
                            }`}
                          >
                            {delta !== null ? `${delta >= 0 ? '+' : ''}${delta.toFixed(1)}%` : '—'}
                          </td>
                          <td className="px-4 py-3 text-right font-mono text-slate-400 whitespace-nowrap">
                            {formatDateTime(job.createdAt)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
