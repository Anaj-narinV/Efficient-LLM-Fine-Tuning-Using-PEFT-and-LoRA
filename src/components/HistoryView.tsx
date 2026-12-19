import { useState } from 'react';
import { ArrowUpRight, Search } from 'lucide-react';
import { formatDomainLabel, PREDEFINED_DOMAINS } from '../lib/domains.ts';
import {
  formatDateTime,
  formatJobStatusLabel,
  type JobStatus,
  type ProjectDomain,
  type TrainingJobRecord,
} from '../types/studio.ts';

interface HistoryViewProps {
  jobs: TrainingJobRecord[];
  onInspectInMonitor: (jobId: string) => void;
}

function statusTextClass(status: JobStatus): string {
  switch (status) {
    case 'completed':
      return 'text-emerald-400';
    case 'failed':
      return 'text-rose-400';
    case 'worker_not_configured':
      return 'text-amber-300';
    case 'cancelled':
      return 'text-slate-400';
    default:
      return 'text-indigo-300';
  }
}

export function HistoryView({ jobs, onInspectInMonitor }: HistoryViewProps) {
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | JobStatus>('all');
  const [domainFilter, setDomainFilter] = useState<'all' | ProjectDomain>('all');
  const [selectedId, setSelectedId] = useState<string | null>(jobs[0]?.id ?? null);

  const filtered = jobs.filter((job) => {
    const jobDomain = job.domain ?? 'general_qa';
    const matchesDomain = domainFilter === 'all' || jobDomain === domainFilter;
    const matchesStatus = statusFilter === 'all' || job.status === statusFilter;
    const q = query.trim().toLowerCase();
    const domainText = formatDomainLabel(job.domain, job.customDomain).toLowerCase();
    const matchesQuery =
      !q ||
      job.projectName.toLowerCase().includes(q) ||
      job.modelId.toLowerCase().includes(q) ||
      job.datasetName.toLowerCase().includes(q) ||
      domainText.includes(q);
    return matchesDomain && matchesStatus && matchesQuery;
  });

  const detailJob = filtered.find((j) => j.id === selectedId) ?? filtered[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold text-slate-50 tracking-tight">
              Experiment History
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Compare past fine-tuning experiments, hyperparameters, and recorded evaluation metrics
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search project, model, domain…"
                className="input-dark pl-8 pr-3 py-1.5 text-xs rounded-lg w-56"
              />
            </div>

            <select
              value={domainFilter}
              onChange={(e) => setDomainFilter(e.target.value as 'all' | ProjectDomain)}
              aria-label="Filter by domain"
              className="input-dark px-2.5 py-1.5 text-xs rounded-lg cursor-pointer"
            >
              <option value="all">All Domains</option>
              {PREDEFINED_DOMAINS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="segmented-dark inline-flex flex-wrap items-center gap-1 p-1 rounded-lg w-fit">
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'completed', label: 'Completed' },
              { id: 'running', label: 'Running' },
              { id: 'failed', label: 'Failed' },
              { id: 'cancelled', label: 'Cancelled' },
              { id: 'worker_not_configured', label: 'Awaiting Worker' },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setStatusFilter(opt.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
                statusFilter === opt.id ? 'segmented-btn-active' : 'segmented-btn-idle'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="glass-panel rounded-xl overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-12 text-center text-sm text-slate-400">
            No experiments match your current filters.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-950/40 border-b border-slate-800/80 text-slate-400">
                <tr>
                  <th className="text-left px-4 py-3 font-medium">Project</th>
                  <th className="text-left px-4 py-3 font-medium">Domain</th>
                  <th className="text-left px-4 py-3 font-medium">Model</th>
                  <th className="text-left px-4 py-3 font-medium">Dataset</th>
                  <th className="text-left px-4 py-3 font-medium">Status</th>
                  <th className="text-right px-4 py-3 font-medium">Tuned PPL</th>
                  <th className="text-right px-4 py-3 font-medium">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {filtered.map((job) => (
                  <tr
                    key={job.id}
                    onClick={() => setSelectedId(job.id)}
                    className={`cursor-pointer transition-colors ${
                      detailJob?.id === job.id
                        ? 'bg-indigo-500/10'
                        : 'hover:bg-indigo-500/[0.05]'
                    }`}
                  >
                    <td className="px-4 py-3 font-medium text-slate-100 whitespace-nowrap">
                      {job.projectName}
                    </td>
                    <td className="px-4 py-3 text-indigo-300 whitespace-nowrap">
                      {formatDomainLabel(job.domain, job.customDomain)}
                    </td>
                    <td className="px-4 py-3 text-slate-300 font-mono truncate max-w-[190px]">
                      {job.modelId}
                    </td>
                    <td className="px-4 py-3 text-slate-400 truncate max-w-[160px]">
                      {job.datasetName}
                    </td>
                    <td className="px-4 py-3 font-medium whitespace-nowrap">
                      <span className={statusTextClass(job.status)}>
                        {formatJobStatusLabel(job.status)}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-100">
                      {job.evalMetrics?.tunedPpl !== undefined
                        ? job.evalMetrics.tunedPpl.toFixed(2)
                        : '—'}
                    </td>
                    <td className="px-4 py-3 text-right text-slate-400 font-mono tabular-nums whitespace-nowrap">
                      {formatDateTime(job.createdAt)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {detailJob && (
        <section className="glass-panel rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">{detailJob.projectName}</h3>
              <p className="text-xs text-slate-400 mt-0.5 tabular-nums">
                <span className="font-medium text-indigo-300">
                  {formatDomainLabel(detailJob.domain, detailJob.customDomain)}
                </span>{' '}
                · <span className="font-mono text-slate-300">{detailJob.modelId}</span> ·{' '}
                {detailJob.datasetName} · {formatJobStatusLabel(detailJob.status)}
              </p>
            </div>
            <button
              type="button"
              onClick={() => onInspectInMonitor(detailJob.id)}
              className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg cursor-pointer whitespace-nowrap"
            >
              Open in Training Monitor
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs tabular-nums pt-4 border-t border-slate-800/70">
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">LoRA Rank</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.loraR}
              </div>
            </div>
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">LoRA Alpha</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.loraAlpha}
              </div>
            </div>
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">Learning Rate</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.lr}
              </div>
            </div>
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">Epochs</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.epochs}
              </div>
            </div>
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">Sequence Length</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.maxSeqLength}
              </div>
            </div>
            <div className="glass-subsurface rounded-lg p-3">
              <div className="text-slate-400">Precision</div>
              <div className="font-mono font-semibold text-slate-100 mt-1">
                {detailJob.config.precision} ({detailJob.config.quantization})
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
