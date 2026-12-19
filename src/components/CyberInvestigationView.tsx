import { useMemo, useState, type DragEvent } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Download,
  FileText,
  FolderClock,
  Loader2,
  Play,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { OFFICIAL_PROJECT_TITLE } from '../lib/cyberReport.ts';
import type { ClassificationEvaluation } from '../lib/cyberDetector.ts';
import {
  formatDateTime,
  type CyberBenchmarkResult,
  type CyberInvestigationRecord,
  type ProjectRecord,
  type SeedTask,
  type TrainingJobRecord,
  type WorkerStatusSummary,
} from '../types/studio.ts';

interface CyberInvestigationViewProps {
  jobs: TrainingJobRecord[];
  projects: ProjectRecord[];
  investigations: CyberInvestigationRecord[];
  workerStatus: WorkerStatusSummary;
  onInvestigationSaved: () => Promise<void>;
  onInvestigationDeleted: () => Promise<void>;
}

type CyberSubTab = 'analyze' | 'evaluate' | 'reports';

function downloadTextFile(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function severityTextClass(severity: 'Low' | 'Medium' | 'High' | 'Critical'): string {
  switch (severity) {
    case 'Critical':
      return 'text-rose-400';
    case 'High':
      return 'text-amber-300';
    case 'Medium':
      return 'text-indigo-300';
    default:
      return 'text-emerald-400';
  }
}

function parseTestItemsClient(raw: string): SeedTask[] {
  const trimmed = raw.replace(/^\uFEFF/, '').trim();
  if (!trimmed) return [];
  const items: SeedTask[] = [];
  if (trimmed.startsWith('[')) {
    const parsed = JSON.parse(trimmed) as unknown;
    if (Array.isArray(parsed)) {
      for (const row of parsed) {
        if (row && typeof row === 'object') {
          const obj = row as Record<string, unknown>;
          const instruction = String(obj.instruction ?? obj.prompt ?? obj.question ?? '').trim();
          const input = String(obj.input ?? obj.context ?? '').trim();
          const response = String(obj.response ?? obj.answer ?? obj.output ?? '').trim();
          if (instruction && response) items.push({ instruction, input, response });
        }
      }
      return items;
    }
  }
  for (const line of trimmed.split(/\r?\n/)) {
    const l = line.trim();
    if (!l.startsWith('{')) continue;
    const obj = JSON.parse(l) as Record<string, unknown>;
    const instruction = String(obj.instruction ?? obj.prompt ?? obj.question ?? '').trim();
    const input = String(obj.input ?? obj.context ?? '').trim();
    const response = String(obj.response ?? obj.answer ?? obj.output ?? '').trim();
    if (instruction && response) items.push({ instruction, input, response });
  }
  return items;
}

export function CyberInvestigationView({
  jobs,
  projects,
  investigations,
  workerStatus,
  onInvestigationSaved,
  onInvestigationDeleted,
}: CyberInvestigationViewProps) {
  const liveGpuJobs = useMemo(
    () =>
      jobs.filter(
        (j) =>
          j.status === 'completed' &&
          j.backendMode === 'remote_gpu_worker' &&
          Boolean(j.adapterId) &&
          j.adapterId !== 'outputs/smoke-test'
      ),
    [jobs]
  );

  const defaultJob =
    liveGpuJobs.find((j) => j.modelId === 'Qwen/Qwen2.5-1.5B-Instruct') ?? liveGpuJobs[0] ?? null;

  const [subTab, setSubTab] = useState<CyberSubTab>('analyze');

  // --- Analyze Incident state ---
  const [title, setTitle] = useState('');
  const [filename, setFilename] = useState('security_logs.csv');
  const [rawInput, setRawInput] = useState('');
  const [selectedJobId, setSelectedJobId] = useState<string>(defaultJob?.id ?? '');
  const [compareBase, setCompareBase] = useState(true);
  const [dragActive, setDragActive] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [activeInvestigation, setActiveInvestigation] = useState<CyberInvestigationRecord | null>(
    investigations[0] ?? null
  );
  const [showRawMarkdown, setShowRawMarkdown] = useState(false);

  // --- Evaluation state ---
  const [evalFilename, setEvalFilename] = useState('labeled_traffic.csv');
  const [evalInput, setEvalInput] = useState('');
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [classificationMetrics, setClassificationMetrics] =
    useState<ClassificationEvaluation | null>(null);
  const [evalRecordCount, setEvalRecordCount] = useState<number>(0);

  const [benchJobId, setBenchJobId] = useState<string>(defaultJob?.id ?? '');
  const [benchSourceMode, setBenchSourceMode] = useState<'project' | 'custom'>('custom');
  const [benchCustomInput, setBenchCustomInput] = useState('');
  const [benchMaxItems, setBenchMaxItems] = useState<number>(5);
  const [benchRunning, setBenchRunning] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [benchResult, setBenchResult] = useState<CyberBenchmarkResult | null>(null);

  const activeJobId = selectedJobId || defaultJob?.id || '';
  const activeBenchJobId = benchJobId || defaultJob?.id || '';
  const benchJobObj = liveGpuJobs.find((j) => j.id === activeBenchJobId) ?? null;
  const benchProjectObj = benchJobObj
    ? projects.find((p) => p.id === benchJobObj.projectId) ?? null
    : null;

  function handleReadFile(file: File, target: 'analyze' | 'eval' | 'bench') {
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      if (target === 'analyze') {
        setFilename(file.name);
        setRawInput(text);
        if (!title.trim()) setTitle(`Incident Analysis — ${file.name}`);
      } else if (target === 'eval') {
        setEvalFilename(file.name);
        setEvalInput(text);
      } else {
        setBenchCustomInput(text);
      }
    };
    reader.onerror = () => {
      if (target === 'analyze') setAnalyzeError('Could not read the selected file.');
      else if (target === 'eval') setEvalError('Could not read the selected evaluation file.');
      else setBenchError('Could not read the selected test questions file.');
    };
    reader.readAsText(file);
  }

  function handleAnalyzeDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleReadFile(file, 'analyze');
  }

  async function handleRunInvestigation(e: React.FormEvent) {
    e.preventDefault();
    if (!rawInput.trim()) {
      setAnalyzeError(
        'Upload or paste CIC-IDS2017 CSV rows, JSON/JSONL records, or security logs first.'
      );
      return;
    }
    setAnalyzing(true);
    setAnalyzeError(null);
    try {
      const res = await fetch('/api/studio/cyber/investigate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: title.trim() || `Incident Analysis — ${filename}`,
          filename,
          content: rawInput,
          jobId: activeJobId || undefined,
          compareBase,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as CyberInvestigationRecord & {
        error?: string;
      };
      if (!res.ok) {
        throw new Error(payload.error || `Investigation failed (HTTP ${res.status})`);
      }
      setActiveInvestigation(payload);
      await onInvestigationSaved();
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : 'Investigation failed');
    } finally {
      setAnalyzing(false);
    }
  }

  async function handleRunDetectionEvaluation(e: React.FormEvent) {
    e.preventDefault();
    if (!evalInput.trim()) {
      setEvalError('Upload or paste labeled CIC-IDS2017 CSV or labeled security log records.');
      return;
    }
    setEvalRunning(true);
    setEvalError(null);
    try {
      const res = await fetch('/api/studio/cyber/evaluate-detection', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: evalFilename,
          content: evalInput,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as {
        recordCount?: number;
        detectedFacts?: { classificationMetrics: ClassificationEvaluation | null };
        error?: string;
      };
      if (!res.ok) {
        throw new Error(payload.error || `Evaluation failed (HTTP ${res.status})`);
      }
      const metrics = payload.detectedFacts?.classificationMetrics ?? null;
      if (!metrics) {
        throw new Error(
          'No ground-truth Label / attack_category / attack_type column was detected in the uploaded rows.'
        );
      }
      setEvalRecordCount(payload.recordCount ?? metrics.evaluatedCount);
      setClassificationMetrics(metrics);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Detection evaluation failed');
    } finally {
      setEvalRunning(false);
    }
  }

  async function handleRunBenchmark(e: React.FormEvent) {
    e.preventDefault();
    if (!activeBenchJobId) {
      setBenchError('No completed live GPU LoRA job is selected.');
      return;
    }
    let testItems: SeedTask[] | undefined;
    if (benchSourceMode === 'custom') {
      try {
        testItems = parseTestItemsClient(benchCustomInput);
      } catch (err) {
        setBenchError(
          err instanceof Error ? err.message : 'Could not parse JSON/JSONL test questions.'
        );
        return;
      }
      if (testItems.length === 0) {
        setBenchError(
          'Provide at least one held-out JSONL/JSON test question with "instruction" and "response" fields.'
        );
        return;
      }
    }

    setBenchRunning(true);
    setBenchError(null);
    try {
      const res = await fetch('/api/studio/cyber/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobId: activeBenchJobId,
          maxItems: benchMaxItems,
          testItems,
        }),
      });
      const payload = (await res.json().catch(() => ({}))) as CyberBenchmarkResult & {
        error?: string;
      };
      if (!res.ok) {
        throw new Error(payload.error || `Benchmark failed (HTTP ${res.status})`);
      }
      setBenchResult(payload);
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : 'Live benchmark failed');
    } finally {
      setBenchRunning(false);
    }
  }

  async function handleDeleteSavedReport(id: string) {
    await fetch(`/api/studio/cyber/investigations/${id}`, { method: 'DELETE' });
    if (activeInvestigation?.id === id) {
      setActiveInvestigation(null);
    }
    await onInvestigationDeleted();
  }

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <div className="text-xs font-medium text-indigo-300">
              AdaptAI Studio · Cybersecurity Domain Module · {OFFICIAL_PROJECT_TITLE}
            </div>
            <h1 className="text-xl sm:text-2xl font-semibold text-slate-50 tracking-tight text-balance">
              AI-Based Cybersecurity Incident Investigation Assistant
            </h1>
            <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
              Domain-specific demonstration module for the <strong className="text-slate-200">Cybersecurity</strong> use case.
              Other domains use the Project Wizard, Training Monitor, and Model Playground directly without cybersecurity detection rules.
            </p>
          </div>

          <div className="segmented-dark inline-flex items-center p-1 rounded-lg shrink-0 self-start">
            <button
              type="button"
              onClick={() => setSubTab('analyze')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                subTab === 'analyze' ? 'segmented-btn-active' : 'segmented-btn-idle'
              }`}
            >
              <ShieldAlert className="w-3.5 h-3.5" />
              Analyze Incident
            </button>
            <button
              type="button"
              onClick={() => setSubTab('evaluate')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                subTab === 'evaluate' ? 'segmented-btn-active' : 'segmented-btn-idle'
              }`}
            >
              <Scale className="w-3.5 h-3.5" />
              Evaluation &amp; Metrics
            </button>
            <button
              type="button"
              onClick={() => setSubTab('reports')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                subTab === 'reports' ? 'segmented-btn-active' : 'segmented-btn-idle'
              }`}
            >
              <FolderClock className="w-3.5 h-3.5" />
              Saved Reports ({investigations.length})
            </button>
          </div>
        </div>

        <div className="pt-3 border-t border-slate-800/70 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 tabular-nums">
          <span>
            GPU Worker:{' '}
            <span
              className={
                workerStatus.gpuWorkerReachable
                  ? 'text-emerald-300'
                  : workerStatus.gpuWorkerConfigured
                    ? 'text-amber-300'
                    : 'text-slate-300'
              }
            >
              {workerStatus.gpuWorkerReachable
                ? `Connected (${workerStatus.gpuDetails?.deviceName ?? 'CUDA'})`
                : workerStatus.gpuWorkerConfigured
                  ? 'Configured (unreachable)'
                  : 'Not connected'}
            </span>
          </span>
          <span aria-hidden="true">·</span>
          <span>{liveGpuJobs.length} completed LoRA adapter(s)</span>
          <span aria-hidden="true">·</span>
          <span>{investigations.length} saved incident report(s)</span>
        </div>
      </section>

      {/* SUB-TAB 1: ANALYZE INCIDENT */}
      {subTab === 'analyze' && (
        <div className="space-y-6 view-enter">
          <form onSubmit={handleRunInvestigation} className="glass-panel rounded-2xl p-6 space-y-5">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300">Incident Title</span>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="e.g., Edge Firewall DDoS / PortScan Investigation"
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300">
                  Fine-Tuned Qwen LoRA Adapter
                </span>
                <select
                  value={activeJobId}
                  onChange={(e) => setSelectedJobId(e.target.value)}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
                >
                  {liveGpuJobs.length === 0 ? (
                    <option value="">No completed GPU Qwen LoRA job available</option>
                  ) : (
                    liveGpuJobs.map((j) => (
                      <option key={j.id} value={j.id}>
                        {j.projectName} · {j.modelId} ({j.remoteJobId ?? j.id})
                      </option>
                    ))
                  )}
                </select>
              </label>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleAnalyzeDrop}
              className={`border-2 border-dashed rounded-xl p-6 text-center transition-colors ${
                dragActive
                  ? 'border-indigo-400/70 bg-indigo-500/10'
                  : 'border-slate-700/80 hover:border-slate-600 bg-slate-950/35'
              }`}
            >
              <UploadCloud className="w-7 h-7 text-indigo-300 mx-auto mb-2" />
              <div className="text-xs font-medium text-slate-200">
                Drop CIC-IDS2017 CSV, JSONL/JSON security logs, or syslog/firewall text here
              </div>
              <div className="text-[11px] text-slate-400 mt-1 mb-3">
                Current file label: <span className="font-mono text-slate-200">{filename}</span>
              </div>
              <label className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-1.5 rounded-lg cursor-pointer">
                Choose Log / Traffic File
                <input
                  type="file"
                  accept=".csv,.json,.jsonl,.log,.txt"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleReadFile(f, 'analyze');
                  }}
                />
              </label>
            </div>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-300">
                Or Paste Security Logs / CIC-IDS2017 CSV Rows
              </span>
              <textarea
                rows={6}
                value={rawInput}
                onChange={(e) => setRawInput(e.target.value)}
                placeholder="Paste CSV rows (with CIC-IDS2017 headers such as Destination Port, Flow Duration, Flow Packets/s, SYN Flag Count, ...) or JSON/JSONL/syslog lines."
                className="input-dark w-full font-mono text-xs rounded-lg p-3"
              />
            </label>

            {analyzeError && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-200 p-3 text-xs flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
                <span>{analyzeError}</span>
              </div>
            )}

            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pt-1">
              <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={compareBase}
                  onChange={(e) => setCompareBase(e.target.checked)}
                  className="rounded"
                />
                Include Base Model comparison (Qwen without LoRA)
              </label>

              <button
                type="submit"
                disabled={analyzing || !rawInput.trim()}
                className="btn-primary inline-flex items-center justify-center gap-2 disabled:opacity-45 text-sm font-medium px-5 py-2.5 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Analyzing &amp; Generating Explanation…
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4" />
                    Run Incident Investigation
                  </>
                )}
              </button>
            </div>
          </form>

          {activeInvestigation && (
            <div className="space-y-6 view-enter">
              {/* Report Header & Export Bar */}
              <section className="glass-panel rounded-2xl p-6 space-y-4">
                <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                  <div className="space-y-1">
                    <div className="text-xs text-slate-400 tabular-nums font-mono">
                      Report ID {activeInvestigation.id} ·{' '}
                      {formatDateTime(activeInvestigation.createdAt)} · Source:{' '}
                      {activeInvestigation.sourceFilename}
                    </div>
                    <h2 className="text-lg font-semibold text-slate-50">
                      {activeInvestigation.title}
                    </h2>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => setShowRawMarkdown((v) => !v)}
                      className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <FileText className="w-3.5 h-3.5" />
                      {showRawMarkdown ? 'Hide Markdown' : 'Preview Markdown'}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile(
                          `${activeInvestigation.id}_incident_report.md`,
                          activeInvestigation.reportMarkdown,
                          'text/markdown;charset=utf-8'
                        )
                      }
                      className="btn-primary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download Report (.md)
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile(
                          `${activeInvestigation.id}_incident_report.json`,
                          JSON.stringify(activeInvestigation, null, 2),
                          'application/json;charset=utf-8'
                        )
                      }
                      className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download JSON
                    </button>
                  </div>
                </div>

                {showRawMarkdown && (
                  <pre className="bg-[#050811] border border-slate-800/80 text-slate-200 rounded-xl p-4 text-xs font-mono overflow-x-auto max-h-96 overflow-y-auto whitespace-pre-wrap">
                    {activeInvestigation.reportMarkdown}
                  </pre>
                )}
              </section>

              {/* Section A: Detected Facts */}
              <section className="glass-panel rounded-2xl p-6 space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-slate-800/70 pb-4">
                  <div>
                    <div className="text-xs font-medium text-emerald-400 flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4" />
                      Detected Facts — Deterministic Detection Model (Measured Telemetry)
                    </div>
                    <h3 className="text-base font-semibold text-slate-100 mt-0.5">
                      Primary Finding: {activeInvestigation.detectedFacts.topAttackCategory}
                    </h3>
                  </div>
                  <div
                    className={`text-sm font-semibold tabular-nums ${severityTextClass(
                      activeInvestigation.detectedFacts.severity
                    )}`}
                  >
                    Severity: {activeInvestigation.detectedFacts.severity}
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5 text-xs tabular-nums">
                  <div className="glass-subsurface rounded-xl p-3.5">
                    <div className="text-slate-400">Total Records</div>
                    <div className="font-display text-lg font-semibold text-slate-50 mt-0.5">
                      {activeInvestigation.detectedFacts.totalRecords}
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3.5">
                    <div className="text-slate-400">Malicious / Anomalous</div>
                    <div className="font-display text-lg font-semibold text-rose-400 mt-0.5">
                      {activeInvestigation.detectedFacts.maliciousRecords}
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3.5">
                    <div className="text-slate-400">Benign</div>
                    <div className="font-display text-lg font-semibold text-emerald-400 mt-0.5">
                      {activeInvestigation.detectedFacts.benignRecords}
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3.5">
                    <div className="text-slate-400">Peak Flow Rate</div>
                    <div className="text-sm font-semibold font-mono text-slate-100 mt-1">
                      {activeInvestigation.detectedFacts.peakPacketRate !== null
                        ? `${activeInvestigation.detectedFacts.peakPacketRate} pkt/s`
                        : 'N/A'}
                    </div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {activeInvestigation.detectedFacts.peakByteRate !== null
                        ? `${activeInvestigation.detectedFacts.peakByteRate} B/s`
                        : 'Byte rate N/A'}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
                  <div className="glass-subsurface rounded-xl p-4 space-y-2">
                    <div className="font-semibold text-slate-100">Category Breakdown</div>
                    <div className="space-y-1.5 tabular-nums">
                      {Object.entries(activeInvestigation.detectedFacts.categoryCounts).map(
                        ([cat, count]) => (
                          <div key={cat} className="flex justify-between gap-2 text-slate-400">
                            <span className="truncate">{cat}</span>
                            <span className="font-mono font-medium text-slate-100">{count}</span>
                          </div>
                        )
                      )}
                    </div>
                  </div>

                  <div className="glass-subsurface rounded-xl p-4 space-y-2">
                    <div className="font-semibold text-slate-100">Observed Ports &amp; Flags</div>
                    <div className="text-slate-400 tabular-nums space-y-1.5">
                      <div>
                        Ports:{' '}
                        {activeInvestigation.detectedFacts.observedDestinationPorts.length > 0
                          ? activeInvestigation.detectedFacts.observedDestinationPorts
                              .map((p) => `${p.port} (${p.count})`)
                              .join(', ')
                          : 'None recorded'}
                      </div>
                      <div>
                        Source IPs:{' '}
                        {activeInvestigation.detectedFacts.observedSourceIps.length > 0
                          ? activeInvestigation.detectedFacts.observedSourceIps
                              .map((ip) => `${ip.ip} (${ip.count})`)
                              .join(', ')
                          : 'None recorded'}
                      </div>
                      <div className="font-mono text-[11px] text-slate-200 pt-1">
                        SYN={activeInvestigation.detectedFacts.tcpFlagsTotal.syn} · RST=
                        {activeInvestigation.detectedFacts.tcpFlagsTotal.rst} · ACK=
                        {activeInvestigation.detectedFacts.tcpFlagsTotal.ack} · PSH=
                        {activeInvestigation.detectedFacts.tcpFlagsTotal.psh}
                      </div>
                    </div>
                  </div>

                  <div className="glass-subsurface rounded-xl p-4 space-y-2">
                    <div className="font-semibold text-slate-100">Matched Detection Signals</div>
                    {activeInvestigation.detectedFacts.matchedSignals.length === 0 ? (
                      <p className="text-slate-400">No malicious signature triggered.</p>
                    ) : (
                      <ul className="space-y-1 text-slate-300 list-disc pl-4">
                        {activeInvestigation.detectedFacts.matchedSignals.map((sig, i) => (
                          <li key={i}>{sig}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>

                {/* Top Evidence Rows */}
                <div className="overflow-x-auto border border-slate-800/80 rounded-xl bg-[#060912]/50">
                  <table className="w-full text-xs">
                    <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                      <tr>
                        <th className="text-left px-3 py-2.5 font-medium">Row</th>
                        <th className="text-left px-3 py-2.5 font-medium">Detected Category</th>
                        <th className="text-right px-3 py-2.5 font-medium">Confidence</th>
                        <th className="text-left px-3 py-2.5 font-medium">Telemetry Evidence</th>
                        <th className="text-left px-3 py-2.5 font-medium">Detection Reason</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {activeInvestigation.detectedFacts.evidenceSamples.map((ev) => (
                        <tr key={ev.rowIndex}>
                          <td className="px-3 py-2.5 text-slate-400 font-mono tabular-nums">
                            {ev.rowIndex}
                          </td>
                          <td className="px-3 py-2.5 font-medium text-slate-100 whitespace-nowrap">
                            {ev.predictedCategory}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                            {(ev.confidence * 100).toFixed(0)}%
                          </td>
                          <td className="px-3 py-2.5 font-mono text-[11px] text-slate-300 max-w-xs truncate">
                            {ev.rawSummary}
                          </td>
                          <td className="px-3 py-2.5 text-slate-400">{ev.reasons.join('; ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Section B: AI-Generated Hypotheses & Recommendations */}
              <section className="glass-panel rounded-2xl p-6 space-y-4">
                <div className="border-b border-slate-800/70 pb-4 space-y-1">
                  <div className="text-xs font-medium text-indigo-300 flex items-center gap-1.5">
                    <Cpu className="w-4 h-4" />
                    AI-Generated Hypotheses, Investigation Steps &amp; Recommendations
                  </div>
                  <p className="text-xs text-slate-400">
                    Important distinction: Statements below are generated by the fine-tuned language model strictly from the Measured Detected Facts above and require analyst verification before containment changes.
                  </p>
                </div>

                {activeInvestigation.aiExplanation.available &&
                activeInvestigation.aiExplanation.tunedExplanation ? (
                  <div
                    className={`grid gap-4 ${
                      activeInvestigation.aiExplanation.baseComparison
                        ? 'grid-cols-1 lg:grid-cols-2'
                        : 'grid-cols-1'
                    }`}
                  >
                    <div className="rounded-xl border border-indigo-400/25 bg-indigo-500/[0.06] p-4 space-y-2">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-semibold text-indigo-200">
                          Fine-Tuned Qwen LoRA Assistant
                        </span>
                        <span className="text-slate-400 font-mono truncate max-w-[200px]">
                          {activeInvestigation.modelId}
                        </span>
                      </div>
                      <div className="text-xs sm:text-sm text-slate-100 whitespace-pre-wrap leading-relaxed">
                        {activeInvestigation.aiExplanation.tunedExplanation}
                      </div>
                    </div>

                    {activeInvestigation.aiExplanation.baseComparison && (
                      <div className="glass-subsurface rounded-xl p-4 space-y-2">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-slate-300">
                            Base Model Comparison (No LoRA)
                          </span>
                          <span className="text-slate-400 font-mono truncate max-w-[200px]">
                            {activeInvestigation.modelId}
                          </span>
                        </div>
                        <div className="text-xs sm:text-sm text-slate-300 whitespace-pre-wrap leading-relaxed">
                          {activeInvestigation.aiExplanation.baseComparison}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-100 p-4 text-xs leading-relaxed">
                    <div className="font-semibold">AI Explanation Unavailable</div>
                    <p className="mt-1 text-amber-200/85">
                      {activeInvestigation.aiExplanation.error ??
                        'Live GPU worker or LoRA adapter could not be reached. Deterministic Detected Facts above remain valid.'}
                    </p>
                  </div>
                )}
              </section>
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 2: EVALUATION & METRICS */}
      {subTab === 'evaluate' && (
        <div className="space-y-6 view-enter">
          <section className="glass-panel rounded-2xl p-6 space-y-5">
            <div className="space-y-1">
              <div className="text-xs font-medium text-indigo-300 flex items-center gap-1.5">
                <BarChart3 className="w-4 h-4" />
                Detection Model Classification Evaluation
              </div>
              <h2 className="text-base font-semibold text-slate-50">
                Evaluate Accuracy, Precision, Recall, Macro F1 &amp; Confusion Matrix
              </h2>
              <p className="text-xs text-slate-400">
                Upload or paste ground-truth labeled CIC-IDS2017 CSV rows or labeled security logs (with a Label / attack_category column) to measure actual classification performance.
              </p>
            </div>

            <form onSubmit={handleRunDetectionEvaluation} className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs text-slate-400">
                  Selected file:{' '}
                  <span className="font-mono text-slate-200">{evalFilename}</span>
                </span>
                <label className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-1.5 rounded-lg cursor-pointer">
                  Load Labeled CSV / JSONL
                  <input
                    type="file"
                    accept=".csv,.json,.jsonl"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleReadFile(f, 'eval');
                    }}
                  />
                </label>
              </div>

              <textarea
                rows={5}
                value={evalInput}
                onChange={(e) => setEvalInput(e.target.value)}
                placeholder="Paste labeled CIC-IDS2017 CSV or labeled JSONL records containing a Label / attack_category field..."
                className="input-dark w-full font-mono text-xs rounded-lg p-3"
              />

              {evalError && (
                <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-200 p-3 text-xs">
                  {evalError}
                </div>
              )}

              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={evalRunning || !evalInput.trim()}
                  className="btn-primary inline-flex items-center gap-2 disabled:opacity-45 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer"
                >
                  {evalRunning ? 'Computing Metrics…' : 'Compute Detection Metrics'}
                </button>
              </div>
            </form>

            {classificationMetrics && (
              <div className="space-y-4 pt-4 border-t border-slate-800/70">
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs tabular-nums">
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Evaluated Rows</div>
                    <div className="font-display text-base font-semibold text-slate-50 mt-0.5">
                      {evalRecordCount}
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Accuracy</div>
                    <div className="font-display text-base font-semibold text-slate-50 mt-0.5">
                      {(classificationMetrics.accuracy * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Macro Precision</div>
                    <div className="font-display text-base font-semibold text-slate-50 mt-0.5">
                      {(classificationMetrics.macroPrecision * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Macro Recall</div>
                    <div className="font-display text-base font-semibold text-slate-50 mt-0.5">
                      {(classificationMetrics.macroRecall * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Macro F1</div>
                    <div className="font-display text-base font-semibold text-indigo-300 mt-0.5">
                      {(classificationMetrics.macroF1 * 100).toFixed(2)}%
                    </div>
                  </div>
                </div>

                <div className="overflow-x-auto border border-slate-800/80 rounded-xl bg-[#060912]/50">
                  <table className="w-full text-xs tabular-nums">
                    <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                      <tr>
                        <th className="text-left px-3 py-2.5 font-medium">Attack Class</th>
                        <th className="text-right px-3 py-2.5 font-medium">Precision</th>
                        <th className="text-right px-3 py-2.5 font-medium">Recall</th>
                        <th className="text-right px-3 py-2.5 font-medium">F1 Score</th>
                        <th className="text-right px-3 py-2.5 font-medium">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {classificationMetrics.perClass.map((row) => (
                        <tr key={row.label}>
                          <td className="px-3 py-2.5 font-medium text-slate-100">{row.label}</td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-300">
                            {(row.precision * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-300">
                            {(row.recall * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono font-medium text-slate-100">
                            {(row.f1 * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-400">
                            {row.support}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-200">
                    Confusion Matrix (Rows = Ground Truth, Columns = Predicted)
                  </div>
                  <div className="overflow-x-auto border border-slate-800/80 rounded-xl bg-[#060912]/50">
                    <table className="w-full text-xs tabular-nums">
                      <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                        <tr>
                          <th className="text-left px-3 py-2.5 font-medium">
                            Actual \ Predicted
                          </th>
                          {classificationMetrics.labels.map((l) => (
                            <th
                              key={l}
                              className="text-right px-3 py-2.5 font-medium whitespace-nowrap"
                            >
                              {l}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {classificationMetrics.labels.map((rowLabel, rIdx) => (
                          <tr key={rowLabel}>
                            <td className="px-3 py-2.5 font-medium text-slate-200 whitespace-nowrap">
                              {rowLabel}
                            </td>
                            {classificationMetrics.confusionMatrix[rIdx].map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`px-3 py-2.5 text-right font-mono ${
                                  rIdx === cIdx && val > 0
                                    ? 'font-semibold text-emerald-300 bg-emerald-500/10'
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
            )}
          </section>

          {/* Held-out Live LLM Comparison */}
          <section className="glass-panel rounded-2xl p-6 space-y-5">
            <div className="space-y-1">
              <div className="text-xs font-medium text-indigo-300 flex items-center gap-1.5">
                <Scale className="w-4 h-4" />
                Live Base vs. Fine-Tuned Qwen Benchmark (Held-Out Questions)
              </div>
              <h2 className="text-base font-semibold text-slate-50">
                Compare Base Qwen2.5-1.5B vs. Fine-Tuned LoRA Adapter on Identical Prompts
              </h2>
              <p className="text-xs text-slate-400">
                Executes live greedy generation (temperature = 0) on the Colab GPU worker for both the Base model and Fine-Tuned adapter, measuring exact ROUGE-1, ROUGE-2, ROUGE-L, and latency.
              </p>
            </div>

            <form onSubmit={handleRunBenchmark} className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <label className="space-y-1.5 md:col-span-2">
                  <span className="text-xs font-medium text-slate-300">Completed GPU LoRA Job</span>
                  <select
                    value={activeBenchJobId}
                    onChange={(e) => setBenchJobId(e.target.value)}
                    className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
                  >
                    {liveGpuJobs.length === 0 ? (
                      <option value="">No completed GPU job available</option>
                    ) : (
                      liveGpuJobs.map((j) => (
                        <option key={j.id} value={j.id}>
                          {j.projectName} · {j.modelId} ({j.remoteJobId ?? j.id})
                        </option>
                      ))
                    )}
                  </select>
                </label>

                <label className="space-y-1.5">
                  <span className="text-xs font-medium text-slate-300">
                    Questions to Evaluate (1–10)
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={benchMaxItems}
                    onChange={(e) =>
                      setBenchMaxItems(Math.max(1, Math.min(10, Number(e.target.value) || 1)))
                    }
                    className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                  />
                </label>
              </div>

              <div className="segmented-dark flex flex-wrap items-center gap-1 p-1 rounded-lg w-fit">
                <button
                  type="button"
                  onClick={() => setBenchSourceMode('custom')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md cursor-pointer transition-colors ${
                    benchSourceMode === 'custom' ? 'segmented-btn-active' : 'segmented-btn-idle'
                  }`}
                >
                  Upload / Paste Held-Out Questions
                </button>
                <button
                  type="button"
                  onClick={() => setBenchSourceMode('project')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md cursor-pointer transition-colors ${
                    benchSourceMode === 'project' ? 'segmented-btn-active' : 'segmented-btn-idle'
                  }`}
                >
                  Use Project Validation Split ({benchProjectObj?.dataset?.testCount ?? 0} rows)
                </button>
              </div>

              {benchSourceMode === 'custom' ? (
                <div className="space-y-2">
                  <div className="flex justify-end">
                    <label className="btn-secondary inline-flex items-center gap-1.5 text-xs font-medium px-3.5 py-1.5 rounded-lg cursor-pointer">
                      Load JSON / JSONL Questions
                      <input
                        type="file"
                        accept=".json,.jsonl"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) handleReadFile(f, 'bench');
                        }}
                      />
                    </label>
                  </div>
                  <textarea
                    rows={5}
                    value={benchCustomInput}
                    onChange={(e) => setBenchCustomInput(e.target.value)}
                    placeholder='Paste JSONL lines with {"instruction": "...", "input": "...", "response": "..."} reference answers...'
                    className="input-dark w-full font-mono text-xs rounded-lg p-3"
                  />
                </div>
              ) : (
                <div className="glass-subsurface rounded-xl p-4 text-xs text-slate-300">
                  {benchProjectObj?.dataset?.testCount ? (
                    <span className="inline-flex items-center gap-1.5 text-emerald-300 font-medium">
                      <CheckCircle2 className="w-4 h-4" />
                      Ready to evaluate up to{' '}
                      {Math.min(benchMaxItems, benchProjectObj.dataset.testCount)} held-out validation rows from project &ldquo;{benchProjectObj.name}&rdquo;.
                    </span>
                  ) : (
                    <span className="text-slate-400">
                      The selected job&apos;s project has no stored validation split yet. Switch to Upload / Paste Held-Out Questions above or upload a dataset in the Project Wizard.
                    </span>
                  )}
                </div>
              )}

              {benchError && (
                <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-200 p-3 text-xs">
                  {benchError}
                </div>
              )}

              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={benchRunning || !activeBenchJobId}
                  className="btn-primary inline-flex items-center gap-2 disabled:opacity-45 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer"
                >
                  {benchRunning ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      Running Live GPU Comparison…
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      Run Live Base vs. Fine-Tuned Benchmark
                    </>
                  )}
                </button>
              </div>
            </form>

            {benchResult && (
              <div className="space-y-4 pt-4 border-t border-slate-800/70">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums">
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Evaluated Prompts</div>
                    <div className="font-display text-base font-semibold text-slate-50 mt-0.5">
                      {benchResult.evaluatedCount}
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Mean ROUGE-1 (Base vs Tuned)</div>
                    <div className="text-sm font-semibold text-slate-100 mt-1 font-mono">
                      {(benchResult.baseMeanRouge1 * 100).toFixed(1)}% →{' '}
                      {(benchResult.tunedMeanRouge1 * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Mean ROUGE-2 (Base vs Tuned)</div>
                    <div className="text-sm font-semibold text-slate-100 mt-1 font-mono">
                      {(benchResult.baseMeanRouge2 * 100).toFixed(1)}% →{' '}
                      {(benchResult.tunedMeanRouge2 * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="glass-subsurface rounded-xl p-3">
                    <div className="text-slate-400">Mean ROUGE-L (Base vs Tuned)</div>
                    <div className="text-sm font-semibold text-indigo-300 mt-1 font-mono">
                      {(benchResult.baseMeanRougeL * 100).toFixed(1)}% →{' '}
                      {(benchResult.tunedMeanRougeL * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                {benchResult.judgeResult && (
                  <div className="glass-subsurface rounded-xl p-3.5 text-xs text-slate-300 flex flex-wrap items-center gap-x-4 gap-y-1 tabular-nums">
                    <span className="font-semibold text-slate-100">
                      Double-Ordered Judge ({benchResult.judgeResult.judgeModel}):
                    </span>
                    <span>Tuned wins: {benchResult.judgeResult.wins.tuned}</span>
                    <span>Base wins: {benchResult.judgeResult.wins.base}</span>
                    <span>Ties: {benchResult.judgeResult.wins.tie}</span>
                  </div>
                )}

                <div className="space-y-3">
                  {benchResult.items.map((item, idx) => (
                    <div key={idx} className="glass-subsurface rounded-xl p-4 space-y-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-100">Question {idx + 1}</span>
                        <span className="text-slate-400 font-mono tabular-nums">
                          Base ROUGE-L {(item.baseRougeL * 100).toFixed(1)}% · Tuned ROUGE-L{' '}
                          {(item.tunedRougeL * 100).toFixed(1)}% · {item.latencyMs} ms
                        </span>
                      </div>
                      <div className="text-slate-200 whitespace-pre-wrap">{item.instruction}</div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        <div className="rounded-lg border border-indigo-400/25 bg-indigo-500/[0.06] p-3 space-y-1">
                          <div className="font-semibold text-indigo-200">Fine-Tuned Response</div>
                          <div className="text-slate-100 whitespace-pre-wrap">
                            {item.tunedResponse}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800/80 bg-slate-950/45 p-3 space-y-1">
                          <div className="font-semibold text-slate-300">Base Response</div>
                          <div className="text-slate-400 whitespace-pre-wrap">
                            {item.baseResponse}
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* SUB-TAB 3: SAVED REPORTS */}
      {subTab === 'reports' && (
        <section className="glass-panel rounded-2xl p-6 space-y-4 view-enter">
          <div>
            <h2 className="text-base font-semibold text-slate-100">Saved Investigation Reports</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Persisted incident analyses with separated Detected Facts, AI Hypotheses, and Markdown exports
            </p>
          </div>

          {investigations.length === 0 ? (
            <div className="py-12 text-center space-y-2.5">
              <ShieldAlert className="w-8 h-8 text-slate-500 mx-auto" />
              <p className="text-sm text-slate-300">No incident investigations saved yet.</p>
              <button
                type="button"
                onClick={() => setSubTab('analyze')}
                className="btn-secondary text-xs font-medium px-3.5 py-2 rounded-lg cursor-pointer"
              >
                Analyze an incident log or traffic file
              </button>
            </div>
          ) : (
            <div className="divide-y divide-slate-800/70">
              {investigations.map((inv) => (
                <div
                  key={inv.id}
                  className="py-4 first:pt-0 last:pb-0 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="text-sm font-semibold text-slate-100 truncate">{inv.title}</div>
                    <div className="text-xs text-slate-400 flex flex-wrap items-center gap-x-2 tabular-nums">
                      <span className={severityTextClass(inv.detectedFacts.severity)}>
                        {inv.detectedFacts.topAttackCategory} ({inv.detectedFacts.severity})
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{inv.detectedFacts.totalRecords} records</span>
                      <span aria-hidden="true">·</span>
                      <span>{inv.sourceFilename}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono">{formatDateTime(inv.createdAt)}</span>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveInvestigation(inv);
                        setSubTab('analyze');
                      }}
                      className="btn-secondary text-xs font-medium px-3 py-1.5 rounded-lg cursor-pointer"
                    >
                      Open Report
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile(
                          `${inv.id}_incident_report.md`,
                          inv.reportMarkdown,
                          'text/markdown;charset=utf-8'
                        )
                      }
                      className="btn-secondary text-xs font-medium px-3 py-1.5 rounded-lg cursor-pointer"
                    >
                      Download .md
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteSavedReport(inv.id)}
                      aria-label={`Delete ${inv.title}`}
                      className="p-1.5 text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 rounded-md cursor-pointer transition-colors"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
