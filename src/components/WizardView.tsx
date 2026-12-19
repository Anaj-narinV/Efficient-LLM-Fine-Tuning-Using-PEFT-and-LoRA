import { useCallback, useEffect, useState, type DragEvent } from 'react';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FileSpreadsheet,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { readJsonResponse } from '../lib/api.ts';
import {
  formatDomainLabel,
  isCybersecurityDomain,
  PREDEFINED_DOMAINS,
} from '../lib/domains.ts';
import type {
  DatasetConversionPreview,
  DatasetInspection,
  DatasetSplitRatios,
  ModelCatalogItem,
  ProjectDomain,
  ProjectRecord,
  TrainingConfigInput,
  WorkerStatusSummary,
} from '../types/studio.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

interface WizardViewProps {
  project: ProjectRecord | null;
  initialDomain?: ProjectDomain;
  initialStep?: number;
  models: ModelCatalogItem[];
  defaultConfig: TrainingConfigInput;
  workerStatus: WorkerStatusSummary;
  onProjectChange: (project: ProjectRecord) => void;
  onTrainingStarted: (jobId: string) => void;
}

const STEPS = [
  { num: 1, title: 'Create Project' },
  { num: 2, title: 'Upload Dataset' },
  { num: 3, title: 'Select AI Model' },
  { num: 4, title: 'Configure Fine-Tuning' },
  { num: 5, title: 'Review & Start' },
];

export function WizardView({
  project,
  initialDomain,
  initialStep,
  models,
  defaultConfig,
  workerStatus,
  onProjectChange,
  onTrainingStarted,
}: WizardViewProps) {
  const [step, setStep] = useState<number>(() => {
    if (initialStep && initialStep >= 1 && initialStep <= 5) {
      if (initialStep >= 2 && !project) return 1;
      return initialStep;
    }
    if (!project) return 1;
    if (!project.dataset) return 2;
    return 3;
  });

  const [name, setName] = useState(project?.name ?? '');
  const [description, setDescription] = useState(project?.description ?? '');
  const [domain, setDomain] = useState<ProjectDomain>(
    project?.domain ?? initialDomain ?? 'general_qa'
  );
  const [customDomain, setCustomDomain] = useState(project?.customDomain ?? '');
  const [selectedModelId, setSelectedModelId] = useState(
    project?.modelId ?? 'Qwen/Qwen2.5-1.5B-Instruct'
  );
  const [config, setConfig] = useState<TrainingConfigInput>(
    project?.trainingConfig ?? defaultConfig
  );

  // Domain-independent dataset staging & column mapping state
  const [stagedFile, setStagedFile] = useState<{
    filename: string;
    uploadId?: string;
    sizeBytes?: number;
    useSampleDataset?: boolean;
  } | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [inspection, setInspection] = useState<DatasetInspection | null>(null);
  const [conversionPreview, setConversionPreview] = useState<DatasetConversionPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewRefreshNonce, setPreviewRefreshNonce] = useState(0);
  const [mapInstructionCol, setMapInstructionCol] = useState('');
  const [mapInputCol, setMapInputCol] = useState('');
  const [mapResponseCol, setMapResponseCol] = useState('');
  const [mapLabelCol, setMapLabelCol] = useState('');
  const [allowCyberAutoConvert, setAllowCyberAutoConvert] = useState(
    isCybersecurityDomain(project?.domain ?? initialDomain) || !project?.domain
  );
  const [splitRatios, setSplitRatios] = useState<DatasetSplitRatios>(
    project?.dataset?.splitRatios ?? { trainPct: 70, valPct: 15, testPct: 15 }
  );
  const [confirmTraining, setConfirmTraining] = useState(false);

  const [dragActive, setDragActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selectedModel = models.find((m) => m.id === selectedModelId) ?? models[0];
  const domainLabel = formatDomainLabel(domain, customDomain);
  const splitSum = splitRatios.trainPct + splitRatios.valPct + splitRatios.testPct;

  async function handleStep1Submit(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) {
      setError('Please enter a project name to continue.');
      return;
    }
    if (domain === 'custom' && !customDomain.trim()) {
      setError('Please enter a name for your custom domain.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const domainPayload = {
        name: name.trim(),
        description: description.trim(),
        domain,
        customDomain: domain === 'custom' ? customDomain.trim() : '',
      };
      const res = project
        ? await fetch(`/api/studio/projects/${project.id}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(domainPayload),
          })
        : await fetch('/api/studio/projects', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(domainPayload),
          });
      const data = await readJsonResponse<ProjectRecord & { error?: string }>(
        res,
        'Could not save project'
      );
      if (!res.ok) throw new Error(data.error || 'Could not save project');
      onProjectChange(data as ProjectRecord);
      setAllowCyberAutoConvert(isCybersecurityDomain(domain));
      setStep(2);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save project');
    } finally {
      setBusy(false);
    }
  }

  function releaseStagedUpload(uploadId?: string) {
    if (!uploadId) return;
    void fetch(`/api/studio/datasets/upload/${encodeURIComponent(uploadId)}`, {
      method: 'DELETE',
    }).catch(() => {});
  }

  const refreshConversionPreview = useCallback(
    async (
      uploadId: string,
      opts: {
        instCol: string;
        inCol: string;
        respCol: string;
        lblCol: string;
        autoCyber: boolean;
      },
      signal?: AbortSignal
    ) => {
      setPreviewLoading(true);
      setPreviewError(null);
      try {
        const hasMapping = Boolean(opts.instCol && opts.respCol);
        const res = await fetch(
          `/api/studio/datasets/upload/${encodeURIComponent(uploadId)}/preview-conversion`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal,
            body: JSON.stringify({
              columnMapping: hasMapping
                ? {
                    instructionCol: opts.instCol,
                    inputCol: opts.inCol || undefined,
                    responseCol: opts.respCol,
                    labelCol: opts.lblCol || undefined,
                  }
                : undefined,
              allowCyberAutoConvert: opts.autoCyber,
              sampleSize: 200,
            }),
          }
        );
        const data = await readJsonResponse<DatasetConversionPreview & { error?: string }>(
          res,
          'Could not preview converted examples'
        );
        if (signal?.aborted) return;
        if (!res.ok) {
          setConversionPreview(null);
          setPreviewError(
            data.error || `Conversion preview failed (HTTP ${res.status}).`
          );
          return;
        }
        setConversionPreview(data);
        setPreviewError(null);
      } catch (err) {
        if (signal?.aborted) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setConversionPreview(null);
        setPreviewError(
          err instanceof Error
            ? err.message
            : 'Unable to load conversion preview. Please try again.'
        );
      } finally {
        if (!signal?.aborted) {
          setPreviewLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    if (!stagedFile?.uploadId || !inspection) {
      setConversionPreview(null);
      setPreviewError(null);
      setPreviewLoading(false);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void refreshConversionPreview(
        stagedFile.uploadId!,
        {
          instCol: mapInstructionCol,
          inCol: mapInputCol,
          respCol: mapResponseCol,
          lblCol: mapLabelCol,
          autoCyber: allowCyberAutoConvert,
        },
        controller.signal
      );
    }, 120);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    stagedFile?.uploadId,
    inspection,
    mapInstructionCol,
    mapInputCol,
    mapResponseCol,
    mapLabelCol,
    allowCyberAutoConvert,
    previewRefreshNonce,
    refreshConversionPreview,
  ]);

  async function uploadAndInspectFile(file: File) {
    const CHUNK_SIZE = 4 * 1024 * 1024; // 4 MB raw chunks stay well below proxy limits
    const previousUploadId = stagedFile?.uploadId;
    setBusy(true);
    setError(null);
    setUploadStatus(`Preparing ${file.name}…`);

    let currentUploadId: string | undefined;
    try {
      const initRes = await fetch('/api/studio/datasets/upload/init', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name }),
      });
      const initData = await readJsonResponse<{
        uploadId?: string;
        filename?: string;
        maxBytes?: number;
        error?: string;
      }>(initRes, 'Could not initialize dataset upload');
      if (!initRes.ok || !initData.uploadId) {
        throw new Error(initData.error || 'Could not initialize dataset upload');
      }

      currentUploadId = initData.uploadId;
      if (initData.maxBytes && file.size > initData.maxBytes) {
        releaseStagedUpload(currentUploadId);
        currentUploadId = undefined;
        throw new Error(
          `File is ${(file.size / (1024 * 1024)).toFixed(1)} MB, which exceeds the ${Math.round(
            initData.maxBytes / (1024 * 1024)
          )} MB limit.`
        );
      }

      const totalBytes = Math.max(1, file.size);
      let offset = 0;
      while (offset < file.size) {
        const end = Math.min(file.size, offset + CHUNK_SIZE);
        const slice = file.slice(offset, end);
        const chunkRes = await fetch(
          `/api/studio/datasets/upload/${encodeURIComponent(currentUploadId)}/chunk`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream' },
            body: slice,
          }
        );
        const chunkData = await readJsonResponse<{ bytesReceived?: number; error?: string }>(
          chunkRes,
          'Could not upload dataset chunk'
        );
        if (!chunkRes.ok) {
          throw new Error(chunkData.error || 'Could not upload dataset chunk');
        }
        offset = end;
        setUploadStatus(
          `Uploading ${(offset / (1024 * 1024)).toFixed(1)} / ${(totalBytes / (1024 * 1024)).toFixed(1)} MB…`
        );
      }

      setUploadStatus('Inspecting columns and row counts…');
      const inspectRes = await fetch(
        `/api/studio/datasets/upload/${encodeURIComponent(currentUploadId)}/inspect`,
        { method: 'POST' }
      );
      const data = await readJsonResponse<DatasetInspection & { error?: string }>(
        inspectRes,
        'Could not inspect dataset columns'
      );
      if (!inspectRes.ok) {
        throw new Error(data.error || 'Could not inspect dataset columns');
      }

      if (previousUploadId && previousUploadId !== currentUploadId) {
        releaseStagedUpload(previousUploadId);
      }

      setStagedFile({
        filename: file.name,
        uploadId: currentUploadId,
        sizeBytes: file.size,
      });
      setInspection(data);
      setConversionPreview(null);
      setPreviewError(null);
      setMapInstructionCol(data.suggestedMapping.instructionCol);
      setMapInputCol(data.suggestedMapping.inputCol);
      setMapResponseCol(data.suggestedMapping.responseCol);
      setMapLabelCol(data.suggestedMapping.labelCol);
      setAllowCyberAutoConvert(
        Boolean(data.detectedCyberSchema) &&
          (isCybersecurityDomain(project?.domain ?? domain) || !project?.domain)
      );
    } catch (err) {
      if (currentUploadId && currentUploadId !== stagedFile?.uploadId) {
        releaseStagedUpload(currentUploadId);
      }
      setError(err instanceof Error ? err.message : 'Could not inspect dataset file');
    } finally {
      setUploadStatus(null);
      setBusy(false);
    }
  }

  async function uploadDatasetPayload(payload: {
    filename?: string;
    uploadId?: string;
    useSampleDataset?: boolean;
    columnMapping?: {
      instructionCol: string;
      inputCol?: string;
      responseCol: string;
      labelCol?: string;
    };
    allowCyberAutoConvert?: boolean;
    splitRatios?: DatasetSplitRatios;
  }) {
    if (!project) return;
    const ratios = payload.splitRatios ?? splitRatios;
    if (ratios.trainPct + ratios.valPct + ratios.testPct !== 100) {
      setError('Train, Validation, and Test split percentages must add up to 100%.');
      return;
    }
    setBusy(true);
    setUploadStatus('Validating, cleaning, and splitting dataset…');
    setError(null);
    try {
      const res = await fetch(`/api/studio/projects/${project.id}/dataset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, splitRatios: ratios }),
      });
      const data = await readJsonResponse<ProjectRecord & { error?: string }>(
        res,
        'Dataset validation failed'
      );
      if (!res.ok) throw new Error(data.error || 'Dataset validation failed');
      onProjectChange(data as ProjectRecord);
      setStagedFile(null);
      setInspection(null);
      setConversionPreview(null);
      setPreviewError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset validation failed');
    } finally {
      setUploadStatus(null);
      setBusy(false);
    }
  }

  async function handleValidateStagedDataset() {
    if (!stagedFile) return;
    const hasMapping = Boolean(mapInstructionCol && mapResponseCol);
    if (!hasMapping && !(allowCyberAutoConvert && inspection?.detectedCyberSchema)) {
      setError('Select columns for both Instruction/Prompt and Target Response before validating.');
      return;
    }
    await uploadDatasetPayload({
      filename: stagedFile.filename,
      uploadId: stagedFile.uploadId,
      useSampleDataset: stagedFile.useSampleDataset,
      columnMapping: hasMapping
        ? {
            instructionCol: mapInstructionCol,
            inputCol: mapInputCol || undefined,
            responseCol: mapResponseCol,
            labelCol: mapLabelCol || undefined,
          }
        : undefined,
      allowCyberAutoConvert,
      splitRatios,
    });
  }

  function handleFileChosen(file: File) {
    if (file.size === 0) {
      setError('The selected file is empty. Please choose a valid CSV, JSON, or JSONL file.');
      return;
    }
    void uploadAndInspectFile(file);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileChosen(file);
  }

  async function handleSaveModelAndContinue(modelId: string) {
    if (!project) return;
    const modelObj = models.find((m) => m.id === modelId);
    const nextConfig: TrainingConfigInput = {
      ...config,
      promptTemplate: modelObj?.defaultTemplate ?? config.promptTemplate,
    };
    setSelectedModelId(modelId);
    setConfig(nextConfig);
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`/api/studio/projects/${project.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId, trainingConfig: nextConfig }),
      });
      const data = await readJsonResponse<ProjectRecord & { error?: string }>(
        res,
        'Failed to save model selection'
      );
      if (!res.ok) throw new Error(data.error || 'Failed to save model selection');
      onProjectChange(data as ProjectRecord);
      setStep(4);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save model selection');
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveConfigAndContinue() {
    if (!project) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`/api/studio/projects/${project.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: selectedModelId, trainingConfig: config }),
      });
      const data = await readJsonResponse<ProjectRecord & { error?: string }>(
        res,
        'Failed to save training settings'
      );
      if (!res.ok) throw new Error(data.error || 'Failed to save training settings');
      onProjectChange(data as ProjectRecord);
      setStep(5);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save training settings');
    } finally {
      setBusy(false);
    }
  }

  async function handleStartTraining() {
    if (!project) return;
    if (!confirmTraining) {
      setError('Please confirm that you want to start this training run.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`/api/studio/projects/${project.id}/train`, {
        method: 'POST',
      });
      const data = await readJsonResponse<{ id: string; error?: string }>(
        res,
        'Failed to launch training'
      );
      if (!res.ok) throw new Error(data.error || 'Failed to launch training');
      onTrainingStarted(data.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to launch training');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Stepper */}
      <div className="glass-panel rounded-2xl p-3.5 sm:p-4">
        <ol className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
          {STEPS.map((item) => {
            const isCurrent = step === item.num;
            const isDone =
              step > item.num ||
              (item.num === 1 && Boolean(project)) ||
              (item.num === 2 && Boolean(project?.dataset));
            const canClick =
              item.num === 1 ||
              (item.num === 2 && Boolean(project)) ||
              (item.num >= 3 && Boolean(project?.dataset));
            return (
              <li key={item.num}>
                <button
                  type="button"
                  disabled={!canClick}
                  onClick={() => canClick && setStep(item.num)}
                  className={`w-full text-left px-3 py-2.5 rounded-xl border transition-all ${
                    isCurrent
                      ? 'border-indigo-400/50 bg-indigo-500/15 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                      : isDone
                        ? 'border-slate-800/80 bg-slate-900/50 hover:border-slate-700 cursor-pointer'
                        : 'border-slate-800/50 bg-transparent opacity-50 cursor-not-allowed'
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className={`w-5 h-5 rounded-full text-[11px] font-semibold flex items-center justify-center shrink-0 tabular-nums ${
                        isCurrent
                          ? 'bg-gradient-to-br from-indigo-500 to-violet-600 text-white'
                          : isDone
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                            : 'bg-slate-800 text-slate-400'
                      }`}
                    >
                      {isDone && !isCurrent ? <Check className="w-3 h-3" /> : item.num}
                    </span>
                    <span
                      className={`text-xs font-medium truncate ${
                        isCurrent ? 'text-indigo-100' : isDone ? 'text-slate-200' : 'text-slate-400'
                      }`}
                    >
                      {item.title}
                    </span>
                  </div>
                </button>
              </li>
            );
          })}
        </ol>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-100 p-4 flex items-start gap-3 text-xs sm:text-sm view-enter">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <div className="flex-1">{error}</div>
        </div>
      )}

      {/* STEP 1 */}
      {step === 1 && (
        <form onSubmit={handleStep1Submit} className="glass-panel rounded-2xl p-6 space-y-6 view-enter">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-slate-50">Step 1: Create a Project</h2>
            <p className="text-sm text-slate-400">
              Give your custom AI project a clear name and select its application domain.
            </p>
          </div>

          <div className="space-y-4">
            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-300">Project name</span>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g., Clinical Summary Assistant"
                className="input-dark w-full rounded-lg px-3.5 py-2.5 text-sm"
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-slate-300">
                Description <span className="text-slate-500 font-normal">(optional)</span>
              </span>
              <textarea
                rows={2}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Briefly describe what you want the model to learn (tone, topic, or response format)."
                className="input-dark w-full rounded-lg px-3.5 py-2.5 text-sm"
              />
            </label>

            <div className="space-y-2.5 pt-1">
              <span className="text-xs font-medium text-slate-300 block">
                Application Domain
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {PREDEFINED_DOMAINS.map((opt) => {
                  const active = domain === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setDomain(opt.id)}
                      className={`text-left rounded-xl p-3.5 transition-all cursor-pointer border ${
                        active
                          ? 'border-indigo-400/55 bg-indigo-500/15 shadow-[0_0_0_1px_rgba(99,102,241,0.18)]'
                          : 'border-slate-800/80 hover:border-slate-700 bg-slate-900/40'
                      }`}
                    >
                      <div className={`text-xs font-semibold ${active ? 'text-indigo-100' : 'text-slate-100'}`}>
                        {opt.label}
                      </div>
                      <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">
                        {opt.description}
                      </p>
                    </button>
                  );
                })}
              </div>

              {domain === 'custom' && (
                <label className="block space-y-1.5 pt-1">
                  <span className="text-xs font-medium text-slate-300">Custom domain name</span>
                  <input
                    type="text"
                    required
                    value={customDomain}
                    onChange={(e) => setCustomDomain(e.target.value)}
                    placeholder="e.g., Legal Contract Review, Agricultural Advisory, Retail Support"
                    className="input-dark w-full rounded-lg px-3.5 py-2 text-sm"
                  />
                </label>
              )}
            </div>
          </div>

          <div className="flex justify-end pt-2">
            <button
              type="submit"
              disabled={busy}
              className="btn-primary inline-flex items-center gap-2 disabled:opacity-50 text-sm font-medium px-5 py-2.5 rounded-lg cursor-pointer"
            >
              {busy ? 'Saving…' : project ? 'Save & Continue' : 'Create Project'}
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </form>
      )}

      {/* STEP 2: DATASET MANAGEMENT */}
      {step === 2 && project && (
        <div className="glass-panel rounded-2xl p-6 space-y-6 view-enter">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="space-y-1">
              <div className="text-xs font-medium text-indigo-300">
                Project Domain: {formatDomainLabel(project.domain, project.customDomain)}
              </div>
              <h2 className="text-lg font-semibold text-slate-50">
                Step 2: Upload &amp; Map Your Dataset
              </h2>
              <p className="text-sm text-slate-400">
                Upload any CSV, JSON, or JSONL dataset regardless of domain. Inspect columns, map fields to instruction-input-response format, and choose your train/validation/test split.
              </p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => uploadDatasetPayload({ useSampleDataset: true })}
              className="btn-secondary inline-flex items-center gap-2 text-xs font-medium px-3.5 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Database className="w-3.5 h-3.5 text-indigo-300" />
              Load Sample Dataset (80 tasks)
            </button>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
              dragActive
                ? 'border-indigo-400/70 bg-indigo-500/10'
                : 'border-slate-700/80 hover:border-slate-600 bg-slate-950/35'
            }`}
          >
            <UploadCloud className="w-8 h-8 text-indigo-300 mx-auto mb-2.5" />
            <p className="text-sm font-medium text-slate-100">
              Drag and drop your CSV, JSON, or JSONL file here
            </p>
            <p className="text-xs text-slate-400 mt-1 mb-4">
              Columns are inspected first so you can map any custom field names before validation (training never starts automatically)
            </p>
            <label className="btn-secondary inline-flex items-center gap-2 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer">
              <FileSpreadsheet className="w-4 h-4 text-indigo-300" />
              Choose File from Computer
              <input
                type="file"
                accept=".csv,.json,.jsonl,text/csv,application/json"
                className="hidden"
                disabled={busy}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (file) handleFileChosen(file);
                }}
              />
            </label>
            {uploadStatus && (
              <p className="text-xs text-indigo-300 mt-3 font-medium tabular-nums">
                {uploadStatus}
              </p>
            )}
          </div>

          {inspection && stagedFile && (
            <div className="glass-subsurface rounded-xl p-5 space-y-5 view-enter">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Column Inspection &amp; Mapping —{' '}
                    <span className="font-mono text-indigo-200">{inspection.filename}</span>
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5 tabular-nums">
                    {inspection.rowCount.toLocaleString()} rows · {inspection.columns.length} columns ·{' '}
                    <span className="uppercase">{inspection.format}</span>
                    {typeof inspection.fileSizeBytes === 'number'
                      ? ` · ${(inspection.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB`
                      : ''}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    releaseStagedUpload(stagedFile.uploadId);
                    setInspection(null);
                    setConversionPreview(null);
                    setPreviewError(null);
                    setStagedFile(null);
                  }}
                  className="text-xs text-slate-400 hover:text-slate-200 cursor-pointer"
                >
                  Clear staged file
                </button>
              </div>

              {inspection.detectedCyberSchema && (
                <label className="flex items-start gap-2.5 bg-indigo-500/10 border border-indigo-400/25 rounded-lg p-3.5 text-xs text-indigo-100 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={allowCyberAutoConvert}
                    onChange={(e) => setAllowCyberAutoConvert(e.target.checked)}
                    className="mt-0.5 rounded"
                  />
                  <span>
                    Detected{' '}
                    <strong>
                      {inspection.detectedCyberKind === 'cic_ids2017'
                        ? 'CIC-IDS2017 network flow'
                        : 'security event log'}
                    </strong>{' '}
                    columns. Enable automatic conversion into cybersecurity instruction-input-response pairs (optional — leave unchecked to map columns manually).
                  </span>
                </label>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Instruction / Prompt *</span>
                  <select
                    value={mapInstructionCol}
                    onChange={(e) => setMapInstructionCol(e.target.value)}
                    className="input-dark w-full rounded-lg px-2.5 py-2 cursor-pointer"
                  >
                    <option value="">Select column…</option>
                    {inspection.columns.map((col) => (
                      <option key={col} value={col}>
                        {col} ({inspection.missingCounts[col] ?? 0} missing)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Input / Context (optional)</span>
                  <select
                    value={mapInputCol}
                    onChange={(e) => setMapInputCol(e.target.value)}
                    className="input-dark w-full rounded-lg px-2.5 py-2 cursor-pointer"
                  >
                    <option value="">None</option>
                    {inspection.columns.map((col) => (
                      <option key={col} value={col}>
                        {col} ({inspection.missingCounts[col] ?? 0} missing)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Target Response *</span>
                  <select
                    value={mapResponseCol}
                    onChange={(e) => setMapResponseCol(e.target.value)}
                    className="input-dark w-full rounded-lg px-2.5 py-2 cursor-pointer"
                  >
                    <option value="">Select column…</option>
                    {inspection.columns.map((col) => (
                      <option key={col} value={col}>
                        {col} ({inspection.missingCounts[col] ?? 0} missing)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Label / Category (optional)</span>
                  <select
                    value={mapLabelCol}
                    onChange={(e) => setMapLabelCol(e.target.value)}
                    className="input-dark w-full rounded-lg px-2.5 py-2 cursor-pointer"
                  >
                    <option value="">None</option>
                    {inspection.columns.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end text-xs pt-3 border-t border-slate-800/70">
                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Train %</span>
                  <input
                    type="number"
                    min={10}
                    max={98}
                    value={splitRatios.trainPct}
                    onChange={(e) =>
                      setSplitRatios({ ...splitRatios, trainPct: Number(e.target.value) || 0 })
                    }
                    className="input-dark w-full rounded-lg px-2.5 py-2 font-mono tabular-nums"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Validation %</span>
                  <input
                    type="number"
                    min={0}
                    max={50}
                    value={splitRatios.valPct}
                    onChange={(e) =>
                      setSplitRatios({ ...splitRatios, valPct: Number(e.target.value) || 0 })
                    }
                    className="input-dark w-full rounded-lg px-2.5 py-2 font-mono tabular-nums"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="font-medium text-slate-300">Test %</span>
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={splitRatios.testPct}
                    onChange={(e) =>
                      setSplitRatios({ ...splitRatios, testPct: Number(e.target.value) || 0 })
                    }
                    className="input-dark w-full rounded-lg px-2.5 py-2 font-mono tabular-nums"
                  />
                </label>
                <div
                  className={`text-xs font-medium pb-2 tabular-nums ${
                    splitSum === 100 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  Total: {splitSum}% {splitSum !== 100 ? '(must equal 100%)' : ''}
                </div>
              </div>

              {inspection.sampleRows.length > 0 && (
                <div className="overflow-x-auto border border-slate-800/80 rounded-lg bg-[#060912]/60">
                  <table className="w-full text-[11px]">
                    <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                      <tr>
                        {inspection.columns.slice(0, 6).map((col) => (
                          <th
                            key={col}
                            className="text-left px-3 py-2 font-medium whitespace-nowrap font-mono"
                          >
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {inspection.sampleRows.slice(0, 3).map((row, idx) => (
                        <tr key={idx}>
                          {inspection.columns.slice(0, 6).map((col) => (
                            <td
                              key={col}
                              className="px-3 py-2 text-slate-300 max-w-[180px] truncate"
                            >
                              {row[col] || '—'}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

            </div>
          )}

          {/* Always-visible Conversion Preview Panel in Step 2 (placed before Validate & Prepare Dataset) */}
          <div
            data-testid="conversion-preview-panel"
            className="glass-subsurface rounded-xl p-5 space-y-3.5 border border-indigo-400/20"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <div className="text-sm font-semibold text-slate-100">
                  Conversion Preview (Sample &amp; Rejection Stats)
                </div>
                <p className="text-xs text-slate-400">
                  Inspect how rows convert into instruction-input-response training pairs before preparing full splits.
                </p>
              </div>
              <div className="flex items-center gap-2.5">
                {conversionPreview && (
                  <span className="text-[11px] font-mono text-indigo-300 bg-indigo-500/10 border border-indigo-400/25 rounded-md px-2 py-1">
                    {conversionPreview.conversionMode === 'manual_mapping'
                      ? 'Manual column mapping'
                      : conversionPreview.conversionMode === 'cic_auto'
                        ? 'CIC-IDS2017 auto-conversion'
                        : conversionPreview.conversionMode === 'security_logs_auto'
                          ? 'Cyber incident auto-conversion'
                          : 'Instruction/response auto-detect'}
                  </span>
                )}
                {stagedFile?.uploadId && inspection && (
                  <button
                    type="button"
                    disabled={previewLoading}
                    onClick={() => setPreviewRefreshNonce((n) => n + 1)}
                    className="btn-secondary inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1.5 rounded-lg disabled:opacity-50 cursor-pointer"
                  >
                    <RefreshCw className={`w-3 h-3 ${previewLoading ? 'animate-spin' : ''}`} />
                    Refresh Preview
                  </button>
                )}
              </div>
            </div>

            {!stagedFile?.uploadId || !inspection ? (
              <div className="rounded-lg border border-dashed border-slate-700/80 bg-[#060912]/50 p-4 text-xs text-slate-400">
                Upload a CSV, JSON, or JSONL dataset above to preview sampled rows, rejection counts, and converted Instruction / Input / Response examples.
              </div>
            ) : previewLoading ? (
              <div className="rounded-lg border border-slate-800/80 bg-[#060912]/60 p-4 text-xs text-indigo-200 flex items-center gap-2.5">
                <RefreshCw className="w-3.5 h-3.5 animate-spin text-indigo-400" />
                <span>Generating conversion preview from {stagedFile.filename}…</span>
              </div>
            ) : previewError ? (
              <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 text-rose-100 p-4 flex flex-wrap items-start justify-between gap-3 text-xs">
                <div className="flex items-start gap-2.5 min-w-0 flex-1">
                  <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                  <div className="space-y-1 min-w-0">
                    <div className="font-semibold text-rose-200">Conversion preview failed</div>
                    <p className="text-rose-100/90 break-words">{previewError}</p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setPreviewRefreshNonce((n) => n + 1)}
                  className="btn-secondary inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1.5 rounded-lg shrink-0 cursor-pointer"
                >
                  <RefreshCw className="w-3 h-3" />
                  Retry
                </button>
              </div>
            ) : conversionPreview ? (
              <div className="space-y-3">
                <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 text-[11px] tabular-nums">
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Sampled</div>
                    <div className="font-mono font-semibold text-slate-100">
                      {conversionPreview.sampleRowsInspected.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Converted</div>
                    <div className="font-mono font-semibold text-slate-100">
                      {conversionPreview.rawConvertedCount.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Kept</div>
                    <div
                      className={`font-mono font-semibold ${
                        conversionPreview.filterReport.kept_rows > 0
                          ? 'text-emerald-400'
                          : 'text-rose-400'
                      }`}
                    >
                      {conversionPreview.filterReport.kept_rows.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Skipped</div>
                    <div className="font-mono font-semibold text-slate-200">
                      {conversionPreview.droppedMalformedRows.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Duplicates</div>
                    <div className="font-mono font-semibold text-slate-200">
                      {conversionPreview.filterReport.duplicate.toLocaleString()}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 px-2.5 py-2">
                    <div className="text-slate-400">Too Short</div>
                    <div className="font-mono font-semibold text-slate-200">
                      {(
                        conversionPreview.filterReport.instruction_too_short +
                        conversionPreview.filterReport.response_too_short
                      ).toLocaleString()}
                    </div>
                  </div>
                </div>

                {(conversionPreview.filterReport.response_too_long > 0 ||
                  conversionPreview.filterReport.response_echoes_instruction > 0 ||
                  conversionPreview.filterReport.response_degenerate > 0 ||
                  conversionPreview.cleanedNumericAnomalies > 0) && (
                  <div className="text-[11px] text-slate-400 flex flex-wrap gap-x-3 gap-y-1 tabular-nums">
                    {conversionPreview.cleanedNumericAnomalies > 0 && (
                      <span>
                        Cleaned anomalies (NaN/Inf):{' '}
                        <span className="font-mono text-slate-200">
                          {conversionPreview.cleanedNumericAnomalies}
                        </span>
                      </span>
                    )}
                    {conversionPreview.filterReport.response_too_long > 0 && (
                      <span>
                        Too long:{' '}
                        <span className="font-mono text-slate-200">
                          {conversionPreview.filterReport.response_too_long}
                        </span>
                      </span>
                    )}
                    {conversionPreview.filterReport.response_echoes_instruction > 0 && (
                      <span>
                        Echoed instruction:{' '}
                        <span className="font-mono text-slate-200">
                          {conversionPreview.filterReport.response_echoes_instruction}
                        </span>
                      </span>
                    )}
                    {conversionPreview.filterReport.response_degenerate > 0 && (
                      <span>
                        Degenerate:{' '}
                        <span className="font-mono text-slate-200">
                          {conversionPreview.filterReport.response_degenerate}
                        </span>
                      </span>
                    )}
                  </div>
                )}

                {conversionPreview.warning && (
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 text-amber-100 px-3.5 py-2.5 text-xs">
                    {conversionPreview.warning}
                  </div>
                )}

                {conversionPreview.sampleExamples.length > 0 ? (
                  <div className="space-y-2">
                    {conversionPreview.sampleExamples.slice(0, 3).map((ex, idx) => (
                      <div
                        key={idx}
                        className="rounded-lg border border-slate-800/80 bg-[#060912]/70 p-3 space-y-1.5 text-[11px]"
                      >
                        <div className="font-medium text-indigo-300">
                          Converted Example #{idx + 1}
                        </div>
                        <div className="text-slate-300">
                          <span className="text-slate-500 font-medium">Instruction: </span>
                          {ex.instruction}
                        </div>
                        {ex.input && (
                          <div className="text-slate-300 font-mono break-words">
                            <span className="text-slate-500 font-sans font-medium">Input: </span>
                            {ex.input}
                          </div>
                        )}
                        <div className="text-emerald-200/90 break-words">
                          <span className="text-slate-500 font-medium">Response: </span>
                          {ex.response}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="rounded-lg border border-slate-800/80 bg-[#060912]/50 p-3 text-xs text-slate-400">
                    No valid converted examples survived quality filtering for this sample. Adjust your column mapping or automatic conversion setting before validating.
                  </div>
                )}
              </div>
            ) : (
              <div className="rounded-lg border border-slate-800/80 bg-[#060912]/50 p-3 text-xs text-slate-400">
                Waiting for conversion preview…
              </div>
            )}

            {inspection && stagedFile && (
              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-800/70">
                <div className="text-[11px] text-slate-400">
                  {previewError
                    ? 'Fix the preview error above or re-select your file before preparing.'
                    : conversionPreview && conversionPreview.filterReport.kept_rows === 0
                      ? 'Prepare is disabled because 0 sampled examples passed quality filtering.'
                      : 'Ready to validate the full dataset and create train/validation/test splits.'}
                </div>
                <button
                  type="button"
                  disabled={
                    busy ||
                    previewLoading ||
                    Boolean(previewError) ||
                    splitSum !== 100 ||
                    (conversionPreview !== null && conversionPreview.filterReport.kept_rows === 0)
                  }
                  onClick={handleValidateStagedDataset}
                  className="btn-primary inline-flex items-center gap-2 disabled:opacity-50 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer"
                >
                  {busy ? 'Validating…' : 'Validate & Prepare Dataset'}
                </button>
              </div>
            )}
          </div>

          {project.dataset && (
            <div className="space-y-4 pt-4 border-t border-slate-800/70">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-medium text-emerald-300">
                  <CheckCircle2 className="w-4 h-4" />
                  Validated {project.dataset.filename}
                </div>
                <div className="text-xs text-slate-400 tabular-nums flex flex-wrap items-center gap-x-2">
                  <span className="text-slate-200">{project.dataset.recordCount} valid</span>
                  <span aria-hidden="true">·</span>
                  <span>{project.dataset.trainCount} train</span>
                  <span aria-hidden="true">·</span>
                  <span>{project.dataset.valCount ?? 0} val</span>
                  <span aria-hidden="true">·</span>
                  <span>{project.dataset.testCount} test</span>
                  <span aria-hidden="true">·</span>
                  <span className="uppercase">{project.dataset.format}</span>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums">
                <div className="glass-subsurface rounded-lg p-3.5">
                  <div className="text-slate-400">Input Rows</div>
                  <div className="font-display text-lg font-semibold text-slate-50 mt-0.5">
                    {project.dataset.filterReport.input_rows}
                  </div>
                </div>
                <div className="glass-subsurface rounded-lg p-3.5">
                  <div className="text-slate-400">Duplicates Removed</div>
                  <div className="font-display text-lg font-semibold text-slate-50 mt-0.5">
                    {project.dataset.filterReport.duplicate}
                  </div>
                </div>
                <div className="glass-subsurface rounded-lg p-3.5">
                  <div className="text-slate-400">Missing Values</div>
                  <div className="font-display text-lg font-semibold text-slate-50 mt-0.5">
                    {project.dataset.missingCounts
                      ? Object.values(project.dataset.missingCounts).reduce((a, b) => a + b, 0)
                      : 0}
                  </div>
                </div>
                <div className="glass-subsurface rounded-lg p-3.5">
                  <div className="text-slate-400">Kept for Training</div>
                  <div className="font-display text-lg font-semibold text-emerald-400 mt-0.5">
                    {project.dataset.recordCount}
                  </div>
                </div>
              </div>

              {project.dataset.labelDistribution &&
                Object.keys(project.dataset.labelDistribution).length > 0 && (
                  <div className="glass-subsurface rounded-lg p-3.5 text-xs text-slate-400 flex flex-wrap items-center gap-x-2 gap-y-1 tabular-nums">
                    <span className="font-semibold text-slate-200">Label distribution:</span>
                    {Object.entries(project.dataset.labelDistribution)
                      .slice(0, 12)
                      .map(([lbl, cnt], idx) => (
                        <span key={lbl}>
                          {idx > 0 && (
                            <span className="mr-2 text-slate-600" aria-hidden="true">
                              ·
                            </span>
                          )}
                          {lbl}: <span className="font-mono text-slate-100">{cnt}</span>
                        </span>
                      ))}
                  </div>
                )}

              {project.dataset.cyberMetadata &&
                project.dataset.cyberMetadata.datasetKind !== 'instruction_response' && (
                  <div className="glass-subsurface rounded-lg p-4 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-slate-100">
                        Cybersecurity Schema:{' '}
                        {project.dataset.cyberMetadata.datasetKind === 'cic_ids2017'
                          ? 'CIC-IDS2017 Network Flow CSV'
                          : 'Security Event Logs'}
                      </span>
                      <span className="text-slate-400 tabular-nums">
                        {project.dataset.cyberMetadata.columns.length} columns ·{' '}
                        {project.dataset.cyberMetadata.cleanedNumericAnomalies} NaN/Infinity cleaned ·{' '}
                        {project.dataset.cyberMetadata.droppedMalformedRows} malformed skipped
                      </span>
                    </div>
                  </div>
                )}

              {project.dataset.warnings.length > 0 && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 text-amber-200 p-3 text-xs space-y-1">
                  {project.dataset.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                </div>
              )}

              <div className="overflow-x-auto border border-slate-800/80 rounded-xl bg-[#060912]/50">
                <table className="w-full text-xs">
                  <thead className="bg-slate-900/70 border-b border-slate-800/80 text-slate-400">
                    <tr>
                      <th className="text-left px-3 py-2.5 font-medium w-12">#</th>
                      <th className="text-left px-3 py-2.5 font-medium">Instruction / Prompt</th>
                      <th className="text-left px-3 py-2.5 font-medium">Target Response</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {project.dataset.preview.map((row, idx) => (
                      <tr key={idx}>
                        <td className="px-3 py-2.5 text-slate-500 font-mono tabular-nums align-top">
                          {idx + 1}
                        </td>
                        <td className="px-3 py-2.5 text-slate-200 align-top max-w-xs">
                          <div className="line-clamp-2">{row.instruction}</div>
                          {row.input && (
                            <div className="text-[11px] text-slate-400 mt-1 line-clamp-1">
                              Context: {row.input}
                            </div>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-slate-400 align-top">
                          <div className="line-clamp-2">{row.response}</div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="flex items-center justify-between pt-2">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100 cursor-pointer transition-colors"
            >
              <ChevronLeft className="w-4 h-4" />
              Back
            </button>
            <button
              type="button"
              disabled={!project.dataset || busy}
              onClick={() => setStep(3)}
              className="btn-primary inline-flex items-center gap-2 disabled:opacity-40 text-sm font-medium px-5 py-2.5 rounded-lg cursor-pointer"
            >
              Continue to Model Selection
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* STEP 3: MODEL SELECTION */}
      {step === 3 && project && (
        <div className="glass-panel rounded-2xl p-6 space-y-6 view-enter">
          <div className="space-y-1">
            <div className="text-xs font-medium text-indigo-300">
              Domain: {formatDomainLabel(project.domain, project.customDomain)} · Model choice is domain-independent
            </div>
            <h2 className="text-lg font-semibold text-slate-50">Step 3: Select an AI Model</h2>
            <p className="text-sm text-slate-400">
              Choose any supported base model for your project. Qwen 2.5 (1.5B Instruct) gives strong instruction following with modest GPU requirements.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3.5">
            {models.map((model) => {
              const selected = selectedModelId === model.id;
              return (
                <button
                  key={model.id}
                  type="button"
                  onClick={() => setSelectedModelId(model.id)}
                  className={`text-left rounded-xl p-4 sm:p-5 transition-all cursor-pointer border ${
                    selected
                      ? 'border-indigo-400/55 bg-indigo-500/12 shadow-[0_0_0_1px_rgba(99,102,241,0.18)]'
                      : 'border-slate-800/80 hover:border-slate-700 bg-slate-900/40'
                  }`}
                >
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="text-base font-semibold text-slate-100">
                        {model.displayName}
                      </span>
                      {model.recommended && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-indigo-300">
                          <Sparkles className="w-3.5 h-3.5" />
                          Recommended
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-slate-400 font-mono tabular-nums">
                      {model.parameterCount} · {model.downloadSize}
                    </div>
                  </div>
                  <p className="text-sm text-slate-400 mt-2 leading-relaxed">{model.description}</p>
                  <div className="mt-3 pt-2.5 border-t border-slate-800/70 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400">
                    <span>Hardware: {model.hardwareRequirement}</span>
                    <span aria-hidden="true">·</span>
                    <span>{model.supportedModes}</span>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="flex items-center justify-between pt-2">
            <button
              type="button"
              onClick={() => setStep(2)}
              className="inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100 cursor-pointer transition-colors"
            >
              <ChevronLeft className="w-4 h-4" />
              Back
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleSaveModelAndContinue(selectedModelId)}
              className="btn-primary inline-flex items-center gap-2 disabled:opacity-50 text-sm font-medium px-5 py-2.5 rounded-lg cursor-pointer"
            >
              Continue to Configuration
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* STEP 4: CONFIGURE FINE-TUNING */}
      {step === 4 && project && (
        <div className="glass-panel rounded-2xl p-6 space-y-6 view-enter">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="space-y-1">
              <h2 className="text-lg font-semibold text-slate-50">
                Step 4: Configure Fine-Tuning
              </h2>
              <p className="text-sm text-slate-400">
                Use the recommended beginner settings or switch to Advanced mode to customize LoRA options.
              </p>
            </div>
            <div className="segmented-dark inline-flex items-center p-1 rounded-lg shrink-0">
              <button
                type="button"
                onClick={() =>
                  setConfig({
                    ...defaultConfig,
                    mode: 'beginner',
                    promptTemplate: selectedModel.defaultTemplate,
                  })
                }
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                  config.mode === 'beginner' ? 'segmented-btn-active' : 'segmented-btn-idle'
                }`}
              >
                Beginner Mode
              </button>
              <button
                type="button"
                onClick={() => setConfig((prev) => ({ ...prev, mode: 'advanced' }))}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                  config.mode === 'advanced' ? 'segmented-btn-active' : 'segmented-btn-idle'
                }`}
              >
                Advanced Mode
              </button>
            </div>
          </div>

          {config.mode === 'beginner' ? (
            <div className="glass-subsurface rounded-xl p-5 space-y-4">
              <div className="flex items-start gap-3">
                <span className="w-9 h-9 rounded-lg bg-indigo-500/15 border border-indigo-400/25 flex items-center justify-center text-indigo-300 shrink-0">
                  <Sliders className="w-4 h-4" />
                </span>
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Recommended Balanced Preset Active
                  </h3>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                    Automatically applies QLoRA 4-bit memory optimization, {config.epochs} full passes over your dataset, and safe learning rate pacing so your model learns your style without memorizing word-for-word.
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-slate-800/70 text-xs tabular-nums">
                <div>
                  <div className="text-slate-400">Training passes</div>
                  <div className="font-semibold font-mono text-slate-100 mt-0.5">
                    {config.epochs} epochs
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">Adapter capacity</div>
                  <div className="font-semibold font-mono text-slate-100 mt-0.5">
                    Rank {config.loraR}
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">Memory optimization</div>
                  <div className="font-semibold font-mono text-slate-100 mt-0.5">4-bit QLoRA</div>
                </div>
                <div>
                  <div className="text-slate-400">Context length</div>
                  <div className="font-semibold font-mono text-slate-100 mt-0.5">
                    {config.maxSeqLength} tokens
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-sm">
              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  LoRA Rank (r)
                  <InfoTooltip
                    label="LoRA Rank"
                    explanation="Controls how much new capacity the adapter has to learn your style. 16 is ideal for most datasets; use 8 for tiny datasets or 32 for complex tasks."
                  />
                </span>
                <input
                  type="number"
                  min={4}
                  max={128}
                  value={config.loraR}
                  onChange={(e) => setConfig({ ...config, loraR: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  LoRA Alpha
                  <InfoTooltip
                    label="LoRA Alpha"
                    explanation="Scales how strongly the adapter affects model predictions. A common rule of thumb is twice the LoRA Rank (e.g., 32 for Rank 16)."
                  />
                </span>
                <input
                  type="number"
                  min={4}
                  max={256}
                  value={config.loraAlpha}
                  onChange={(e) => setConfig({ ...config, loraAlpha: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  LoRA Dropout
                  <InfoTooltip
                    label="LoRA Dropout"
                    explanation="Randomly pauses a small percentage (like 5%) of adapter weights during each step to prevent overfitting on small datasets."
                  />
                </span>
                <input
                  type="number"
                  step="0.01"
                  min={0}
                  max={0.5}
                  value={config.loraDropout}
                  onChange={(e) => setConfig({ ...config, loraDropout: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Learning Rate
                  <InfoTooltip
                    label="Learning Rate"
                    explanation="How big of an adjustment the model makes after seeing each batch. 0.0002 (2e-4) is a reliable default for LoRA."
                  />
                </span>
                <input
                  type="number"
                  step="0.00005"
                  min={0.000001}
                  max={0.01}
                  value={config.lr}
                  onChange={(e) => setConfig({ ...config, lr: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Epochs
                  <InfoTooltip
                    label="Epochs"
                    explanation="How many complete passes the training makes through your dataset. 3 passes usually captures style without memorizing."
                  />
                </span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={config.epochs}
                  onChange={(e) => setConfig({ ...config, epochs: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Batch Size
                  <InfoTooltip
                    label="Batch Size"
                    explanation="How many examples are processed together on the GPU at one time. Keep at 2 for 8–16 GB GPUs."
                  />
                </span>
                <input
                  type="number"
                  min={1}
                  max={32}
                  value={config.batchSize}
                  onChange={(e) => setConfig({ ...config, batchSize: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Sequence Length
                  <InfoTooltip
                    label="Sequence Length"
                    explanation="Maximum number of tokens (roughly 750 words per 1024 tokens) the model reads per training example."
                  />
                </span>
                <input
                  type="number"
                  min={128}
                  max={4096}
                  step={128}
                  value={config.maxSeqLength}
                  onChange={(e) => setConfig({ ...config, maxSeqLength: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Gradient Accumulation
                  <InfoTooltip
                    label="Gradient Accumulation"
                    explanation="Combines multiple small batches before updating weights, giving smoother training without needing extra GPU memory."
                  />
                </span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={config.gradAccum}
                  onChange={(e) => setConfig({ ...config, gradAccum: Number(e.target.value) })}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1.5">
                <span className="text-xs font-medium text-slate-300 flex items-center">
                  Precision &amp; Compression
                  <InfoTooltip
                    label="Precision"
                    explanation="bfloat16 (bf16) paired with 4-bit QLoRA reduces memory usage by roughly 4x while preserving answer quality."
                  />
                </span>
                <select
                  value={`${config.precision}:${config.quantization}`}
                  onChange={(e) => {
                    const [precision, quantization] = e.target.value.split(':') as [
                      TrainingConfigInput['precision'],
                      TrainingConfigInput['quantization'],
                    ];
                    setConfig({ ...config, precision, quantization });
                  }}
                  className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
                >
                  <option value="bf16:4bit-nf4">bf16 + 4-bit QLoRA (Recommended)</option>
                  <option value="bf16:none">bf16 + Full-precision LoRA</option>
                  <option value="fp16:4bit-nf4">fp16 + 4-bit QLoRA</option>
                  <option value="fp32:none">fp32 (CPU / Debug)</option>
                </select>
              </label>
            </div>
          )}

          <div className="flex items-center justify-between pt-2">
            <button
              type="button"
              onClick={() => setStep(3)}
              className="inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100 cursor-pointer transition-colors"
            >
              <ChevronLeft className="w-4 h-4" />
              Back
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={handleSaveConfigAndContinue}
              className="btn-primary inline-flex items-center gap-2 disabled:opacity-50 text-sm font-medium px-5 py-2.5 rounded-lg cursor-pointer"
            >
              Review &amp; Continue
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* STEP 5: REVIEW & CONFIRM */}
      {step === 5 && project && project.dataset && (
        <div className="glass-panel rounded-2xl p-6 space-y-6 view-enter">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-slate-50">
              Step 5: Review &amp; Start Training
            </h2>
            <p className="text-sm text-slate-400">
              Confirm your project settings below before dispatching the training job.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
            <div className="glass-subsurface rounded-xl p-4 space-y-2">
              <div className="text-xs font-medium text-slate-400">Project, Domain &amp; Dataset</div>
              <div className="font-semibold text-slate-100">{project.name}</div>
              <div className="text-xs font-medium text-indigo-300">Domain: {domainLabel}</div>
              {project.description && (
                <p className="text-xs text-slate-400 leading-relaxed">{project.description}</p>
              )}
              <div className="pt-2.5 border-t border-slate-800/70 text-xs text-slate-300 tabular-nums space-y-1">
                <div>Dataset file: {project.dataset.filename}</div>
                <div>
                  Split: {project.dataset.trainCount} train / {project.dataset.valCount ?? 0} val /{' '}
                  {project.dataset.testCount} test rows
                </div>
                {project.dataset.columnMapping && (
                  <div className="font-mono text-[11px] text-slate-400">
                    Fields: {project.dataset.columnMapping.instructionCol} →{' '}
                    {project.dataset.columnMapping.responseCol}
                  </div>
                )}
              </div>
            </div>

            <div className="glass-subsurface rounded-xl p-4 space-y-2">
              <div className="text-xs font-medium text-slate-400">Model &amp; Hardware</div>
              <div className="font-semibold text-slate-100">{selectedModel.displayName}</div>
              <div className="text-xs text-slate-400">{selectedModel.hardwareRequirement}</div>
              <div className="pt-2.5 border-t border-slate-800/70 text-xs text-slate-300 tabular-nums space-y-1">
                <div>
                  Mode: {config.mode === 'beginner' ? 'Beginner Recommended' : 'Advanced Custom'}
                </div>
                <div className="font-mono text-[11px] text-slate-300">
                  LoRA r={config.loraR}, α={config.loraAlpha} · {config.epochs} epochs · lr=
                  {config.lr} · {config.precision} ({config.quantization})
                </div>
              </div>
            </div>
          </div>

          {!workerStatus.gpuWorkerReachable && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-100 p-4 flex items-start gap-3 text-xs leading-relaxed">
              <Cpu className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold">External Cloud GPU Worker Not Connected Yet</div>
                <p className="mt-1 text-amber-200/85">
                  {workerStatus.gpuWorkerMessage} Starting this job will record your validated configuration honestly in the Training Monitor with status &ldquo;Awaiting GPU worker&rdquo; rather than generating simulated metrics.
                </p>
              </div>
            </div>
          )}

          <label className="flex items-start gap-2.5 glass-subsurface rounded-xl p-4 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={confirmTraining}
              onChange={(e) => setConfirmTraining(e.target.checked)}
              className="mt-0.5 rounded"
            />
            <span className="leading-relaxed">
              I confirm the selected domain (<strong className="text-slate-100">{domainLabel}</strong>), dataset split ({project.dataset.trainCount} train / {project.dataset.valCount ?? 0} val / {project.dataset.testCount} test), model (<strong className="text-slate-100">{selectedModel.displayName}</strong>), and LoRA settings above, and want to submit this training run.
            </span>
          </label>

          <div className="flex items-center justify-between pt-2">
            <button
              type="button"
              onClick={() => setStep(4)}
              className="inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100 cursor-pointer transition-colors"
            >
              <ChevronLeft className="w-4 h-4" />
              Back
            </button>
            <button
              type="button"
              disabled={busy || !confirmTraining}
              onClick={handleStartTraining}
              className="btn-primary inline-flex items-center gap-2 disabled:opacity-45 text-sm font-medium px-5 py-2.5 rounded-lg cursor-pointer"
            >
              <Play className="w-4 h-4" />
              {busy ? 'Dispatching…' : 'Start Training'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
