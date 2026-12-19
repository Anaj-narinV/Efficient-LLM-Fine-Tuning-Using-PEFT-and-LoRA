import type { CyberDatasetMetadata } from '../lib/cyberDataset.ts';
import type { IncidentDetectionFacts } from '../lib/cyberDetector.ts';
import type { ProjectDomain } from '../lib/domains.ts';
import type { JudgeResult } from '../lib/evaluate.ts';

export type { ProjectDomain };

export type NavSection =
  | 'dashboard'
  | 'wizard'
  | 'projects'
  | 'monitor'
  | 'analytics'
  | 'playground'
  | 'cyber'
  | 'history'
  | 'settings';

export type PromptTemplateName = 'alpaca' | 'chatml';

export interface SeedTask {
  instruction: string;
  input: string;
  response: string;
}

export interface FilterReport {
  input_rows: number;
  duplicate: number;
  instruction_too_short: number;
  response_too_short: number;
  response_too_long: number;
  response_echoes_instruction: number;
  response_degenerate: number;
  kept_rows: number;
}

export interface ModelCatalogItem {
  id: string;
  displayName: string;
  family: string;
  description: string;
  parameterCount: string;
  downloadSize: string;
  hardwareRequirement: string;
  recommended: boolean;
  defaultTemplate: PromptTemplateName;
  supportedModes: string;
}

export interface TrainingConfigInput {
  mode: 'beginner' | 'advanced';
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
  promptTemplate: PromptTemplateName;
}

export interface ColumnMapping {
  instructionCol: string;
  inputCol?: string;
  responseCol: string;
  labelCol?: string;
}

export interface DatasetSplitRatios {
  trainPct: number;
  valPct: number;
  testPct: number;
}

export interface DatasetInspection {
  uploadId?: string;
  fileSizeBytes?: number;
  filename: string;
  format: 'csv' | 'json' | 'jsonl';
  rowCount: number;
  columns: string[];
  sampleRows: Array<Record<string, string>>;
  missingCounts: Record<string, number>;
  suggestedMapping: {
    instructionCol: string;
    inputCol: string;
    responseCol: string;
    labelCol: string;
  };
  detectedCyberSchema: boolean;
  detectedCyberKind: 'cic_ids2017' | 'security_logs' | null;
}

export interface DatasetConversionPreview {
  conversionMode: 'manual_mapping' | 'cic_auto' | 'security_logs_auto' | 'auto_instruction';
  sampleRowsInspected: number;
  rawConvertedCount: number;
  droppedMalformedRows: number;
  cleanedNumericAnomalies: number;
  filterReport: FilterReport;
  sampleExamples: SeedTask[];
  warning: string | null;
}

export interface ProjectDatasetInfo {
  filename: string;
  format: 'csv' | 'json' | 'jsonl';
  recordCount: number;
  trainCount: number;
  valCount?: number;
  testCount: number;
  filterReport: FilterReport;
  warnings: string[];
  preview: SeedTask[];
  columns?: string[];
  columnMapping?: ColumnMapping;
  missingCounts?: Record<string, number>;
  labelDistribution?: Record<string, number>;
  splitRatios?: DatasetSplitRatios;
  cyberMetadata?: CyberDatasetMetadata;
  storageMode?: 'inline' | 'disk';
}

export interface ProjectRecord {
  id: string;
  name: string;
  description: string;
  domain?: ProjectDomain;
  customDomain?: string;
  modelId: string;
  dataset: ProjectDatasetInfo | null;
  trainingConfig: TrainingConfigInput;
  latestJobId: string | null;
  createdAt: string;
  updatedAt: string;
}

export type JobStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'worker_not_configured';

export interface TrainingJobRecord {
  id: string;
  projectId: string;
  projectName: string;
  domain?: ProjectDomain;
  customDomain?: string;
  modelId: string;
  datasetName: string;
  config: TrainingConfigInput;
  status: JobStatus;
  backendMode: 'remote_gpu_worker' | 'historical_baseline' | 'unconnected';
  remoteJobId: string | null;
  adapterId: string | null;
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
  createdAt: string;
  startedAt: string | null;
  completedAt: string | null;
}

export interface GpuWorkerHealthDetails {
  status: string;
  cuda: boolean;
  deviceName: string | null;
  vramTotalGb: number | null;
  vramFreeGb: number | null;
  activeJobs: number;
  authRequired: boolean;
}

export interface WorkerStatusSummary {
  gpuWorkerConfigured: boolean;
  gpuWorkerReachable: boolean;
  gpuWorkerUrlMasked: string | null;
  gpuWorkerMessage: string;
  gpuDetails: GpuWorkerHealthDetails | null;
  inferenceConfigured: boolean;
  judgeConfigured: boolean;
}

export interface EvalSample {
  id: number;
  instruction: string;
  base: string;
  tuned: string;
  reference: string;
  baseSummary: string;
  tunedSummary: string;
}

export interface EvalSnapshot {
  generatedMeta: string;
  baseNll: number;
  basePpl: number;
  tunedNll: number;
  tunedPpl: number;
  samples: EvalSample[];
}

export interface CyberAiExplanation {
  available: boolean;
  error: string | null;
  tunedExplanation: string | null;
  baseComparison: string | null;
  source: string | null;
  promptTemplate: PromptTemplateName | null;
}

export interface CyberInvestigationRecord {
  id: string;
  title: string;
  sourceFilename: string;
  createdAt: string;
  jobId: string | null;
  modelId: string | null;
  adapterId: string | null;
  detectedFacts: IncidentDetectionFacts;
  aiExplanation: CyberAiExplanation;
  reportMarkdown: string;
}

export interface CyberBenchmarkItemResult {
  instruction: string;
  reference: string;
  baseResponse: string;
  tunedResponse: string;
  baseRouge1: number;
  baseRouge2: number;
  baseRougeL: number;
  tunedRouge1: number;
  tunedRouge2: number;
  tunedRougeL: number;
  latencyMs: number;
}

export interface CyberBenchmarkResult {
  jobId: string;
  modelId: string;
  adapterId: string;
  promptTemplate: PromptTemplateName;
  evaluatedCount: number;
  baseMeanRouge1: number;
  baseMeanRouge2: number;
  baseMeanRougeL: number;
  tunedMeanRouge1: number;
  tunedMeanRouge2: number;
  tunedMeanRougeL: number;
  judgeResult: JudgeResult | null;
  items: CyberBenchmarkItemResult[];
}

export interface StudioOverview {
  projects: ProjectRecord[];
  jobs: TrainingJobRecord[];
  models: ModelCatalogItem[];
  advancedDefaults: TrainingConfigInput;
  workerStatus: WorkerStatusSummary;
  evalSnapshot: EvalSnapshot;
  bundledSeedTasksCount: number;
  investigations: CyberInvestigationRecord[];
}

export function formatJobStatusLabel(status: JobStatus): string {
  switch (status) {
    case 'completed':
      return 'Completed';
    case 'running':
      return 'Training in progress';
    case 'queued':
      return 'Queued';
    case 'failed':
      return 'Failed';
    case 'cancelled':
      return 'Cancelled';
    case 'worker_not_configured':
      return 'Awaiting GPU worker';
  }
}

export function formatShortDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

export function formatDateTime(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}
