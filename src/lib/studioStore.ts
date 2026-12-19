import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type {
  ColumnMapping,
  CyberInvestigationRecord,
  DatasetSplitRatios,
  ProjectDomain,
} from '../types/studio.ts';
import type { PromptTemplateName } from './common.ts';
import type { CyberDatasetMetadata } from './cyberDataset.ts';
import { normalizeProjectDomain } from './domains.ts';
import { parseResultsMarkdown, type EvalSnapshot } from './evaluate.ts';
import {
  cancelRemoteJob,
  dispatchRemoteTraining,
  fetchRemoteJobLogs,
  fetchRemoteJobStatus,
  getWorkerStatus,
  type WorkerStatusSummary,
} from './gpuWorker.ts';
import {
  loadSeedTasks,
  prepareDataset,
  sha256File,
  type FilterReport,
  type SeedTask,
} from './prepareData.ts';
import { meanRouge, scoreRouge, summarizationSubset } from './rouge.ts';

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
  trainTasks: SeedTask[];
  valTasks?: SeedTask[];
  testTasks: SeedTask[];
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

interface PersistedState {
  projects: ProjectRecord[];
  jobs: TrainingJobRecord[];
  advancedDefaults: TrainingConfigInput;
  investigations?: CyberInvestigationRecord[];
}

export const MODEL_CATALOG: ModelCatalogItem[] = [
  {
    id: 'Qwen/Qwen2.5-1.5B-Instruct',
    displayName: 'Qwen 2.5 (1.5B Instruct)',
    family: 'Qwen 2.5',
    description:
      'Balanced, instruction-following language model ideal for custom assistants, summarization, Q&A, and structured outputs.',
    parameterCount: '1.5B parameters',
    downloadSize: '~3.1 GB weights',
    hardwareRequirement: '8 GB VRAM (4-bit QLoRA) or 16 GB VRAM (bf16 LoRA)',
    recommended: true,
    defaultTemplate: 'chatml',
    supportedModes: 'QLoRA 4-bit & Full-precision LoRA',
  },
  {
    id: 'Qwen/Qwen2.5-3B-Instruct',
    displayName: 'Qwen 2.5 (3B Instruct)',
    family: 'Qwen 2.5',
    description:
      'Higher reasoning capacity for nuanced domain writing, multi-step instructions, and classification.',
    parameterCount: '3.0B parameters',
    downloadSize: '~6.2 GB weights',
    hardwareRequirement: '12 GB VRAM (4-bit QLoRA) or 24 GB VRAM (bf16 LoRA)',
    recommended: false,
    defaultTemplate: 'chatml',
    supportedModes: 'QLoRA 4-bit & LoRA (External GPU worker)',
  },
  {
    id: 'gpt2',
    displayName: 'GPT-2 (124M Smoke Test)',
    family: 'GPT-2',
    description:
      'Compact baseline model included in this repository for fast CPU pipeline verification and smoke testing.',
    parameterCount: '124M parameters',
    downloadSize: '~500 MB weights',
    hardwareRequirement: 'CPU or 4 GB VRAM (Smoke testing only)',
    recommended: false,
    defaultTemplate: 'alpaca',
    supportedModes: 'CPU / Single-GPU smoke test',
  },
];

export const DEFAULT_TRAINING_CONFIG: TrainingConfigInput = {
  mode: 'beginner',
  loraR: 16,
  loraAlpha: 32,
  loraDropout: 0.05,
  lr: 2e-4,
  epochs: 3,
  batchSize: 2,
  maxSeqLength: 1024,
  gradAccum: 8,
  precision: 'bf16',
  quantization: '4bit-nf4',
  promptTemplate: 'chatml',
};

const ROOT_DIR = process.cwd();
const SEED_PATH = path.join(ROOT_DIR, 'data', 'raw', 'seed_tasks.jsonl');
const RESULTS_PATH = path.join(ROOT_DIR, 'eval', 'results.md');
const STATE_PATH = path.join(ROOT_DIR, 'data', 'studio_state.json');
const DATASETS_DIR = path.resolve(ROOT_DIR, 'data', 'datasets');
const INLINE_DATASET_MAX_ROWS = 2000;

function resolveProjectDatasetDir(projectId: string): string | null {
  if (!/^[a-zA-Z0-9_-]{1,80}$/.test(projectId)) return null;
  const resolved = path.resolve(DATASETS_DIR, projectId);
  if (!resolved.startsWith(DATASETS_DIR + path.sep)) return null;
  return resolved;
}

function writeTasksJsonl(filePath: string, tasks: SeedTask[]): void {
  const fd = fs.openSync(filePath, 'w');
  try {
    const chunkSize = 500;
    for (let i = 0; i < tasks.length; i += chunkSize) {
      const end = Math.min(tasks.length, i + chunkSize);
      let buf = '';
      for (let j = i; j < end; j++) {
        buf += JSON.stringify(tasks[j]) + '\n';
      }
      fs.writeSync(fd, buf, null, 'utf-8');
    }
  } finally {
    fs.closeSync(fd);
  }
}

function readTasksJsonl(filePath: string): SeedTask[] {
  if (!fs.existsSync(filePath)) return [];
  const raw = fs.readFileSync(filePath, 'utf-8');
  const tasks: SeedTask[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const parsed = JSON.parse(trimmed) as SeedTask;
      if (parsed && typeof parsed.instruction === 'string' && typeof parsed.response === 'string') {
        tasks.push({
          instruction: parsed.instruction,
          input: typeof parsed.input === 'string' ? parsed.input : '',
          response: parsed.response,
        });
      }
    } catch {
      // skip malformed line
    }
  }
  return tasks;
}

export function sanitizeProjectForApi(project: ProjectRecord): ProjectRecord {
  if (!project.dataset) return project;
  const {
    trainTasks: _train,
    valTasks: _val,
    testTasks: _test,
    ...datasetMeta
  } = project.dataset;
  return {
    ...project,
    dataset: {
      ...datasetMeta,
      trainTasks: [],
      valTasks: [],
      testTasks: [],
    },
  };
}

class StudioStore {
  public seedTasks: SeedTask[] = [];
  public evalSnapshot: EvalSnapshot;
  public projects: ProjectRecord[] = [];
  public jobs: TrainingJobRecord[] = [];
  public investigations: CyberInvestigationRecord[] = [];
  public advancedDefaults: TrainingConfigInput = { ...DEFAULT_TRAINING_CONFIG };

  constructor() {
    this.seedTasks = loadSeedTasks(SEED_PATH);
    this.evalSnapshot = parseResultsMarkdown(RESULTS_PATH);
    this.loadOrInitializeState();
  }

  private loadOrInitializeState(): void {
    if (fs.existsSync(STATE_PATH)) {
      try {
        const raw = fs.readFileSync(STATE_PATH, 'utf-8');
        const parsed = JSON.parse(raw) as PersistedState;
        if (Array.isArray(parsed.projects) && Array.isArray(parsed.jobs)) {
          this.projects = parsed.projects;
          this.jobs = parsed.jobs;
          this.investigations = Array.isArray(parsed.investigations) ? parsed.investigations : [];
          this.advancedDefaults = parsed.advancedDefaults ?? { ...DEFAULT_TRAINING_CONFIG };
          return;
        }
      } catch {
        // Fall through to clean initialization if state file is corrupted
      }
    }

    const seedSha = sha256File(SEED_PATH);
    const split = prepareDataset(this.seedTasks, 'data/raw/seed_tasks.jsonl', seedSha, {
      testSize: 12,
      seed: 42,
    });

    const summarySamples = summarizationSubset(this.evalSnapshot.samples);
    const tunedRouge = meanRouge(summarySamples.map((s) => scoreRouge(s.tuned, s.reference)));

    const baselineProjectId = 'proj_seed_smoke_baseline';
    const baselineJobId = 'job_seed_smoke_baseline';

    const baselineProject: ProjectRecord = {
      id: baselineProjectId,
      name: 'Repository Smoke Baseline (Seed Tasks)',
      description:
        'Verified reference experiment from the repository evaluation report using the bundled 80 seed instruction tasks.',
      modelId: 'gpt2',
      dataset: {
        filename: 'seed_tasks.jsonl',
        format: 'jsonl',
        recordCount: this.seedTasks.length,
        trainCount: split.train.length,
        testCount: split.test.length,
        filterReport: split.report,
        warnings: [],
        preview: split.train.slice(0, 8),
        trainTasks: split.train,
        testTasks: split.test,
      },
      trainingConfig: {
        ...DEFAULT_TRAINING_CONFIG,
        mode: 'advanced',
        maxSeqLength: 256,
        gradAccum: 1,
        precision: 'fp32',
        quantization: 'none',
        promptTemplate: 'alpaca',
      },
      latestJobId: baselineJobId,
      createdAt: '2026-12-16T16:10:00Z',
      updatedAt: '2026-12-16T16:17:00Z',
    };

    const baselineJob: TrainingJobRecord = {
      id: baselineJobId,
      projectId: baselineProjectId,
      projectName: baselineProject.name,
      modelId: 'gpt2',
      datasetName: 'seed_tasks.jsonl',
      config: baselineProject.trainingConfig,
      status: 'completed',
      backendMode: 'historical_baseline',
      remoteJobId: null,
      adapterId: 'outputs/smoke-test',
      progressPct: 100,
      lossHistory: [],
      evalMetrics: {
        baseNll: this.evalSnapshot.baseNll,
        basePpl: this.evalSnapshot.basePpl,
        tunedNll: this.evalSnapshot.tunedNll,
        tunedPpl: this.evalSnapshot.tunedPpl,
        rouge1: tunedRouge?.rouge1.f1,
        rouge2: tunedRouge?.rouge2.f1,
        rougeL: tunedRouge?.rougeL.f1,
      },
      logs: [
        'Historical baseline imported from eval/results.md (10-step CPU smoke run on gpt2).',
        `Held-out NLL: ${this.evalSnapshot.baseNll} (Base) -> ${this.evalSnapshot.tunedNll} (LoRA-tuned)`,
        `Held-out Perplexity: ${this.evalSnapshot.basePpl} (Base) -> ${this.evalSnapshot.tunedPpl} (LoRA-tuned)`,
      ],
      errorMessage: null,
      createdAt: '2026-12-16T16:10:00Z',
      startedAt: '2026-12-16T16:12:00Z',
      completedAt: '2026-12-16T16:17:00Z',
    };

    this.projects = [baselineProject];
    this.jobs = [baselineJob];
    this.saveState();
  }

  private saveState(): void {
    const dir = path.dirname(STATE_PATH);
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
    const payload: PersistedState = {
      projects: this.projects,
      jobs: this.jobs,
      investigations: this.investigations,
      advancedDefaults: this.advancedDefaults,
    };
    fs.writeFileSync(STATE_PATH, JSON.stringify(payload, null, 2), 'utf-8');
  }

  public createProject(input: {
    name: string;
    description: string;
    domain?: ProjectDomain;
    customDomain?: string;
  }): ProjectRecord {
    const now = new Date().toISOString();
    const domain = normalizeProjectDomain(input.domain);
    const customDomain = domain === 'custom' ? input.customDomain?.trim() || '' : undefined;
    const project: ProjectRecord = {
      id: `proj_${crypto.randomBytes(5).toString('hex')}`,
      name: input.name.trim(),
      description: input.description.trim(),
      domain,
      customDomain,
      modelId: 'Qwen/Qwen2.5-1.5B-Instruct',
      dataset: null,
      trainingConfig: { ...this.advancedDefaults },
      latestJobId: null,
      createdAt: now,
      updatedAt: now,
    };
    this.projects.unshift(project);
    this.saveState();
    return project;
  }

  public updateProject(
    projectId: string,
    patch: Partial<
      Pick<
        ProjectRecord,
        'name' | 'description' | 'domain' | 'customDomain' | 'modelId' | 'dataset' | 'trainingConfig'
      >
    >
  ): ProjectRecord {
    const idx = this.projects.findIndex((p) => p.id === projectId);
    if (idx === -1) {
      throw new Error(`Project not found: ${projectId}`);
    }
    const existing = this.projects[idx];
    const nextDomain =
      patch.domain !== undefined ? normalizeProjectDomain(patch.domain) : existing.domain;
    const nextCustomDomain =
      nextDomain === 'custom'
        ? (patch.customDomain !== undefined ? patch.customDomain.trim() : existing.customDomain) || ''
        : undefined;
    const updated: ProjectRecord = {
      ...existing,
      ...patch,
      domain: nextDomain,
      customDomain: nextCustomDomain,
      updatedAt: new Date().toISOString(),
    };
    this.projects[idx] = updated;
    this.saveState();
    return updated;
  }

  public saveProjectDataset(
    projectId: string,
    meta: Omit<ProjectDatasetInfo, 'trainTasks' | 'valTasks' | 'testTasks' | 'storageMode'>,
    splits: { train: SeedTask[]; val: SeedTask[]; test: SeedTask[] }
  ): ProjectRecord {
    const useDisk = meta.recordCount > INLINE_DATASET_MAX_ROWS;
    const dsDir = resolveProjectDatasetDir(projectId);

    if (useDisk && dsDir) {
      fs.mkdirSync(dsDir, { recursive: true });
      writeTasksJsonl(path.join(dsDir, 'train.jsonl'), splits.train);
      writeTasksJsonl(path.join(dsDir, 'val.jsonl'), splits.val);
      writeTasksJsonl(path.join(dsDir, 'test.jsonl'), splits.test);

      return this.updateProject(projectId, {
        dataset: {
          ...meta,
          storageMode: 'disk',
          trainTasks: [],
          valTasks: [],
          testTasks: [],
        },
      });
    }

    if (dsDir && fs.existsSync(dsDir)) {
      fs.rmSync(dsDir, { recursive: true, force: true });
    }

    return this.updateProject(projectId, {
      dataset: {
        ...meta,
        storageMode: 'inline',
        trainTasks: splits.train,
        valTasks: splits.val,
        testTasks: splits.test,
      },
    });
  }

  public getProjectSplitTasks(
    projectId: string,
    split: 'train' | 'val' | 'test'
  ): SeedTask[] {
    const project = this.projects.find((p) => p.id === projectId);
    if (!project?.dataset) return [];
    const inlineList =
      split === 'train'
        ? project.dataset.trainTasks
        : split === 'val'
          ? project.dataset.valTasks ?? []
          : project.dataset.testTasks;
    if (inlineList && inlineList.length > 0) return inlineList;
    if (project.dataset.storageMode === 'disk') {
      const dsDir = resolveProjectDatasetDir(projectId);
      if (dsDir) {
        return readTasksJsonl(path.join(dsDir, `${split}.jsonl`));
      }
    }
    return [];
  }

  public deleteProject(projectId: string): void {
    this.projects = this.projects.filter((p) => p.id !== projectId);
    this.jobs = this.jobs.filter((j) => j.projectId !== projectId);
    const dsDir = resolveProjectDatasetDir(projectId);
    if (dsDir && fs.existsSync(dsDir)) {
      fs.rmSync(dsDir, { recursive: true, force: true });
    }
    this.saveState();
  }

  public updateAdvancedDefaults(cfg: TrainingConfigInput): TrainingConfigInput {
    this.advancedDefaults = { ...cfg };
    this.saveState();
    return this.advancedDefaults;
  }

  public async startTrainingJob(projectId: string): Promise<TrainingJobRecord> {
    const project = this.projects.find((p) => p.id === projectId);
    if (!project) {
      throw new Error(`Project not found: ${projectId}`);
    }
    if (!project.dataset) {
      throw new Error('Please upload and validate a dataset before starting training.');
    }
    const trainTasks = this.getProjectSplitTasks(projectId, 'train');
    const valTasks = this.getProjectSplitTasks(projectId, 'val');
    const testTasks = this.getProjectSplitTasks(projectId, 'test');
    if (trainTasks.length === 0) {
      throw new Error('Please upload and validate a dataset before starting training.');
    }

    const now = new Date().toISOString();
    const jobId = `job_${crypto.randomBytes(5).toString('hex')}`;

    const dispatch = await dispatchRemoteTraining({
      projectId: project.id,
      projectName: project.name,
      modelId: project.modelId,
      trainTasks,
      testTasks,
      config: project.trainingConfig,
    });

    let job: TrainingJobRecord;
    const jobDomain = project.domain ?? 'general_qa';
    const jobCustomDomain = jobDomain === 'custom' ? project.customDomain : undefined;
    const valCount = project.dataset.valCount ?? valTasks.length;

    if (dispatch.connected) {
      job = {
        id: jobId,
        projectId: project.id,
        projectName: project.name,
        domain: jobDomain,
        customDomain: jobCustomDomain,
        modelId: project.modelId,
        datasetName: project.dataset.filename,
        config: project.trainingConfig,
        status: dispatch.initialSnapshot.status,
        backendMode: 'remote_gpu_worker',
        remoteJobId: dispatch.remoteJobId,
        adapterId: dispatch.initialSnapshot.adapterId ?? null,
        progressPct: dispatch.initialSnapshot.progressPct,
        lossHistory: dispatch.initialSnapshot.lossHistory,
        evalMetrics: dispatch.initialSnapshot.evalMetrics,
        logs: dispatch.initialSnapshot.logs,
        errorMessage: dispatch.initialSnapshot.errorMessage,
        createdAt: now,
        startedAt: dispatch.initialSnapshot.startedAt,
        completedAt: dispatch.initialSnapshot.completedAt,
      };
    } else {
      job = {
        id: jobId,
        projectId: project.id,
        projectName: project.name,
        domain: jobDomain,
        customDomain: jobCustomDomain,
        modelId: project.modelId,
        datasetName: project.dataset.filename,
        config: project.trainingConfig,
        status: 'worker_not_configured',
        backendMode: 'unconnected',
        remoteJobId: null,
        adapterId: null,
        progressPct: null,
        lossHistory: [],
        evalMetrics: null,
        logs: [
          `Job created for ${project.modelId} [${jobDomain === 'custom' && jobCustomDomain ? jobCustomDomain : jobDomain}] on ${project.dataset.filename} (${trainTasks.length} train / ${valCount} val / ${testTasks.length} test rows).`,
          dispatch.message,
        ],
        errorMessage: dispatch.message,
        createdAt: now,
        startedAt: null,
        completedAt: null,
      };
    }

    this.jobs.unshift(job);
    const pIdx = this.projects.findIndex((p) => p.id === projectId);
    if (pIdx !== -1) {
      this.projects[pIdx] = {
        ...this.projects[pIdx],
        latestJobId: job.id,
        updatedAt: now,
      };
    }
    this.saveState();
    return job;
  }

  public async refreshJob(jobId: string): Promise<TrainingJobRecord> {
    const idx = this.jobs.findIndex((j) => j.id === jobId);
    if (idx === -1) {
      throw new Error(`Training job not found: ${jobId}`);
    }
    const existing = this.jobs[idx];
    if (
      existing.backendMode === 'remote_gpu_worker' &&
      existing.remoteJobId &&
      (existing.status === 'queued' || existing.status === 'running')
    ) {
      const snap = await fetchRemoteJobStatus(existing.remoteJobId);
      if (snap) {
        const updated: TrainingJobRecord = {
          ...existing,
          status: snap.status,
          progressPct: snap.progressPct,
          lossHistory: snap.lossHistory,
          evalMetrics: snap.evalMetrics,
          logs: snap.logs,
          errorMessage: snap.errorMessage,
          startedAt: snap.startedAt,
          completedAt: snap.completedAt,
          adapterId: snap.adapterId ?? existing.adapterId,
        };
        this.jobs[idx] = updated;
        this.saveState();
        return updated;
      }
    }
    return existing;
  }

  public async getJobLogs(
    jobId: string,
    offset = 0
  ): Promise<{ logs: string[]; total: number; status: JobStatus }> {
    const idx = this.jobs.findIndex((j) => j.id === jobId);
    if (idx === -1) {
      throw new Error(`Training job not found: ${jobId}`);
    }
    const existing = this.jobs[idx];
    const isActiveRemoteJob =
      existing.backendMode === 'remote_gpu_worker' &&
      Boolean(existing.remoteJobId) &&
      (existing.status === 'queued' || existing.status === 'running');
    if (isActiveRemoteJob && existing.remoteJobId) {
      const remote = await fetchRemoteJobLogs(existing.remoteJobId, offset);
      if (remote) {
        if (offset === 0 && remote.logs.length > 0) {
          this.jobs[idx] = { ...existing, logs: remote.logs };
          this.saveState();
        } else if (offset === existing.logs.length && remote.logs.length > 0) {
          this.jobs[idx] = { ...existing, logs: [...existing.logs, ...remote.logs] };
          this.saveState();
        }
        return {
          logs: remote.logs,
          total: remote.total,
          status: (remote.status as JobStatus) ?? existing.status,
        };
      }
    }
    const sliced = existing.logs.slice(Math.max(0, offset));
    return {
      logs: sliced,
      total: existing.logs.length,
      status: existing.status,
    };
  }

  public async cancelJob(jobId: string): Promise<TrainingJobRecord> {
    const idx = this.jobs.findIndex((j) => j.id === jobId);
    if (idx === -1) {
      throw new Error(`Training job not found: ${jobId}`);
    }
    const existing = this.jobs[idx];
    if (existing.status === 'completed' || existing.status === 'failed' || existing.status === 'cancelled') {
      return existing;
    }
    let nextStatus: JobStatus = 'cancelled';
    let note = 'Cancellation requested by user.';
    if (existing.backendMode === 'remote_gpu_worker' && existing.remoteJobId) {
      const remoteCancel = await cancelRemoteJob(existing.remoteJobId);
      if (remoteCancel.status === 'running' || remoteCancel.status === 'queued') {
        nextStatus = remoteCancel.status;
      } else if (remoteCancel.status === 'cancelled') {
        nextStatus = 'cancelled';
      }
      if (remoteCancel.message) {
        note = remoteCancel.message;
      }
    }
    const updated: TrainingJobRecord = {
      ...existing,
      status: nextStatus,
      completedAt: nextStatus === 'cancelled' ? new Date().toISOString() : existing.completedAt,
      logs: [...existing.logs, note],
    };
    this.jobs[idx] = updated;
    this.saveState();
    return updated;
  }

  public async syncRemoteJob(input: {
    remoteJobId: string;
    modelId?: string;
    projectName?: string;
    datasetName?: string;
    promptTemplate?: PromptTemplateName;
  }): Promise<TrainingJobRecord> {
    const remoteJobId = input.remoteJobId.trim();
    if (!remoteJobId) {
      throw new Error('remoteJobId is required.');
    }

    const existing = this.jobs.find((j) => j.remoteJobId === remoteJobId || j.id === remoteJobId);
    const snap = await fetchRemoteJobStatus(remoteJobId);
    if (!snap) {
      throw new Error(`Remote GPU job '${remoteJobId}' was not found on the external worker.`);
    }

    if (existing) {
      const idx = this.jobs.findIndex((j) => j.id === existing.id);
      const updated: TrainingJobRecord = {
        ...existing,
        status: snap.status,
        progressPct: snap.progressPct,
        lossHistory: snap.lossHistory,
        evalMetrics: snap.evalMetrics,
        logs: snap.logs,
        errorMessage: snap.errorMessage,
        startedAt: snap.startedAt,
        completedAt: snap.completedAt,
        adapterId: snap.adapterId ?? existing.adapterId,
      };
      this.jobs[idx] = updated;
      this.saveState();
      return updated;
    }

    const modelId = input.modelId?.trim() || 'Qwen/Qwen2.5-1.5B-Instruct';
    const promptTemplate: PromptTemplateName = input.promptTemplate ?? 'chatml';
    const projectId = `proj_${remoteJobId}`;
    const jobId = `job_${remoteJobId}`;
    const now = new Date().toISOString();

    if (!this.projects.some((p) => p.id === projectId)) {
      this.projects.unshift({
        id: projectId,
        name: input.projectName?.trim() || `Synced Qwen Training (${remoteJobId})`,
        description: `Synced from external GPU worker job ${remoteJobId}.`,
        modelId,
        dataset: null,
        trainingConfig: { ...DEFAULT_TRAINING_CONFIG, promptTemplate },
        latestJobId: jobId,
        createdAt: snap.startedAt ?? now,
        updatedAt: snap.completedAt ?? now,
      });
    }

    const syncedJob: TrainingJobRecord = {
      id: jobId,
      projectId,
      projectName: input.projectName?.trim() || `Synced Qwen Training (${remoteJobId})`,
      modelId,
      datasetName: input.datasetName?.trim() || 'seed_tasks.jsonl',
      config: { ...DEFAULT_TRAINING_CONFIG, promptTemplate },
      status: snap.status,
      backendMode: 'remote_gpu_worker',
      remoteJobId,
      adapterId: snap.adapterId ?? null,
      progressPct: snap.progressPct,
      lossHistory: snap.lossHistory,
      evalMetrics: snap.evalMetrics,
      logs: snap.logs,
      errorMessage: snap.errorMessage,
      createdAt: snap.startedAt ?? now,
      startedAt: snap.startedAt,
      completedAt: snap.completedAt,
    };

    this.jobs.unshift(syncedJob);
    this.saveState();
    return syncedJob;
  }

  public saveInvestigation(record: CyberInvestigationRecord): CyberInvestigationRecord {
    this.investigations.unshift(record);
    this.saveState();
    return record;
  }

  public deleteInvestigation(id: string): void {
    this.investigations = this.investigations.filter((inv) => inv.id !== id);
    this.saveState();
  }

  public async getStudioOverview(): Promise<{
    projects: ProjectRecord[];
    jobs: TrainingJobRecord[];
    models: ModelCatalogItem[];
    advancedDefaults: TrainingConfigInput;
    workerStatus: WorkerStatusSummary;
    evalSnapshot: EvalSnapshot;
    bundledSeedTasksCount: number;
    investigations: CyberInvestigationRecord[];
  }> {
    const workerStatus = await getWorkerStatus();
    return {
      projects: this.projects.map(sanitizeProjectForApi),
      jobs: this.jobs,
      models: MODEL_CATALOG,
      advancedDefaults: this.advancedDefaults,
      workerStatus,
      evalSnapshot: this.evalSnapshot,
      bundledSeedTasksCount: this.seedTasks.length,
      investigations: this.investigations,
    };
  }
}

export const studioStore = new StudioStore();
