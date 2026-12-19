import { formatDomainLabel } from './domains.ts';
import type {
  CyberInvestigationRecord,
  ProjectDomain,
  ProjectRecord,
  TrainingJobRecord,
} from '../types/studio.ts';

export interface ParsedLogTelemetry {
  trainableParams: number | null;
  totalParams: number | null;
  trainablePct: number | null;
  targetModules: string[];
  totalSteps: number | null;
  logEpochs: number | null;
  trainSplitLogged: number | null;
  testSplitLogged: number | null;
  evalLossSeries: Array<{ step: number; loss: number }>;
  lrSeries: Array<{ step: number; lr: number }>;
  durationSeconds: number | null;
}

export function parseJobLogTelemetry(job: TrainingJobRecord): ParsedLogTelemetry {
  let trainableParams: number | null = null;
  let totalParams: number | null = null;
  let trainablePct: number | null = null;
  let targetModules: string[] = [];
  let totalSteps: number | null = null;
  let logEpochs: number | null = null;
  let trainSplitLogged: number | null = null;
  let testSplitLogged: number | null = null;
  const evalLossSeries: Array<{ step: number; loss: number }> = [];
  const lrSeries: Array<{ step: number; lr: number }> = [];

  for (const line of job.logs ?? []) {
    const paramMatch = line.match(
      /trainable params:\s*([\d,]+)\s*\/\s*([\d,]+)\s*\(([\d.]+)%\)/i
    );
    if (paramMatch) {
      trainableParams = Number(paramMatch[1].replace(/,/g, ''));
      totalParams = Number(paramMatch[2].replace(/,/g, ''));
      trainablePct = Number(paramMatch[3]);
    }

    const targetsMatch = line.match(/targets=\[([^\]]+)\]/i);
    if (targetsMatch) {
      targetModules = targetsMatch[1]
        .split(',')
        .map((t) => t.replace(/['"\s]/g, ''))
        .filter(Boolean);
    }

    const stepEpochMatch = line.match(/for\s+(\d+)\s+epoch\(s\)\s*\((\d+)\s+optimizer steps\)/i);
    if (stepEpochMatch) {
      logEpochs = Number(stepEpochMatch[1]);
      totalSteps = Number(stepEpochMatch[2]);
    }

    const splitMatch = line.match(/\((\d+)\s+train\s*\/\s*(\d+)\s+test records\)/i);
    if (splitMatch) {
      trainSplitLogged = Number(splitMatch[1]);
      testSplitLogged = Number(splitMatch[2]);
    }

    const evalStepMatch = line.match(/Step\s+(\d+).*?(?:eval_loss|val_loss)\s*[:=]\s*([\d.]+)/i);
    if (evalStepMatch) {
      evalLossSeries.push({
        step: Number(evalStepMatch[1]),
        loss: Number(evalStepMatch[2]),
      });
    }

    const lrStepMatch = line.match(/Step\s+(\d+).*?(?:learning_rate|\blr\b)\s*[:=]\s*([\d.eE+-]+)/i);
    if (lrStepMatch) {
      lrSeries.push({
        step: Number(lrStepMatch[1]),
        lr: Number(lrStepMatch[2]),
      });
    }
  }

  let durationSeconds: number | null = null;
  if (job.startedAt && job.completedAt) {
    const startMs = new Date(job.startedAt).getTime();
    const endMs = new Date(job.completedAt).getTime();
    if (!Number.isNaN(startMs) && !Number.isNaN(endMs) && endMs >= startMs) {
      durationSeconds = (endMs - startMs) / 1000;
    }
  }

  return {
    trainableParams,
    totalParams,
    trainablePct,
    targetModules,
    totalSteps: totalSteps ?? (job.lossHistory.length > 0 ? job.lossHistory.length : null),
    logEpochs,
    trainSplitLogged,
    testSplitLogged,
    evalLossSeries,
    lrSeries,
    durationSeconds,
  };
}

export function computeMovingAverage(
  series: Array<{ step: number; loss: number }>,
  windowSize = 5
): Array<{ step: number; loss: number }> {
  if (series.length === 0) return [];
  const half = Math.max(1, Math.floor(windowSize));
  return series.map((pt, idx) => {
    const start = Math.max(0, idx - half + 1);
    const slice = series.slice(start, idx + 1);
    const mean = slice.reduce((acc, s) => acc + s.loss, 0) / slice.length;
    return { step: pt.step, loss: Number(mean.toFixed(4)) };
  });
}

export interface EpochSummary {
  epoch: number;
  startStep: number;
  endStep: number;
  avgLoss: number;
  minLoss: number;
  maxLoss: number;
  endLoss: number;
  sampleCount: number;
}

export function computeEpochSummaries(
  lossHistory: Array<{ step: number; loss: number }>,
  epochs: number
): EpochSummary[] {
  if (lossHistory.length === 0 || epochs <= 0) return [];
  const safeEpochs = Math.min(epochs, lossHistory.length);
  const perEpoch = lossHistory.length / safeEpochs;
  const result: EpochSummary[] = [];

  for (let e = 0; e < safeEpochs; e += 1) {
    const from = Math.floor(e * perEpoch);
    const to = e === safeEpochs - 1 ? lossHistory.length : Math.floor((e + 1) * perEpoch);
    const slice = lossHistory.slice(from, to);
    if (slice.length === 0) continue;
    const losses = slice.map((p) => p.loss);
    const avg = losses.reduce((a, b) => a + b, 0) / losses.length;
    result.push({
      epoch: e + 1,
      startStep: slice[0].step,
      endStep: slice[slice.length - 1].step,
      avgLoss: avg,
      minLoss: Math.min(...losses),
      maxLoss: Math.max(...losses),
      endLoss: slice[slice.length - 1].loss,
      sampleCount: slice.length,
    });
  }
  return result;
}

export function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  if (mins < 60) return `${mins}m ${secs}s`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m`;
}

export interface ActivityEvent {
  id: string;
  kind: 'job_completed' | 'job_failed' | 'job_running' | 'job_pending' | 'project' | 'investigation';
  title: string;
  subtitle: string;
  timestamp: string;
  targetSection: 'monitor' | 'projects' | 'wizard' | 'cyber';
  jobId?: string;
  projectId?: string;
}

export function buildRecentActivity(
  projects: ProjectRecord[],
  jobs: TrainingJobRecord[],
  investigations: CyberInvestigationRecord[],
  limit = 7
): ActivityEvent[] {
  const events: ActivityEvent[] = [];

  for (const job of jobs) {
    const ts = job.completedAt ?? job.startedAt ?? job.createdAt;
    const domain = formatDomainLabel(job.domain, job.customDomain);
    events.push({
      id: `job-${job.id}`,
      kind:
        job.status === 'completed'
          ? 'job_completed'
          : job.status === 'failed'
            ? 'job_failed'
            : job.status === 'running' || job.status === 'queued'
              ? 'job_running'
              : 'job_pending',
      title:
        job.status === 'completed'
          ? `Training completed: ${job.projectName}`
          : job.status === 'failed'
            ? `Training failed: ${job.projectName}`
            : job.status === 'running'
              ? `Training running: ${job.projectName}`
              : job.status === 'queued'
                ? `Training queued: ${job.projectName}`
                : job.status === 'cancelled'
                  ? `Training cancelled: ${job.projectName}`
                  : `Awaiting GPU worker: ${job.projectName}`,
      subtitle: `${domain} · ${job.modelId}${
        job.evalMetrics?.tunedPpl !== undefined
          ? ` · Tuned PPL ${job.evalMetrics.tunedPpl.toFixed(2)}`
          : ''
      }`,
      timestamp: ts,
      targetSection: 'monitor',
      jobId: job.id,
    });
  }

  for (const proj of projects) {
    events.push({
      id: `proj-${proj.id}`,
      kind: 'project',
      title: `Workspace updated: ${proj.name}`,
      subtitle: `${formatDomainLabel(proj.domain, proj.customDomain)} · ${
        proj.dataset ? `${proj.dataset.recordCount} validated rows` : 'No dataset uploaded'
      }`,
      timestamp: proj.updatedAt,
      targetSection: 'projects',
      projectId: proj.id,
    });
  }

  for (const inv of investigations) {
    events.push({
      id: `inv-${inv.id}`,
      kind: 'investigation',
      title: `Incident report: ${inv.title}`,
      subtitle: `${inv.detectedFacts.topAttackCategory} · ${inv.detectedFacts.severity} severity · ${inv.detectedFacts.totalRecords} records`,
      timestamp: inv.createdAt,
      targetSection: 'cyber',
    });
  }

  return events
    .sort((a, b) => {
      const ta = new Date(a.timestamp).getTime() || 0;
      const tb = new Date(b.timestamp).getTime() || 0;
      return tb - ta;
    })
    .slice(0, limit);
}

export interface DomainBucket {
  domain: ProjectDomain;
  label: string;
  projects: number;
  jobs: number;
  datasetRows: number;
}

export function buildDomainDistribution(
  projects: ProjectRecord[],
  jobs: TrainingJobRecord[]
): DomainBucket[] {
  const map = new Map<string, DomainBucket>();
  for (const p of projects) {
    const dom = p.domain ?? 'general_qa';
    const label = formatDomainLabel(p.domain, p.customDomain);
    const key = `${dom}:${label}`;
    const existing = map.get(key) ?? { domain: dom, label, projects: 0, jobs: 0, datasetRows: 0 };
    existing.projects += 1;
    existing.datasetRows += p.dataset?.recordCount ?? 0;
    map.set(key, existing);
  }
  for (const j of jobs) {
    const dom = j.domain ?? 'general_qa';
    const label = formatDomainLabel(j.domain, j.customDomain);
    const key = `${dom}:${label}`;
    const existing = map.get(key) ?? { domain: dom, label, projects: 0, jobs: 0, datasetRows: 0 };
    existing.jobs += 1;
    map.set(key, existing);
  }
  return Array.from(map.values()).sort(
    (a, b) => b.projects + b.jobs - (a.projects + a.jobs)
  );
}
