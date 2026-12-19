import 'dotenv/config';
import cors from 'cors';
import crypto from 'node:crypto';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import type { PromptTemplateName } from './src/lib/common.ts';
import { analyzeSecurityRecords, parseSecurityInput } from './src/lib/cyberDetector.ts';
import {
  buildInvestigationMarkdownReport,
  buildInvestigationPrompt,
} from './src/lib/cyberReport.ts';
import {
  inspectDatasetFile,
  inspectUploadedDataset,
  parseDatasetFile,
  parseUploadedDataset,
  previewDatasetConversion,
  splitTrainValTest,
} from './src/lib/datasetParser.ts';
import { normalizeProjectDomain } from './src/lib/domains.ts';
import { runJudgeDoubleOrdered, type EvalSample } from './src/lib/evaluate.ts';
import {
  callInferenceBackend,
  getWorkerStatus,
  GpuWorkerRequestError,
} from './src/lib/gpuWorker.ts';
import type { SeedTask } from './src/lib/prepareData.ts';
import { meanRouge, scoreRouge, summarizationSubset } from './src/lib/rouge.ts';
import {
  DEFAULT_TRAINING_CONFIG,
  sanitizeProjectForApi,
  studioStore,
  type TrainingConfigInput,
} from './src/lib/studioStore.ts';
import type {
  ColumnMapping,
  CyberBenchmarkItemResult,
  CyberInvestigationRecord,
  DatasetSplitRatios,
  ProjectDomain,
} from './src/types/studio.ts';

const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';
const STAGING_DIR = path.resolve(process.cwd(), 'data', 'staging');
const MAX_STAGED_FILE_BYTES = 150 * 1024 * 1024; // 150 MB hard cap
const STAGING_TTL_MS = 2 * 60 * 60 * 1000; // 2 hours
const UPLOAD_ID_RE = /^[a-f0-9]{24}$/;

interface StagedUploadMeta {
  filename: string;
  createdAt: number;
  bytesReceived: number;
}

const stagedUploads = new Map<string, StagedUploadMeta>();

function resolveStagedPath(uploadId: string): string | null {
  if (!UPLOAD_ID_RE.test(uploadId)) return null;
  const resolved = path.resolve(STAGING_DIR, `${uploadId}.raw`);
  if (!resolved.startsWith(STAGING_DIR + path.sep)) return null;
  return resolved;
}

function resolveStagedMetaPath(uploadId: string): string | null {
  if (!UPLOAD_ID_RE.test(uploadId)) return null;
  const resolved = path.resolve(STAGING_DIR, `${uploadId}.meta.json`);
  if (!resolved.startsWith(STAGING_DIR + path.sep)) return null;
  return resolved;
}

function saveStagedUploadMeta(uploadId: string, meta: StagedUploadMeta): void {
  stagedUploads.set(uploadId, meta);
  const metaPath = resolveStagedMetaPath(uploadId);
  if (!metaPath) return;
  try {
    fs.mkdirSync(STAGING_DIR, { recursive: true });
    fs.writeFileSync(metaPath, JSON.stringify(meta), 'utf-8');
  } catch {
    // ignore sidecar write errors; in-memory map still works for current process
  }
}

function getStagedUploadMeta(uploadId: string): StagedUploadMeta | null {
  const filePath = resolveStagedPath(uploadId);
  if (!filePath || !fs.existsSync(filePath)) return null;

  const existing = stagedUploads.get(uploadId);
  if (existing) return existing;

  const metaPath = resolveStagedMetaPath(uploadId);
  if (metaPath && fs.existsSync(metaPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as Partial<StagedUploadMeta>;
      if (typeof parsed.filename === 'string' && parsed.filename.trim()) {
        const recovered: StagedUploadMeta = {
          filename: path.basename(parsed.filename.trim()).slice(0, 180) || 'dataset.csv',
          createdAt: typeof parsed.createdAt === 'number' ? parsed.createdAt : Date.now(),
          bytesReceived:
            typeof parsed.bytesReceived === 'number'
              ? parsed.bytesReceived
              : fs.statSync(filePath).size,
        };
        stagedUploads.set(uploadId, recovered);
        return recovered;
      }
    } catch {
      // fall through to safe recovery below
    }
  }

  // Recover pre-existing fresh .raw file after restart by checking file age and content
  try {
    const stat = fs.statSync(filePath);
    if (Date.now() - stat.mtimeMs > STAGING_TTL_MS) return null;
    const fd = fs.openSync(filePath, 'r');
    const buf = Buffer.alloc(Math.min(512, stat.size));
    const bytesRead = fs.readSync(fd, buf, 0, buf.length, 0);
    fs.closeSync(fd);
    const head = buf.subarray(0, bytesRead).toString('utf-8').trimStart();
    const inferredExt = head.startsWith('{') || head.startsWith('[') ? 'jsonl' : 'csv';
    const recovered: StagedUploadMeta = {
      filename: `uploaded_dataset.${inferredExt}`,
      createdAt: stat.birthtimeMs || stat.mtimeMs,
      bytesReceived: stat.size,
    };
    saveStagedUploadMeta(uploadId, recovered);
    return recovered;
  } catch {
    return null;
  }
}

function cleanupStagedUpload(uploadId: string): void {
  stagedUploads.delete(uploadId);
  for (const target of [resolveStagedPath(uploadId), resolveStagedMetaPath(uploadId)]) {
    if (target && fs.existsSync(target)) {
      try {
        fs.unlinkSync(target);
      } catch {
        // ignore cleanup errors
      }
    }
  }
}

function cleanupExpiredStagingFiles(): void {
  try {
    if (!fs.existsSync(STAGING_DIR)) return;
    const now = Date.now();
    for (const entry of fs.readdirSync(STAGING_DIR)) {
      if (!entry.endsWith('.raw') && !entry.endsWith('.meta.json')) continue;
      const fullPath = path.resolve(STAGING_DIR, entry);
      if (!fullPath.startsWith(STAGING_DIR + path.sep)) continue;
      try {
        const stat = fs.statSync(fullPath);
        if (now - stat.mtimeMs > STAGING_TTL_MS) {
          fs.unlinkSync(fullPath);
          const id = entry.endsWith('.meta.json') ? entry.slice(0, -10) : entry.slice(0, -4);
          stagedUploads.delete(id);
        }
      } catch {
        // ignore
      }
    }
  } catch {
    // ignore
  }
}

function formatBodyParserError(err: unknown): { status: number; message: string } | null {
  if (!err || typeof err !== 'object') return null;
  const e = err as { type?: string; status?: number; statusCode?: number; message?: string };
  if (e.type === 'entity.too.large' || e.status === 413 || e.statusCode === 413) {
    return {
      status: 413,
      message:
        'Request payload is too large for a single request. Use the chunked dataset upload flow for large CSV/JSON/JSONL files.',
    };
  }
  if (err instanceof SyntaxError && 'body' in err) {
    return { status: 400, message: 'Invalid JSON request body.' };
  }
  if (e.type === 'entity.parse.failed') {
    return { status: 400, message: 'Unable to parse request body.' };
  }
  if (e.type === 'request.aborted') {
    return { status: 400, message: 'Upload request was interrupted before completion.' };
  }
  return null;
}

async function startServer() {
  fs.mkdirSync(STAGING_DIR, { recursive: true });
  cleanupExpiredStagingFiles();

  const app = express();
  app.use(cors());
  app.use(express.json({ limit: '50mb' }));
  app.use((err: unknown, req: Request, res: Response, next: express.NextFunction) => {
    const bodyErr = formatBodyParserError(err);
    if (bodyErr) {
      res.status(bodyErr.status).json({ error: bodyErr.message });
      return;
    }
    if (req.path.startsWith('/api/')) {
      const e = err as { status?: number; statusCode?: number; message?: string };
      const status =
        typeof e?.status === 'number' && e.status >= 400 && e.status < 600
          ? e.status
          : typeof e?.statusCode === 'number' && e.statusCode >= 400 && e.statusCode < 600
            ? e.statusCode
            : 500;
      res.status(status).json({
        error: e?.message || 'Unexpected server error while handling API request.',
      });
      return;
    }
    next(err);
  });

  app.get('/health', async (_req: Request, res: Response) => {
    const worker = await getWorkerStatus();
    res.json({
      status: 'ok',
      gpuWorkerConfigured: worker.gpuWorkerConfigured,
      gpuWorkerReachable: worker.gpuWorkerReachable,
      gpuWorkerMessage: worker.gpuWorkerMessage,
      gpuDetails: worker.gpuDetails,
      inferenceConfigured: worker.inferenceConfigured,
    });
  });

  app.get('/api/studio/worker-health', async (_req: Request, res: Response) => {
    try {
      const worker = await getWorkerStatus();
      res.json(worker);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/api/studio/overview', async (_req: Request, res: Response) => {
    try {
      const overview = await studioStore.getStudioOverview();
      res.json(overview);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/projects', (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const name = typeof body.name === 'string' ? body.name.trim() : '';
      const description = typeof body.description === 'string' ? body.description.trim() : '';
      const domain = body.domain !== undefined ? normalizeProjectDomain(body.domain) : 'general_qa';
      const customDomain = typeof body.customDomain === 'string' ? body.customDomain.trim() : '';
      if (!name) {
        res.status(400).json({ error: 'Project name is required.' });
        return;
      }
      if (domain === 'custom' && !customDomain) {
        res.status(400).json({ error: 'Please enter a name for your custom domain.' });
        return;
      }
      const project = studioStore.createProject({ name, description, domain, customDomain });
      res.status(201).json(sanitizeProjectForApi(project));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.patch('/api/studio/projects/:id', (req: Request, res: Response) => {
    try {
      const projectId = String(req.params.id);
      const body = (req.body ?? {}) as Record<string, unknown>;
      const patch: Partial<{
        name: string;
        description: string;
        domain: ProjectDomain;
        customDomain: string;
        modelId: string;
        trainingConfig: TrainingConfigInput;
      }> = {};

      if (typeof body.name === 'string' && body.name.trim()) {
        patch.name = body.name.trim();
      }
      if (typeof body.description === 'string') {
        patch.description = body.description.trim();
      }
      if (body.domain !== undefined) {
        patch.domain = normalizeProjectDomain(body.domain);
      }
      if (typeof body.customDomain === 'string') {
        patch.customDomain = body.customDomain.trim();
      }
      if (patch.domain === 'custom' && patch.customDomain !== undefined && !patch.customDomain) {
        res.status(400).json({ error: 'Please enter a name for your custom domain.' });
        return;
      }
      if (typeof body.modelId === 'string' && body.modelId.trim()) {
        patch.modelId = body.modelId.trim();
      }
      if (body.trainingConfig && typeof body.trainingConfig === 'object') {
        const cfg = body.trainingConfig as Record<string, unknown>;
        patch.trainingConfig = {
          mode: cfg.mode === 'advanced' ? 'advanced' : 'beginner',
          loraR: Number(cfg.loraR ?? DEFAULT_TRAINING_CONFIG.loraR),
          loraAlpha: Number(cfg.loraAlpha ?? DEFAULT_TRAINING_CONFIG.loraAlpha),
          loraDropout: Number(cfg.loraDropout ?? DEFAULT_TRAINING_CONFIG.loraDropout),
          lr: Number(cfg.lr ?? DEFAULT_TRAINING_CONFIG.lr),
          epochs: Number(cfg.epochs ?? DEFAULT_TRAINING_CONFIG.epochs),
          batchSize: Number(cfg.batchSize ?? DEFAULT_TRAINING_CONFIG.batchSize),
          maxSeqLength: Number(cfg.maxSeqLength ?? DEFAULT_TRAINING_CONFIG.maxSeqLength),
          gradAccum: Number(cfg.gradAccum ?? DEFAULT_TRAINING_CONFIG.gradAccum),
          precision:
            cfg.precision === 'fp16' || cfg.precision === 'fp32' ? cfg.precision : 'bf16',
          quantization:
            cfg.quantization === '8bit' || cfg.quantization === 'none'
              ? cfg.quantization
              : '4bit-nf4',
          promptTemplate: cfg.promptTemplate === 'alpaca' ? 'alpaca' : 'chatml',
        };
      }

      const updated = studioStore.updateProject(projectId, patch);
      res.json(sanitizeProjectForApi(updated));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(msg.startsWith('Project not found') ? 404 : 400).json({ error: msg });
    }
  });

  app.delete('/api/studio/projects/:id', (req: Request, res: Response) => {
    studioStore.deleteProject(String(req.params.id));
    res.json({ ok: true });
  });

  // --- Chunked dataset staging endpoints (works independently of GPU and reverse-proxy body limits) ---
  app.post('/api/studio/datasets/upload/init', async (req: Request, res: Response) => {
    try {
      cleanupExpiredStagingFiles();
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rawName = typeof body.filename === 'string' ? body.filename.trim() : '';
      const filename = path.basename(rawName || 'dataset.csv').slice(0, 180) || 'dataset.csv';
      const uploadId = crypto.randomBytes(12).toString('hex');
      const filePath = resolveStagedPath(uploadId);
      if (!filePath) {
        res.status(500).json({ error: 'Unable to initialize staging path.' });
        return;
      }
      fs.mkdirSync(STAGING_DIR, { recursive: true });
      await fs.promises.writeFile(filePath, '');
      saveStagedUploadMeta(uploadId, {
        filename,
        createdAt: Date.now(),
        bytesReceived: 0,
      });
      res.status(201).json({ uploadId, filename, maxBytes: MAX_STAGED_FILE_BYTES });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post(
    '/api/studio/datasets/upload/:uploadId/chunk',
    express.raw({ type: ['application/octet-stream', 'text/plain', 'text/csv'], limit: '16mb' }),
    async (req: Request, res: Response) => {
      try {
        const uploadId = String(req.params.uploadId);
        const filePath = resolveStagedPath(uploadId);
        const meta = getStagedUploadMeta(uploadId);
        if (!filePath || !fs.existsSync(filePath) || !meta) {
          res.status(404).json({ error: 'Staged upload session not found or expired. Please re-select the file.' });
          return;
        }

        const chunkBuf = Buffer.isBuffer(req.body)
          ? req.body
          : typeof req.body === 'object' &&
              req.body !== null &&
              typeof (req.body as Record<string, unknown>).content === 'string'
            ? Buffer.from(String((req.body as Record<string, unknown>).content), 'utf-8')
            : null;

        if (!chunkBuf) {
          res.status(400).json({ error: 'Upload chunk must be raw bytes or JSON { content }.' });
          return;
        }

        if (meta.bytesReceived + chunkBuf.length > MAX_STAGED_FILE_BYTES) {
          cleanupStagedUpload(uploadId);
          res.status(413).json({
            error: `Uploaded file exceeds the ${Math.round(MAX_STAGED_FILE_BYTES / (1024 * 1024))} MB limit.`,
          });
          return;
        }

        await fs.promises.appendFile(filePath, chunkBuf);
        meta.bytesReceived += chunkBuf.length;
        saveStagedUploadMeta(uploadId, meta);

        res.json({
          uploadId,
          bytesReceived: meta.bytesReceived,
        });
      } catch (err) {
        res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
      }
    }
  );

  app.post('/api/studio/datasets/upload/:uploadId/inspect', async (req: Request, res: Response) => {
    try {
      const uploadId = String(req.params.uploadId);
      const filePath = resolveStagedPath(uploadId);
      const meta = getStagedUploadMeta(uploadId);
      if (!filePath || !fs.existsSync(filePath) || !meta) {
        res.status(404).json({ error: 'Staged upload session not found or expired. Please re-select the file.' });
        return;
      }

      const inspection = await inspectDatasetFile(filePath, meta.filename);
      res.json({
        ...inspection,
        uploadId,
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post(
    '/api/studio/datasets/upload/:uploadId/preview-conversion',
    async (req: Request, res: Response) => {
      try {
        const uploadId = String(req.params.uploadId);
        const filePath = resolveStagedPath(uploadId);
        const meta = getStagedUploadMeta(uploadId);
        if (!filePath || !fs.existsSync(filePath) || !meta) {
          res.status(404).json({
            error: 'Staged upload session not found or expired. Please re-select the file.',
          });
          return;
        }

        const body = (req.body ?? {}) as Record<string, unknown>;
        let columnMapping: ColumnMapping | undefined;
        if (body.columnMapping && typeof body.columnMapping === 'object') {
          const cm = body.columnMapping as Record<string, unknown>;
          const instCol = typeof cm.instructionCol === 'string' ? cm.instructionCol.trim() : '';
          const respCol = typeof cm.responseCol === 'string' ? cm.responseCol.trim() : '';
          if (instCol && respCol) {
            columnMapping = {
              instructionCol: instCol,
              inputCol:
                typeof cm.inputCol === 'string' && cm.inputCol.trim()
                  ? cm.inputCol.trim()
                  : undefined,
              responseCol: respCol,
              labelCol:
                typeof cm.labelCol === 'string' && cm.labelCol.trim()
                  ? cm.labelCol.trim()
                  : undefined,
            };
          }
        }

        const allowCyberAutoConvert =
          body.allowCyberAutoConvert !== undefined ? Boolean(body.allowCyberAutoConvert) : true;
        const rawSampleSize = Number(body.sampleSize ?? 200);
        const sampleSize = Number.isFinite(rawSampleSize)
          ? Math.max(10, Math.min(500, Math.round(rawSampleSize)))
          : 200;

        const preview = await previewDatasetConversion(
          filePath,
          meta.filename,
          { columnMapping, allowCyberAutoConvert },
          sampleSize
        );
        res.json(preview);
      } catch (err) {
        res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
      }
    }
  );

  app.delete('/api/studio/datasets/upload/:uploadId', (req: Request, res: Response) => {
    const uploadId = String(req.params.uploadId);
    if (!UPLOAD_ID_RE.test(uploadId)) {
      res.status(400).json({ error: 'Invalid uploadId.' });
      return;
    }
    cleanupStagedUpload(uploadId);
    res.json({ ok: true });
  });

  app.post('/api/studio/datasets/inspect', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      if (body.useSampleDataset === true) {
        const samplePath = path.join(process.cwd(), 'data', 'raw', 'seed_tasks.jsonl');
        const inspection = await inspectDatasetFile(samplePath, 'seed_tasks.jsonl');
        res.json(inspection);
        return;
      }

      if (typeof body.uploadId === 'string' && body.uploadId.trim()) {
        const uploadId = body.uploadId.trim();
        const filePath = resolveStagedPath(uploadId);
        const meta = stagedUploads.get(uploadId);
        if (!filePath || !fs.existsSync(filePath) || !meta) {
          res.status(404).json({ error: 'Staged upload session not found or expired. Please re-select the file.' });
          return;
        }
        const inspection = await inspectDatasetFile(filePath, meta.filename);
        res.json({ ...inspection, uploadId });
        return;
      }

      const filename = typeof body.filename === 'string' ? body.filename.trim() : 'dataset.jsonl';
      const content = typeof body.content === 'string' ? body.content : '';
      const inspection = inspectUploadedDataset(filename, content);
      res.json(inspection);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/projects/:id/dataset', async (req: Request, res: Response) => {
    let uploadIdToClean: string | null = null;
    try {
      const projectId = String(req.params.id);
      const existingProject = studioStore.projects.find((p) => p.id === projectId);
      if (!existingProject) {
        res.status(404).json({ error: `Project not found: ${projectId}` });
        return;
      }

      const body = (req.body ?? {}) as Record<string, unknown>;

      let columnMapping: ColumnMapping | undefined;
      if (body.columnMapping && typeof body.columnMapping === 'object') {
        const cm = body.columnMapping as Record<string, unknown>;
        const instCol = typeof cm.instructionCol === 'string' ? cm.instructionCol.trim() : '';
        const respCol = typeof cm.responseCol === 'string' ? cm.responseCol.trim() : '';
        if (instCol && respCol) {
          columnMapping = {
            instructionCol: instCol,
            inputCol:
              typeof cm.inputCol === 'string' && cm.inputCol.trim()
                ? cm.inputCol.trim()
                : undefined,
            responseCol: respCol,
            labelCol:
              typeof cm.labelCol === 'string' && cm.labelCol.trim()
                ? cm.labelCol.trim()
                : undefined,
          };
        }
      }

      const allowCyberAutoConvert =
        body.allowCyberAutoConvert !== undefined
          ? Boolean(body.allowCyberAutoConvert)
          : existingProject.domain === 'cybersecurity' || existingProject.domain === undefined;

      let filename: string;
      let parsed: Awaited<ReturnType<typeof parseDatasetFile>>;

      if (body.useSampleDataset === true) {
        filename = 'seed_tasks.jsonl';
        const samplePath = path.join(process.cwd(), 'data', 'raw', 'seed_tasks.jsonl');
        parsed = await parseDatasetFile(samplePath, filename, {
          columnMapping,
          allowCyberAutoConvert,
        });
      } else if (typeof body.uploadId === 'string' && body.uploadId.trim()) {
        const uploadId = body.uploadId.trim();
        const filePath = resolveStagedPath(uploadId);
        const meta = getStagedUploadMeta(uploadId);
        if (!filePath || !fs.existsSync(filePath) || !meta) {
          res.status(404).json({
            error: 'Staged upload session not found or expired. Please re-select the dataset file.',
          });
          return;
        }
        uploadIdToClean = uploadId;
        filename = meta.filename;
        parsed = await parseDatasetFile(filePath, filename, {
          columnMapping,
          allowCyberAutoConvert,
        });
      } else {
        filename = typeof body.filename === 'string' ? body.filename.trim() : 'dataset.jsonl';
        const content = typeof body.content === 'string' ? body.content : '';
        parsed = parseUploadedDataset(filename, content, {
          columnMapping,
          allowCyberAutoConvert,
        });
      }

      const rawSplit =
        body.splitRatios && typeof body.splitRatios === 'object'
          ? (body.splitRatios as Partial<DatasetSplitRatios>)
          : { trainPct: 70, valPct: 15, testPct: 15 };
      const split = splitTrainValTest(parsed.tasks, rawSplit, 42);

      const updated = studioStore.saveProjectDataset(
        projectId,
        {
          filename,
          format: parsed.format,
          recordCount: parsed.tasks.length,
          trainCount: split.train.length,
          valCount: split.val.length,
          testCount: split.test.length,
          filterReport: parsed.report,
          warnings: parsed.warnings,
          preview: parsed.preview,
          columns: parsed.columns,
          columnMapping: parsed.columnMapping,
          missingCounts: parsed.missingCounts,
          labelDistribution: parsed.labelDistribution,
          splitRatios: split.ratios,
          cyberMetadata: parsed.cyberMetadata,
        },
        {
          train: split.train,
          val: split.val,
          test: split.test,
        }
      );

      if (uploadIdToClean) {
        cleanupStagedUpload(uploadIdToClean);
      }

      res.json(sanitizeProjectForApi(updated));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      res.status(msg.startsWith('Project not found') ? 404 : 400).json({ error: msg });
    }
  });

  app.post('/api/studio/projects/:id/train', async (req: Request, res: Response) => {
    try {
      const job = await studioStore.startTrainingJob(String(req.params.id));
      res.status(201).json(job);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const status =
        err instanceof GpuWorkerRequestError
          ? err.statusCode
          : msg.startsWith('Project not found')
            ? 404
            : 400;
      res.status(status).json({ error: msg });
    }
  });

  app.get('/api/studio/jobs/:id', async (req: Request, res: Response) => {
    try {
      const job = await studioStore.refreshJob(String(req.params.id));
      res.json(job);
    } catch (err) {
      const status = err instanceof GpuWorkerRequestError ? err.statusCode : 404;
      res.status(status).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/api/studio/jobs/:id/logs', async (req: Request, res: Response) => {
    try {
      const offset = Number(req.query.offset ?? 0);
      const data = await studioStore.getJobLogs(
        String(req.params.id),
        Number.isFinite(offset) ? offset : 0
      );
      res.json(data);
    } catch (err) {
      const status = err instanceof GpuWorkerRequestError ? err.statusCode : 404;
      res.status(status).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/jobs/sync-remote', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const remoteJobId = typeof body.remoteJobId === 'string' ? body.remoteJobId.trim() : '';
      if (!remoteJobId) {
        res.status(400).json({ error: 'remoteJobId is required.' });
        return;
      }
      const job = await studioStore.syncRemoteJob({
        remoteJobId,
        modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
        projectName: typeof body.projectName === 'string' ? body.projectName : undefined,
        datasetName: typeof body.datasetName === 'string' ? body.datasetName : undefined,
        promptTemplate: body.promptTemplate === 'alpaca' ? 'alpaca' : 'chatml',
      });
      res.json(job);
    } catch (err) {
      const status = err instanceof GpuWorkerRequestError ? err.statusCode : 404;
      res.status(status).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/jobs/:id/cancel', async (req: Request, res: Response) => {
    try {
      const job = await studioStore.cancelJob(String(req.params.id));
      res.json(job);
    } catch (err) {
      const status = err instanceof GpuWorkerRequestError ? err.statusCode : 400;
      res.status(status).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.put('/api/studio/settings', (req: Request, res: Response) => {
    try {
      const cfg = (req.body ?? {}) as Record<string, unknown>;
      const saved = studioStore.updateAdvancedDefaults({
        mode: cfg.mode === 'advanced' ? 'advanced' : 'beginner',
        loraR: Number(cfg.loraR ?? DEFAULT_TRAINING_CONFIG.loraR),
        loraAlpha: Number(cfg.loraAlpha ?? DEFAULT_TRAINING_CONFIG.loraAlpha),
        loraDropout: Number(cfg.loraDropout ?? DEFAULT_TRAINING_CONFIG.loraDropout),
        lr: Number(cfg.lr ?? DEFAULT_TRAINING_CONFIG.lr),
        epochs: Number(cfg.epochs ?? DEFAULT_TRAINING_CONFIG.epochs),
        batchSize: Number(cfg.batchSize ?? DEFAULT_TRAINING_CONFIG.batchSize),
        maxSeqLength: Number(cfg.maxSeqLength ?? DEFAULT_TRAINING_CONFIG.maxSeqLength),
        gradAccum: Number(cfg.gradAccum ?? DEFAULT_TRAINING_CONFIG.gradAccum),
        precision:
          cfg.precision === 'fp16' || cfg.precision === 'fp32' ? cfg.precision : 'bf16',
        quantization:
          cfg.quantization === '8bit' || cfg.quantization === 'none'
            ? cfg.quantization
            : '4bit-nf4',
        promptTemplate: cfg.promptTemplate === 'alpaca' ? 'alpaca' : 'chatml',
      });
      res.json(saved);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/playground/generate', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const instruction = typeof body.instruction === 'string' ? body.instruction.trim() : '';
    if (!instruction) {
      res.status(400).json({ available: false, error: 'Please enter a prompt before sending.' });
      return;
    }

    const requestedJobId =
      typeof body.jobId === 'string' && body.jobId.trim() ? body.jobId.trim() : null;

    const liveCompletedJobs = studioStore.jobs.filter(
      (j) =>
        j.status === 'completed' &&
        j.backendMode === 'remote_gpu_worker' &&
        Boolean(j.adapterId)
    );
    const latestQwenJob = liveCompletedJobs.find(
      (j) => j.modelId === 'Qwen/Qwen2.5-1.5B-Instruct'
    );
    const job = requestedJobId
      ? studioStore.jobs.find((j) => j.id === requestedJobId)
      : latestQwenJob ?? liveCompletedJobs[0];

    if (requestedJobId && !job) {
      res.status(404).json({
        available: false,
        error: `Selected training job '${requestedJobId}' was not found.`,
      });
      return;
    }

    if (!job) {
      res.status(400).json({
        available: false,
        error:
          'No completed GPU fine-tuning job is available yet. Run and complete a Qwen/Qwen2.5-1.5B-Instruct training job first so its LoRA adapter can be loaded.',
      });
      return;
    }

    if (
      job.backendMode === 'historical_baseline' ||
      job.adapterId === 'outputs/smoke-test'
    ) {
      res.status(400).json({
        available: false,
        modelId: job.modelId,
        adapterId: job.adapterId,
        error:
          'Repository Smoke Baseline (gpt2 / outputs/smoke-test) is a historical evaluation snapshot from eval/results.md, not a live LoRA adapter on the GPU worker. Select a completed Qwen/Qwen2.5-1.5B-Instruct training job instead.',
      });
      return;
    }

    if (job.status !== 'completed' || !job.adapterId) {
      res.status(400).json({
        available: false,
        modelId: job.modelId,
        adapterId: job.adapterId,
        error: `Training job '${job.projectName}' has no completed LoRA adapter available yet (status: ${job.status}).`,
      });
      return;
    }

    const promptTemplate: PromptTemplateName =
      body.promptTemplate === 'alpaca'
        ? 'alpaca'
        : body.promptTemplate === 'chatml'
          ? 'chatml'
          : job.config.promptTemplate ?? 'chatml';

    const rawMaxTokens = Number(body.maxNewTokens ?? 256);
    const maxNewTokens = Number.isFinite(rawMaxTokens)
      ? Math.max(16, Math.min(2048, Math.round(rawMaxTokens)))
      : 256;
    const rawTemp = Number(body.temperature ?? 0.7);
    const temperature = Number.isFinite(rawTemp) ? Math.max(0, Math.min(2, rawTemp)) : 0.7;
    const rawTopP = Number(body.topP ?? 0.9);
    const topP = Number.isFinite(rawTopP) ? Math.max(0.05, Math.min(1, rawTopP)) : 0.9;
    const rawRepPen = Number(body.repetitionPenalty ?? 1.1);
    const repetitionPenalty = Number.isFinite(rawRepPen)
      ? Math.max(1.0, Math.min(2.0, rawRepPen))
      : 1.1;
    const compareBase = body.compareBase !== false;

    const result = await callInferenceBackend({
      instruction,
      modelId: job.modelId,
      adapterId: job.adapterId,
      promptTemplate,
      maxNewTokens,
      temperature,
      topP,
      repetitionPenalty,
      compareBase,
    });

    if (!result.available) {
      res.status(result.statusCode ?? 503).json({
        available: false,
        error: result.reason,
        modelId: job.modelId,
        adapterId: job.adapterId,
      });
      return;
    }

    res.json({
      available: true,
      response: result.response,
      baseResponse: result.baseResponse ?? null,
      modelId: job.modelId,
      adapterId: result.adapterDir ?? job.adapterId,
      promptTemplate: result.promptTemplate ?? promptTemplate,
      generationConfig: {
        maxNewTokens,
        temperature,
        topP,
        repetitionPenalty,
        compareBase,
      },
      source: result.source,
    });
  });

  app.post('/generate', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const instruction = typeof body.instruction === 'string' ? body.instruction.trim() : '';
    if (!instruction) {
      res.status(422).json({ detail: 'instruction must not be blank' });
      return;
    }
    const result = await callInferenceBackend({
      instruction,
      modelId: String(body.model_id ?? 'Qwen/Qwen2.5-1.5B-Instruct'),
      adapterId: body.adapter_dir ? String(body.adapter_dir) : null,
      promptTemplate: body.prompt_template === 'alpaca' ? 'alpaca' : 'chatml',
      maxNewTokens: Number(body.max_new_tokens ?? 256),
      temperature: Number(body.temperature ?? 0.7),
      topP: Number(body.top_p ?? 0.9),
      repetitionPenalty: Number(body.repetition_penalty ?? 1.1),
      compareBase: body.compare_base === true,
    });

    if (!result.available) {
      res.status(result.statusCode ?? 503).json({ detail: result.reason });
      return;
    }

    res.json({
      response: result.response,
      base_response: result.baseResponse ?? null,
      model: String(body.model_id ?? 'Qwen/Qwen2.5-1.5B-Instruct'),
      adapter: result.adapterDir ?? (body.adapter_dir ? String(body.adapter_dir) : null),
      prompt_template: result.promptTemplate ?? (body.prompt_template === 'alpaca' ? 'alpaca' : 'chatml'),
    });
  });

  app.post('/api/evaluate/rouge', (req: Request, res: Response) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    if (typeof body.candidate === 'string' && typeof body.reference === 'string') {
      res.json({
        mode: 'custom',
        scores: scoreRouge(body.candidate, body.reference),
      });
      return;
    }

    const summarySamples = summarizationSubset(studioStore.evalSnapshot.samples);
    const baseScores = summarySamples.map((s) => scoreRouge(s.base, s.reference));
    const tunedScores = summarySamples.map((s) => scoreRouge(s.tuned, s.reference));

    res.json({
      mode: 'heldout-subset',
      subsetSize: summarySamples.length,
      meanBase: meanRouge(baseScores),
      meanTuned: meanRouge(tunedScores),
    });
  });

  // --- Cybersecurity Incident Investigation & Evaluation Endpoints ---
  app.post('/api/studio/cyber/evaluate-detection', (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const content = typeof body.content === 'string' ? body.content : '';
      const filename =
        typeof body.filename === 'string' && body.filename.trim()
          ? body.filename.trim()
          : 'traffic_logs.csv';
      const records = parseSecurityInput(content, filename);
      if (records.length === 0) {
        res.status(400).json({ error: 'No valid log or network flow records found.' });
        return;
      }
      const facts = analyzeSecurityRecords(records);
      res.json({
        filename,
        recordCount: records.length,
        detectedFacts: facts,
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/api/studio/cyber/investigate', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const content = typeof body.content === 'string' ? body.content : '';
      const filename =
        typeof body.filename === 'string' && body.filename.trim()
          ? body.filename.trim()
          : 'incident_logs.csv';
      const title =
        typeof body.title === 'string' && body.title.trim()
          ? body.title.trim()
          : `Incident Analysis — ${filename}`;
      const compareBase = body.compareBase !== false;

      const records = parseSecurityInput(content, filename);
      if (records.length === 0) {
        res.status(400).json({ error: 'No valid security log or network flow records found.' });
        return;
      }

      const detectedFacts = analyzeSecurityRecords(records);

      const requestedJobId =
        typeof body.jobId === 'string' && body.jobId.trim() ? body.jobId.trim() : null;
      const liveJobs = studioStore.jobs.filter(
        (j) =>
          j.status === 'completed' &&
          j.backendMode === 'remote_gpu_worker' &&
          Boolean(j.adapterId) &&
          j.adapterId !== 'outputs/smoke-test'
      );
      const latestQwen = liveJobs.find((j) => j.modelId === 'Qwen/Qwen2.5-1.5B-Instruct');
      const selectedJob = requestedJobId
        ? studioStore.jobs.find((j) => j.id === requestedJobId)
        : latestQwen ?? liveJobs[0];

      let aiExplanation: CyberInvestigationRecord['aiExplanation'];

      if (
        selectedJob &&
        (selectedJob.backendMode === 'historical_baseline' ||
          selectedJob.adapterId === 'outputs/smoke-test')
      ) {
        aiExplanation = {
          available: false,
          error:
            'Selected job is the historical GPT-2 smoke baseline, not a live Qwen LoRA adapter.',
          tunedExplanation: null,
          baseComparison: null,
          source: null,
          promptTemplate: null,
        };
      } else if (!selectedJob || !selectedJob.adapterId || selectedJob.status !== 'completed') {
        aiExplanation = {
          available: false,
          error:
            'No completed Qwen LoRA adapter is available to explain findings. Detected facts above come strictly from the deterministic detection engine.',
          tunedExplanation: null,
          baseComparison: null,
          source: null,
          promptTemplate: null,
        };
      } else {
        const prompt = buildInvestigationPrompt(detectedFacts, filename);
        const inf = await callInferenceBackend({
          instruction: prompt,
          modelId: selectedJob.modelId,
          adapterId: selectedJob.adapterId,
          promptTemplate: selectedJob.config.promptTemplate,
          maxNewTokens: Number(body.maxNewTokens ?? 384),
          temperature: Number(body.temperature ?? 0.3),
          topP: 0.9,
          repetitionPenalty: 1.15,
          compareBase,
        });

        if (inf.available) {
          aiExplanation = {
            available: true,
            error: null,
            tunedExplanation: inf.response,
            baseComparison: inf.baseResponse ?? null,
            source: inf.source,
            promptTemplate: inf.promptTemplate ?? selectedJob.config.promptTemplate,
          };
        } else {
          aiExplanation = {
            available: false,
            error: inf.reason,
            tunedExplanation: null,
            baseComparison: null,
            source: null,
            promptTemplate: selectedJob.config.promptTemplate,
          };
        }
      }

      const id = `inv_${crypto.randomBytes(5).toString('hex')}`;
      const createdAt = new Date().toISOString();
      const reportMarkdown = buildInvestigationMarkdownReport({
        id,
        title,
        sourceFilename: filename,
        createdAt,
        modelId: selectedJob?.modelId ?? null,
        adapterId: selectedJob?.adapterId ?? null,
        facts: detectedFacts,
        ai: aiExplanation,
      });

      const saved = studioStore.saveInvestigation({
        id,
        title,
        sourceFilename: filename,
        createdAt,
        jobId: selectedJob?.id ?? null,
        modelId: selectedJob?.modelId ?? null,
        adapterId: selectedJob?.adapterId ?? null,
        detectedFacts,
        aiExplanation,
        reportMarkdown,
      });

      res.status(201).json(saved);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.delete('/api/studio/cyber/investigations/:id', (req: Request, res: Response) => {
    studioStore.deleteInvestigation(String(req.params.id));
    res.json({ ok: true });
  });

  app.post('/api/studio/cyber/benchmark', async (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const requestedJobId =
        typeof body.jobId === 'string' && body.jobId.trim() ? body.jobId.trim() : null;
      const liveJobs = studioStore.jobs.filter(
        (j) =>
          j.status === 'completed' &&
          j.backendMode === 'remote_gpu_worker' &&
          Boolean(j.adapterId) &&
          j.adapterId !== 'outputs/smoke-test'
      );
      const selectedJob = requestedJobId
        ? studioStore.jobs.find((j) => j.id === requestedJobId)
        : liveJobs.find((j) => j.modelId === 'Qwen/Qwen2.5-1.5B-Instruct') ?? liveJobs[0];

      if (
        !selectedJob ||
        selectedJob.backendMode !== 'remote_gpu_worker' ||
        !selectedJob.adapterId ||
        selectedJob.status !== 'completed'
      ) {
        res.status(400).json({
          error:
            'A completed GPU-trained Qwen LoRA job with an active adapter is required to run live base vs. fine-tuned benchmarking.',
        });
        return;
      }

      let testItems: SeedTask[] = [];
      if (Array.isArray(body.testItems)) {
        testItems = body.testItems
          .filter(
            (x): x is Record<string, unknown> =>
              Boolean(x && typeof x === 'object' && !Array.isArray(x))
          )
          .map((x) => ({
            instruction: String(x.instruction ?? '').trim(),
            input: String(x.input ?? '').trim(),
            response: String(x.response ?? '').trim(),
          }))
          .filter((x) => x.instruction.length > 0 && x.response.length > 0);
      } else {
        const storedTestTasks = studioStore.getProjectSplitTasks(selectedJob.projectId, 'test');
        if (storedTestTasks.length > 0) {
          testItems = storedTestTasks;
        }
      }

      if (testItems.length === 0) {
        res.status(400).json({
          error:
            'No held-out test questions with reference answers found for this job. Upload or paste held-out test JSONL/CSV questions (instruction + response) to benchmark.',
        });
        return;
      }

      const maxItems = Math.max(1, Math.min(10, Number(body.maxItems ?? 5) || 5));
      const slice = testItems.slice(0, maxItems);
      const maxNewTokens = Math.max(32, Math.min(512, Number(body.maxNewTokens ?? 192) || 192));
      const temperature = Number.isFinite(Number(body.temperature))
        ? Math.max(0, Math.min(1, Number(body.temperature)))
        : 0.0;
      const repetitionPenalty = Number.isFinite(Number(body.repetitionPenalty))
        ? Math.max(1.0, Math.min(2.0, Number(body.repetitionPenalty)))
        : 1.1;

      const items: CyberBenchmarkItemResult[] = [];
      for (const task of slice) {
        const fullPrompt = task.input
          ? `${task.instruction}\n\nTelemetry:\n${task.input}`
          : task.instruction;
        const started = Date.now();
        const inf = await callInferenceBackend({
          instruction: fullPrompt,
          modelId: selectedJob.modelId,
          adapterId: selectedJob.adapterId,
          promptTemplate: selectedJob.config.promptTemplate,
          maxNewTokens,
          temperature,
          topP: 0.9,
          repetitionPenalty,
          compareBase: true,
        });
        const latencyMs = Date.now() - started;

        if (!inf.available) {
          res.status(inf.statusCode ?? 503).json({ error: inf.reason });
          return;
        }

        const baseResp = inf.baseResponse ?? '';
        const tunedResp = inf.response;
        const baseR = scoreRouge(baseResp, task.response);
        const tunedR = scoreRouge(tunedResp, task.response);

        items.push({
          instruction: fullPrompt,
          reference: task.response,
          baseResponse: baseResp,
          tunedResponse: tunedResp,
          baseRouge1: baseR.rouge1.f1,
          baseRouge2: baseR.rouge2.f1,
          baseRougeL: baseR.rougeL.f1,
          tunedRouge1: tunedR.rouge1.f1,
          tunedRouge2: tunedR.rouge2.f1,
          tunedRougeL: tunedR.rougeL.f1,
          latencyMs,
        });
      }

      const avg = (vals: number[]) =>
        vals.length ? Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(4)) : 0;

      const evalSamples: EvalSample[] = items.map((it, idx) => ({
        id: idx + 1,
        instruction: it.instruction,
        base: it.baseResponse,
        tuned: it.tunedResponse,
        reference: it.reference,
        baseSummary: '',
        tunedSummary: '',
      }));
      const judgeResult = await runJudgeDoubleOrdered(evalSamples);

      res.json({
        jobId: selectedJob.id,
        modelId: selectedJob.modelId,
        adapterId: selectedJob.adapterId,
        promptTemplate: selectedJob.config.promptTemplate,
        evaluatedCount: items.length,
        baseMeanRouge1: avg(items.map((i) => i.baseRouge1)),
        baseMeanRouge2: avg(items.map((i) => i.baseRouge2)),
        baseMeanRougeL: avg(items.map((i) => i.baseRougeL)),
        tunedMeanRouge1: avg(items.map((i) => i.tunedRouge1)),
        tunedMeanRouge2: avg(items.map((i) => i.tunedRouge2)),
        tunedMeanRougeL: avg(items.map((i) => i.tunedRougeL)),
        judgeResult,
        items,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // --- Guaranteed JSON 404 & Error Handlers for /api/* routes ---
  app.use('/api', (req: Request, res: Response) => {
    res.status(404).json({
      error: `API endpoint not found: ${req.method} ${req.originalUrl}`,
    });
  });

  app.use((err: unknown, req: Request, res: Response, next: express.NextFunction) => {
    const bodyErr = formatBodyParserError(err);
    if (bodyErr && req.path.startsWith('/api/')) {
      res.status(bodyErr.status).json({ error: bodyErr.message });
      return;
    }
    if (req.path.startsWith('/api/')) {
      const e = err as { status?: number; statusCode?: number; message?: string };
      const status =
        typeof e?.status === 'number' && e.status >= 400 && e.status < 600
          ? e.status
          : typeof e?.statusCode === 'number' && e.statusCode >= 400 && e.statusCode < 600
            ? e.statusCode
            : 500;
      res.status(status).json({
        error: e?.message || 'Unexpected server error.',
      });
      return;
    }
    next(err);
  });

  // --- Vite middleware (dev) / Static serving (prod) ---
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(process.cwd(), 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.use((_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, HOST, () => {
    console.log(`AI Fine-Tuning Studio listening on http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
