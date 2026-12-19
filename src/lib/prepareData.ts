import crypto from 'node:crypto';
import fs from 'node:fs';
import { buildPrompt, createSeededRng, type PromptTemplateName } from './common.ts';

export interface SeedTask {
  instruction: string;
  input: string;
  response: string;
}

export interface FilterOptions {
  dedup?: boolean;
  minInstructionWords?: number;
  minResponseWords?: number;
  maxResponseWords?: number;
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

export interface DatasetSplitResult {
  report: FilterReport;
  train: SeedTask[];
  test: SeedTask[];
  manifest: {
    input: { path: string; sha256: string; rows: number };
    seed: number;
    test_size: number;
    splits: {
      train: { path: string; rows: number; sha256: string };
      test: { path: string; rows: number; sha256: string };
    };
    filters: FilterReport;
  };
  stats: {
    train_avg_words: number;
    test_avg_words: number;
  };
}

export interface PreferenceTriple {
  prompt: string;
  chosen: string;
  rejected: string;
}

export function loadSeedTasks(filePath: string): SeedTask[] {
  const raw = fs.readFileSync(filePath, 'utf-8');
  const tasks: SeedTask[] = [];
  const lines = raw.split(/\r?\n/);

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) return;
    let obj: unknown;
    try {
      obj = JSON.parse(line);
    } catch (err) {
      throw new Error(`${filePath}:${idx + 1}: invalid JSON: ${String(err)}`);
    }
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
      throw new Error(`${filePath}:${idx + 1}: expected a JSON object`);
    }
    const rec = obj as Record<string, unknown>;
    if (!rec.instruction || !rec.response) {
      throw new Error(`${filePath}:${idx + 1}: 'instruction' and 'response' are required`);
    }
    tasks.push({
      instruction: String(rec.instruction).trim(),
      input: rec.input ? String(rec.input).trim() : '',
      response: String(rec.response).trim(),
    });
  });

  if (tasks.length === 0) {
    throw new Error(`No tasks found in ${filePath}`);
  }
  return tasks;
}

function normalizeText(text: string): string {
  return text.trim().split(/\s+/).filter(Boolean).join(' ').toLowerCase();
}

function wordCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

export function filterTasks(
  tasks: SeedTask[],
  options: FilterOptions = {}
): { kept: SeedTask[]; report: FilterReport } {
  const dedup = options.dedup ?? true;
  const minInstructionWords = options.minInstructionWords ?? 3;
  const minResponseWords = options.minResponseWords ?? 3;
  const maxResponseWords = options.maxResponseWords ?? 1024;

  if (minInstructionWords < 0 || minResponseWords < 0 || maxResponseWords < 0) {
    throw new Error('filter word limits must be non-negative');
  }
  if (maxResponseWords < minResponseWords) {
    throw new Error('maxResponseWords must be >= minResponseWords');
  }

  const report: FilterReport = {
    input_rows: tasks.length,
    duplicate: 0,
    instruction_too_short: 0,
    response_too_short: 0,
    response_too_long: 0,
    response_echoes_instruction: 0,
    response_degenerate: 0,
    kept_rows: 0,
  };

  const seen = new Set<string>();
  const kept: SeedTask[] = [];

  for (const task of tasks) {
    const key = JSON.stringify([
      normalizeText(task.instruction),
      normalizeText(task.input),
      normalizeText(task.response),
    ]);
    if (dedup && seen.has(key)) {
      report.duplicate += 1;
      continue;
    }
    seen.add(key);

    if (wordCount(task.instruction) < minInstructionWords) {
      report.instruction_too_short += 1;
      continue;
    }

    const nResp = wordCount(task.response);
    if (nResp < minResponseWords) {
      report.response_too_short += 1;
      continue;
    }
    if (nResp > maxResponseWords) {
      report.response_too_long += 1;
      continue;
    }

    if (normalizeText(task.response) === normalizeText(task.instruction)) {
      report.response_echoes_instruction += 1;
      continue;
    }

    const respWords = task.response.trim().split(/\s+/);
    const uniqueWords = new Set(respWords.map((w) => w.toLowerCase()));
    if (respWords.length > 1 && uniqueWords.size === 1) {
      report.response_degenerate += 1;
      continue;
    }

    kept.push(task);
  }

  report.kept_rows = kept.length;
  return { kept, report };
}

function sha256String(content: string): string {
  return crypto.createHash('sha256').update(content, 'utf-8').digest('hex');
}

export function sha256File(filePath: string): string {
  const buf = fs.readFileSync(filePath);
  return crypto.createHash('sha256').update(buf).digest('hex');
}

export function prepareDataset(
  tasks: SeedTask[],
  inputPath: string,
  inputSha256: string,
  options: FilterOptions & { testSize?: number; seed?: number } = {}
): DatasetSplitResult {
  const seed = options.seed ?? 42;
  const { kept, report } = filterTasks(tasks, options);
  const testSize = Math.min(Math.max(1, options.testSize ?? 12), Math.max(1, kept.length - 1));

  const indices = kept.map((_, i) => i);
  const rng = createSeededRng(seed);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const testIndices = new Set(indices.slice(0, testSize));
  const test: SeedTask[] = [];
  const train: SeedTask[] = [];
  kept.forEach((task, idx) => {
    if (testIndices.has(idx)) {
      test.push(task);
    } else {
      train.push(task);
    }
  });

  const avgWords = (rows: SeedTask[]): number => {
    if (rows.length === 0) return 0;
    const sum = rows.reduce((acc, r) => acc + wordCount(r.response), 0);
    return Number((sum / rows.length).toFixed(1));
  };

  return {
    report,
    train,
    test,
    manifest: {
      input: {
        path: inputPath,
        sha256: inputSha256,
        rows: report.input_rows,
      },
      seed,
      test_size: testSize,
      splits: {
        train: {
          path: 'train',
          rows: train.length,
          sha256: sha256String(JSON.stringify(train)),
        },
        test: {
          path: 'test',
          rows: test.length,
          sha256: sha256String(JSON.stringify(test)),
        },
      },
      filters: report,
    },
    stats: {
      train_avg_words: avgWords(train),
      test_avg_words: avgWords(test),
    },
  };
}

export function buildPreferencesFromSft(
  trainTasks: SeedTask[],
  seed = 42,
  template: PromptTemplateName = 'alpaca'
): PreferenceTriple[] {
  const n = trainTasks.length;
  if (n < 2) {
    throw new Error('Need at least 2 SFT examples to build preference pairs');
  }
  const rng = createSeededRng(seed);
  const idx = Array.from({ length: n }, (_, i) => i);

  let foundDerangement = false;
  for (let attempt = 0; attempt < 100; attempt++) {
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    if (idx.every((val, i) => val !== i)) {
      foundDerangement = true;
      break;
    }
  }
  if (!foundDerangement) {
    for (let i = 0; i < n; i++) {
      idx[i] = (i + 1) % n;
    }
  }

  return trainTasks.map((ex, i) => ({
    prompt: buildPrompt(ex.instruction, ex.input, template),
    chosen: ex.response.trim(),
    rejected: trainTasks[idx[i]].response.trim(),
  }));
}
