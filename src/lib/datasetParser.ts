import fs from 'node:fs';
import readline from 'node:readline';
import type {
  ColumnMapping,
  DatasetConversionPreview,
  DatasetInspection,
  DatasetSplitRatios,
} from '../types/studio.ts';
import { createSeededRng } from './common.ts';
import {
  convertCicRowsToTasks,
  convertSecurityLogObjectToTask,
  convertSecurityLogObjectsToTasks,
  isCicIdsColumns,
  isSecurityLogObject,
  type CyberDatasetMetadata,
} from './cyberDataset.ts';
import { filterTasks, type FilterReport, type SeedTask } from './prepareData.ts';

export interface ParsedDatasetResult {
  format: 'csv' | 'json' | 'jsonl';
  tasks: SeedTask[];
  report: FilterReport;
  preview: SeedTask[];
  warnings: string[];
  columns: string[];
  columnMapping?: ColumnMapping;
  missingCounts: Record<string, number>;
  labelDistribution: Record<string, number>;
  cyberMetadata?: CyberDatasetMetadata;
}

export interface DatasetParseOptions {
  columnMapping?: ColumnMapping;
  allowCyberAutoConvert?: boolean;
}

export interface TrainValTestSplitResult {
  train: SeedTask[];
  val: SeedTask[];
  test: SeedTask[];
  ratios: DatasetSplitRatios;
}

function parseCsvRows(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = text[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r' && next === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
      i++;
    } else if (ch === '\n' || ch === '\r') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim().length > 0));
}

function detectFormat(filename: string, trimmed: string): 'csv' | 'json' | 'jsonl' {
  const ext = filename.toLowerCase().split('.').pop() || '';
  if (ext === 'csv') return 'csv';
  if (ext === 'json') return 'json';
  if (ext === 'jsonl') return 'jsonl';
  if (trimmed.startsWith('[')) return 'json';
  if (trimmed.startsWith('{')) return 'jsonl';
  return 'csv';
}

function cellToString(val: unknown): string {
  if (val === null || val === undefined) return '';
  if (typeof val === 'string') return val.trim();
  if (typeof val === 'object') return JSON.stringify(val);
  return String(val).trim();
}

function isMissingValue(val: string): boolean {
  const lower = val.trim().toLowerCase();
  return lower === '' || lower === 'null' || lower === 'none' || lower === 'nan' || lower === 'n/a';
}

function extractRawTable(
  filename: string,
  rawContent: string
): {
  format: 'csv' | 'json' | 'jsonl';
  columns: string[];
  rawCsvHeaders?: string[];
  rawCsvRows?: string[][];
  objects: Array<Record<string, string>>;
  parseErrors: string[];
} {
  const trimmed = rawContent.replace(/^\uFEFF/, '').trim();
  if (!trimmed) {
    throw new Error(
      'The uploaded file is empty. Please upload a CSV, JSON, or JSONL file with training examples.'
    );
  }

  const format = detectFormat(filename, trimmed);
  const parseErrors: string[] = [];

  if (format === 'csv') {
    const rows = parseCsvRows(trimmed);
    if (rows.length < 2) {
      throw new Error('CSV files must include a header row and at least one example row.');
    }
    const rawCsvHeaders = rows[0].map((h) => h.trim());
    const columns = rawCsvHeaders.filter((h) => h.length > 0);
    const dataRows = rows.slice(1);
    const objects = dataRows.map((cells) => {
      const obj: Record<string, string> = {};
      rawCsvHeaders.forEach((h, idx) => {
        if (!h) return;
        obj[h] = cellToString(cells[idx] ?? '');
      });
      return obj;
    });
    return { format, columns, rawCsvHeaders, rawCsvRows: dataRows, objects, parseErrors };
  }

  if (format === 'json') {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`Invalid JSON syntax: ${err instanceof Error ? err.message : String(err)}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : parsed &&
          typeof parsed === 'object' &&
          Array.isArray((parsed as Record<string, unknown>).data)
        ? ((parsed as Record<string, unknown>).data as unknown[])
        : null;
    if (!arr) {
      throw new Error('JSON file must contain an array of objects (or { "data": [...] }).');
    }

    const colSet = new Set<string>();
    const objects: Array<Record<string, string>> = [];
    arr.forEach((item, idx) => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        parseErrors.push(`Item ${idx + 1}: Expected an object.`);
        return;
      }
      const obj: Record<string, string> = {};
      for (const [k, v] of Object.entries(item as Record<string, unknown>)) {
        const cleanK = k.trim();
        if (!cleanK) continue;
        colSet.add(cleanK);
        obj[cleanK] = cellToString(v);
      }
      objects.push(obj);
    });
    return { format, columns: Array.from(colSet), objects, parseErrors };
  }

  // JSONL
  const lines = trimmed.split(/\r?\n/);
  const colSet = new Set<string>();
  const objects: Array<Record<string, string>> = [];
  lines.forEach((line, idx) => {
    const clean = line.trim();
    if (!clean) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      parseErrors.push(
        `Line ${idx + 1}: Invalid JSON (${err instanceof Error ? err.message : String(err)})`
      );
      return;
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      parseErrors.push(`Line ${idx + 1}: Expected a JSON object.`);
      return;
    }
    const obj: Record<string, string> = {};
    for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
      const cleanK = k.trim();
      if (!cleanK) continue;
      colSet.add(cleanK);
      obj[cleanK] = cellToString(v);
    }
    objects.push(obj);
  });

  if (objects.length === 0 && parseErrors.length > 0) {
    throw new Error(parseErrors.slice(0, 3).join(' '));
  }
  return { format, columns: Array.from(colSet), objects, parseErrors };
}

function findMatchingColumn(columns: string[], candidates: string[]): string {
  for (const cand of candidates) {
    const match = columns.find((c) => c.trim().toLowerCase() === cand);
    if (match) return match;
  }
  return '';
}

function computeMissingCounts(
  columns: string[],
  objects: Array<Record<string, string>>
): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const col of columns) {
    counts[col] = 0;
  }
  for (const obj of objects) {
    for (const col of columns) {
      const val = obj[col] ?? '';
      if (isMissingValue(val)) counts[col] += 1;
    }
  }
  return counts;
}

function computeLabelDistribution(
  objects: Array<Record<string, string>>,
  labelCol?: string
): Record<string, number> {
  if (!labelCol) return {};
  const dist: Record<string, number> = {};
  for (const obj of objects) {
    const raw = (obj[labelCol] ?? '').trim();
    if (!raw || isMissingValue(raw)) continue;
    dist[raw] = (dist[raw] ?? 0) + 1;
  }
  return dist;
}

export function inspectUploadedDataset(filename: string, rawContent: string): DatasetInspection {
  const table = extractRawTable(filename, rawContent);
  const lowerHeaders = table.columns.map((c) => c.toLowerCase());
  const cic = table.format === 'csv' && isCicIdsColumns(lowerHeaders);
  const secLog =
    !cic && table.objects.length > 0 && isSecurityLogObject(table.objects[0] as Record<string, unknown>);

  const missingCounts = computeMissingCounts(table.columns, table.objects);
  const instructionCol = findMatchingColumn(table.columns, [
    'instruction',
    'prompt',
    'question',
    'user',
    'query',
    'task',
    'input_text',
  ]);
  const inputCol = findMatchingColumn(table.columns, [
    'input',
    'context',
    'telemetry',
    'details',
    'passage',
    'document',
  ]);
  const responseCol = findMatchingColumn(table.columns, [
    'response',
    'output',
    'completion',
    'answer',
    'assistant',
    'target',
    'reply',
  ]);
  const labelCol = findMatchingColumn(table.columns, [
    'label',
    'category',
    'class',
    'attack_category',
    'attack_type',
    'attack_cat',
    'domain',
    'topic',
    'tag',
  ]);

  return {
    filename,
    format: table.format,
    rowCount: table.objects.length,
    columns: table.columns,
    sampleRows: table.objects.slice(0, 5),
    missingCounts,
    suggestedMapping: {
      instructionCol,
      inputCol,
      responseCol,
      labelCol,
    },
    detectedCyberSchema: cic || secLog,
    detectedCyberKind: cic ? 'cic_ids2017' : secLog ? 'security_logs' : null,
  };
}

function normalizeRecord(
  obj: unknown,
  rowLabel: string
): { task?: SeedTask; error?: string } {
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    return { error: `${rowLabel}: Expected an object with instruction and response fields.` };
  }
  const rec = obj as Record<string, unknown>;

  const instructionRaw = rec.instruction ?? rec.prompt ?? rec.question ?? rec.user ?? rec.query;
  const inputRaw = rec.input ?? rec.context ?? '';
  const responseRaw = rec.response ?? rec.output ?? rec.completion ?? rec.answer ?? rec.assistant;

  const instruction = cellToString(instructionRaw);
  const input = cellToString(inputRaw);
  const response = cellToString(responseRaw);

  if (!instruction) {
    return {
      error: `${rowLabel}: Missing required 'instruction' (or 'prompt'/'question') text.`,
    };
  }
  if (!response) {
    return {
      error: `${rowLabel}: Missing required 'response' (or 'output'/'answer') text.`,
    };
  }

  return { task: { instruction, input, response } };
}

export function parseUploadedDataset(
  filename: string,
  rawContent: string,
  options: DatasetParseOptions = {}
): ParsedDatasetResult {
  const table = extractRawTable(filename, rawContent);
  const { format, columns, objects, parseErrors } = table;
  const missingCounts = computeMissingCounts(columns, objects);
  const warnings: string[] = [];
  const errors: string[] = [...parseErrors];
  let rawTasks: SeedTask[] = [];
  let cyberMetadata: CyberDatasetMetadata | undefined;
  let appliedMapping: ColumnMapping | undefined;
  let labelDistribution: Record<string, number> = {};

  const mapping = options.columnMapping;
  const hasExplicitMapping = Boolean(
    mapping && mapping.instructionCol?.trim() && mapping.responseCol?.trim()
  );

  if (hasExplicitMapping && mapping) {
    const instCol = mapping.instructionCol.trim();
    const respCol = mapping.responseCol.trim();
    const inCol = mapping.inputCol?.trim() || undefined;
    const lblCol = mapping.labelCol?.trim() || undefined;

    if (!columns.includes(instCol)) {
      throw new Error(`Mapped instruction column "${instCol}" was not found in the dataset.`);
    }
    if (!columns.includes(respCol)) {
      throw new Error(`Mapped response column "${respCol}" was not found in the dataset.`);
    }
    if (inCol && !columns.includes(inCol)) {
      throw new Error(`Mapped input/context column "${inCol}" was not found in the dataset.`);
    }
    if (lblCol && !columns.includes(lblCol)) {
      throw new Error(`Mapped label column "${lblCol}" was not found in the dataset.`);
    }

    appliedMapping = {
      instructionCol: instCol,
      inputCol: inCol,
      responseCol: respCol,
      labelCol: lblCol,
    };

    objects.forEach((obj, idx) => {
      const instruction = (obj[instCol] ?? '').trim();
      const input = inCol ? (obj[inCol] ?? '').trim() : '';
      const response = (obj[respCol] ?? '').trim();
      if (!instruction || !response) {
        errors.push(`Row ${idx + 1}: Missing mapped instruction or response value.`);
        return;
      }
      rawTasks.push({ instruction, input, response });
    });

    labelDistribution = computeLabelDistribution(objects, lblCol);
  } else {
    const lowerHeaders = columns.map((h) => h.trim().toLowerCase());
    const hasInst = lowerHeaders.some((h) =>
      ['instruction', 'prompt', 'question', 'user', 'query'].includes(h)
    );
    const hasResp = lowerHeaders.some((h) =>
      ['response', 'output', 'completion', 'answer', 'assistant'].includes(h)
    );
    const allowCyber = options.allowCyberAutoConvert !== false;

    if (hasInst && hasResp) {
      const autoLabelCol = findMatchingColumn(columns, [
        'label',
        'category',
        'class',
        'attack_category',
        'attack_type',
        'domain',
        'topic',
      ]);
      appliedMapping = {
        instructionCol:
          findMatchingColumn(columns, ['instruction', 'prompt', 'question', 'user', 'query']) ||
          'instruction',
        inputCol: findMatchingColumn(columns, ['input', 'context']) || undefined,
        responseCol:
          findMatchingColumn(columns, ['response', 'output', 'completion', 'answer', 'assistant']) ||
          'response',
        labelCol: autoLabelCol || undefined,
      };
      objects.forEach((obj, idx) => {
        const lowerObj: Record<string, string> = {};
        for (const [k, v] of Object.entries(obj)) {
          lowerObj[k.toLowerCase()] = v;
        }
        const norm = normalizeRecord(lowerObj, `Row ${idx + 1}`);
        if (norm.error) errors.push(norm.error);
        else if (norm.task) rawTasks.push(norm.task);
      });
      labelDistribution = computeLabelDistribution(objects, autoLabelCol || undefined);
      cyberMetadata = {
        datasetKind: 'instruction_response',
        columns,
        cleanedNumericAnomalies: 0,
        droppedMalformedRows: errors.length,
        labelDistribution,
      };
    } else if (allowCyber && format === 'csv' && table.rawCsvHeaders && table.rawCsvRows && isCicIdsColumns(lowerHeaders)) {
      const converted = convertCicRowsToTasks(table.rawCsvHeaders, table.rawCsvRows);
      rawTasks = converted.tasks;
      cyberMetadata = converted.metadata;
      labelDistribution = converted.metadata.labelDistribution;
      if (cyberMetadata.cleanedNumericAnomalies > 0) {
        warnings.push(
          `Cleaned ${cyberMetadata.cleanedNumericAnomalies} NaN/Infinity numeric value(s) from CIC-IDS2017 telemetry.`
        );
      }
      if (cyberMetadata.droppedMalformedRows > 0) {
        warnings.push(
          `Skipped ${cyberMetadata.droppedMalformedRows} malformed or unlabeled row(s).`
        );
      }
    } else if (allowCyber && objects.length > 0 && isSecurityLogObject(objects[0] as Record<string, unknown>)) {
      const converted = convertSecurityLogObjectsToTasks(objects);
      rawTasks = converted.tasks;
      cyberMetadata = converted.metadata;
      labelDistribution = converted.metadata.labelDistribution;
    } else {
      throw new Error(
        `Could not auto-detect instruction/response fields. Map your dataset columns manually (Instruction and Response required). Found columns: ${columns.join(', ')}`
      );
    }
  }

  if (errors.length > 0 && rawTasks.length === 0) {
    throw new Error(errors.slice(0, 3).join(' '));
  }
  if (errors.length > 0) {
    warnings.push(`${errors.length} row(s) skipped due to validation issues (e.g., ${errors[0]})`);
  }

  const { kept, report } = filterTasks(rawTasks, {
    dedup: true,
    minInstructionWords: 3,
    minResponseWords: 3,
    maxResponseWords: 1024,
  });

  if (kept.length < 4) {
    throw new Error(
      `Only ${kept.length} valid example(s) remained after quality filtering (minimum 4 required to create train/validation/test splits).`
    );
  }

  if (report.duplicate > 0) {
    warnings.push(`Removed ${report.duplicate} duplicate example(s).`);
  }
  const shortRemoved = report.instruction_too_short + report.response_too_short;
  if (shortRemoved > 0) {
    warnings.push(`Filtered ${shortRemoved} example(s) shorter than 3 words.`);
  }

  return {
    format,
    tasks: kept,
    report,
    preview: kept.slice(0, 8),
    warnings,
    columns,
    columnMapping: appliedMapping,
    missingCounts,
    labelDistribution,
    cyberMetadata,
  };
}

export function splitTrainValTest(
  tasks: SeedTask[],
  rawRatios: Partial<DatasetSplitRatios> = {},
  seed = 42
): TrainValTestSplitResult {
  const trainPct = Number.isFinite(Number(rawRatios.trainPct)) ? Math.round(Number(rawRatios.trainPct)) : 70;
  const valPct = Number.isFinite(Number(rawRatios.valPct)) ? Math.round(Number(rawRatios.valPct)) : 15;
  const testPct = Number.isFinite(Number(rawRatios.testPct)) ? Math.round(Number(rawRatios.testPct)) : 15;

  if (trainPct < 10 || valPct < 0 || testPct < 1 || trainPct + valPct + testPct !== 100) {
    throw new Error('Split percentages must sum to 100% (Train >= 10%, Validation >= 0%, Test >= 1%).');
  }

  const n = tasks.length;
  const indices = tasks.map((_, i) => i);
  const rng = createSeededRng(seed);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  let testCount = Math.max(1, Math.round((n * testPct) / 100));
  let valCount = valPct > 0 ? Math.max(1, Math.round((n * valPct) / 100)) : 0;

  // Ensure train always has at least 1 row (prefer >= 2 for larger datasets)
  while (testCount + valCount >= n && valCount > 0) {
    valCount -= 1;
  }
  while (testCount + valCount >= n && testCount > 1) {
    testCount -= 1;
  }

  const testSet = new Set(indices.slice(0, testCount));
  const valSet = new Set(indices.slice(testCount, testCount + valCount));

  const train: SeedTask[] = [];
  const val: SeedTask[] = [];
  const test: SeedTask[] = [];
  tasks.forEach((task, idx) => {
    if (testSet.has(idx)) test.push(task);
    else if (valSet.has(idx)) val.push(task);
    else train.push(task);
  });

  return {
    train,
    val,
    test,
    ratios: { trainPct, valPct, testPct },
  };
}

function buildSuggestedMapping(columns: string[]) {
  return {
    instructionCol: findMatchingColumn(columns, [
      'instruction',
      'prompt',
      'question',
      'user',
      'query',
      'task',
      'input_text',
    ]),
    inputCol: findMatchingColumn(columns, [
      'input',
      'context',
      'telemetry',
      'details',
      'passage',
      'document',
    ]),
    responseCol: findMatchingColumn(columns, [
      'response',
      'output',
      'completion',
      'answer',
      'assistant',
      'target',
      'reply',
    ]),
    labelCol: findMatchingColumn(columns, [
      'label',
      'category',
      'class',
      'attack_category',
      'attack_type',
      'attack_cat',
      'domain',
      'topic',
      'tag',
    ]),
  };
}

function detectFormatFromFile(filePath: string, filename: string): 'csv' | 'json' | 'jsonl' {
  const ext = filename.toLowerCase().split('.').pop() || '';
  if (ext === 'csv') return 'csv';
  if (ext === 'json') return 'json';
  if (ext === 'jsonl') return 'jsonl';

  const fd = fs.openSync(filePath, 'r');
  try {
    const buf = Buffer.alloc(512);
    const bytesRead = fs.readSync(fd, buf, 0, buf.length, 0);
    const prefix = buf.subarray(0, bytesRead).toString('utf-8').replace(/^\uFEFF/, '').trimStart();
    if (prefix.startsWith('[')) return 'json';
    if (prefix.startsWith('{')) return 'jsonl';
    return 'csv';
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * Streams RFC-4180 CSV rows from disk with O(1) memory per row.
 * Handles UTF-8 BOM, quoted fields, escaped quotes (""), embedded newlines,
 * and CRLF/CR/LF endings split across chunk boundaries.
 */
async function streamCsvFile(
  filePath: string,
  onRow: (cells: string[], rowIndex: number) => void,
  maxDataRows?: number
): Promise<void> {
  let row: string[] = [];
  let field = '';
  let inQuotes = false;
  let pendingCR = false;
  let pendingQuote = false;
  let isFirstChunk = true;
  let rowIndex = 0;
  let stopped = false;

  const emitRow = () => {
    row.push(field);
    field = '';
    if (row.some((c) => c.trim().length > 0)) {
      onRow(row, rowIndex);
      rowIndex += 1;
      if (maxDataRows !== undefined && rowIndex > maxDataRows) {
        stopped = true;
      }
    }
    row = [];
  };

  const stream = fs.createReadStream(filePath, { encoding: 'utf-8', highWaterMark: 256 * 1024 });

  try {
    for await (const rawChunk of stream) {
      if (stopped) break;
      let chunk = String(rawChunk);
      if (isFirstChunk) {
        isFirstChunk = false;
        if (chunk.charCodeAt(0) === 0xfeff) {
          chunk = chunk.slice(1);
        }
      }

      for (let i = 0; i < chunk.length; i++) {
        if (stopped) break;
        const ch = chunk[i];

        if (pendingQuote) {
          pendingQuote = false;
          if (ch === '"') {
            field += '"';
            continue;
          }
          inQuotes = false;
        }

        if (pendingCR) {
          pendingCR = false;
          if (ch === '\n') {
            continue;
          }
        }

        if (inQuotes) {
          if (ch === '"') {
            if (i + 1 < chunk.length) {
              if (chunk[i + 1] === '"') {
                field += '"';
                i += 1;
              } else {
                inQuotes = false;
              }
            } else {
              pendingQuote = true;
            }
          } else {
            field += ch;
          }
          continue;
        }

        if (ch === '"') {
          inQuotes = true;
        } else if (ch === ',') {
          row.push(field);
          field = '';
        } else if (ch === '\r') {
          emitRow();
          pendingCR = true;
        } else if (ch === '\n') {
          emitRow();
        } else {
          field += ch;
        }
      }
    }
  } finally {
    stream.destroy();
  }

  if (!stopped) {
    if (pendingQuote) {
      inQuotes = false;
    }
    if (field.length > 0 || row.length > 0) {
      emitRow();
    }
  }
}

function finalizeTasksResult(
  format: 'csv' | 'json' | 'jsonl',
  columns: string[],
  rawTasks: SeedTask[],
  errors: string[],
  warnings: string[],
  missingCounts: Record<string, number>,
  labelDistribution: Record<string, number>,
  appliedMapping?: ColumnMapping,
  cyberMetadata?: CyberDatasetMetadata
): ParsedDatasetResult {
  if (errors.length > 0 && rawTasks.length === 0) {
    throw new Error(errors.slice(0, 3).join(' '));
  }
  if (errors.length > 0) {
    warnings.push(`${errors.length} row(s) skipped due to validation issues (e.g., ${errors[0]})`);
  }

  const { kept, report } = filterTasks(rawTasks, {
    dedup: true,
    minInstructionWords: 3,
    minResponseWords: 3,
    maxResponseWords: 1024,
  });

  if (kept.length < 4) {
    throw new Error(
      `Only ${kept.length} valid example(s) remained after quality filtering (minimum 4 required to create train/validation/test splits).`
    );
  }

  if (report.duplicate > 0) {
    warnings.push(`Removed ${report.duplicate} duplicate example(s).`);
  }
  const shortRemoved = report.instruction_too_short + report.response_too_short;
  if (shortRemoved > 0) {
    warnings.push(`Filtered ${shortRemoved} example(s) shorter than 3 words.`);
  }

  return {
    format,
    tasks: kept,
    report,
    preview: kept.slice(0, 8),
    warnings,
    columns,
    columnMapping: appliedMapping,
    missingCounts,
    labelDistribution,
    cyberMetadata,
  };
}

/**
 * Inspects a staged dataset file directly from disk using streaming parsing for
 * CSV and JSONL so 100,000+ row files inspect quickly with bounded memory.
 */
export async function inspectDatasetFile(
  filePath: string,
  filename: string
): Promise<DatasetInspection> {
  const stat = fs.statSync(filePath);
  if (stat.size === 0) {
    throw new Error(
      'The uploaded file is empty. Please upload a CSV, JSON, or JSONL file with training examples.'
    );
  }

  const format = detectFormatFromFile(filePath, filename);

  if (format === 'csv') {
    let rawHeaders: string[] = [];
    let columns: string[] = [];
    let validIndices: Array<{ col: string; idx: number }> = [];
    const missingCounts: Record<string, number> = {};
    const sampleRows: Array<Record<string, string>> = [];
    let rowCount = 0;

    await streamCsvFile(filePath, (cells, rowIndex) => {
      if (rowIndex === 0) {
        rawHeaders = cells.map((h) => h.trim());
        columns = rawHeaders.filter((h) => h.length > 0);
        validIndices = rawHeaders
          .map((col, idx) => ({ col, idx }))
          .filter((entry) => entry.col.length > 0);
        for (const col of columns) {
          missingCounts[col] = 0;
        }
        return;
      }

      rowCount += 1;
      const shouldSample = sampleRows.length < 5;
      const sampleObj: Record<string, string> | null = shouldSample ? {} : null;

      for (let i = 0; i < validIndices.length; i++) {
        const { col, idx } = validIndices[i];
        const val = cellToString(cells[idx] ?? '');
        if (isMissingValue(val)) {
          missingCounts[col] += 1;
        }
        if (sampleObj) {
          sampleObj[col] = val;
        }
      }
      if (sampleObj) {
        sampleRows.push(sampleObj);
      }
    });

    if (columns.length === 0 || rowCount === 0) {
      throw new Error('CSV files must include a header row and at least one example row.');
    }

    const lowerHeaders = columns.map((c) => c.toLowerCase());
    const cic = isCicIdsColumns(lowerHeaders);
    const secLog =
      !cic &&
      sampleRows.length > 0 &&
      isSecurityLogObject(sampleRows[0] as Record<string, unknown>);

    return {
      filename,
      format,
      rowCount,
      columns,
      sampleRows,
      missingCounts,
      suggestedMapping: buildSuggestedMapping(columns),
      detectedCyberSchema: cic || secLog,
      detectedCyberKind: cic ? 'cic_ids2017' : secLog ? 'security_logs' : null,
      fileSizeBytes: stat.size,
    };
  }

  if (format === 'jsonl') {
    const colSet = new Set<string>();
    const missingCounts: Record<string, number> = {};
    const sampleRows: Array<Record<string, string>> = [];
    const seenColsPerRow = new Set<string>();
    let rowCount = 0;
    let firstParseError: string | null = null;
    let lineNo = 0;

    const rl = readline.createInterface({
      input: fs.createReadStream(filePath, { encoding: 'utf-8' }),
      crlfDelay: Infinity,
    });

    for await (const rawLine of rl) {
      lineNo += 1;
      const clean = (lineNo === 1 ? rawLine.replace(/^\uFEFF/, '') : rawLine).trim();
      if (!clean) continue;
      let parsed: unknown;
      try {
        parsed = JSON.parse(clean);
      } catch (err) {
        if (!firstParseError) {
          firstParseError = `Line ${lineNo}: Invalid JSON (${err instanceof Error ? err.message : String(err)})`;
        }
        continue;
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        if (!firstParseError) {
          firstParseError = `Line ${lineNo}: Expected a JSON object.`;
        }
        continue;
      }

      const rec = parsed as Record<string, unknown>;
      const prevRowCount = rowCount;
      rowCount += 1;
      seenColsPerRow.clear();

      const sampleObj: Record<string, string> | null = sampleRows.length < 5 ? {} : null;

      for (const [k, v] of Object.entries(rec)) {
        const cleanK = k.trim();
        if (!cleanK) continue;
        if (!colSet.has(cleanK)) {
          colSet.add(cleanK);
          // All prior rows lacked this newly discovered column
          missingCounts[cleanK] = prevRowCount;
        }
        seenColsPerRow.add(cleanK);
        const val = cellToString(v);
        if (isMissingValue(val)) {
          missingCounts[cleanK] = (missingCounts[cleanK] ?? 0) + 1;
        }
        if (sampleObj) sampleObj[cleanK] = val;
      }

      for (const existingCol of colSet) {
        if (!seenColsPerRow.has(existingCol)) {
          missingCounts[existingCol] = (missingCounts[existingCol] ?? 0) + 1;
        }
      }

      if (sampleObj) sampleRows.push(sampleObj);
    }

    if (rowCount === 0) {
      throw new Error(firstParseError || 'No valid JSON objects found in the JSONL file.');
    }

    const columns = Array.from(colSet);
    const secLog =
      sampleRows.length > 0 && isSecurityLogObject(sampleRows[0] as Record<string, unknown>);

    return {
      filename,
      format,
      rowCount,
      columns,
      sampleRows,
      missingCounts,
      suggestedMapping: buildSuggestedMapping(columns),
      detectedCyberSchema: secLog,
      detectedCyberKind: secLog ? 'security_logs' : null,
      fileSizeBytes: stat.size,
    };
  }

  // JSON array fallback
  const content = await fs.promises.readFile(filePath, 'utf-8');
  const inspection = inspectUploadedDataset(filename, content);
  return { ...inspection, fileSizeBytes: stat.size };
}

/**
 * Parses and validates a staged dataset file from disk.
 * Streams CSV and JSONL files to avoid holding duplicate full-table object arrays in memory.
 */
export async function parseDatasetFile(
  filePath: string,
  filename: string,
  options: DatasetParseOptions = {}
): Promise<ParsedDatasetResult> {
  const format = detectFormatFromFile(filePath, filename);

  if (format === 'json') {
    const content = await fs.promises.readFile(filePath, 'utf-8');
    return parseUploadedDataset(filename, content, options);
  }

  if (format === 'csv') {
    const mapping = options.columnMapping;
    const hasExplicitMapping = Boolean(
      mapping && mapping.instructionCol?.trim() && mapping.responseCol?.trim()
    );

    let rawHeaders: string[] = [];
    let columns: string[] = [];
    let validIndices: Array<{ col: string; idx: number }> = [];
    let missingCounts: Record<string, number> = {};
    const warnings: string[] = [];
    const errors: string[] = [];
    const rawTasks: SeedTask[] = [];
    const labelDistribution: Record<string, number> = {};
    let appliedMapping: ColumnMapping | undefined;
    let cyberMetadata: CyberDatasetMetadata | undefined;

    // Auto-detection modes resolved on header row (object avoids TS narrowing inside callback)
    const parserState: { mode: 'explicit' | 'auto_instruction' | 'cic_auto' | 'sec_log_auto' } = {
      mode: 'explicit',
    };
    let instIdx = -1;
    let inIdx = -1;
    let respIdx = -1;
    let lblIdx = -1;
    const cicRowsBuffer: string[][] = [];
    const secLogStats = {
      cleanedNumericAnomalies: 0,
      droppedMalformedRows: 0,
      labelDistribution: {} as Record<string, number>,
    };

    const allowCyber = options.allowCyberAutoConvert !== false;

    await streamCsvFile(filePath, (cells, rowIndex) => {
      if (rowIndex === 0) {
        rawHeaders = cells.map((h) => h.trim());
        columns = rawHeaders.filter((h) => h.length > 0);
        validIndices = rawHeaders
          .map((col, idx) => ({ col, idx }))
          .filter((entry) => entry.col.length > 0);
        for (const col of columns) {
          missingCounts[col] = 0;
        }

        const lowerHeaders = rawHeaders.map((h) => h.trim().toLowerCase());

        if (hasExplicitMapping && mapping) {
          const instCol = mapping.instructionCol.trim();
          const respCol = mapping.responseCol.trim();
          const inCol = mapping.inputCol?.trim() || undefined;
          const lblCol = mapping.labelCol?.trim() || undefined;

          if (!columns.includes(instCol)) {
            throw new Error(`Mapped instruction column "${instCol}" was not found in the dataset.`);
          }
          if (!columns.includes(respCol)) {
            throw new Error(`Mapped response column "${respCol}" was not found in the dataset.`);
          }
          if (inCol && !columns.includes(inCol)) {
            throw new Error(`Mapped input/context column "${inCol}" was not found in the dataset.`);
          }
          if (lblCol && !columns.includes(lblCol)) {
            throw new Error(`Mapped label column "${lblCol}" was not found in the dataset.`);
          }

          appliedMapping = {
            instructionCol: instCol,
            inputCol: inCol,
            responseCol: respCol,
            labelCol: lblCol,
          };
          instIdx = rawHeaders.indexOf(instCol);
          inIdx = inCol ? rawHeaders.indexOf(inCol) : -1;
          respIdx = rawHeaders.indexOf(respCol);
          lblIdx = lblCol ? rawHeaders.indexOf(lblCol) : -1;
          parserState.mode = 'explicit';
        } else {
          const lowerCols = columns.map((h) => h.toLowerCase());
          const hasInst = lowerCols.some((h) =>
            ['instruction', 'prompt', 'question', 'user', 'query'].includes(h)
          );
          const hasResp = lowerCols.some((h) =>
            ['response', 'output', 'completion', 'answer', 'assistant'].includes(h)
          );

          if (hasInst && hasResp) {
            const instCol =
              findMatchingColumn(columns, ['instruction', 'prompt', 'question', 'user', 'query']) ||
              'instruction';
            const inCol = findMatchingColumn(columns, ['input', 'context']) || undefined;
            const respCol =
              findMatchingColumn(columns, ['response', 'output', 'completion', 'answer', 'assistant']) ||
              'response';
            const lblCol =
              findMatchingColumn(columns, [
                'label',
                'category',
                'class',
                'attack_category',
                'attack_type',
                'domain',
                'topic',
              ]) || undefined;

            appliedMapping = {
              instructionCol: instCol,
              inputCol: inCol,
              responseCol: respCol,
              labelCol: lblCol,
            };
            instIdx = rawHeaders.indexOf(instCol);
            inIdx = inCol ? rawHeaders.indexOf(inCol) : -1;
            respIdx = rawHeaders.indexOf(respCol);
            lblIdx = lblCol ? rawHeaders.indexOf(lblCol) : -1;
            parserState.mode = 'auto_instruction';
          } else if (allowCyber && isCicIdsColumns(lowerHeaders)) {
            parserState.mode = 'cic_auto';
          } else if (allowCyber && isSecurityLogObject(Object.fromEntries(columns.map((c) => [c, ''])))) {
            parserState.mode = 'sec_log_auto';
          } else {
            throw new Error(
              `Could not auto-detect instruction/response fields. Map your dataset columns manually (Instruction and Response required). Found columns: ${columns.join(', ')}`
            );
          }
        }
        return;
      }

      for (let i = 0; i < validIndices.length; i++) {
        const { col, idx } = validIndices[i];
        const val = cellToString(cells[idx] ?? '');
        if (isMissingValue(val)) {
          missingCounts[col] += 1;
        }
      }

      if (parserState.mode === 'explicit' || parserState.mode === 'auto_instruction') {
        const instruction = cellToString(cells[instIdx] ?? '');
        const input = inIdx >= 0 ? cellToString(cells[inIdx] ?? '') : '';
        const response = cellToString(cells[respIdx] ?? '');
        if (lblIdx >= 0) {
          const lbl = cellToString(cells[lblIdx] ?? '');
          if (lbl && !isMissingValue(lbl)) {
            labelDistribution[lbl] = (labelDistribution[lbl] ?? 0) + 1;
          }
        }
        if (!instruction || !response) {
          if (errors.length < 25) {
            errors.push(`Row ${rowIndex}: Missing mapped instruction or response value.`);
          } else if (errors.length === 25) {
            errors.push('Additional rows also had missing values.');
          }
          return;
        }
        rawTasks.push({ instruction, input, response });
      } else if (parserState.mode === 'cic_auto') {
        cicRowsBuffer.push(cells);
      } else if (parserState.mode === 'sec_log_auto') {
        const obj: Record<string, unknown> = {};
        for (let i = 0; i < validIndices.length; i++) {
          const { col, idx } = validIndices[i];
          obj[col] = cellToString(cells[idx] ?? '');
        }
        const task = convertSecurityLogObjectToTask(obj, secLogStats);
        if (task) rawTasks.push(task);
      }
    });

    if (columns.length === 0) {
      throw new Error('CSV files must include a header row and at least one example row.');
    }

    if (parserState.mode === 'cic_auto') {
      const converted = convertCicRowsToTasks(rawHeaders, cicRowsBuffer);
      rawTasks.push(...converted.tasks);
      cyberMetadata = converted.metadata;
      Object.assign(labelDistribution, converted.metadata.labelDistribution);
      if (cyberMetadata.cleanedNumericAnomalies > 0) {
        warnings.push(
          `Cleaned ${cyberMetadata.cleanedNumericAnomalies} NaN/Infinity numeric value(s) from CIC-IDS2017 telemetry.`
        );
      }
      if (cyberMetadata.droppedMalformedRows > 0) {
        warnings.push(
          `Skipped ${cyberMetadata.droppedMalformedRows} malformed or unlabeled row(s).`
        );
      }
    } else if (parserState.mode === 'sec_log_auto') {
      cyberMetadata = {
        datasetKind: 'security_logs',
        columns,
        cleanedNumericAnomalies: secLogStats.cleanedNumericAnomalies,
        droppedMalformedRows: secLogStats.droppedMalformedRows,
        labelDistribution: secLogStats.labelDistribution,
      };
      Object.assign(labelDistribution, secLogStats.labelDistribution);
      if (cyberMetadata.cleanedNumericAnomalies > 0) {
        warnings.push(
          `Cleaned ${cyberMetadata.cleanedNumericAnomalies} NaN/Infinity value(s) from incident records.`
        );
      }
      if (cyberMetadata.droppedMalformedRows > 0) {
        warnings.push(
          `Skipped ${cyberMetadata.droppedMalformedRows} malformed or incomplete incident row(s).`
        );
      }
    } else if (parserState.mode === 'auto_instruction') {
      cyberMetadata = {
        datasetKind: 'instruction_response',
        columns,
        cleanedNumericAnomalies: 0,
        droppedMalformedRows: errors.length,
        labelDistribution,
      };
    }

    return finalizeTasksResult(
      'csv',
      columns,
      rawTasks,
      errors,
      warnings,
      missingCounts,
      labelDistribution,
      appliedMapping,
      cyberMetadata
    );
  }

  // JSONL fallback
  const content = await fs.promises.readFile(filePath, 'utf-8');
  return parseUploadedDataset(filename, content, options);
}

/**
 * Generates a fast, bounded preview of converted instruction-input-response examples
 * and rejection statistics BEFORE committing full dataset validation and splitting.
 */
export async function previewDatasetConversion(
  filePath: string,
  filename: string,
  options: DatasetParseOptions = {},
  maxSampleRows = 200
): Promise<DatasetConversionPreview> {
  const format = detectFormatFromFile(filePath, filename);
  const mapping = options.columnMapping;
  const hasExplicitMapping = Boolean(
    mapping && mapping.instructionCol?.trim() && mapping.responseCol?.trim()
  );
  const allowCyber = options.allowCyberAutoConvert !== false;

  const rawTasks: SeedTask[] = [];
  let sampleRowsInspected = 0;
  let droppedMalformedRows = 0;
  let cleanedNumericAnomalies = 0;
  const modeState: {
    mode: DatasetConversionPreview['conversionMode'];
  } = { mode: hasExplicitMapping ? 'manual_mapping' : 'auto_instruction' };

  if (format === 'csv') {
    let rawHeaders: string[] = [];
    let columns: string[] = [];
    let validIndices: Array<{ col: string; idx: number }> = [];
    let instIdx = -1;
    let inIdx = -1;
    let respIdx = -1;
    const cicRows: string[][] = [];
    const secStats = {
      cleanedNumericAnomalies: 0,
      droppedMalformedRows: 0,
      labelDistribution: {} as Record<string, number>,
    };

    await streamCsvFile(
      filePath,
      (cells, rowIndex) => {
        if (rowIndex === 0) {
          rawHeaders = cells.map((h) => h.trim());
          columns = rawHeaders.filter((h) => h.length > 0);
          validIndices = rawHeaders
            .map((col, idx) => ({ col, idx }))
            .filter((entry) => entry.col.length > 0);
          const lowerHeaders = rawHeaders.map((h) => h.trim().toLowerCase());

          if (hasExplicitMapping && mapping) {
            modeState.mode = 'manual_mapping';
            instIdx = rawHeaders.indexOf(mapping.instructionCol.trim());
            inIdx = mapping.inputCol?.trim() ? rawHeaders.indexOf(mapping.inputCol.trim()) : -1;
            respIdx = rawHeaders.indexOf(mapping.responseCol.trim());
          } else if (allowCyber && isCicIdsColumns(lowerHeaders)) {
            modeState.mode = 'cic_auto';
          } else if (allowCyber && isSecurityLogObject(Object.fromEntries(columns.map((c) => [c, ''])))) {
            modeState.mode = 'security_logs_auto';
          } else {
            const instCol = findMatchingColumn(columns, ['instruction', 'prompt', 'question', 'user', 'query']);
            const inCol = findMatchingColumn(columns, ['input', 'context']);
            const respCol = findMatchingColumn(columns, ['response', 'output', 'completion', 'answer', 'assistant']);
            modeState.mode = 'auto_instruction';
            instIdx = instCol ? rawHeaders.indexOf(instCol) : -1;
            inIdx = inCol ? rawHeaders.indexOf(inCol) : -1;
            respIdx = respCol ? rawHeaders.indexOf(respCol) : -1;
          }
          return;
        }

        sampleRowsInspected += 1;

        if (modeState.mode === 'manual_mapping' || modeState.mode === 'auto_instruction') {
          if (instIdx < 0 || respIdx < 0) {
            droppedMalformedRows += 1;
            return;
          }
          const instruction = cellToString(cells[instIdx] ?? '');
          const input = inIdx >= 0 ? cellToString(cells[inIdx] ?? '') : '';
          const response = cellToString(cells[respIdx] ?? '');
          if (!instruction || !response) {
            droppedMalformedRows += 1;
            return;
          }
          rawTasks.push({ instruction, input, response });
        } else if (modeState.mode === 'cic_auto') {
          cicRows.push(cells);
        } else if (modeState.mode === 'security_logs_auto') {
          const obj: Record<string, unknown> = {};
          for (let i = 0; i < validIndices.length; i++) {
            const { col, idx } = validIndices[i];
            obj[col] = cellToString(cells[idx] ?? '');
          }
          const task = convertSecurityLogObjectToTask(obj, secStats);
          if (task) rawTasks.push(task);
        }
      },
      maxSampleRows
    );

    if (modeState.mode === 'cic_auto') {
      const converted = convertCicRowsToTasks(rawHeaders, cicRows);
      rawTasks.push(...converted.tasks);
      droppedMalformedRows = converted.metadata.droppedMalformedRows;
      cleanedNumericAnomalies = converted.metadata.cleanedNumericAnomalies;
    } else if (modeState.mode === 'security_logs_auto') {
      droppedMalformedRows = secStats.droppedMalformedRows;
      cleanedNumericAnomalies = secStats.cleanedNumericAnomalies;
    }
  } else {
    // JSON/JSONL bounded preview using existing parser
    try {
      const parsed = await parseDatasetFile(filePath, filename, options);
      const sample = parsed.tasks.slice(0, maxSampleRows);
      const { report } = filterTasks(sample, {
        dedup: true,
        minInstructionWords: 3,
        minResponseWords: 3,
        maxResponseWords: 1024,
      });
      return {
        conversionMode: hasExplicitMapping
          ? 'manual_mapping'
          : parsed.cyberMetadata?.datasetKind === 'security_logs'
            ? 'security_logs_auto'
            : 'auto_instruction',
        sampleRowsInspected: parsed.report.input_rows,
        rawConvertedCount: parsed.report.input_rows,
        droppedMalformedRows: parsed.cyberMetadata?.droppedMalformedRows ?? 0,
        cleanedNumericAnomalies: parsed.cyberMetadata?.cleanedNumericAnomalies ?? 0,
        filterReport: report,
        sampleExamples: parsed.tasks.slice(0, 3),
        warning: null,
      };
    } catch (err) {
      const emptyReport: FilterReport = {
        input_rows: 0,
        duplicate: 0,
        instruction_too_short: 0,
        response_too_short: 0,
        response_too_long: 0,
        response_echoes_instruction: 0,
        response_degenerate: 0,
        kept_rows: 0,
      };
      return {
        conversionMode: hasExplicitMapping ? 'manual_mapping' : 'auto_instruction',
        sampleRowsInspected: 0,
        rawConvertedCount: 0,
        droppedMalformedRows: 0,
        cleanedNumericAnomalies: 0,
        filterReport: emptyReport,
        sampleExamples: [],
        warning: err instanceof Error ? err.message : String(err),
      };
    }
  }

  const { kept, report } = filterTasks(rawTasks, {
    dedup: true,
    minInstructionWords: 3,
    minResponseWords: 3,
    maxResponseWords: 1024,
  });

  let warning: string | null = null;
  if (kept.length === 0) {
    if (sampleRowsInspected > 0 && rawTasks.length === 0) {
      warning =
        modeState.mode === 'manual_mapping'
          ? 'No rows in the sample contained non-empty mapped Instruction and Response values. Check your selected columns.'
          : modeState.mode === 'auto_instruction'
            ? 'No instruction/response columns matched automatically. Enable cybersecurity auto-conversion or select columns manually.'
            : `All ${droppedMalformedRows} sampled rows were skipped during conversion because required telemetry or label fields were missing.`;
    } else {
      warning =
        'No sampled examples survived quality filtering (check duplicate/length counts below).';
    }
  }

  return {
    conversionMode: modeState.mode,
    sampleRowsInspected,
    rawConvertedCount: rawTasks.length,
    droppedMalformedRows,
    cleanedNumericAnomalies,
    filterReport: report,
    sampleExamples: kept.slice(0, 3),
    warning,
  };
}
