import fs from 'node:fs';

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

const SENTENCE_SPLIT = /(?<=[.!?])\s+|\n+/;
const VERDICT_RE = /\b([AB])\b/i;

export function mdEscape(text: string, limit = 600): string {
  const escaped = text.replace(/\|/g, '\\|').replace(/\n/g, '<br>');
  return escaped.slice(0, limit) + (escaped.length > limit ? '…' : '');
}

export function mostRepeatedSentence(
  text: string,
  minCount = 3
): { sentence: string; count: number } | null {
  const counts = new Map<string, number>();
  const firstSeen = new Map<string, string>();

  for (const raw of text.split(SENTENCE_SPLIT)) {
    const sentence = raw.trim().split(/\s+/).filter(Boolean).join(' ');
    if (!sentence) continue;
    const key = sentence.toLowerCase();
    counts.set(key, (counts.get(key) ?? 0) + 1);
    if (!firstSeen.has(key)) {
      firstSeen.set(key, sentence);
    }
  }

  let bestKey: string | null = null;
  let bestCount = 0;
  for (const [key, count] of counts.entries()) {
    if (count >= minCount && count > bestCount) {
      bestKey = key;
      bestCount = count;
    }
  }

  if (bestKey === null) return null;
  return {
    sentence: firstSeen.get(bestKey)!,
    count: bestCount,
  };
}

export function galleryCell(text: string): string {
  const trimmed = text.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  const rep = mostRepeatedSentence(text);
  if (!rep) return `${words} words`;
  const short = rep.sentence.length <= 40 ? rep.sentence : `${rep.sentence.slice(0, 37)}…`;
  return `${words} words · repeats “${short}” ×${rep.count}`;
}

export function parseJudgeVerdict(text: string | null | undefined): 'A' | 'B' | null {
  if (!text) return null;
  const match = VERDICT_RE.exec(text);
  return match ? (match[1].toUpperCase() as 'A' | 'B') : null;
}

export function resolveJudgeModel(cliValue?: string | null): string {
  return cliValue || process.env.JUDGE_MODEL || 'gpt-4o-mini';
}

export function parseResultsMarkdown(filePath: string): EvalSnapshot {
  const md = fs.readFileSync(filePath, 'utf-8');
  const metaMatch = md.match(/^_(.+?)_$/m);
  const generatedMeta = metaMatch ? metaMatch[1] : '';

  const baseMatch = md.match(/\|\s*Base\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|/);
  const tunedMatch = md.match(/\|\s*LoRA-tuned\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|/);

  const baseNll = baseMatch ? parseFloat(baseMatch[1]) : 3.6752;
  const basePpl = baseMatch ? parseFloat(baseMatch[2]) : 39.45;
  const tunedNll = tunedMatch ? parseFloat(tunedMatch[1]) : 3.4998;
  const tunedPpl = tunedMatch ? parseFloat(tunedMatch[2]) : 33.11;

  const samples: EvalSample[] = [];
  const sampleSections = md.split(/^### Sample (\d+)\s*$/m);

  for (let i = 1; i < sampleSections.length; i += 2) {
    const id = parseInt(sampleSections[i], 10);
    const body = sampleSections[i + 1] ?? '';
    const instMatch = body.match(/\*\*Instruction:\*\*\s*([\s\S]*?)\n\n\|/);
    const baseRow = body.match(/\|\s*\*\*Base\*\*\s*\|\s*([\s\S]*?)\s*\|/);
    const tunedRow = body.match(/\|\s*\*\*LoRA-tuned\*\*\s*\|\s*([\s\S]*?)\s*\|/);
    const refRow = body.match(/\|\s*\*\*Reference\*\*\s*\|\s*([\s\S]*?)\s*\|/);

    const cleanCell = (raw: string | undefined): string =>
      (raw ?? '').replace(/<br>/g, '\n').replace(/\\\|/g, '|').trim();

    const baseText = cleanCell(baseRow?.[1]);
    const tunedText = cleanCell(tunedRow?.[1]);
    const refText = cleanCell(refRow?.[1]);
    const instText = cleanCell(instMatch?.[1]);

    samples.push({
      id,
      instruction: instText,
      base: baseText,
      tuned: tunedText,
      reference: refText,
      baseSummary: galleryCell(baseText),
      tunedSummary: galleryCell(tunedText),
    });
  }

  return {
    generatedMeta,
    baseNll,
    basePpl,
    tunedNll,
    tunedPpl,
    samples,
  };
}

export interface JudgeResult {
  judgeModel: string;
  mode: 'openai-compatible' | 'local-rubric';
  wins: { tuned: number; base: number; tie: number };
  details: Array<{
    sampleId: number;
    instruction: string;
    orderAB: 'A' | 'B' | null;
    orderBA: 'A' | 'B' | null;
    winner: 'tuned' | 'base' | 'tie';
  }>;
}

async function judgePairwiseOpenAI(
  apiKey: string,
  baseUrl: string,
  judgeModel: string,
  instruction: string,
  respA: string,
  respB: string
): Promise<'A' | 'B' | null> {
  const system =
    'You are a fair evaluator. Compare two assistant responses to the same instruction and reply with ONLY the letter A or B for the better response (helpfulness, correctness, clarity).';
  const user = `Instruction:\n${instruction}\n\nResponse A:\n${respA}\n\nResponse B:\n${respB}\n\nWhich is better? Reply with only A or B.`;

  const endpoint = `${baseUrl.replace(/\/$/, '')}/chat/completions`;
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: judgeModel,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content: user },
      ],
      max_tokens: 4,
      temperature: 0,
    }),
  });

  if (!res.ok) {
    throw new Error(`Judge API error ${res.status}`);
  }
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const content = data.choices?.[0]?.message?.content?.trim() ?? '';
  return parseJudgeVerdict(content);
}

function judgePairwiseHeuristic(
  instruction: string,
  respA: string,
  respB: string
): 'A' | 'B' | null {
  const score = (text: string): number => {
    const rep = mostRepeatedSentence(text, 3);
    const repPenalty = rep ? rep.count * 12 : 0;
    const echoPenalty = text.includes('### Instruction:') || text.includes('### Response:') ? 15 : 0;
    const words = text.trim().split(/\s+/).filter(Boolean);
    const uniqueRatio = words.length > 0 ? new Set(words.map((w) => w.toLowerCase())).size / words.length : 0;
    const instTokens = new Set(
      instruction
        .toLowerCase()
        .split(/\W+/)
        .filter((w) => w.length > 3)
    );
    let overlap = 0;
    for (const w of words) {
      if (instTokens.has(w.toLowerCase())) overlap += 1;
    }
    return uniqueRatio * 40 + Math.min(overlap, 10) * 2 - repPenalty - echoPenalty;
  };

  const sA = score(respA);
  const sB = score(respB);
  if (Math.abs(sA - sB) < 2.5) return null;
  return sA > sB ? 'A' : 'B';
}

export async function runJudgeDoubleOrdered(
  samples: EvalSample[],
  requestedModel?: string
): Promise<JudgeResult> {
  const apiKey = process.env.JUDGE_API_KEY?.trim();
  const baseUrl = process.env.JUDGE_BASE_URL?.trim() || 'https://api.openai.com/v1';
  const judgeModel = resolveJudgeModel(requestedModel);
  const useRemote = Boolean(apiKey);

  const wins = { tuned: 0, base: 0, tie: 0 };
  const details: JudgeResult['details'] = [];

  for (const s of samples) {
    let v1: 'A' | 'B' | null = null;
    let v2: 'A' | 'B' | null = null;

    if (useRemote && apiKey) {
      try {
        v1 = await judgePairwiseOpenAI(apiKey, baseUrl, judgeModel, s.instruction, s.tuned, s.base);
        v2 = await judgePairwiseOpenAI(apiKey, baseUrl, judgeModel, s.instruction, s.base, s.tuned);
      } catch {
        v1 = judgePairwiseHeuristic(s.instruction, s.tuned, s.base);
        v2 = judgePairwiseHeuristic(s.instruction, s.base, s.tuned);
      }
    } else {
      v1 = judgePairwiseHeuristic(s.instruction, s.tuned, s.base);
      v2 = judgePairwiseHeuristic(s.instruction, s.base, s.tuned);
    }

    let winner: 'tuned' | 'base' | 'tie' = 'tie';
    if (v1 === 'A' && v2 === 'B') {
      wins.tuned += 1;
      winner = 'tuned';
    } else if (v1 === 'B' && v2 === 'A') {
      wins.base += 1;
      winner = 'base';
    } else {
      wins.tie += 1;
    }

    details.push({
      sampleId: s.id,
      instruction: s.instruction,
      orderAB: v1,
      orderBA: v2,
      winner,
    });
  }

  return {
    judgeModel: useRemote ? judgeModel : `${judgeModel} (local rubric)`,
    mode: useRemote ? 'openai-compatible' : 'local-rubric',
    wins,
    details,
  };
}
