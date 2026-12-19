export interface RougeMetric {
  precision: number;
  recall: number;
  f1: number;
}

export interface RougeScores {
  rouge1: RougeMetric;
  rouge2: RougeMetric;
  rougeL: RougeMetric;
}

const SUMMARIZE_RE = /\bsummar\w*\b/i;
const TOKEN_RE = /[a-z0-9]+/g;

export function tokenize(text: string): string[] {
  return text.toLowerCase().match(TOKEN_RE) ?? [];
}

export function isSummarization(instruction: string): boolean {
  return SUMMARIZE_RE.test(instruction || '');
}

export function summarizationSubset<T extends { instruction?: string }>(examples: T[]): T[] {
  return examples.filter((ex) => isSummarization(ex.instruction ?? ''));
}

function ngrams(tokens: string[], n: number): Map<string, number> {
  const counts = new Map<string, number>();
  if (n <= 0 || tokens.length < n) return counts;
  for (let i = 0; i <= tokens.length - n; i++) {
    const key = tokens.slice(i, i + n).join('\u0000');
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return counts;
}

function prf(overlap: number, candTotal: number, refTotal: number): RougeMetric {
  const precision = candTotal > 0 ? overlap / candTotal : 0;
  const recall = refTotal > 0 ? overlap / refTotal : 0;
  if (precision + recall === 0) {
    return { precision, recall, f1: 0 };
  }
  return {
    precision,
    recall,
    f1: (2 * precision * recall) / (precision + recall),
  };
}

export function rougeN(candidate: string, reference: string, n: number): RougeMetric {
  const cand = ngrams(tokenize(candidate), n);
  const ref = ngrams(tokenize(reference), n);
  let overlap = 0;
  let candTotal = 0;
  let refTotal = 0;

  for (const [key, count] of cand.entries()) {
    candTotal += count;
    const refCount = ref.get(key) ?? 0;
    overlap += Math.min(count, refCount);
  }
  for (const count of ref.values()) {
    refTotal += count;
  }

  return prf(overlap, candTotal, refTotal);
}

function lcsLength(a: string[], b: string[]): number {
  let prev = new Array<number>(b.length + 1).fill(0);
  for (const x of a) {
    const cur = new Array<number>(b.length + 1).fill(0);
    for (let j = 1; j <= b.length; j++) {
      cur[j] = x === b[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1]);
    }
    prev = cur;
  }
  return prev[b.length];
}

export function rougeL(candidate: string, reference: string): RougeMetric {
  const candTokens = tokenize(candidate);
  const refTokens = tokenize(reference);
  const lcs = lcsLength(candTokens, refTokens);
  return prf(lcs, candTokens.length, refTokens.length);
}

export function scoreRouge(candidate: string, reference: string): RougeScores {
  return {
    rouge1: rougeN(candidate, reference, 1),
    rouge2: rougeN(candidate, reference, 2),
    rougeL: rougeL(candidate, reference),
  };
}

export function meanRouge(perExampleScores: RougeScores[]): RougeScores | null {
  if (perExampleScores.length === 0) return null;
  const n = perExampleScores.length;
  const avgMetric = (key: keyof RougeScores): RougeMetric => ({
    precision:
      perExampleScores.reduce((acc, s) => acc + s[key].precision, 0) / n,
    recall: perExampleScores.reduce((acc, s) => acc + s[key].recall, 0) / n,
    f1: perExampleScores.reduce((acc, s) => acc + s[key].f1, 0) / n,
  });
  return {
    rouge1: avgMetric('rouge1'),
    rouge2: avgMetric('rouge2'),
    rougeL: avgMetric('rougeL'),
  };
}
