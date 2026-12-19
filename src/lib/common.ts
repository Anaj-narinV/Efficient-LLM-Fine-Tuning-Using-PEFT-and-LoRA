export type PromptTemplateName = 'alpaca' | 'chatml';

export const CHATML_END = '<|im_end|>';
export const PROMPT_TEMPLATES: readonly PromptTemplateName[] = ['alpaca', 'chatml'];

export function buildPrompt(
  instruction: string,
  inputText = '',
  template: PromptTemplateName = 'alpaca'
): string {
  if (!PROMPT_TEMPLATES.includes(template)) {
    throw new Error(
      `unknown prompt template: ${JSON.stringify(template)} (valid: ${PROMPT_TEMPLATES.join(', ')})`
    );
  }
  const cleanInst = instruction.trim();
  const cleanInput = inputText ? inputText.trim() : '';

  if (template === 'chatml') {
    let text = `<|im_start|>user\n${cleanInst}`;
    if (cleanInput) {
      text += `\n\n${cleanInput}`;
    }
    text += `\n${CHATML_END}\n<|im_start|>assistant\n`;
    return text;
  }

  let text = `### Instruction:\n${cleanInst}`;
  if (cleanInput) {
    text += `\n\n### Input:\n${cleanInput}`;
  }
  text += '\n\n### Response:\n';
  return text;
}

export function formatFullText(
  instruction: string,
  inputText: string,
  response: string,
  eosToken: string,
  template: PromptTemplateName = 'alpaca'
): string {
  const prompt = buildPrompt(instruction, inputText, template);
  if (template === 'chatml') {
    let terminator = CHATML_END;
    if (eosToken && eosToken !== CHATML_END) {
      terminator += eosToken;
    }
    return prompt + response.trim() + terminator;
  }
  return prompt + response.trim() + eosToken;
}

export function defaultTargetModules(modelType: string): string[] {
  const lower = modelType.toLowerCase();
  if (lower.includes('gpt2')) {
    return ['c_attn', 'c_proj'];
  }
  if (['llama', 'mistral', 'qwen', 'gemma', 'phi'].some((k) => lower.includes(k))) {
    return ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'];
  }
  return ['q_proj', 'v_proj'];
}

export interface MaskedToken {
  token: string;
  label: number;
  masked: boolean;
}

/**
 * Simulates word/subword tokenization and response-only loss masking (-100)
 * matching `make_tokenize_fn` in src/common.py.
 */
export function tokenMaskPreview(
  instruction: string,
  inputText: string,
  response: string,
  template: PromptTemplateName = 'alpaca',
  eosToken = '<|endoftext|>'
): {
  prompt: string;
  fullText: string;
  tokens: MaskedToken[];
  promptTokenCount: number;
  responseTokenCount: number;
} {
  const prompt = buildPrompt(instruction, inputText, template);
  const effectiveEos = template === 'chatml' ? CHATML_END : eosToken;
  const fullText = formatFullText(instruction, inputText, response, effectiveEos, template);

  const tokenizeRough = (txt: string): string[] => {
    const matches = txt.match(/<\|[^|]+\|>|###\s+\w+:|\S+|\n+/g);
    return matches ?? [];
  };

  const promptTokens = tokenizeRough(prompt);
  const fullTokens = tokenizeRough(fullText);
  const nPrompt = Math.min(promptTokens.length, fullTokens.length);

  const tokens: MaskedToken[] = fullTokens.map((tok, idx) => {
    const isMasked = idx < nPrompt;
    return {
      token: tok,
      label: isMasked ? -100 : 1000 + idx,
      masked: isMasked,
    };
  });

  return {
    prompt,
    fullText,
    tokens,
    promptTokenCount: nPrompt,
    responseTokenCount: Math.max(0, fullTokens.length - nPrompt),
  };
}

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
