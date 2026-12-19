export type ProjectDomain =
  | 'cybersecurity'
  | 'healthcare'
  | 'finance'
  | 'education'
  | 'general_qa'
  | 'custom';

export interface DomainOption {
  id: ProjectDomain;
  label: string;
  description: string;
  exampleUseCase: string;
}

export const APP_NAME = 'AdaptAI Studio';

export const OFFICIAL_PROJECT_TITLE =
  'Efficient Large Language Model Adaptation Using Parameter-Efficient Fine-Tuning and LoRA';

export const CURRENT_DEMO_USE_CASE =
  'AI-Based Cybersecurity Incident Investigation Assistant';

export const PREDEFINED_DOMAINS: DomainOption[] = [
  {
    id: 'cybersecurity',
    label: 'Cybersecurity',
    description: 'Threat triage, incident investigation, log analysis, and defensive response assistants.',
    exampleUseCase: 'SOC alerts, CIC-IDS2017 telemetry, vulnerability reports',
  },
  {
    id: 'healthcare',
    label: 'Healthcare',
    description: 'Clinical documentation summaries, patient education Q&A, and medical terminology support.',
    exampleUseCase: 'De-identified intake notes, guideline Q&A, triage summaries',
  },
  {
    id: 'finance',
    label: 'Finance',
    description: 'Financial report summaries, compliance checklists, and customer banking support.',
    exampleUseCase: 'Earnings Q&A, policy lookup, risk classification notes',
  },
  {
    id: 'education',
    label: 'Education',
    description: 'Tutoring assistants, quiz generation, concept explanations, and grading feedback.',
    exampleUseCase: 'Course FAQs, step-by-step problem explanations, rubric reviews',
  },
  {
    id: 'general_qa',
    label: 'General Q&A',
    description: 'General-purpose instruction following, writing tone adaptation, summarization, and chat.',
    exampleUseCase: 'Seed instruction tasks, helpdesk replies, structured extraction',
  },
  {
    id: 'custom',
    label: 'Custom Domain',
    description: 'Bring your own specialized field, terminology, or industry workflow.',
    exampleUseCase: 'Legal, manufacturing, agritech, logistics, or internal docs',
  },
];

const VALID_DOMAIN_SET = new Set<ProjectDomain>([
  'cybersecurity',
  'healthcare',
  'finance',
  'education',
  'general_qa',
  'custom',
]);

export function normalizeProjectDomain(raw: unknown): ProjectDomain {
  if (typeof raw === 'string') {
    const clean = raw.trim().toLowerCase() as ProjectDomain;
    if (VALID_DOMAIN_SET.has(clean)) return clean;
  }
  return 'general_qa';
}

export function formatDomainLabel(
  domain?: ProjectDomain | null,
  customDomain?: string | null
): string {
  if (domain === 'custom') {
    const trimmed = customDomain?.trim();
    return trimmed ? trimmed : 'Custom Domain';
  }
  const found = PREDEFINED_DOMAINS.find((d) => d.id === domain);
  return found ? found.label : 'General Q&A';
}

export function isCybersecurityDomain(domain?: ProjectDomain | null): boolean {
  return domain === 'cybersecurity';
}
