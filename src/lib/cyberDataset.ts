import type { SeedTask } from './prepareData.ts';

export type DatasetKind = 'instruction_response' | 'cic_ids2017' | 'security_logs';

export interface CyberDatasetMetadata {
  datasetKind: DatasetKind;
  columns: string[];
  cleanedNumericAnomalies: number;
  droppedMalformedRows: number;
  labelDistribution: Record<string, number>;
}

const CIC_SIGNATURE_COLUMNS = new Set([
  'destination port',
  'flow duration',
  'total fwd packets',
  'total backward packets',
  'flow bytes/s',
  'flow packets/s',
  'fwd packet length max',
  'packet length mean',
  'syn flag count',
  'rst flag count',
  'ack flag count',
  'average packet size',
  'init_win_bytes_forward',
]);

const LOG_SIGNATURE_FIELDS = new Set([
  'src_ip',
  'source_ip',
  'attacker_ip',
  'dst_ip',
  'dest_ip',
  'target_ip',
  'target_system',
  'dst_port',
  'destination_port',
  'protocol',
  'event_type',
  'incident_id',
  'message',
  'raw_log',
  'payload',
  'attack_category',
  'attack_type',
  'attack_severity',
  'mitigation_method',
  'data_compromised_gb',
  'attack_duration_min',
  'response_time_min',
  'security_tools_used',
  'user_role',
  'industry',
  'outcome',
  'label',
  'severity',
  'timestamp',
]);

const TARGET_OR_LABEL_FIELDS = new Set([
  'label',
  'attack_category',
  'attack_type',
  'attack_cat',
  'category',
  'classification',
  'mitigation_method',
  'mitigation',
  'explanation',
  'analysis',
  'recommendation',
  'response',
]);

const PRIORITY_TELEMETRY_FIELDS = [
  'timestamp',
  'incident_id',
  'src_ip',
  'source_ip',
  'attacker_ip',
  'dst_ip',
  'dest_ip',
  'target_ip',
  'dst_port',
  'destination_port',
  'protocol',
  'target_system',
  'event_type',
  'action',
  'status',
  'outcome',
  'attack_severity',
  'severity',
  'data_compromised_gb',
  'attack_duration_min',
  'response_time_min',
  'security_tools_used',
  'user_role',
  'location',
  'industry',
  'message',
  'payload',
  'raw_log',
];

function isAnomalyToken(text: string): boolean {
  const lower = text.trim().toLowerCase();
  return lower === 'nan' || lower === 'infinity' || lower === '-infinity' || lower === 'inf' || lower === '-inf';
}

function isBlankOrNullToken(text: string): boolean {
  const lower = text.trim().toLowerCase();
  return lower === '' || lower === 'null' || lower === 'none' || lower === 'n/a';
}

function cleanNumber(val: unknown): { value: number | null; wasAnomaly: boolean } {
  if (val === null || val === undefined) return { value: null, wasAnomaly: false };
  const s = String(val).trim();
  if (!s) return { value: null, wasAnomaly: false };
  if (isAnomalyToken(s)) {
    return { value: null, wasAnomaly: true };
  }
  const num = Number(s);
  if (!Number.isFinite(num)) {
    return { value: null, wasAnomaly: true };
  }
  return { value: num, wasAnomaly: false };
}

export function isCicIdsColumns(normalizedHeaders: string[]): boolean {
  let matches = 0;
  for (const h of normalizedHeaders) {
    if (CIC_SIGNATURE_COLUMNS.has(h.trim().toLowerCase())) matches++;
  }
  return matches >= 3;
}

export function isSecurityLogObject(rec: Record<string, unknown>): boolean {
  const keys = Object.keys(rec).map((k) => k.trim().toLowerCase());
  let matches = 0;
  for (const k of keys) {
    if (LOG_SIGNATURE_FIELDS.has(k)) matches++;
  }
  return matches >= 2;
}

function summarizeCicFlowGuidance(label: string, metrics: Record<string, number | null>): string {
  const upper = label.toUpperCase();
  const port = metrics['destination port'];
  const pps = metrics['flow packets/s'];
  const bps = metrics['flow bytes/s'];
  const syn = metrics['syn flag count'];
  const rst = metrics['rst flag count'];
  const dur = metrics['flow duration'];

  if (upper === 'BENIGN') {
    return (
      `Classification: BENIGN network flow. Observed telemetry on port ${port ?? 'N/A'} ` +
      `(${pps !== null ? `${pps.toFixed(1)} pkt/s` : 'normal packet rate'}, ` +
      `${bps !== null ? `${bps.toFixed(0)} B/s` : 'normal byte rate'}) falls within expected baseline behavior. ` +
      `Recommended action: No containment required; continue routine baseline monitoring.`
    );
  }

  if (upper.includes('DDOS') || upper.includes('DOS')) {
    return (
      `Classification: ${label} (High severity availability attack). ` +
      `Detected high-volume or resource-exhaustion flow behavior targeting port ${port ?? 'N/A'} ` +
      `(packet rate: ${pps !== null ? `${pps.toFixed(1)} pkt/s` : 'elevated'}, ` +
      `duration: ${dur !== null ? `${dur} us` : 'recorded'}, SYN=${syn ?? 0}, RST=${rst ?? 0}). ` +
      `Investigation steps: Inspect source IP aggregation, upstream firewall/WAF rate-limit counters, and service thread saturation. ` +
      `Mitigation: Apply rate-limiting or SYN-cookie protection and block abusive source ranges.`
    );
  }

  if (upper.includes('PORTSCAN') || upper.includes('SCAN')) {
    return (
      `Classification: ${label} (Medium severity reconnaissance). ` +
      `Short-duration probing toward destination port ${port ?? 'N/A'} with control flags SYN=${syn ?? 0}, RST=${rst ?? 0}. ` +
      `Investigation steps: Correlate across sequential destination ports from the same source host in firewall logs. ` +
      `Mitigation: Restrict exposed ports via security groups and block scanning source IPs.`
    );
  }

  if (upper.includes('PATATOR') || upper.includes('BRUTE')) {
    return (
      `Classification: ${label} (High severity credential attack). ` +
      `Repeated authentication attempts targeting service port ${port ?? 'N/A'}. ` +
      `Investigation steps: Audit authentication logs for failed logins, lockouts, and any subsequent successful session from the source IP. ` +
      `Mitigation: Enforce MFA, fail2ban/account lockout, and restrict SSH/FTP access to trusted bastions.`
    );
  }

  if (upper.includes('WEB ATTACK')) {
    return (
      `Classification: ${label} (High severity application-layer attack). ` +
      `Suspicious HTTP/HTTPS traffic targeting port ${port ?? 'N/A'}. ` +
      `Investigation steps: Inspect web server and WAF logs for SQL injection, XSS payloads, or directory brute-forcing on the target endpoint. ` +
      `Mitigation: Enable strict WAF rules, parameterized queries, and output encoding.`
    );
  }

  return (
    `Classification: ${label} (High severity security incident). ` +
    `Anomalous network flow observed on port ${port ?? 'N/A'} ` +
    `(SYN=${syn ?? 0}, RST=${rst ?? 0}, packet rate=${pps !== null ? `${pps.toFixed(1)} pkt/s` : 'N/A'}). ` +
    `Investigation steps: Isolate affected host telemetry, correlate full packet/DNS logs, and verify lateral movement indicators. ` +
    `Mitigation: Block suspicious external endpoints and rotate potentially exposed credentials.`
  );
}

export function convertCicRowsToTasks(
  headers: string[],
  rows: string[][]
): { tasks: SeedTask[]; metadata: CyberDatasetMetadata } {
  const cleanHeaders = headers.map((h) => h.trim());
  const lowerHeaders = cleanHeaders.map((h) => h.toLowerCase());
  const labelIdx = lowerHeaders.findIndex((h) => h === 'label' || h === 'attack_cat' || h === 'class');

  if (labelIdx === -1) {
    throw new Error(
      'CIC-IDS2017 training CSV requires a Label column (e.g., Label or attack_cat) to build supervised fine-tuning pairs.'
    );
  }

  const featurePriority = [
    'destination port',
    'flow duration',
    'total fwd packets',
    'total backward packets',
    'total length of fwd packets',
    'total length of bwd packets',
    'fwd packet length max',
    'bwd packet length mean',
    'flow bytes/s',
    'flow packets/s',
    'flow iat mean',
    'syn flag count',
    'rst flag count',
    'psh flag count',
    'ack flag count',
    'average packet size',
    'init_win_bytes_forward',
  ];

  let cleanedNumericAnomalies = 0;
  let droppedMalformedRows = 0;
  const labelDistribution: Record<string, number> = {};
  const tasks: SeedTask[] = [];

  for (let r = 0; r < rows.length; r++) {
    const cells = rows[r];
    if (cells.length < Math.max(4, Math.floor(cleanHeaders.length * 0.5))) {
      droppedMalformedRows++;
      continue;
    }

    const label = (cells[labelIdx] ?? '').trim();
    if (!label) {
      droppedMalformedRows++;
      continue;
    }

    const numericMap: Record<string, number | null> = {};
    const telemetryParts: string[] = [];

    for (const feat of featurePriority) {
      const idx = lowerHeaders.indexOf(feat);
      if (idx === -1) continue;
      const { value, wasAnomaly } = cleanNumber(cells[idx]);
      if (wasAnomaly) cleanedNumericAnomalies++;
      numericMap[feat] = value;
      if (value !== null) {
        telemetryParts.push(`${cleanHeaders[idx]}=${value}`);
      }
    }

    // Fallback if non-standard subset of CIC columns
    if (telemetryParts.length < 3) {
      for (let c = 0; c < cleanHeaders.length; c++) {
        if (c === labelIdx) continue;
        const { value, wasAnomaly } = cleanNumber(cells[c]);
        if (wasAnomaly) cleanedNumericAnomalies++;
        if (value !== null) {
          telemetryParts.push(`${cleanHeaders[c]}=${value}`);
        }
        if (telemetryParts.length >= 12) break;
      }
    }

    if (telemetryParts.length < 2) {
      droppedMalformedRows++;
      continue;
    }

    labelDistribution[label] = (labelDistribution[label] ?? 0) + 1;
    tasks.push({
      instruction:
        'Analyze this CIC-IDS2017 network flow record, identify the likely traffic or attack category, cite observed telemetry indicators, and recommend investigation and mitigation steps.',
      input: telemetryParts.join('; '),
      response: summarizeCicFlowGuidance(label, numericMap),
    });
  }

  return {
    tasks,
    metadata: {
      datasetKind: 'cic_ids2017',
      columns: cleanHeaders,
      cleanedNumericAnomalies,
      droppedMalformedRows,
      labelDistribution,
    },
  };
}

function getCleanField(rec: Record<string, string>, key: string): string {
  const val = rec[key];
  if (!val || isBlankOrNullToken(val) || isAnomalyToken(val)) return '';
  return val;
}

/**
 * Converts a single cybersecurity incident or security log record into an
 * instruction-input-response training example using ONLY values present in the row.
 * Returns null if the row lacks sufficient grounded telemetry or label/response data.
 */
export function convertSecurityLogObjectToTask(
  raw: Record<string, unknown>,
  stats: {
    cleanedNumericAnomalies: number;
    droppedMalformedRows: number;
    labelDistribution: Record<string, number>;
    columnSet?: Set<string>;
  }
): SeedTask | null {
  const rec: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    const cleanK = k.trim();
    if (!cleanK) continue;
    stats.columnSet?.add(cleanK);
    if (v === undefined || v === null) continue;
    const s = String(v).trim();
    if (isAnomalyToken(s)) {
      stats.cleanedNumericAnomalies += 1;
      continue;
    }
    if (isBlankOrNullToken(s)) continue;
    rec[cleanK.toLowerCase()] = s;
  }

  const label =
    getCleanField(rec, 'label') ||
    getCleanField(rec, 'attack_category') ||
    getCleanField(rec, 'attack_type') ||
    getCleanField(rec, 'attack_cat') ||
    getCleanField(rec, 'category') ||
    getCleanField(rec, 'classification');

  const existingExplanation =
    getCleanField(rec, 'explanation') ||
    getCleanField(rec, 'analysis') ||
    getCleanField(rec, 'recommendation') ||
    getCleanField(rec, 'response');

  const mitigation =
    getCleanField(rec, 'mitigation_method') || getCleanField(rec, 'mitigation');

  // Build observable telemetry input in deterministic priority order, then include
  // any remaining non-target columns so custom incident schemas are fully preserved.
  const evidenceFields: string[] = [];
  const usedKeys = new Set<string>();

  for (const key of PRIORITY_TELEMETRY_FIELDS) {
    const val = rec[key];
    if (!val) continue;
    evidenceFields.push(`${key}=${val}`);
    usedKeys.add(key);
  }

  for (const [key, val] of Object.entries(rec)) {
    if (usedKeys.has(key) || TARGET_OR_LABEL_FIELDS.has(key)) continue;
    evidenceFields.push(`${key}=${val}`);
    usedKeys.add(key);
  }

  if (evidenceFields.length < 2) {
    stats.droppedMalformedRows += 1;
    return null;
  }

  if (!label && !existingExplanation && !mitigation) {
    stats.droppedMalformedRows += 1;
    return null;
  }

  const effectiveLabel = label || 'Security Event';
  stats.labelDistribution[effectiveLabel] = (stats.labelDistribution[effectiveLabel] ?? 0) + 1;

  let responseText: string;
  if (existingExplanation) {
    responseText = existingExplanation;
  } else {
    // Strictly grounded factual summary composed ONLY from fields present in this row.
    const sentences: string[] = [];
    if (label) {
      sentences.push(`Attack type: ${label}.`);
    }
    const severity = getCleanField(rec, 'attack_severity') || getCleanField(rec, 'severity');
    if (severity) {
      sentences.push(`Severity: ${severity}.`);
    }
    const outcome = getCleanField(rec, 'outcome');
    if (outcome) {
      sentences.push(`Outcome: ${outcome}.`);
    }
    const targetSystem = getCleanField(rec, 'target_system');
    if (targetSystem) {
      sentences.push(`Target system: ${targetSystem}.`);
    }

    const endpoints: string[] = [];
    const attackerIp = getCleanField(rec, 'attacker_ip') || getCleanField(rec, 'src_ip') || getCleanField(rec, 'source_ip');
    const targetIp = getCleanField(rec, 'target_ip') || getCleanField(rec, 'dst_ip') || getCleanField(rec, 'dest_ip');
    const dstPort = getCleanField(rec, 'dst_port') || getCleanField(rec, 'destination_port');
    const protocol = getCleanField(rec, 'protocol');
    if (attackerIp) endpoints.push(`attacker_ip=${attackerIp}`);
    if (targetIp) endpoints.push(`target_ip=${targetIp}`);
    if (dstPort) endpoints.push(`dst_port=${dstPort}`);
    if (protocol) endpoints.push(`protocol=${protocol}`);
    if (endpoints.length > 0) {
      sentences.push(`Observed network details: ${endpoints.join(', ')}.`);
    }

    const metrics: string[] = [];
    const dataGb = getCleanField(rec, 'data_compromised_gb');
    const durationMin = getCleanField(rec, 'attack_duration_min');
    const responseMin = getCleanField(rec, 'response_time_min');
    if (dataGb) metrics.push(`data_compromised_gb=${dataGb}`);
    if (durationMin) metrics.push(`attack_duration_min=${durationMin}`);
    if (responseMin) metrics.push(`response_time_min=${responseMin}`);
    if (metrics.length > 0) {
      sentences.push(`Impact and timing: ${metrics.join(', ')}.`);
    }

    const context: string[] = [];
    const tools = getCleanField(rec, 'security_tools_used');
    const role = getCleanField(rec, 'user_role');
    const location = getCleanField(rec, 'location');
    const industry = getCleanField(rec, 'industry');
    const eventType = getCleanField(rec, 'event_type');
    const message = getCleanField(rec, 'message') || getCleanField(rec, 'raw_log');
    if (eventType) context.push(`event_type=${eventType}`);
    if (tools) context.push(`security_tools_used=${tools}`);
    if (role) context.push(`user_role=${role}`);
    if (location) context.push(`location=${location}`);
    if (industry) context.push(`industry=${industry}`);
    if (message) context.push(`message=${message}`);
    if (context.length > 0) {
      sentences.push(`Incident context: ${context.join(', ')}.`);
    }

    if (mitigation) {
      sentences.push(`Recorded mitigation method: ${mitigation}.`);
    }

    // Fallback when a row only has label + generic telemetry columns
    if (sentences.length <= 1 && evidenceFields.length > 0) {
      sentences.push(`Recorded evidence: ${evidenceFields.slice(0, 6).join(', ')}.`);
    }

    responseText = sentences.join(' ');
  }

  return {
    instruction:
      'Analyze this cybersecurity incident record using only the provided telemetry. Summarize the incident classification, observed indicators, impact details, and recorded mitigation.',
    input: evidenceFields.join('; '),
    response: responseText,
  };
}

export function convertSecurityLogObjectsToTasks(
  objects: Array<Record<string, unknown>>
): { tasks: SeedTask[]; metadata: CyberDatasetMetadata } {
  const columnSet = new Set<string>();
  const stats = {
    cleanedNumericAnomalies: 0,
    droppedMalformedRows: 0,
    labelDistribution: {} as Record<string, number>,
    columnSet,
  };
  const tasks: SeedTask[] = [];

  for (const raw of objects) {
    const task = convertSecurityLogObjectToTask(raw, stats);
    if (task) tasks.push(task);
  }

  return {
    tasks,
    metadata: {
      datasetKind: 'security_logs',
      columns: Array.from(columnSet),
      cleanedNumericAnomalies: stats.cleanedNumericAnomalies,
      droppedMalformedRows: stats.droppedMalformedRows,
      labelDistribution: stats.labelDistribution,
    },
  };
}
