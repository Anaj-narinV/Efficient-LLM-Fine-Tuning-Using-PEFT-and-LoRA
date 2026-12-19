import { isCicIdsColumns } from './cyberDataset.ts';

export type AttackCategory =
  | 'BENIGN'
  | 'DDoS / DoS Flood'
  | 'PortScan'
  | 'Brute Force'
  | 'Web Attack'
  | 'Botnet / C2'
  | 'Infiltration / Exploit';

export interface ParsedSecurityRecord {
  rowIndex: number;
  kind: 'cic_flow' | 'security_log';
  rawSummary: string;
  srcIp?: string;
  dstIp?: string;
  dstPort?: number;
  protocol?: string;
  flowDuration?: number;
  fwdPackets?: number;
  bwdPackets?: number;
  flowBytesPerSec?: number;
  flowPacketsPerSec?: number;
  synCount?: number;
  rstCount?: number;
  ackCount?: number;
  pshCount?: number;
  avgPacketSize?: number;
  message?: string;
  groundTruthRaw?: string;
  groundTruthCategory?: AttackCategory;
}

export interface DetectedRecordPrediction {
  rowIndex: number;
  predictedCategory: AttackCategory;
  confidence: number;
  severity: 'Low' | 'Medium' | 'High' | 'Critical';
  reasons: string[];
  rawSummary: string;
  groundTruthCategory?: AttackCategory;
}

export interface PerClassMetrics {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassificationEvaluation {
  evaluatedCount: number;
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  perClass: PerClassMetrics[];
  labels: string[];
  confusionMatrix: number[][];
}

export interface IncidentDetectionFacts {
  totalRecords: number;
  maliciousRecords: number;
  benignRecords: number;
  topAttackCategory: AttackCategory;
  severity: 'Low' | 'Medium' | 'High' | 'Critical';
  categoryCounts: Record<string, number>;
  observedDestinationPorts: Array<{ port: number; count: number }>;
  observedSourceIps: Array<{ ip: string; count: number }>;
  peakPacketRate: number | null;
  peakByteRate: number | null;
  tcpFlagsTotal: { syn: number; rst: number; ack: number; psh: number };
  matchedSignals: string[];
  evidenceSamples: DetectedRecordPrediction[];
  classificationMetrics: ClassificationEvaluation | null;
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
    if (ch === '"') inQuotes = true;
    else if (ch === ',') {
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
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

function toFiniteNumber(val: unknown): number | undefined {
  if (val === null || val === undefined) return undefined;
  const s = String(val).trim();
  if (!s) return undefined;
  const n = Number(s);
  return Number.isFinite(n) ? n : undefined;
}

export function normalizeAttackLabel(rawLabel: string): AttackCategory {
  const lower = rawLabel.trim().toLowerCase();
  if (!lower || lower === 'benign' || lower === 'normal') return 'BENIGN';
  if (lower.includes('ddos') || lower.includes('dos') || lower.includes('hulk') || lower.includes('goldeneye') || lower.includes('slowloris') || lower.includes('slowhttptest')) {
    return 'DDoS / DoS Flood';
  }
  if (lower.includes('portscan') || lower.includes('port scan') || lower.includes('scan')) {
    return 'PortScan';
  }
  if (/web\s*attack|webattack|sql|xss|csrf/i.test(lower)) {
    return 'Web Attack';
  }
  if (lower.includes('patator') || lower.includes('brute') || lower.includes('ssh') || lower.includes('ftp') || lower.includes('auth')) {
    return 'Brute Force';
  }
  if (lower.includes('bot') || lower.includes('c2') || lower.includes('beacon')) {
    return 'Botnet / C2';
  }
  return 'Infiltration / Exploit';
}

export function parseSecurityInput(rawContent: string, filename = 'logs.csv'): ParsedSecurityRecord[] {
  const trimmed = rawContent.replace(/^\uFEFF/, '').trim();
  if (!trimmed) {
    throw new Error('Uploaded security log or traffic input is empty.');
  }

  const ext = filename.toLowerCase().split('.').pop() || '';
  const records: ParsedSecurityRecord[] = [];

  if (ext === 'json' || (ext !== 'jsonl' && trimmed.startsWith('['))) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(`Invalid JSON syntax: ${err instanceof Error ? err.message : String(err)}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as Record<string, unknown>).data)
        ? ((parsed as Record<string, unknown>).data as unknown[])
        : null;
    if (!arr) {
      throw new Error('JSON security input must be an array of log/flow objects.');
    }
    arr.forEach((item, idx) => {
      if (item && typeof item === 'object' && !Array.isArray(item)) {
        records.push(objectToSecurityRecord(item as Record<string, unknown>, idx + 1));
      }
    });
    return records;
  }

  if (ext === 'jsonl' || trimmed.startsWith('{')) {
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    lines.forEach((line, idx) => {
      try {
        const obj = JSON.parse(line) as Record<string, unknown>;
        records.push(objectToSecurityRecord(obj, idx + 1));
      } catch {
        records.push({
          rowIndex: idx + 1,
          kind: 'security_log',
          rawSummary: line.slice(0, 260),
          message: line,
        });
      }
    });
    return records;
  }

  const csvRows = parseCsvRows(trimmed);
  if (csvRows.length >= 2 && csvRows[0].length >= 2) {
    const headers = csvRows[0].map((h) => h.trim());
    const lowerHeaders = headers.map((h) => h.toLowerCase());
    const cic = isCicIdsColumns(lowerHeaders);

    for (let r = 1; r < csvRows.length; r++) {
      const cells = csvRows[r];
      const obj: Record<string, unknown> = {};
      headers.forEach((h, i) => {
        obj[h] = cells[i] ?? '';
      });
      const rec = objectToSecurityRecord(obj, r + 1);
      if (cic) rec.kind = 'cic_flow';
      records.push(rec);
    }
    return records;
  }

  // Raw plain-text syslog / auth / firewall lines fallback
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  lines.forEach((line, idx) => {
    const ipMatch = line.match(/\b(?:\d{1,3}\.){3}\d{1,3}\b/);
    const portMatch = line.match(/\bport\s+(\d{1,5})\b/i);
    records.push({
      rowIndex: idx + 1,
      kind: 'security_log',
      rawSummary: line.slice(0, 260),
      srcIp: ipMatch?.[0],
      dstPort: portMatch ? Number(portMatch[1]) : undefined,
      message: line,
    });
  });
  return records;
}

function objectToSecurityRecord(raw: Record<string, unknown>, rowIndex: number): ParsedSecurityRecord {
  const rec: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(raw)) {
    rec[k.trim().toLowerCase()] = v;
  }

  const srcIp = (rec.src_ip ?? rec.source_ip ?? rec['source ip']) ? String(rec.src_ip ?? rec.source_ip ?? rec['source ip']).trim() : undefined;
  const dstIp = (rec.dst_ip ?? rec.dest_ip ?? rec['destination ip']) ? String(rec.dst_ip ?? rec.dest_ip ?? rec['destination ip']).trim() : undefined;
  const dstPort = toFiniteNumber(rec['destination port'] ?? rec.dst_port ?? rec.destination_port ?? rec.port);
  const protocol = (rec.protocol ?? rec.proto) ? String(rec.protocol ?? rec.proto).trim() : undefined;
  const flowDuration = toFiniteNumber(rec['flow duration'] ?? rec.flow_duration);
  const fwdPackets = toFiniteNumber(rec['total fwd packets'] ?? rec.fwd_packets);
  const bwdPackets = toFiniteNumber(rec['total backward packets'] ?? rec.bwd_packets);
  const flowBytesPerSec = toFiniteNumber(rec['flow bytes/s'] ?? rec.flow_bytes_s);
  const flowPacketsPerSec = toFiniteNumber(rec['flow packets/s'] ?? rec.flow_packets_s);
  const synCount = toFiniteNumber(rec['syn flag count'] ?? rec.syn_count);
  const rstCount = toFiniteNumber(rec['rst flag count'] ?? rec.rst_count);
  const ackCount = toFiniteNumber(rec['ack flag count'] ?? rec.ack_count);
  const pshCount = toFiniteNumber(rec['psh flag count'] ?? rec.psh_count);
  const avgPacketSize = toFiniteNumber(rec['average packet size'] ?? rec['packet length mean'] ?? rec.avg_packet_size);
  const msgRaw = rec.message ?? rec.payload ?? rec.raw_log ?? rec.event_type ?? rec.uri ?? '';
  const message = msgRaw ? String(msgRaw).trim() : undefined;

  const labelRaw = rec.label ?? rec.attack_category ?? rec.attack_type ?? rec.class;
  const groundTruthRaw = labelRaw !== undefined && String(labelRaw).trim() ? String(labelRaw).trim() : undefined;

  const summaryParts: string[] = [];
  if (srcIp) summaryParts.push(`src=${srcIp}`);
  if (dstIp) summaryParts.push(`dst=${dstIp}`);
  if (dstPort !== undefined) summaryParts.push(`port=${dstPort}`);
  if (flowPacketsPerSec !== undefined) summaryParts.push(`pps=${flowPacketsPerSec.toFixed(1)}`);
  if (flowBytesPerSec !== undefined) summaryParts.push(`bps=${flowBytesPerSec.toFixed(0)}`);
  if (synCount !== undefined && synCount > 0) summaryParts.push(`SYN=${synCount}`);
  if (rstCount !== undefined && rstCount > 0) summaryParts.push(`RST=${rstCount}`);
  if (message) summaryParts.push(message.slice(0, 120));

  return {
    rowIndex,
    kind: flowDuration !== undefined || flowPacketsPerSec !== undefined ? 'cic_flow' : 'security_log',
    rawSummary: summaryParts.join(' | ') || `Row ${rowIndex}`,
    srcIp,
    dstIp,
    dstPort,
    protocol,
    flowDuration,
    fwdPackets,
    bwdPackets,
    flowBytesPerSec,
    flowPacketsPerSec,
    synCount,
    rstCount,
    ackCount,
    pshCount,
    avgPacketSize,
    message,
    groundTruthRaw,
    groundTruthCategory: groundTruthRaw ? normalizeAttackLabel(groundTruthRaw) : undefined,
  };
}

export function classifySecurityRecord(rec: ParsedSecurityRecord): DetectedRecordPrediction {
  const scores: Record<AttackCategory, number> = {
    BENIGN: 0.25,
    'DDoS / DoS Flood': 0,
    PortScan: 0,
    'Brute Force': 0,
    'Web Attack': 0,
    'Botnet / C2': 0,
    'Infiltration / Exploit': 0,
  };
  const reasons: string[] = [];
  const msg = (rec.message ?? '').toLowerCase();

  // 1. Web Attack indicators
  if (
    /(union\s+select|or\s+1=1|'--|sleep\(|<script|onerror=|javascript:|\.\.\/\.\.\/|\/etc\/passwd|cmd=|sqlmap|nikto|dirbuster)/i.test(
      msg
    )
  ) {
    scores['Web Attack'] += 0.92;
    reasons.push('HTTP/URI payload matched SQLi, XSS, path traversal, or web scanner signature');
  } else if (
    (rec.dstPort === 80 || rec.dstPort === 443 || rec.dstPort === 8080) &&
    (rec.pshCount ?? 0) >= 2 &&
    (rec.flowBytesPerSec ?? 0) > 0 &&
    (rec.flowPacketsPerSec ?? 0) < 200 &&
    /(400|403|404|500|alert|waf|xss|sqli)/i.test(msg)
  ) {
    scores['Web Attack'] += 0.68;
    reasons.push(`Web traffic anomaly on HTTP port ${rec.dstPort}`);
  }

  // 2. Brute Force indicators
  if (
    /(failed password|authentication failure|invalid user|too many authentication|530 login incorrect|brute|patator|failed login)/i.test(
      msg
    )
  ) {
    scores['Brute Force'] += 0.9;
    reasons.push('Repeated authentication failure signature detected');
  } else if (
    (rec.dstPort === 21 || rec.dstPort === 22 || rec.dstPort === 3389 || rec.dstPort === 23) &&
    (rec.fwdPackets ?? 0) >= 8 &&
    (rec.synCount ?? 0) >= 1 &&
    (rec.flowDuration ?? 0) > 500000 &&
    (rec.avgPacketSize ?? 999) < 160
  ) {
    scores['Brute Force'] += 0.72;
    reasons.push(`Repeated small control exchanges on auth port ${rec.dstPort}`);
  }

  // 3. DDoS / DoS Flood indicators
  const pps = rec.flowPacketsPerSec ?? 0;
  const bps = rec.flowBytesPerSec ?? 0;
  const fwd = rec.fwdPackets ?? 0;
  const bwd = rec.bwdPackets ?? 0;
  if (
    /(ddos|dos hulk|slowloris|goldeneye|syn flood|udp flood|http flood)/i.test(msg) ||
    pps >= 5000 ||
    bps >= 500000 ||
    (fwd >= 50 && bwd <= 2 && (rec.dstPort === 80 || rec.dstPort === 443)) ||
    ((rec.flowDuration ?? 0) >= 10000000 && (rec.synCount ?? 0) >= 2 && bps < 250 && (rec.dstPort === 80 || rec.dstPort === 443))
  ) {
    scores['DDoS / DoS Flood'] += 0.85;
    reasons.push(
      `High-rate or resource-exhaustion flow profile (pps=${pps.toFixed(1)}, bps=${bps.toFixed(0)}, fwd=${fwd}, bwd=${bwd})`
    );
  }

  // 4. PortScan indicators
  if (
    /(portscan|port scan|nmap|masscan|syn scan)/i.test(msg) ||
    ((rec.synCount ?? 0) >= 1 &&
      (rec.rstCount ?? 0) >= 1 &&
      fwd <= 3 &&
      bwd <= 2 &&
      (rec.avgPacketSize ?? 999) <= 75) ||
    (pps >= 400 && (rec.avgPacketSize ?? 999) <= 60 && fwd <= 2 && bwd <= 2)
  ) {
    scores.PortScan += 0.82;
    reasons.push(
      `Short SYN/RST probe signature (avg_pkt=${rec.avgPacketSize ?? 'N/A'}, SYN=${rec.synCount ?? 0}, RST=${rec.rstCount ?? 0})`
    );
  }

  // 5. Botnet / C2 indicators
  if (
    /(botnet|c2|command and control|beacon|ares|mirai|tor exit)/i.test(msg) ||
    (rec.dstPort !== undefined && [1960, 6667, 6697, 8081, 9001, 5555].includes(rec.dstPort))
  ) {
    scores['Botnet / C2'] += 0.78;
    reasons.push(`Outbound C2 / botnet port or beaconing signature (port=${rec.dstPort ?? 'N/A'})`);
  }

  // 6. Infiltration / Exploit indicators
  if (
    /(infiltration|heartbleed|meterpreter|reverse shell|mimikatz|ransomware|eternalblue|exploit)/i.test(msg) ||
    (rec.dstPort !== undefined && [4444, 1337, 31337, 445].includes(rec.dstPort) && (fwd >= 15 || bps > 50000))
  ) {
    scores['Infiltration / Exploit'] += 0.84;
    reasons.push(`Suspicious lateral/exploit channel indicator (port=${rec.dstPort ?? 'N/A'})`);
  }

  let bestCat: AttackCategory = 'BENIGN';
  let bestScore = scores.BENIGN;
  for (const [cat, sc] of Object.entries(scores) as Array<[AttackCategory, number]>) {
    if (sc > bestScore) {
      bestScore = sc;
      bestCat = cat;
    }
  }

  if (bestCat === 'BENIGN' && reasons.length === 0) {
    reasons.push('Telemetry within baseline thresholds; no attack signature matched');
  }

  const confidence = Number(Math.min(0.99, Math.max(0.5, bestScore)).toFixed(2));
  const severity: DetectedRecordPrediction['severity'] =
    bestCat === 'BENIGN'
      ? 'Low'
      : bestCat === 'PortScan'
        ? 'Medium'
        : bestCat === 'Infiltration / Exploit' || bestCat === 'DDoS / DoS Flood'
          ? 'Critical'
          : 'High';

  return {
    rowIndex: rec.rowIndex,
    predictedCategory: bestCat,
    confidence,
    severity,
    reasons,
    rawSummary: rec.rawSummary,
    groundTruthCategory: rec.groundTruthCategory,
  };
}

export function evaluateDetectionMetrics(
  predictions: DetectedRecordPrediction[]
): ClassificationEvaluation | null {
  const labeled = predictions.filter((p) => p.groundTruthCategory !== undefined);
  if (labeled.length === 0) return null;

  const labelSet = new Set<string>();
  for (const p of labeled) {
    labelSet.add(p.groundTruthCategory!);
    labelSet.add(p.predictedCategory);
  }
  const labels = Array.from(labelSet).sort();
  const idxMap = new Map(labels.map((l, i) => [l, i]));
  const n = labels.length;
  const cm: number[][] = Array.from({ length: n }, () => Array(n).fill(0));

  let correct = 0;
  for (const p of labeled) {
    const ti = idxMap.get(p.groundTruthCategory!)!;
    const pi = idxMap.get(p.predictedCategory)!;
    cm[ti][pi] += 1;
    if (ti === pi) correct += 1;
  }

  const perClass: PerClassMetrics[] = labels.map((label, i) => {
    const tp = cm[i][i];
    const fn = cm[i].reduce((sum, val, j) => (j !== i ? sum + val : sum), 0);
    const fp = cm.reduce((sum, row, r) => (r !== i ? sum + row[i] : sum), 0);
    const support = tp + fn;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      label,
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support,
    };
  });

  const activeClasses = perClass.filter((c) => c.support > 0);
  const denom = Math.max(1, activeClasses.length);
  const macroPrecision = Number(
    (activeClasses.reduce((s, c) => s + c.precision, 0) / denom).toFixed(4)
  );
  const macroRecall = Number(
    (activeClasses.reduce((s, c) => s + c.recall, 0) / denom).toFixed(4)
  );
  const macroF1 = Number(
    (activeClasses.reduce((s, c) => s + c.f1, 0) / denom).toFixed(4)
  );

  return {
    evaluatedCount: labeled.length,
    accuracy: Number((correct / labeled.length).toFixed(4)),
    macroPrecision,
    macroRecall,
    macroF1,
    perClass,
    labels,
    confusionMatrix: cm,
  };
}

export function analyzeSecurityRecords(records: ParsedSecurityRecord[]): IncidentDetectionFacts {
  const predictions = records.map(classifySecurityRecord);
  const categoryCounts: Record<string, number> = {};
  const portCounts = new Map<number, number>();
  const ipCounts = new Map<string, number>();
  const signalSet = new Set<string>();

  let maliciousRecords = 0;
  let benignRecords = 0;
  let peakPacketRate: number | null = null;
  let peakByteRate: number | null = null;
  const tcpFlagsTotal = { syn: 0, rst: 0, ack: 0, psh: 0 };

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const pred = predictions[i];
    categoryCounts[pred.predictedCategory] = (categoryCounts[pred.predictedCategory] ?? 0) + 1;
    if (pred.predictedCategory === 'BENIGN') {
      benignRecords++;
    } else {
      maliciousRecords++;
      pred.reasons.forEach((r) => signalSet.add(r));
    }

    if (rec.dstPort !== undefined) {
      portCounts.set(rec.dstPort, (portCounts.get(rec.dstPort) ?? 0) + 1);
    }
    if (rec.srcIp) {
      ipCounts.set(rec.srcIp, (ipCounts.get(rec.srcIp) ?? 0) + 1);
    }
    if (rec.flowPacketsPerSec !== undefined) {
      peakPacketRate =
        peakPacketRate === null
          ? rec.flowPacketsPerSec
          : Math.max(peakPacketRate, rec.flowPacketsPerSec);
    }
    if (rec.flowBytesPerSec !== undefined) {
      peakByteRate =
        peakByteRate === null ? rec.flowBytesPerSec : Math.max(peakByteRate, rec.flowBytesPerSec);
    }
    tcpFlagsTotal.syn += rec.synCount ?? 0;
    tcpFlagsTotal.rst += rec.rstCount ?? 0;
    tcpFlagsTotal.ack += rec.ackCount ?? 0;
    tcpFlagsTotal.psh += rec.pshCount ?? 0;
  }

  let topAttackCategory: AttackCategory = 'BENIGN';
  let topMaliciousCount = 0;
  for (const [cat, count] of Object.entries(categoryCounts)) {
    if (cat !== 'BENIGN' && count > topMaliciousCount) {
      topMaliciousCount = count;
      topAttackCategory = cat as AttackCategory;
    }
  }

  const severity: IncidentDetectionFacts['severity'] =
    maliciousRecords === 0
      ? 'Low'
      : topAttackCategory === 'DDoS / DoS Flood' || topAttackCategory === 'Infiltration / Exploit'
        ? 'Critical'
        : topAttackCategory === 'PortScan' && maliciousRecords < 10
          ? 'Medium'
          : 'High';

  const maliciousSamples = predictions
    .filter((p) => p.predictedCategory !== 'BENIGN')
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 8);

  const evidenceSamples =
    maliciousSamples.length > 0 ? maliciousSamples : predictions.slice(0, 5);

  return {
    totalRecords: records.length,
    maliciousRecords,
    benignRecords,
    topAttackCategory,
    severity,
    categoryCounts,
    observedDestinationPorts: Array.from(portCounts.entries())
      .map(([port, count]) => ({ port, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 8),
    observedSourceIps: Array.from(ipCounts.entries())
      .map(([ip, count]) => ({ ip, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 8),
    peakPacketRate: peakPacketRate !== null ? Number(peakPacketRate.toFixed(2)) : null,
    peakByteRate: peakByteRate !== null ? Number(peakByteRate.toFixed(2)) : null,
    tcpFlagsTotal,
    matchedSignals: Array.from(signalSet).slice(0, 8),
    evidenceSamples,
    classificationMetrics: evaluateDetectionMetrics(predictions),
  };
}
