import type { CyberAiExplanation } from '../types/studio.ts';
import type { IncidentDetectionFacts } from './cyberDetector.ts';

export const OFFICIAL_PROJECT_TITLE =
  'EFFICIENT LARGE LANGUAGE MODEL ADAPTATION USING PARAMETER-EFFICIENT FINE-TUNING AND LORA';

export function buildInvestigationPrompt(
  facts: IncidentDetectionFacts,
  sourceFilename: string
): string {
  const categorySummary = Object.entries(facts.categoryCounts)
    .map(([k, v]) => `${k}: ${v}`)
    .join(', ');
  const portsSummary =
    facts.observedDestinationPorts.length > 0
      ? facts.observedDestinationPorts.map((p) => `${p.port} (${p.count})`).join(', ')
      : 'None recorded';
  const ipsSummary =
    facts.observedSourceIps.length > 0
      ? facts.observedSourceIps.map((ip) => `${ip.ip} (${ip.count})`).join(', ')
      : 'None recorded';
  const evidenceLines = facts.evidenceSamples
    .slice(0, 4)
    .map(
      (e) =>
        `- Row ${e.rowIndex} [${e.predictedCategory}, conf=${e.confidence}]: ${e.rawSummary} (${e.reasons.join('; ')})`
    )
    .join('\n');

  return [
    `You are a SOC Cybersecurity Incident Investigation Assistant analyzing detected telemetry from "${sourceFilename}".`,
    `Rely ONLY on the measured Detected Facts below; do not invent extra IP addresses, ports, or packet counts.`,
    ``,
    `Detected Facts:`,
    `- Total records analyzed: ${facts.totalRecords}`,
    `- Malicious / anomalous records: ${facts.maliciousRecords} | Benign records: ${facts.benignRecords}`,
    `- Primary detected attack category: ${facts.topAttackCategory} (Severity: ${facts.severity})`,
    `- Category breakdown: ${categorySummary}`,
    `- Observed destination ports: ${portsSummary}`,
    `- Observed source IPs: ${ipsSummary}`,
    `- Peak flow rates: ${facts.peakPacketRate ?? 'N/A'} pkt/s, ${facts.peakByteRate ?? 'N/A'} B/s`,
    `- TCP flag totals: SYN=${facts.tcpFlagsTotal.syn}, RST=${facts.tcpFlagsTotal.rst}, ACK=${facts.tcpFlagsTotal.ack}, PSH=${facts.tcpFlagsTotal.psh}`,
    `- Matched detection signals: ${facts.matchedSignals.join('; ') || 'None'}`,
    `- Top evidence rows:\n${evidenceLines}`,
    ``,
    `Provide a concise, structured incident response with three labeled headings:`,
    `1. AI-Generated Hypotheses (root cause & likely attacker objective based on the facts above)`,
    `2. Investigation & Triage Steps (concrete analyst verification checks)`,
    `3. Containment & Remediation Recommendations (prioritized defensive actions)`,
  ].join('\n');
}

export function buildInvestigationMarkdownReport(params: {
  id: string;
  title: string;
  sourceFilename: string;
  createdAt: string;
  modelId: string | null;
  adapterId: string | null;
  facts: IncidentDetectionFacts;
  ai: CyberAiExplanation;
}): string {
  const { id, title, sourceFilename, createdAt, modelId, adapterId, facts, ai } = params;
  const lines: string[] = [
    `# Cybersecurity Incident Investigation Report`,
    `**Project Title:** ${OFFICIAL_PROJECT_TITLE}`,
    `**Application Use Case:** AI-Based Cybersecurity Incident Investigation Assistant`,
    ``,
    `- **Report ID:** \`${id}\``,
    `- **Incident Title:** ${title}`,
    `- **Source Input:** \`${sourceFilename}\``,
    `- **Generated At:** ${createdAt}`,
    `- **Detection Summary:** **${facts.topAttackCategory}** · Severity: **${facts.severity}**`,
    `- **Fine-Tuned Model:** ${modelId ? `\`${modelId}\`` : 'N/A'}`,
    `- **LoRA Adapter:** ${adapterId ? `\`${adapterId}\`` : 'None loaded'}`,
    ``,
    `---`,
    ``,
    `## 1. Detected Facts (Deterministic Detection Model — Measured Telemetry)`,
    ``,
    `| Metric | Measured Value |`,
    `| --- | --- |`,
    `| Total Records Analyzed | ${facts.totalRecords} |`,
    `| Malicious / Anomalous Records | ${facts.maliciousRecords} |`,
    `| Benign Records | ${facts.benignRecords} |`,
    `| Primary Detected Category | ${facts.topAttackCategory} |`,
    `| Assessed Severity | ${facts.severity} |`,
    `| Peak Packet Rate | ${facts.peakPacketRate !== null ? `${facts.peakPacketRate} pkt/s` : 'N/A'} |`,
    `| Peak Byte Rate | ${facts.peakByteRate !== null ? `${facts.peakByteRate} B/s` : 'N/A'} |`,
    `| TCP Flags (SYN / RST / ACK / PSH) | ${facts.tcpFlagsTotal.syn} / ${facts.tcpFlagsTotal.rst} / ${facts.tcpFlagsTotal.ack} / ${facts.tcpFlagsTotal.psh} |`,
    ``,
    `### Category Counts`,
    ...Object.entries(facts.categoryCounts).map(([cat, cnt]) => `- **${cat}**: ${cnt}`),
    ``,
    `### Matched Detection Signals`,
    ...(facts.matchedSignals.length > 0
      ? facts.matchedSignals.map((s) => `- ${s}`)
      : ['- No attack signature matched.']),
    ``,
    `### Top Observed Evidence Rows`,
    ...facts.evidenceSamples.map(
      (e) =>
        `- **Row ${e.rowIndex}** (${e.predictedCategory}, confidence ${e.confidence}, severity ${e.severity}): \`${e.rawSummary}\` — ${e.reasons.join('; ')}`
    ),
  ];

  if (facts.classificationMetrics) {
    const cm = facts.classificationMetrics;
    lines.push(
      ``,
      `---`,
      ``,
      `## 2. Detection Classification Metrics (Measured Against Ground-Truth Labels)`,
      ``,
      `- **Evaluated Rows:** ${cm.evaluatedCount}`,
      `- **Accuracy:** ${(cm.accuracy * 100).toFixed(2)}%`,
      `- **Macro Precision:** ${(cm.macroPrecision * 100).toFixed(2)}%`,
      `- **Macro Recall:** ${(cm.macroRecall * 100).toFixed(2)}%`,
      `- **Macro F1:** ${(cm.macroF1 * 100).toFixed(2)}%`,
      ``,
      `| Class | Precision | Recall | F1 | Support |`,
      `| --- | ---: | ---: | ---: | ---: |`,
      ...cm.perClass.map(
        (c) =>
          `| ${c.label} | ${(c.precision * 100).toFixed(1)}% | ${(c.recall * 100).toFixed(1)}% | ${(c.f1 * 100).toFixed(1)}% | ${c.support} |`
      )
    );
  }

  lines.push(
    ``,
    `---`,
    ``,
    `## ${facts.classificationMetrics ? '3' : '2'}. AI-Generated Hypotheses, Investigation Steps & Recommendations`,
    `_Notice: Statements below are generated by the fine-tuned LLM from the detected facts above and should be verified by a human analyst._`,
    ``
  );

  if (ai.available && ai.tunedExplanation) {
    lines.push(`### Fine-Tuned LoRA Assistant (${modelId ?? 'Qwen'})`, ``, ai.tunedExplanation, ``);
    if (ai.baseComparison) {
      lines.push(`### Base Model Comparison (${modelId ?? 'Qwen'}, No LoRA)`, ``, ai.baseComparison, ``);
    }
  } else {
    lines.push(`**AI Explanation Unavailable:** ${ai.error ?? 'No live GPU worker or LoRA adapter connected.'}`, ``);
  }

  return lines.join('\n');
}
