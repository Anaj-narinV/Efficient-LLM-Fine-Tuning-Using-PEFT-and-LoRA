import assert from 'node:assert/strict';
import {
  convertCicRowsToTasks,
  convertSecurityLogObjectsToTasks,
  isSecurityLogObject,
} from '../src/lib/cyberDataset.ts';
import { splitTrainValTest } from '../src/lib/datasetParser.ts';
import { filterTasks } from '../src/lib/prepareData.ts';

function wordCount(text: string): number {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

// 1. Exact 15-column cleaned_cybersecurity_incidents.csv schema
const incidentRows: Array<Record<string, unknown>> = [
  {
    attack_type: 'DDoS',
    target_system: 'Web Server',
    outcome: 'Blocked',
    timestamp: '2025-01-12 08:15:00',
    attacker_ip: '203.0.113.10',
    target_ip: '198.51.100.20',
    data_compromised_gb: '0.0',
    attack_duration_min: '18',
    security_tools_used: 'WAF',
    user_role: 'External',
    location: 'Frankfurt',
    attack_severity: 'High',
    industry: 'Finance',
    response_time_min: '4',
    mitigation_method: 'Rate Limiting',
  },
  {
    attack_type: 'Phishing',
    target_system: 'Email Gateway',
    outcome: 'Mitigated',
    timestamp: '2025-01-12 09:20:00',
    attacker_ip: '203.0.113.44',
    target_ip: '198.51.100.12',
    data_compromised_gb: '1.2',
    attack_duration_min: '42',
    security_tools_used: 'SIEM',
    user_role: 'Employee',
    location: 'London',
    attack_severity: 'Medium',
    industry: 'Healthcare',
    response_time_min: '11',
    mitigation_method: 'Credential Reset',
  },
  {
    attack_type: 'Ransomware',
    target_system: 'File Server',
    outcome: 'Contained',
    timestamp: '2025-01-12 10:05:00',
    attacker_ip: '203.0.113.99',
    target_ip: '198.51.100.55',
    data_compromised_gb: '12.5',
    attack_duration_min: '95',
    security_tools_used: 'EDR',
    user_role: 'Admin',
    location: 'Singapore',
    attack_severity: 'Critical',
    industry: 'Manufacturing',
    response_time_min: '22',
    mitigation_method: 'Host Isolation',
  },
  {
    attack_type: 'SQL Injection',
    target_system: 'Customer DB',
    outcome: 'Blocked',
    timestamp: '2025-01-12 11:30:00',
    attacker_ip: '203.0.113.71',
    target_ip: '198.51.100.88',
    data_compromised_gb: 'NaN',
    attack_duration_min: 'Infinity',
    security_tools_used: 'WAF',
    user_role: 'External',
    location: 'Tokyo',
    attack_severity: 'High',
    industry: 'Retail',
    response_time_min: '6',
    mitigation_method: 'Parameterized Queries',
  },
  {
    attack_type: 'Brute Force',
    target_system: 'SSH Bastion',
    outcome: 'Blocked',
    timestamp: '2025-01-12 12:45:00',
    attacker_ip: '203.0.113.15',
    target_ip: '198.51.100.3',
    data_compromised_gb: '0.0',
    attack_duration_min: '33',
    security_tools_used: 'Firewall',
    user_role: 'External',
    location: 'New York',
    attack_severity: 'Medium',
    industry: 'Education',
    response_time_min: '8',
    mitigation_method: 'IP Blocklist',
  },
  {
    attack_type: 'Malware',
    target_system: 'Workstation',
    outcome: 'Quarantined',
    timestamp: '2025-01-12 13:10:00',
    attacker_ip: '203.0.113.28',
    target_ip: '198.51.100.77',
    data_compromised_gb: '0.4',
    attack_duration_min: '12',
    security_tools_used: 'EDR',
    user_role: 'Contractor',
    location: 'Toronto',
    attack_severity: 'High',
    industry: 'Energy',
    response_time_min: '5',
    mitigation_method: 'Endpoint Quarantine',
  },
  {
    attack_type: 'Port Scan',
    target_system: 'Edge Router',
    outcome: 'Detected',
    timestamp: '2025-01-12 14:00:00',
    attacker_ip: '203.0.113.63',
    target_ip: '198.51.100.1',
    data_compromised_gb: '0.0',
    attack_duration_min: '7',
    security_tools_used: 'IDS',
    user_role: 'External',
    location: 'Sydney',
    attack_severity: 'Low',
    industry: 'Telecom',
    response_time_min: '3',
    mitigation_method: 'ACL Update',
  },
  {
    attack_type: 'DDoS',
    target_system: 'API Gateway',
    outcome: 'Mitigated',
    timestamp: '2025-01-12 15:25:00',
    attacker_ip: '203.0.113.105',
    target_ip: '198.51.100.40',
    data_compromised_gb: '0.0',
    attack_duration_min: '29',
    security_tools_used: 'CDN',
    user_role: 'External',
    location: 'Paris',
    attack_severity: 'High',
    industry: 'Finance',
    response_time_min: '5',
    mitigation_method: 'Traffic Scrubbing',
  },
  // Malformed row: missing label, explanation, and mitigation
  {
    target_system: 'Unknown',
    timestamp: '2025-01-12 16:00:00',
    attacker_ip: '203.0.113.200',
  },
  // Malformed row: fewer than 2 telemetry fields
  {
    attack_type: 'DDoS',
    timestamp: '2025-01-12 16:05:00',
    mitigation_method: 'Rate Limiting',
  },
];

assert.equal(isSecurityLogObject(incidentRows[0]), true, 'Incident row must be detected as security_logs');

const converted = convertSecurityLogObjectsToTasks(incidentRows);
assert.equal(converted.tasks.length, 8, 'Expected 8 valid rows and 2 dropped malformed rows');
assert.equal(converted.metadata.droppedMalformedRows, 2, 'Expected 2 droppedMalformedRows');
assert.equal(converted.metadata.cleanedNumericAnomalies, 2, 'Expected NaN and Infinity to be counted');

// Verify groundedness and no target/label leakage into input
for (let i = 0; i < converted.tasks.length; i++) {
  const task = converted.tasks[i];
  const src = incidentRows[i];
  assert.ok(wordCount(task.instruction) >= 3, 'Instruction must have >= 3 words');
  assert.ok(wordCount(task.response) >= 3, 'Response must have >= 3 words');
  assert.equal(task.input.includes('attack_type='), false, 'attack_type must not leak into input');
  assert.equal(task.input.includes('mitigation_method='), false, 'mitigation_method must not leak into input');
  assert.ok(task.response.includes(String(src.attack_type)), 'Response must cite actual attack_type');
  assert.ok(task.response.includes(String(src.mitigation_method)), 'Response must cite actual mitigation_method');
  assert.ok(task.response.includes(String(src.target_system)), 'Response must cite actual target_system');
  assert.equal(task.response.includes('NaN'), false, 'NaN must be cleaned out of response');
  assert.equal(task.response.includes('Infinity'), false, 'Infinity must be cleaned out of response');
  assert.equal(task.input.includes('NaN'), false, 'NaN must be cleaned out of input');
  assert.equal(task.input.includes('Infinity'), false, 'Infinity must be cleaned out of input');
}

// 2. Quality filtering must keep valid distinct examples and still reject bad rows
const { kept, report } = filterTasks([
  ...converted.tasks,
  converted.tasks[0], // duplicate
  { instruction: 'Hi', input: 'x=1', response: 'Valid response with enough words.' }, // instruction too short
  { instruction: 'Analyze this record carefully please.', input: 'x=1', response: 'Short' }, // response too short
  { instruction: 'Analyze this record carefully please.', input: 'x=1', response: 'Analyze this record carefully please.' }, // echo
  { instruction: 'Analyze this record carefully please.', input: 'x=1', response: 'alert alert alert alert' }, // degenerate
]);

assert.equal(report.kept_rows, 8);
assert.equal(report.duplicate, 1);
assert.equal(report.instruction_too_short, 1);
assert.equal(report.response_too_short, 1);
assert.equal(report.response_echoes_instruction, 1);
assert.equal(report.response_degenerate, 1);

// 3. Train/Validation/Test split verification
const split = splitTrainValTest(kept, { trainPct: 70, valPct: 15, testPct: 15 }, 42);
assert.equal(split.train.length + split.val.length + split.test.length, kept.length);
assert.ok(split.train.length >= 1 && split.val.length >= 1 && split.test.length >= 1);

// 4. Classic security_logs schema still works
const classicLogs = convertSecurityLogObjectsToTasks([
  {
    timestamp: '2025-01-01T00:00:00Z',
    src_ip: '10.0.0.5',
    dst_ip: '10.0.0.10',
    dst_port: '22',
    protocol: 'TCP',
    message: 'Multiple failed SSH logins',
    label: 'Brute Force',
  },
]);
assert.equal(classicLogs.tasks.length, 1);
assert.ok(classicLogs.tasks[0].input.includes('src_ip=10.0.0.5'));
assert.ok(classicLogs.tasks[0].response.includes('Brute Force'));

// 5. CIC-IDS2017 flow schema still works
const cic = convertCicRowsToTasks(
  ['Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Flow Bytes/s', 'Flow Packets/s', 'SYN Flag Count', 'RST Flag Count', 'Label'],
  [['80', '12000', '14', '5000', '1200', '1', '0', 'DDoS']]
);
assert.equal(cic.tasks.length, 1);
assert.ok(cic.tasks[0].response.includes('DDoS'));

console.log('ALL CYBER CONVERSION TESTS PASSED');
console.log('Sample converted task:', JSON.stringify(converted.tasks[0], null, 2));
console.log('Filter report:', JSON.stringify(report));
console.log('Split counts:', { train: split.train.length, val: split.val.length, test: split.test.length });
