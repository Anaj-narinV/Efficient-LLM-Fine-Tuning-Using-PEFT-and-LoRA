import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Server, Sliders } from 'lucide-react';
import type { TrainingConfigInput, WorkerStatusSummary } from '../types/studio.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

interface AdvancedSettingsViewProps {
  defaults: TrainingConfigInput;
  workerStatus: WorkerStatusSummary;
  onSaveDefaults: (cfg: TrainingConfigInput) => Promise<void>;
}

export function AdvancedSettingsView({
  defaults,
  workerStatus,
  onSaveDefaults,
}: AdvancedSettingsViewProps) {
  const [form, setForm] = useState<TrainingConfigInput>(defaults);
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    setForm(defaults);
  }, [defaults]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setSavedMsg(false);
    setSaveError(null);
    try {
      await onSaveDefaults(form);
      setSavedMsg(true);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Failed to save default settings');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="max-w-5xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-50 tracking-tight">Advanced Settings</h2>
        <p className="text-xs text-slate-400 mt-0.5">
          Configure default LoRA parameters for new projects and verify external cloud GPU worker connectivity.
        </p>
      </div>

      <section className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2.5">
          <span className="w-8 h-8 rounded-lg bg-indigo-500/10 border border-indigo-400/20 flex items-center justify-center text-indigo-300">
            <Server className="w-4 h-4" />
          </span>
          <h3 className="text-sm font-semibold text-slate-100">
            External Cloud GPU Worker &amp; Backend Connections
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="glass-subsurface rounded-xl p-4 space-y-1.5">
            <div className="text-slate-400">Training GPU Worker</div>
            <div
              className={`font-semibold ${
                workerStatus.gpuWorkerReachable ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {workerStatus.gpuWorkerReachable
                ? `Connected (${workerStatus.gpuWorkerUrlMasked})`
                : workerStatus.gpuWorkerConfigured
                  ? 'Configured (Not reachable)'
                  : 'Not connected'}
            </div>
            <p className="text-slate-400 leading-relaxed">
              Set <span className="font-mono text-slate-200">GPU_WORKER_URL</span> on the server to run real Qwen 2.5 LoRA training on a CUDA GPU.
            </p>
          </div>

          <div className="glass-subsurface rounded-xl p-4 space-y-1.5">
            <div className="text-slate-400">Playground Inference</div>
            <div
              className={`font-semibold ${
                workerStatus.inferenceConfigured ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {workerStatus.inferenceConfigured ? 'Endpoint configured' : 'Not connected'}
            </div>
            <p className="text-slate-400 leading-relaxed">
              Uses <span className="font-mono text-slate-200">GPU_WORKER_URL</span> or{' '}
              <span className="font-mono text-slate-200">INFERENCE_BASE_URL</span> for live prompt generation.
            </p>
          </div>

          <div className="glass-subsurface rounded-xl p-4 space-y-1.5">
            <div className="text-slate-400">LLM Evaluation Judge</div>
            <div
              className={`font-semibold ${
                workerStatus.judgeConfigured ? 'text-emerald-400' : 'text-slate-300'
              }`}
            >
              {workerStatus.judgeConfigured ? 'Configured' : 'Optional (not set)'}
            </div>
            <p className="text-slate-400 leading-relaxed">
              Set <span className="font-mono text-slate-200">JUDGE_API_KEY</span> to enable pairwise automated judge scoring.
            </p>
          </div>
        </div>
      </section>

      <form onSubmit={handleSubmit} className="glass-panel rounded-2xl p-6 space-y-6">
        <div className="flex items-center gap-2.5">
          <span className="w-8 h-8 rounded-lg bg-violet-500/10 border border-violet-400/20 flex items-center justify-center text-violet-300">
            <Sliders className="w-4 h-4" />
          </span>
          <h3 className="text-sm font-semibold text-slate-100">
            Default LoRA &amp; Training Hyperparameters
          </h3>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-sm">
          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              LoRA Rank
              <InfoTooltip
                label="LoRA Rank"
                explanation="Size of the trainable adapter matrices. 16 balances expressiveness and memory efficiency."
              />
            </span>
            <input
              type="number"
              min={4}
              max={128}
              value={form.loraR}
              onChange={(e) => setForm({ ...form, loraR: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              LoRA Alpha
              <InfoTooltip
                label="LoRA Alpha"
                explanation="Scaling factor applied to adapter updates. Commonly set to 2x LoRA Rank."
              />
            </span>
            <input
              type="number"
              min={4}
              max={256}
              value={form.loraAlpha}
              onChange={(e) => setForm({ ...form, loraAlpha: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              LoRA Dropout
              <InfoTooltip
                label="LoRA Dropout"
                explanation="Regularization rate on adapter layers (0.05 = 5% dropout)."
              />
            </span>
            <input
              type="number"
              step="0.01"
              min={0}
              max={0.5}
              value={form.loraDropout}
              onChange={(e) => setForm({ ...form, loraDropout: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Learning Rate
              <InfoTooltip
                label="Learning Rate"
                explanation="Optimizer step size. 0.0002 is standard for Qwen LoRA fine-tuning."
              />
            </span>
            <input
              type="number"
              step="0.00005"
              min={0.000001}
              max={0.01}
              value={form.lr}
              onChange={(e) => setForm({ ...form, lr: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Epochs
              <InfoTooltip
                label="Epochs"
                explanation="Number of complete passes through your training dataset."
              />
            </span>
            <input
              type="number"
              min={1}
              max={20}
              value={form.epochs}
              onChange={(e) => setForm({ ...form, epochs: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Batch Size
              <InfoTooltip
                label="Batch Size"
                explanation="Examples processed per device step before gradient accumulation."
              />
            </span>
            <input
              type="number"
              min={1}
              max={32}
              value={form.batchSize}
              onChange={(e) => setForm({ ...form, batchSize: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Sequence Length
              <InfoTooltip
                label="Sequence Length"
                explanation="Maximum token window per training example (1024 recommended)."
              />
            </span>
            <input
              type="number"
              min={128}
              max={4096}
              step={128}
              value={form.maxSeqLength}
              onChange={(e) => setForm({ ...form, maxSeqLength: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Gradient Accumulation
              <InfoTooltip
                label="Gradient Accumulation"
                explanation="Micro-batches averaged per optimizer update (batchSize × gradAccum = effective batch)."
              />
            </span>
            <input
              type="number"
              min={1}
              max={64}
              value={form.gradAccum}
              onChange={(e) => setForm({ ...form, gradAccum: Number(e.target.value) })}
              className="input-dark w-full rounded-lg px-3 py-2 text-sm font-mono tabular-nums"
            />
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Precision
              <InfoTooltip
                label="Precision"
                explanation="Numerical format used during training (bf16 recommended for modern GPUs)."
              />
            </span>
            <select
              value={form.precision}
              onChange={(e) =>
                setForm({
                  ...form,
                  precision: e.target.value as TrainingConfigInput['precision'],
                })
              }
              className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
            >
              <option value="bf16">bfloat16 (bf16)</option>
              <option value="fp16">float16 (fp16)</option>
              <option value="fp32">float32 (fp32)</option>
            </select>
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Quantization
              <InfoTooltip
                label="Quantization"
                explanation="Compresses base model weights to reduce GPU VRAM usage (4-bit NF4 recommended for QLoRA)."
              />
            </span>
            <select
              value={form.quantization}
              onChange={(e) =>
                setForm({
                  ...form,
                  quantization: e.target.value as TrainingConfigInput['quantization'],
                })
              }
              className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
            >
              <option value="4bit-nf4">4-bit NF4 (QLoRA)</option>
              <option value="8bit">8-bit</option>
              <option value="none">None (Full precision LoRA)</option>
            </select>
          </label>

          <label className="space-y-1.5">
            <span className="text-xs font-medium text-slate-300 flex items-center">
              Prompt Template
              <InfoTooltip
                label="Prompt Template"
                explanation="Formatting wrapper applied consistently during training and inference (ChatML recommended for Qwen 2.5)."
              />
            </span>
            <select
              value={form.promptTemplate}
              onChange={(e) =>
                setForm({
                  ...form,
                  promptTemplate: e.target.value as TrainingConfigInput['promptTemplate'],
                })
              }
              className="input-dark w-full rounded-lg px-3 py-2 text-sm cursor-pointer"
            >
              <option value="chatml">ChatML (Qwen 2.5 default)</option>
              <option value="alpaca">Alpaca</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-slate-800/70">
          {saveError ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-rose-400">
              <AlertCircle className="w-4 h-4 shrink-0" />
              {saveError}
            </span>
          ) : savedMsg ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-400">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              Default settings saved
            </span>
          ) : (
            <span className="text-xs text-slate-400">
              Applied automatically to newly created projects
            </span>
          )}
          <button
            type="submit"
            disabled={saving}
            className="btn-primary disabled:opacity-50 text-xs font-medium px-5 py-2 rounded-lg cursor-pointer whitespace-nowrap"
          >
            {saving ? 'Saving…' : 'Save Defaults'}
          </button>
        </div>
      </form>
    </div>
  );
}
