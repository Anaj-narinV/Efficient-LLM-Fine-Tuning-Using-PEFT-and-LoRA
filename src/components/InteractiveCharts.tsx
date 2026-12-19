import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';

export interface StepPoint {
  step: number;
  loss: number;
}

interface LossLineChartProps {
  id: string;
  trainSeries: StepPoint[];
  smoothedSeries?: StepPoint[];
  valSeries?: StepPoint[];
  epochs?: number;
  showMovingAvg?: boolean;
  height?: number;
}

export function LossLineChart({
  id,
  trainSeries,
  smoothedSeries = [],
  valSeries = [],
  epochs = 1,
  showMovingAvg = true,
  height = 240,
}: LossLineChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [zoomPct, setZoomPct] = useState<[number, number]>([0, 100]);

  const { visibleTrain, visibleSmooth, visibleVal, minVal, maxVal } = useMemo(() => {
    const startIdx = Math.floor((zoomPct[0] / 100) * Math.max(0, trainSeries.length - 2));
    const endIdx = Math.max(
      startIdx + 2,
      Math.ceil((zoomPct[1] / 100) * trainSeries.length)
    );
    const vTrain = trainSeries.slice(startIdx, endIdx);
    const vSmooth = smoothedSeries.slice(startIdx, endIdx);
    const stepMin = vTrain[0]?.step ?? 0;
    const stepMax = vTrain[vTrain.length - 1]?.step ?? 0;
    const vVal = valSeries.filter((p) => p.step >= stepMin && p.step <= stepMax);
    const allLosses = [
      ...vTrain.map((p) => p.loss),
      ...(showMovingAvg ? vSmooth.map((p) => p.loss) : []),
      ...vVal.map((p) => p.loss),
    ];
    const lo = allLosses.length > 0 ? Math.min(...allLosses) : 0;
    const hi = allLosses.length > 0 ? Math.max(...allLosses) : 1;
    const pad = Math.max(0.05, (hi - lo) * 0.12);
    return {
      visibleTrain: vTrain,
      visibleSmooth: vSmooth,
      visibleVal: vVal,
      minVal: Math.max(0, lo - pad),
      maxVal: hi + pad,
    };
  }, [trainSeries, smoothedSeries, valSeries, showMovingAvg, zoomPct]);

  if (visibleTrain.length < 2) {
    return (
      <div className="py-12 text-center border border-dashed border-slate-700/70 rounded-xl text-xs text-slate-400">
        Not enough step loss points to render a curve.
      </div>
    );
  }

  const width = 680;
  const padL = 48;
  const padR = 18;
  const padT = 18;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const ySpan = Math.max(0.001, maxVal - minVal);
  const stepMin = visibleTrain[0].step;
  const stepMax = visibleTrain[visibleTrain.length - 1].step;
  const xSpan = Math.max(1, stepMax - stepMin);

  const mapX = (step: number) => padL + ((step - stepMin) / xSpan) * plotW;
  const mapY = (loss: number) => padT + plotH - ((loss - minVal) / ySpan) * plotH;

  const trainPath = visibleTrain
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.step).toFixed(1)},${mapY(p.loss).toFixed(1)}`)
    .join(' ');
  const trainArea = `${trainPath} L${mapX(visibleTrain[visibleTrain.length - 1].step).toFixed(1)},${(padT + plotH).toFixed(1)} L${mapX(visibleTrain[0].step).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

  const smoothPath =
    showMovingAvg && visibleSmooth.length >= 2
      ? visibleSmooth
          .map(
            (p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.step).toFixed(1)},${mapY(p.loss).toFixed(1)}`
          )
          .join(' ')
      : '';

  const valPath =
    visibleVal.length >= 2
      ? visibleVal
          .map(
            (p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.step).toFixed(1)},${mapY(p.loss).toFixed(1)}`
          )
          .join(' ')
      : '';

  const activePoint =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < visibleTrain.length
      ? visibleTrain[hoverIdx]
      : null;
  const activeSmooth =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < visibleSmooth.length
      ? visibleSmooth[hoverIdx]
      : null;

  const epochMarkers: number[] = [];
  if (epochs > 1 && trainSeries.length >= epochs) {
    const fullMin = trainSeries[0].step;
    const fullMax = trainSeries[trainSeries.length - 1].step;
    for (let e = 1; e < epochs; e += 1) {
      const s = fullMin + ((fullMax - fullMin) * e) / epochs;
      if (s > stepMin && s < stepMax) epochMarkers.push(s);
    }
  }

  return (
    <div className="space-y-3">
      <div className="relative glass-subsurface rounded-xl p-3">
        <svg
          key={`${id}-${zoomPct[0]}-${zoomPct[1]}`}
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto touch-none select-none"
          role="img"
          aria-label="Interactive training loss curve"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width;
            const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
            const idx = Math.round(ratio * (visibleTrain.length - 1));
            setHoverIdx(idx);
          }}
        >
          <defs>
            <linearGradient id={`grad-train-${id}`} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#6366F1" />
              <stop offset="100%" stopColor="#8B5CF6" />
            </linearGradient>
            <linearGradient id={`grad-area-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#6366F1" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#6366F1" stopOpacity="0.0" />
            </linearGradient>
            <linearGradient id={`grad-smooth-${id}`} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#38BDF8" />
              <stop offset="100%" stopColor="#A78BFA" />
            </linearGradient>
          </defs>

          {/* Horizontal Y gridlines */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const y = padT + t * plotH;
            const labelVal = maxVal - t * ySpan;
            return (
              <g key={t}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="rgba(148,163,184,0.12)"
                  strokeWidth="1"
                  strokeDasharray={t === 1 ? undefined : '4 4'}
                />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="#94A3B8"
                  fontSize="10"
                  fontFamily="JetBrains Mono"
                >
                  {labelVal.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Epoch boundaries */}
          {epochMarkers.map((s, idx) => {
            const x = mapX(s);
            return (
              <g key={idx}>
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={padT + plotH}
                  stroke="rgba(167,139,250,0.28)"
                  strokeWidth="1"
                  strokeDasharray="3 4"
                />
                <text
                  x={x + 4}
                  y={padT + 10}
                  fill="#C4B5FD"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono"
                >
                  E{idx + 2}
                </text>
              </g>
            );
          })}

          {/* Train area + raw curve */}
          <path d={trainArea} fill={`url(#grad-area-${id})`} className="chart-area-animate" />
          <path
            d={trainPath}
            fill="none"
            stroke={`url(#grad-train-${id})`}
            strokeWidth={showMovingAvg ? '1.6' : '2.4'}
            strokeOpacity={showMovingAvg ? 0.55 : 1}
            strokeLinecap="round"
            strokeLinejoin="round"
            pathLength={1}
            className="chart-line-animate"
          />

          {/* Smoothed moving average */}
          {smoothPath && (
            <path
              d={smoothPath}
              fill="none"
              stroke={`url(#grad-smooth-${id})`}
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              pathLength={1}
              className="chart-line-animate"
            />
          )}

          {/* Optional validation curve */}
          {valPath && (
            <path
              d={valPath}
              fill="none"
              stroke="#34D399"
              strokeWidth="2.2"
              strokeDasharray="5 3"
              strokeLinecap="round"
              pathLength={1}
              className="chart-line-animate"
            />
          )}

          {/* X Axis labels */}
          <text
            x={padL}
            y={height - 6}
            fill="#94A3B8"
            fontSize="10"
            fontFamily="JetBrains Mono"
          >
            Step {stepMin}
          </text>
          <text
            x={width - padR}
            y={height - 6}
            textAnchor="end"
            fill="#94A3B8"
            fontSize="10"
            fontFamily="JetBrains Mono"
          >
            Step {stepMax}
          </text>

          {/* Interactive crosshair */}
          {activePoint && (
            <g>
              <line
                x1={mapX(activePoint.step)}
                y1={padT}
                x2={mapX(activePoint.step)}
                y2={padT + plotH}
                stroke="rgba(165,180,252,0.5)"
                strokeWidth="1"
              />
              <circle
                cx={mapX(activePoint.step)}
                cy={mapY(activePoint.loss)}
                r="4.5"
                fill="#6366F1"
                stroke="#EEF2FF"
                strokeWidth="1.5"
              />
              {showMovingAvg && activeSmooth && (
                <circle
                  cx={mapX(activeSmooth.step)}
                  cy={mapY(activeSmooth.loss)}
                  r="4"
                  fill="#38BDF8"
                  stroke="#F0F9FF"
                  strokeWidth="1.5"
                />
              )}
            </g>
          )}
        </svg>

        {/* Interactive Tooltip */}
        {activePoint && (
          <div
            className="pointer-events-none absolute top-4 right-4 rounded-lg bg-[#0B1120]/95 border border-indigo-400/35 px-3 py-2 text-[11px] font-mono tabular-nums shadow-xl backdrop-blur-md space-y-0.5"
          >
            <div className="text-slate-300 font-semibold">Step {activePoint.step}</div>
            <div className="text-indigo-300">Train loss: {activePoint.loss.toFixed(4)}</div>
            {showMovingAvg && activeSmooth && (
              <div className="text-sky-300">5-step avg: {activeSmooth.loss.toFixed(4)}</div>
            )}
          </div>
        )}
      </div>

      {/* Legend + Range Zoom Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-400">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 rounded bg-indigo-400" />
            Train loss
          </span>
          {showMovingAvg && smoothedSeries.length > 0 && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 rounded bg-sky-400" />
              5-step moving avg
            </span>
          )}
          {valSeries.length >= 2 && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 rounded bg-emerald-400" />
              Validation loss
            </span>
          )}
        </div>

        {trainSeries.length > 10 && (
          <div className="flex items-center gap-2">
            <span>Range</span>
            <button
              type="button"
              onClick={() => setZoomPct([0, 100])}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                zoomPct[0] === 0 && zoomPct[1] === 100
                  ? 'bg-indigo-500/25 text-indigo-200'
                  : 'hover:text-slate-200'
              }`}
            >
              All
            </button>
            <button
              type="button"
              onClick={() => setZoomPct([0, 50])}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                zoomPct[0] === 0 && zoomPct[1] === 50
                  ? 'bg-indigo-500/25 text-indigo-200'
                  : 'hover:text-slate-200'
              }`}
            >
              First half
            </button>
            <button
              type="button"
              onClick={() => setZoomPct([50, 100])}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                zoomPct[0] === 50 && zoomPct[1] === 100
                  ? 'bg-indigo-500/25 text-indigo-200'
                  : 'hover:text-slate-200'
              }`}
            >
              Last half
            </button>
            <button
              type="button"
              onClick={() => setZoomPct([75, 100])}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                zoomPct[0] === 75 && zoomPct[1] === 100
                  ? 'bg-indigo-500/25 text-indigo-200'
                  : 'hover:text-slate-200'
              }`}
            >
              Final 25%
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

interface ComparisonItem {
  label: string;
  baseValue: number;
  tunedValue: number;
  unit?: string;
  lowerIsBetter?: boolean;
}

export function GroupedComparisonBarChart({ items }: { items: ComparisonItem[] }) {
  const [hovered, setHovered] = useState<string | null>(null);
  const maxVal = Math.max(
    0.001,
    ...items.flatMap((i) => [i.baseValue, i.tunedValue])
  );

  return (
    <div className="space-y-4">
      {items.map((item, idx) => {
        const basePct = (item.baseValue / maxVal) * 100;
        const tunedPct = (item.tunedValue / maxVal) * 100;
        const delta = item.baseValue > 0 ? ((item.tunedValue - item.baseValue) / item.baseValue) * 100 : 0;
        const improved = item.lowerIsBetter ? item.tunedValue < item.baseValue : item.tunedValue > item.baseValue;
        const isHovered = hovered === item.label;

        return (
          <div
            key={item.label}
            onMouseEnter={() => setHovered(item.label)}
            onMouseLeave={() => setHovered(null)}
            className={`glass-subsurface rounded-xl p-4 space-y-2.5 transition-colors ${
              isHovered ? 'border-indigo-400/35' : ''
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-200">{item.label}</span>
              <span
                className={`font-mono tabular-nums ${
                  improved ? 'text-emerald-300' : 'text-amber-300'
                }`}
              >
                {delta >= 0 ? '+' : ''}
                {delta.toFixed(1)}% vs base
              </span>
            </div>

            <div className="space-y-2 text-[11px] font-mono tabular-nums">
              <div className="grid grid-cols-[72px_1fr_56px] items-center gap-2.5">
                <span className="text-slate-400">Base</span>
                <div className="h-2.5 bg-slate-800/90 rounded-full overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.max(2, basePct)}%` }}
                    transition={{ duration: 0.7, delay: idx * 0.08, ease: [0.16, 1, 0.3, 1] }}
                    className="h-full rounded-full bg-slate-500/80"
                  />
                </div>
                <span className="text-right text-slate-300">
                  {item.baseValue.toFixed(2)}
                  {item.unit ?? ''}
                </span>
              </div>

              <div className="grid grid-cols-[72px_1fr_56px] items-center gap-2.5">
                <span className="text-indigo-300">Fine-tuned</span>
                <div className="h-2.5 bg-slate-800/90 rounded-full overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.max(2, tunedPct)}%` }}
                    transition={{ duration: 0.85, delay: idx * 0.08 + 0.06, ease: [0.16, 1, 0.3, 1] }}
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-400"
                  />
                </div>
                <span className="text-right text-slate-100 font-semibold">
                  {item.tunedValue.toFixed(2)}
                  {item.unit ?? ''}
                </span>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export interface HorizontalBarItem {
  label: string;
  value: number;
  suffix?: string;
  sublabel?: string;
  colorClass?: string;
}

export function HorizontalDistributionChart({ items }: { items: HorizontalBarItem[] }) {
  const maxVal = Math.max(1, ...items.map((i) => i.value));
  if (items.length === 0) {
    return <p className="text-xs text-slate-400">No distribution data available.</p>;
  }
  return (
    <div className="space-y-3">
      {items.map((item, idx) => (
        <div key={item.label} className="space-y-1 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-200 truncate">{item.label}</span>
            <span className="font-mono tabular-nums text-slate-300 shrink-0">
              {item.value}
              {item.suffix ?? ''}
              {item.sublabel ? ` · ${item.sublabel}` : ''}
            </span>
          </div>
          <div className="h-2 bg-slate-800/90 rounded-full overflow-hidden">
            <motion.div
              initial={{ width: 0 }}
              animate={{ width: `${Math.max(2, (item.value / maxVal) * 100)}%` }}
              transition={{ duration: 0.72, delay: idx * 0.05, ease: [0.16, 1, 0.3, 1] }}
              className={`h-full rounded-full ${
                item.colorClass ?? 'bg-gradient-to-r from-indigo-500 to-violet-400'
              }`}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

export interface DonutSegment {
  label: string;
  value: number;
  color: string;
}

export function SplitDonutChart({
  segments,
  centerLabel,
  centerValue,
  size = 148,
}: {
  segments: DonutSegment[];
  centerLabel: string;
  centerValue: string;
  size?: number;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const total = segments.reduce((sum, s) => sum + Math.max(0, s.value), 0);
  const radius = (size - 22) / 2;
  const circumference = 2 * Math.PI * radius;

  let cumulative = 0;

  return (
    <div className="flex flex-col sm:flex-row items-center gap-5">
      <div className="relative shrink-0" style={{ width: size, height: size }}>
        <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-full -rotate-90">
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="rgba(148,163,184,0.12)"
            strokeWidth="12"
          />
          {total > 0 &&
            segments.map((seg, idx) => {
              const frac = Math.max(0, seg.value) / total;
              const dashLen = frac * circumference;
              const offset = -cumulative * circumference;
              cumulative += frac;
              const isActive = hovered === seg.label;
              return (
                <motion.circle
                  key={seg.label}
                  cx={size / 2}
                  cy={size / 2}
                  r={radius}
                  fill="none"
                  stroke={seg.color}
                  strokeWidth={isActive ? 15 : 12}
                  strokeDasharray={`${dashLen} ${circumference}`}
                  strokeDashoffset={offset}
                  initial={{ opacity: 0, strokeDasharray: `0 ${circumference}` }}
                  animate={{ opacity: 1, strokeDasharray: `${dashLen} ${circumference}` }}
                  transition={{ duration: 0.75, delay: idx * 0.1, ease: [0.16, 1, 0.3, 1] }}
                  onMouseEnter={() => setHovered(seg.label)}
                  onMouseLeave={() => setHovered(null)}
                  className="cursor-pointer transition-[stroke-width] duration-150"
                />
              );
            })}
        </svg>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="font-display text-lg font-semibold text-slate-50 tabular-nums leading-none">
            {centerValue}
          </span>
          <span className="text-[10px] text-slate-400 mt-1">{centerLabel}</span>
        </div>
      </div>

      <div className="space-y-2 text-xs flex-1 w-full">
        {segments.map((seg) => {
          const pct = total > 0 ? (seg.value / total) * 100 : 0;
          return (
            <div
              key={seg.label}
              onMouseEnter={() => setHovered(seg.label)}
              onMouseLeave={() => setHovered(null)}
              className={`flex items-center justify-between gap-3 px-2.5 py-1.5 rounded-lg transition-colors ${
                hovered === seg.label ? 'bg-indigo-500/10' : ''
              }`}
            >
              <span className="inline-flex items-center gap-2 text-slate-300">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: seg.color }}
                />
                {seg.label}
              </span>
              <span className="font-mono tabular-nums text-slate-200">
                {seg.value} ({pct.toFixed(1)}%)
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
