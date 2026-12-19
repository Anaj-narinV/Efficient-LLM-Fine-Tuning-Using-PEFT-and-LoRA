import { useState } from 'react';
import { HelpCircle } from 'lucide-react';

interface InfoTooltipProps {
  label: string;
  explanation: string;
}

export function InfoTooltip({ label, explanation }: InfoTooltipProps) {
  const [open, setOpen] = useState(false);

  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onBlur={() => setOpen(false)}
        aria-label={`Explain ${label}`}
        className="ml-1.5 text-slate-400 hover:text-indigo-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60 rounded transition-colors cursor-pointer"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute left-0 bottom-full mb-2 w-64 p-2.5 bg-[#0F172A]/95 border border-slate-700/80 text-slate-200 text-xs leading-relaxed rounded-lg shadow-2xl z-30 pointer-events-none backdrop-blur-md"
        >
          {explanation}
        </span>
      )}
    </span>
  );
}
