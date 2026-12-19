import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  Briefcase,
  CheckCircle2,
  Clock,
  Cpu,
  FolderOpen,
  GraduationCap,
  HeartPulse,
  History,
  MessageSquare,
  Plus,
  Server,
  ShieldAlert,
  Sliders,
  Sparkles,
  UploadCloud,
  XCircle,
} from 'lucide-react';
import { buildRecentActivity } from '../lib/analytics.ts';
import {
  APP_NAME,
  CURRENT_DEMO_USE_CASE,
  formatDomainLabel,
  OFFICIAL_PROJECT_TITLE,
  PREDEFINED_DOMAINS,
} from '../lib/domains.ts';
import {
  formatDateTime,
  formatJobStatusLabel,
  formatShortDate,
  type NavSection,
  type ProjectDomain,
  type ProjectRecord,
  type StudioOverview,
} from '../types/studio.ts';
import { AnimatedNumber } from './AnimatedNumber.tsx';

interface DashboardViewProps {
  overview: StudioOverview;
  onStartNewProject: (preferredDomain?: ProjectDomain) => void;
  onOpenDatasetUpload: () => void;
  onOpenProject: (project: ProjectRecord) => void;
  onNavigate: (section: NavSection, jobId?: string) => void;
}

const DOMAIN_ICONS: Record<ProjectDomain, typeof ShieldAlert> = {
  cybersecurity: ShieldAlert,
  healthcare: HeartPulse,
  finance: Briefcase,
  education: GraduationCap,
  general_qa: MessageSquare,
  custom: Sliders,
};

function jobStatusTextClass(status: string): string {
  switch (status) {
    case 'completed':
      return 'text-emerald-400';
    case 'failed':
      return 'text-rose-400';
    case 'worker_not_configured':
      return 'text-amber-300';
    case 'cancelled':
      return 'text-slate-400';
    default:
      return 'text-indigo-300';
  }
}

const containerVariants = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.06, delayChildren: 0.04 },
  },
};

const itemVariants = {
  hidden: { opacity: 0, y: 14 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.36, ease: [0.16, 1, 0.3, 1] as const },
  },
};

export function DashboardView({
  overview,
  onStartNewProject,
  onOpenDatasetUpload,
  onOpenProject,
  onNavigate,
}: DashboardViewProps) {
  const completedCount = overview.jobs.filter((j) => j.status === 'completed').length;
  const failedCount = overview.jobs.filter((j) => j.status === 'failed').length;
  const activeCount = overview.jobs.filter(
    (j) => j.status === 'running' || j.status === 'queued'
  ).length;
  const incidentCount = (overview.investigations ?? []).length;
  const workerReachable = overview.workerStatus.gpuWorkerReachable;
  const workerConfigured = overview.workerStatus.gpuWorkerConfigured;
  const gpuDevice = overview.workerStatus.gpuDetails?.deviceName;
  const activity = buildRecentActivity(
    overview.projects,
    overview.jobs,
    overview.investigations ?? [],
    6
  );

  const metricCards = [
    {
      label: 'Projects',
      value: overview.projects.length,
      icon: FolderOpen,
      detail: 'Active workspaces',
      floatClass: 'float-gentle-1',
      onClick: () => onNavigate('projects'),
    },
    {
      label: 'Supported Models',
      value: overview.models.length,
      icon: Cpu,
      detail: 'PEFT / LoRA ready',
      floatClass: 'float-gentle-2',
      onClick: () => onStartNewProject(),
    },
    {
      label: 'Completed Runs',
      value: completedCount,
      icon: Activity,
      detail: `${failedCount} failed · ${activeCount} active`,
      floatClass: 'float-gentle-3',
      onClick: () => onNavigate('history'),
    },
    {
      label: 'Incident Reports',
      value: incidentCount,
      icon: ShieldAlert,
      detail: 'Cybersecurity demo',
      floatClass: 'float-gentle-4',
      onClick: () => onNavigate('cyber'),
    },
  ];

  const quickActions = [
    {
      label: 'Create Project',
      icon: Plus,
      onClick: () => onStartNewProject(),
      primary: true,
    },
    {
      label: 'Dataset Upload',
      icon: UploadCloud,
      onClick: onOpenDatasetUpload,
      primary: false,
    },
    {
      label: 'Analytics Center',
      icon: BarChart3,
      onClick: () => onNavigate('analytics'),
      primary: false,
    },
    {
      label: 'Model Playground',
      icon: MessageSquare,
      onClick: () => onNavigate('playground'),
      primary: false,
    },
    {
      label: 'Incident Investigation',
      icon: ShieldAlert,
      onClick: () => onNavigate('cyber'),
      primary: false,
    },
    {
      label: 'Experiment History',
      icon: History,
      onClick: () => onNavigate('history'),
      primary: false,
    },
  ];

  return (
    <motion.div
      variants={containerVariants}
      initial="hidden"
      animate="show"
      className="space-y-8"
    >
      {/* Premium Welcome Header */}
      <motion.section
        variants={itemVariants}
        className="glass-panel rounded-2xl p-6 sm:p-8 relative overflow-hidden"
      >
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-24 -right-24 w-80 h-80 rounded-full opacity-40"
          style={{
            background:
              'radial-gradient(circle, rgba(99, 102, 241, 0.38) 0%, rgba(139, 92, 246, 0.14) 45%, transparent 72%)',
          }}
        />

        <div className="relative flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
          <div className="space-y-2 max-w-3xl">
            <div className="text-xs font-medium text-indigo-300 tracking-wide">
              {OFFICIAL_PROJECT_TITLE}
            </div>
            <h1 className="text-2xl sm:text-4xl font-semibold text-slate-50 tracking-tight text-balance">
              Welcome to{' '}
              <span className="bg-gradient-to-r from-indigo-200 via-violet-200 to-sky-200 bg-clip-text text-transparent">
                {APP_NAME}
              </span>
            </h1>
            <p className="text-xs sm:text-sm text-slate-400">
              Current demonstration application:{' '}
              <span className="text-slate-200 font-medium">{CURRENT_DEMO_USE_CASE}</span>
            </p>
          </div>

          {/* Live GPU Worker Connection Indicator */}
          <button
            type="button"
            onClick={() => onNavigate('analytics')}
            className="glass-subsurface rounded-xl px-4 py-3 flex items-center gap-3.5 text-left hover:border-indigo-400/40 transition-colors cursor-pointer shrink-0 self-start lg:self-auto"
          >
            <span
              className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 ${
                workerReachable
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                  : workerConfigured
                    ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                    : 'bg-slate-800/80 text-slate-400 border border-slate-700/70'
              }`}
            >
              <Server className="w-4 h-4" />
            </span>
            <div className="min-w-0">
              <div className="text-[11px] text-slate-400 leading-tight">GPU Worker</div>
              <div
                className={`text-xs font-semibold flex items-center gap-2 mt-0.5 whitespace-nowrap ${
                  workerReachable
                    ? 'text-emerald-300'
                    : workerConfigured
                      ? 'text-amber-300'
                      : 'text-slate-200'
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    workerReachable
                      ? 'bg-emerald-400 live-pulse-ring'
                      : workerConfigured
                        ? 'bg-amber-400'
                        : 'bg-slate-500'
                  }`}
                />
                <span>
                  {workerReachable
                    ? gpuDevice
                      ? `Connected · ${gpuDevice}`
                      : 'Connected'
                    : workerConfigured
                      ? 'Configured (unreachable)'
                      : 'Not connected'}
                </span>
              </div>
            </div>
            <ArrowUpRight className="w-3.5 h-3.5 text-slate-500 shrink-0" />
          </button>
        </div>

        {/* Quick Actions */}
        <div className="relative mt-6 pt-5 border-t border-slate-800/70 flex flex-wrap items-center gap-2.5">
          {quickActions.map((action) => {
            const Icon = action.icon;
            return (
              <motion.button
                key={action.label}
                type="button"
                whileHover={{ y: -2 }}
                whileTap={{ scale: 0.97 }}
                onClick={action.onClick}
                className={`inline-flex items-center gap-2 text-xs font-medium px-4 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60 ${
                  action.primary ? 'btn-primary' : 'btn-secondary'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {action.label}
              </motion.button>
            );
          })}
        </div>
      </motion.section>

      {/* Four Animated Floating Metric Cards */}
      <motion.section
        variants={itemVariants}
        className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
      >
        {metricCards.map((card) => {
          const Icon = card.icon;
          return (
            <button
              key={card.label}
              type="button"
              onClick={card.onClick}
              className={`glass-card glass-card-interactive ${card.floatClass} rounded-xl p-5 text-left flex flex-col justify-between gap-4 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-400">{card.label}</span>
                <span className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500/20 to-violet-500/10 border border-indigo-400/20 flex items-center justify-center text-indigo-300">
                  <Icon className="w-4 h-4" />
                </span>
              </div>
              <div className="space-y-1">
                <div className="font-display text-3xl font-semibold text-slate-50 tracking-tight tabular-nums">
                  <AnimatedNumber value={card.value} />
                </div>
                <div className="text-xs text-slate-400 tabular-nums">{card.detail}</div>
              </div>
            </button>
          );
        })}
      </motion.section>

      {/* Supported Domains */}
      <motion.section variants={itemVariants} className="space-y-3.5">
        <div>
          <h2 className="text-base font-semibold text-slate-100">Supported Domains</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select a domain to start a project — datasets and model selection remain independent
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
          {PREDEFINED_DOMAINS.map((dom) => {
            const Icon = DOMAIN_ICONS[dom.id];
            const isDemo = dom.id === 'cybersecurity';
            return (
              <motion.button
                key={dom.id}
                type="button"
                whileHover={{ y: -2 }}
                whileTap={{ scale: 0.99 }}
                onClick={() => onStartNewProject(dom.id)}
                className="glass-card glass-card-interactive rounded-xl p-4 text-left flex items-start gap-3.5 cursor-pointer group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60"
              >
                <span
                  className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 border transition-colors ${
                    isDemo
                      ? 'bg-indigo-500/15 border-indigo-400/30 text-indigo-300'
                      : 'bg-slate-800/70 border-slate-700/60 text-slate-300 group-hover:text-indigo-300 group-hover:border-indigo-400/30'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                </span>
                <div className="min-w-0 space-y-1 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-100 truncate">
                      {dom.label}
                    </span>
                    {isDemo && (
                      <span className="text-[11px] font-medium text-indigo-300 whitespace-nowrap shrink-0">
                        Active Demo
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed line-clamp-2">
                    {dom.description}
                  </p>
                </div>
              </motion.button>
            );
          })}
        </div>
      </motion.section>

      {/* Projects & Recent Jobs */}
      <motion.div
        variants={itemVariants}
        className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start"
      >
        <section className="xl:col-span-6 space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-100">My Projects</h2>
            <button
              type="button"
              onClick={() => onNavigate('projects')}
              className="text-xs font-medium text-indigo-300 hover:text-indigo-200 inline-flex items-center gap-1 whitespace-nowrap cursor-pointer transition-colors"
            >
              View all <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {overview.projects.length === 0 ? (
            <div className="glass-panel rounded-xl p-10 text-center space-y-3">
              <FolderOpen className="w-7 h-7 text-slate-500 mx-auto" />
              <p className="text-sm text-slate-300">No projects created yet.</p>
              <button
                type="button"
                onClick={() => onStartNewProject()}
                className="btn-primary text-xs font-medium px-4 py-2 rounded-lg cursor-pointer"
              >
                Create your first project
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              {overview.projects.slice(0, 4).map((project) => {
                const latestJob = overview.jobs.find((j) => j.id === project.latestJobId);
                return (
                  <button
                    key={project.id}
                    type="button"
                    onClick={() => onOpenProject(project)}
                    className="glass-card glass-card-interactive rounded-xl p-4 text-left flex flex-col justify-between gap-4 cursor-pointer group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60"
                  >
                    <div className="space-y-1.5 min-w-0">
                      <div className="flex items-start justify-between gap-2">
                        <h3 className="text-sm font-semibold text-slate-100 truncate group-hover:text-white">
                          {project.name}
                        </h3>
                        <ArrowUpRight className="w-3.5 h-3.5 text-slate-500 group-hover:text-indigo-300 shrink-0 mt-0.5 transition-colors" />
                      </div>
                      <div className="text-xs text-indigo-300 font-medium truncate">
                        {formatDomainLabel(project.domain, project.customDomain)}
                      </div>
                      <p className="text-xs text-slate-400 line-clamp-2 leading-relaxed">
                        {project.description || 'Fine-tuning workspace ready for configuration.'}
                      </p>
                    </div>
                    <div className="pt-3 border-t border-slate-800/70 flex items-center justify-between gap-2 text-[11px] text-slate-400 tabular-nums">
                      <span className="truncate font-mono text-slate-300">
                        {project.dataset ? `${project.dataset.recordCount} rows` : 'No dataset'}
                      </span>
                      <span
                        className={`font-medium shrink-0 ${
                          latestJob ? jobStatusTextClass(latestJob.status) : 'text-slate-400'
                        }`}
                      >
                        {latestJob ? formatJobStatusLabel(latestJob.status) : 'Draft'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        <section className="xl:col-span-6 space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-100">Recent Training Jobs</h2>
            <button
              type="button"
              onClick={() => onNavigate('monitor')}
              className="text-xs font-medium text-indigo-300 hover:text-indigo-200 inline-flex items-center gap-1 whitespace-nowrap cursor-pointer transition-colors"
            >
              Open monitor <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="glass-panel rounded-xl overflow-hidden">
            {overview.jobs.length === 0 ? (
              <div className="p-10 text-center space-y-2">
                <Cpu className="w-7 h-7 text-slate-500 mx-auto" />
                <p className="text-sm text-slate-300">No training jobs started yet.</p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-800/80 text-slate-400 bg-slate-950/35">
                      <th className="text-left px-4 py-2.5 font-medium">Project</th>
                      <th className="text-left px-3 py-2.5 font-medium">Domain</th>
                      <th className="text-left px-3 py-2.5 font-medium">Status</th>
                      <th className="text-right px-4 py-2.5 font-medium">Started</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {overview.jobs.slice(0, 6).map((job) => (
                      <tr
                        key={job.id}
                        onClick={() => onNavigate('monitor', job.id)}
                        className="hover:bg-indigo-500/[0.08] cursor-pointer transition-colors"
                      >
                        <td className="px-4 py-3 max-w-[165px]">
                          <div className="font-medium text-slate-100 truncate">
                            {job.projectName}
                          </div>
                          <div className="text-[11px] text-slate-400 font-mono truncate">
                            {job.modelId}
                          </div>
                        </td>
                        <td className="px-3 py-3 text-slate-300 whitespace-nowrap">
                          {formatDomainLabel(job.domain, job.customDomain)}
                        </td>
                        <td className="px-3 py-3 whitespace-nowrap">
                          <span className={`font-medium ${jobStatusTextClass(job.status)}`}>
                            {formatJobStatusLabel(job.status)}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-right text-slate-400 font-mono tabular-nums whitespace-nowrap">
                          {formatDateTime(job.startedAt ?? job.createdAt)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      </motion.div>

      {/* Recent Activity Timeline & Available Base Models */}
      <motion.div
        variants={itemVariants}
        className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start"
      >
        <section className="xl:col-span-5 glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Recent Activity</h2>
            <button
              type="button"
              onClick={() => onNavigate('analytics')}
              className="text-xs font-medium text-indigo-300 hover:text-indigo-200 inline-flex items-center gap-1 cursor-pointer"
            >
              Analytics <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          {activity.length === 0 ? (
            <p className="text-xs text-slate-400 py-6">No recorded activity yet.</p>
          ) : (
            <ol className="space-y-3">
              {activity.map((ev) => {
                const Icon =
                  ev.kind === 'job_completed'
                    ? CheckCircle2
                    : ev.kind === 'job_failed'
                      ? XCircle
                      : ev.kind === 'job_running'
                        ? Clock
                        : ev.kind === 'investigation'
                          ? ShieldAlert
                          : FolderOpen;
                const color =
                  ev.kind === 'job_completed'
                    ? 'text-emerald-400'
                    : ev.kind === 'job_failed'
                      ? 'text-rose-400'
                      : ev.kind === 'job_running'
                        ? 'text-indigo-300'
                        : 'text-violet-300';
                return (
                  <li key={ev.id}>
                    <button
                      type="button"
                      onClick={() => onNavigate(ev.targetSection, ev.jobId)}
                      className="w-full text-left flex items-start gap-3 p-2.5 -mx-2.5 rounded-lg hover:bg-indigo-500/[0.06] transition-colors cursor-pointer"
                    >
                      <Icon className={`w-4 h-4 shrink-0 mt-0.5 ${color}`} />
                      <div className="min-w-0 flex-1 space-y-0.5">
                        <div className="text-xs font-medium text-slate-100 truncate">
                          {ev.title}
                        </div>
                        <div className="text-[11px] text-slate-400 truncate">{ev.subtitle}</div>
                      </div>
                      <span className="text-[11px] text-slate-500 font-mono tabular-nums whitespace-nowrap shrink-0">
                        {formatShortDate(ev.timestamp)}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
        </section>

        <section className="xl:col-span-7 space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">Available Base Models</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Open pre-trained foundation models compatible with LoRA / QLoRA adaptation
              </p>
            </div>
            <span className="text-xs text-slate-400 tabular-nums whitespace-nowrap">
              Catalog · {formatShortDate(new Date().toISOString())}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
            {overview.models.map((model) => (
              <div
                key={model.id}
                className="glass-card glass-card-interactive rounded-xl p-4 flex flex-col justify-between gap-3"
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-100 truncate">
                      {model.displayName}
                    </span>
                    {model.recommended && (
                      <span className="text-[11px] font-medium text-indigo-300 inline-flex items-center gap-1 shrink-0 whitespace-nowrap">
                        <Sparkles className="w-3 h-3" />
                        Top
                      </span>
                    )}
                  </div>
                  <div className="text-xs font-mono text-slate-400 tabular-nums">
                    {model.parameterCount} · {model.downloadSize}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed line-clamp-2 pt-0.5">
                    {model.description}
                  </p>
                </div>
                <div className="pt-2.5 border-t border-slate-800/70 text-[11px] text-slate-400">
                  {model.hardwareRequirement}
                </div>
              </div>
            ))}
          </div>
        </section>
      </motion.div>
    </motion.div>
  );
}
