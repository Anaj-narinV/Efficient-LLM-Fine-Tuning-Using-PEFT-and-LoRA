import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'framer-motion';
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  History,
  Home,
  Layers,
  Menu,
  MessageSquare,
  Plus,
  Settings,
  ShieldAlert,
  Wand2,
  X,
} from 'lucide-react';
import { readJsonResponse } from './lib/api.ts';
import { AdvancedSettingsView } from './components/AdvancedSettingsView.tsx';
import { AmbientBackdrop } from './components/AmbientBackdrop.tsx';
import { AnalyticsView } from './components/AnalyticsView.tsx';
import { CyberInvestigationView } from './components/CyberInvestigationView.tsx';
import { DashboardView } from './components/DashboardView.tsx';
import { HistoryView } from './components/HistoryView.tsx';
import { MonitorView } from './components/MonitorView.tsx';
import { PlaygroundView } from './components/PlaygroundView.tsx';
import { ProjectsView } from './components/ProjectsView.tsx';
import { ToastStack, type ToastMessage } from './components/ToastProvider.tsx';
import { WizardView } from './components/WizardView.tsx';
import type {
  NavSection,
  ProjectDomain,
  ProjectRecord,
  StudioOverview,
  TrainingConfigInput,
  TrainingJobRecord,
  WorkerStatusSummary,
} from './types/studio.ts';

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof Home }> = [
  { id: 'dashboard', label: 'Dashboard', icon: Home },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'wizard', label: 'Project Wizard', icon: Wand2 },
  { id: 'projects', label: 'My Projects', icon: FolderOpen },
  { id: 'monitor', label: 'Training Monitor', icon: Activity },
  { id: 'playground', label: 'Model Playground', icon: MessageSquare },
  { id: 'cyber', label: 'Cyber Investigation', icon: ShieldAlert },
  { id: 'history', label: 'Experiment History', icon: History },
  { id: 'settings', label: 'Advanced Settings', icon: Settings },
];

const SECTION_TITLES: Record<NavSection, string> = {
  dashboard: 'Dashboard',
  analytics: 'Analytics Center',
  wizard: 'Project Creation Wizard',
  projects: 'My Projects',
  monitor: 'Training Monitor',
  playground: 'Model Playground',
  cyber: 'Cybersecurity Incident Investigation',
  history: 'Experiment History',
  settings: 'Advanced Settings',
};

export default function App() {
  const [section, setSection] = useState<NavSection>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [overview, setOverview] = useState<StudioOverview | null>(null);
  const [activeProject, setActiveProject] = useState<ProjectRecord | null>(null);
  const [wizardInitialDomain, setWizardInitialDomain] = useState<ProjectDomain | null>(null);
  const [wizardInitialStep, setWizardInitialStep] = useState<number | null>(null);
  const [wizardNonce, setWizardNonce] = useState(0);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastTimersRef = useRef<Map<string, number>>(new Map());

  const dismissToast = useCallback((id: string) => {
    const timer = toastTimersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      toastTimersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (tone: ToastMessage['tone'], title: string, detail?: string) => {
      const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, tone, title, detail }]);
      const timer = window.setTimeout(() => {
        dismissToast(id);
      }, 4500);
      toastTimersRef.current.set(id, timer);
    },
    [dismissToast]
  );

  useEffect(() => {
    const timers = toastTimersRef.current;
    return () => {
      timers.forEach((timer) => window.clearTimeout(timer));
      timers.clear();
    };
  }, []);

  const loadOverview = useCallback(async () => {
    try {
      const res = await fetch('/api/studio/overview');
      const data = await readJsonResponse<StudioOverview & { error?: string }>(
        res,
        `Failed to load studio overview (HTTP ${res.status})`
      );
      if (!res.ok) {
        throw new Error(data.error || `Failed to load studio overview (HTTP ${res.status})`);
      }
      setOverview(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach studio backend');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  const hasActiveJobs = Boolean(
    overview?.jobs.some((j) => j.status === 'queued' || j.status === 'running')
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => {
      void loadOverview();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, loadOverview]);

  function handleStartNewProject(preferredDomain?: ProjectDomain) {
    setActiveProject(null);
    setWizardInitialDomain(preferredDomain ?? null);
    setWizardInitialStep(null);
    setWizardNonce((n) => n + 1);
    setSection('wizard');
    setMobileMenuOpen(false);
  }

  function handleOpenDatasetUpload() {
    const candidate =
      activeProject ??
      overview?.projects.find((p) => p.id !== 'proj_seed_smoke_baseline') ??
      overview?.projects[0] ??
      null;
    if (candidate) {
      setActiveProject(candidate);
      setWizardInitialDomain(null);
      setWizardInitialStep(2);
    } else {
      setActiveProject(null);
      setWizardInitialDomain(null);
      setWizardInitialStep(1);
    }
    setWizardNonce((n) => n + 1);
    setSection('wizard');
    setMobileMenuOpen(false);
  }

  function handleOpenProject(project: ProjectRecord) {
    setActiveProject(project);
    setWizardInitialDomain(null);
    setWizardInitialStep(null);
    setWizardNonce((n) => n + 1);
    setSection('wizard');
    setMobileMenuOpen(false);
  }

  function handleNavigate(next: NavSection, jobId?: string) {
    if (jobId) setSelectedJobId(jobId);
    setSection(next);
    setMobileMenuOpen(false);
  }

  async function handleDeleteProject(projectId: string) {
    try {
      const targetName = overview?.projects.find((p) => p.id === projectId)?.name;
      const res = await fetch(`/api/studio/projects/${projectId}`, { method: 'DELETE' });
      if (!res.ok) {
        const payload = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(payload.error || `Failed to delete project (HTTP ${res.status})`);
      }
      if (activeProject?.id === projectId) {
        setActiveProject(null);
      }
      await loadOverview();
      pushToast(
        'success',
        'Project deleted',
        targetName ? `Removed "${targetName}" from the workspace.` : undefined
      );
    } catch (err) {
      pushToast(
        'error',
        'Delete failed',
        err instanceof Error ? err.message : 'Unable to delete project.'
      );
    }
  }

  async function handleProjectChange(updated: ProjectRecord) {
    setActiveProject(updated);
    await loadOverview();
  }

  async function handleTrainingStarted(jobId: string) {
    setSelectedJobId(jobId);
    await loadOverview();
    setSection('monitor');
    pushToast('info', 'Training job submitted', `Tracking run ${jobId} in Training Monitor.`);
  }

  const handleRefreshJob = useCallback(async (jobId: string) => {
    const res = await fetch(`/api/studio/jobs/${jobId}`);
    const payload = (await res.json().catch(() => ({}))) as TrainingJobRecord & { error?: string };
    if (!res.ok) {
      throw new Error(payload.error || `Failed to refresh job status (HTTP ${res.status})`);
    }
    setOverview((prev) =>
      prev
        ? {
            ...prev,
            jobs: prev.jobs.map((j) => (j.id === jobId ? payload : j)),
          }
        : prev
    );
  }, []);

  const handleRefreshLogs = useCallback(async (jobId: string, offset: number) => {
    const res = await fetch(`/api/studio/jobs/${jobId}/logs?offset=${Math.max(0, offset)}`);
    const payload = (await res.json().catch(() => ({}))) as {
      logs?: string[];
      total?: number;
      status?: TrainingJobRecord['status'];
      error?: string;
    };
    if (!res.ok) {
      throw new Error(payload.error || `Failed to fetch training logs (HTTP ${res.status})`);
    }
    const incoming = payload.logs ?? [];
    if (incoming.length > 0 || payload.status) {
      setOverview((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          jobs: prev.jobs.map((j) => {
            if (j.id !== jobId) return j;
            const mergedLogs =
              offset === 0
                ? incoming
                : offset === j.logs.length
                  ? [...j.logs, ...incoming]
                  : j.logs;
            return {
              ...j,
              logs: mergedLogs,
              status: payload.status ?? j.status,
            };
          }),
        };
      });
    }
  }, []);

  const handleCancelJob = useCallback(
    async (jobId: string) => {
      const res = await fetch(`/api/studio/jobs/${jobId}/cancel`, { method: 'POST' });
      const payload = (await res.json().catch(() => ({}))) as TrainingJobRecord & {
        error?: string;
      };
      if (!res.ok) {
        pushToast(
          'error',
          'Cancel failed',
          payload.error || `Failed to cancel job (HTTP ${res.status})`
        );
        throw new Error(payload.error || `Failed to cancel job (HTTP ${res.status})`);
      }
      setOverview((prev) =>
        prev
          ? {
              ...prev,
              jobs: prev.jobs.map((j) => (j.id === jobId ? payload : j)),
            }
          : prev
      );
      pushToast('warning', 'Training job cancelled', `Stopped job ${jobId}.`);
    },
    [pushToast]
  );

  const handleRefreshWorkerHealth = useCallback(async () => {
    try {
      const res = await fetch('/api/studio/worker-health');
      const payload = (await res.json().catch(() => ({}))) as WorkerStatusSummary & {
        error?: string;
      };
      if (!res.ok) {
        throw new Error(payload.error || `Failed to check GPU worker health (HTTP ${res.status})`);
      }
      setOverview((prev) => (prev ? { ...prev, workerStatus: payload } : prev));
      if (payload.gpuWorkerReachable) {
        pushToast(
          'success',
          'GPU worker connected',
          payload.gpuDetails?.deviceName
            ? `Reachable on ${payload.gpuDetails.deviceName}.`
            : payload.gpuWorkerMessage
        );
      } else {
        pushToast('warning', 'GPU worker unreachable', payload.gpuWorkerMessage);
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to check GPU worker health.';
      pushToast('error', 'Worker health check failed', message);
      throw err;
    }
  }, [pushToast]);

  async function handleSaveDefaults(cfg: TrainingConfigInput) {
    try {
      const res = await fetch('/api/studio/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg),
      });
      if (!res.ok) {
        const payload = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(payload.error || `Failed to save default settings (HTTP ${res.status})`);
      }
      await loadOverview();
      pushToast('success', 'Defaults saved', 'Updated workspace PEFT/LoRA training defaults.');
    } catch (err) {
      pushToast(
        'error',
        'Save failed',
        err instanceof Error ? err.message : 'Unable to save default settings.'
      );
      throw err;
    }
  }

  const workerConnected = Boolean(overview?.workerStatus.gpuWorkerReachable);
  const workerConfigured = Boolean(overview?.workerStatus.gpuWorkerConfigured);

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-[#080B14] text-slate-100 flex relative overflow-x-clip">
        <AmbientBackdrop />

        {/* Desktop Collapsible Sidebar */}
        <aside
          className={`hidden lg:flex lg:flex-col lg:shrink-0 sticky top-0 h-screen z-30 border-r border-slate-800/70 bg-[#0A0F1D]/82 backdrop-blur-xl transition-[width] duration-250 ease-out ${
            sidebarCollapsed ? 'w-[72px]' : 'w-64'
          }`}
        >
          <div
            className={`h-16 border-b border-slate-800/70 flex items-center ${
              sidebarCollapsed ? 'justify-center px-2' : 'justify-between px-4'
            }`}
          >
            <button
              type="button"
              onClick={() => handleNavigate('dashboard')}
              className="flex items-center gap-2.5 min-w-0 cursor-pointer group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60 rounded-lg"
              title="AdaptAI Studio"
            >
              <span className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shrink-0 shadow-[0_0_20px_-6px_rgba(99,102,241,0.65)] transition-transform duration-200 group-hover:scale-105">
                <Layers className="w-4 h-4 text-white" />
              </span>
              {!sidebarCollapsed && (
                <span className="font-display text-[15px] font-semibold tracking-tight text-slate-100 whitespace-nowrap truncate group-hover:text-white transition-colors">
                  AdaptAI Studio
                </span>
              )}
            </button>

            {!sidebarCollapsed && (
              <button
                type="button"
                onClick={() => setSidebarCollapsed(true)}
                aria-label="Collapse sidebar"
                title="Collapse sidebar"
                className="p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 transition-colors cursor-pointer shrink-0"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
            )}
          </div>

          <nav className="flex-1 p-3 space-y-1 overflow-y-auto" aria-label="Main navigation">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = section === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  title={sidebarCollapsed ? item.label : undefined}
                  aria-label={item.label}
                  aria-current={active ? 'page' : undefined}
                  className={`relative w-full flex items-center rounded-lg text-[13px] font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/60 ${
                    sidebarCollapsed ? 'justify-center px-2 py-2.5' : 'gap-3 px-3 py-2.5'
                  } ${
                    active
                      ? 'text-indigo-100'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/45'
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-active-pill"
                      transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                      className="absolute inset-0 rounded-lg bg-gradient-to-r from-indigo-500/22 to-violet-500/12 border border-indigo-400/25 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)] -z-10"
                    />
                  )}
                  <Icon
                    className={`w-4 h-4 shrink-0 transition-colors ${
                      active ? 'text-indigo-300' : 'text-slate-400'
                    }`}
                  />
                  {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                </button>
              );
            })}
          </nav>

          <div className="p-3 border-t border-slate-800/70 space-y-2">
            {sidebarCollapsed ? (
              <button
                type="button"
                onClick={() => setSidebarCollapsed(false)}
                aria-label="Expand sidebar"
                title="Expand sidebar"
                className="w-full flex items-center justify-center p-2 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 transition-colors cursor-pointer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            ) : (
              <button
                type="button"
                onClick={() => handleNavigate('analytics')}
                className="w-full text-left rounded-lg glass-subsurface p-3 space-y-1.5 text-xs hover:border-indigo-400/30 transition-colors cursor-pointer"
              >
                <div className="font-medium text-slate-200">Multi-Domain PEFT / LoRA</div>
                <div className="flex items-center gap-2 text-slate-400">
                  <span
                    aria-hidden="true"
                    className={`relative w-2 h-2 rounded-full shrink-0 ${
                      workerConnected
                        ? 'bg-emerald-400 live-pulse-ring'
                        : workerConfigured
                          ? 'bg-amber-400'
                          : 'bg-slate-500'
                    }`}
                  />
                  <span className="truncate">
                    {workerConnected
                      ? 'GPU worker connected'
                      : workerConfigured
                        ? 'Worker unreachable'
                        : 'GPU worker offline'}
                  </span>
                </div>
              </button>
            )}
          </div>
        </aside>

        {/* Mobile Navigation Drawer */}
        <AnimatePresence>
          {mobileMenuOpen && (
            <div className="fixed inset-0 z-50 lg:hidden flex">
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
                className="fixed inset-0 bg-[#02050C]/75 backdrop-blur-sm"
                onClick={() => setMobileMenuOpen(false)}
              />
              <motion.aside
                initial={{ x: -288 }}
                animate={{ x: 0 }}
                exit={{ x: -288 }}
                transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
                className="relative w-72 max-w-[85vw] bg-[#0B1120] h-full border-r border-slate-800/80 flex flex-col z-50 shadow-2xl"
              >
                <div className="h-16 px-5 border-b border-slate-800/70 flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <span className="w-7 h-7 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shrink-0">
                      <Layers className="w-3.5 h-3.5 text-white" />
                    </span>
                    <span className="font-display text-sm font-semibold text-slate-100 whitespace-nowrap">
                      AdaptAI Studio
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setMobileMenuOpen(false)}
                    aria-label="Close navigation"
                    className="p-2 text-slate-400 hover:text-slate-100 rounded-lg hover:bg-slate-800/70"
                  >
                    <X className="w-5 h-5" />
                  </button>
                </div>
                <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
                  {NAV_ITEMS.map((item) => {
                    const Icon = item.icon;
                    const active = section === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => handleNavigate(item.id)}
                        className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium whitespace-nowrap transition-colors ${
                          active
                            ? 'bg-indigo-500/20 text-indigo-100 border border-indigo-400/25'
                            : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                        }`}
                      >
                        <Icon className="w-4 h-4 shrink-0" />
                        {item.label}
                      </button>
                    );
                  })}
                </nav>
              </motion.aside>
            </div>
          )}
        </AnimatePresence>

        {/* Main Content Shell */}
        <div className="flex-1 flex flex-col min-w-0 relative z-10">
          <header className="h-16 bg-[#080B14]/72 backdrop-blur-xl border-b border-slate-800/70 px-4 sm:px-8 flex items-center justify-between gap-6 sticky top-0 z-20">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                aria-label="Open navigation"
                className="lg:hidden p-2 -ml-2 text-slate-400 hover:text-slate-100 rounded-lg hover:bg-slate-800/60"
              >
                <Menu className="w-5 h-5" />
              </button>
              <div className="flex items-center gap-2 text-sm min-w-0">
                <span className="text-slate-400 hidden sm:inline whitespace-nowrap">
                  AdaptAI Studio
                </span>
                <span className="text-slate-600 hidden sm:inline" aria-hidden="true">
                  /
                </span>
                <AnimatePresence mode="wait">
                  <motion.span
                    key={section}
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    transition={{ duration: 0.16, ease: [0.16, 1, 0.3, 1] }}
                    className="font-semibold text-slate-100 truncate"
                  >
                    {SECTION_TITLES[section]}
                  </motion.span>
                </AnimatePresence>
              </div>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              {hasActiveJobs && (
                <button
                  type="button"
                  onClick={() => handleNavigate('monitor')}
                  className="hidden sm:inline-flex items-center gap-2 text-[11px] font-medium text-indigo-200 bg-indigo-500/15 border border-indigo-400/25 px-3 py-1.5 rounded-lg cursor-pointer hover:bg-indigo-500/25 transition-colors"
                >
                  <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 live-pulse-ring" />
                  Live job running
                </button>
              )}
              <button
                type="button"
                onClick={() => handleStartNewProject()}
                className="btn-primary inline-flex items-center gap-1.5 text-xs font-medium px-4 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
              >
                <Plus className="w-3.5 h-3.5" />
                New Project
              </button>
            </div>
          </header>

          <main className="flex-1 p-4 sm:p-8 max-w-7xl w-full mx-auto">
            {loading && !overview ? (
              <div className="space-y-6" aria-busy="true" aria-label="Loading workspace">
                <div className="h-44 rounded-2xl border border-slate-800/70 skeleton-shimmer" />
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="h-28 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                  <div className="h-28 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                  <div className="h-28 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                  <div className="h-28 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                </div>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="h-64 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                  <div className="h-64 rounded-xl border border-slate-800/70 skeleton-shimmer" />
                </div>
              </div>
            ) : error ? (
              <div className="glass-panel rounded-2xl p-6 space-y-3 border border-rose-500/30 bg-rose-950/20 text-rose-100 view-enter">
                <div className="text-sm font-semibold">Unable to load AdaptAI Studio</div>
                <p className="text-xs text-rose-200/80">{error}</p>
                <button
                  type="button"
                  onClick={loadOverview}
                  className="btn-secondary text-xs font-medium px-3.5 py-2 rounded-lg cursor-pointer"
                >
                  Retry
                </button>
              </div>
            ) : overview ? (
              <AnimatePresence mode="wait">
                <motion.div
                  key={section}
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
                >
                  {section === 'dashboard' && (
                    <DashboardView
                      overview={overview}
                      onStartNewProject={handleStartNewProject}
                      onOpenDatasetUpload={handleOpenDatasetUpload}
                      onOpenProject={handleOpenProject}
                      onNavigate={handleNavigate}
                    />
                  )}

                  {section === 'analytics' && (
                    <AnalyticsView
                      overview={overview}
                      onRefreshWorkerHealth={handleRefreshWorkerHealth}
                      onNavigate={handleNavigate}
                    />
                  )}

                  {section === 'wizard' && (
                    <WizardView
                      key={`${activeProject?.id ?? 'new'}-${wizardNonce}`}
                      project={activeProject}
                      initialDomain={wizardInitialDomain ?? undefined}
                      initialStep={wizardInitialStep ?? undefined}
                      models={overview.models}
                      defaultConfig={overview.advancedDefaults}
                      workerStatus={overview.workerStatus}
                      onProjectChange={handleProjectChange}
                      onTrainingStarted={handleTrainingStarted}
                    />
                  )}

                  {section === 'projects' && (
                    <ProjectsView
                      projects={overview.projects}
                      jobs={overview.jobs}
                      onCreateNew={() => handleStartNewProject()}
                      onOpenProject={handleOpenProject}
                      onDeleteProject={handleDeleteProject}
                    />
                  )}

                  {section === 'monitor' && (
                    <MonitorView
                      jobs={overview.jobs}
                      selectedJobId={selectedJobId}
                      workerStatus={overview.workerStatus}
                      onSelectJob={(id) => setSelectedJobId(id)}
                      onRefreshJob={handleRefreshJob}
                      onRefreshLogs={handleRefreshLogs}
                      onCancelJob={handleCancelJob}
                      onRefreshWorkerHealth={handleRefreshWorkerHealth}
                      onStartNewProject={() => handleStartNewProject()}
                    />
                  )}

                  {section === 'playground' && (
                    <PlaygroundView
                      jobs={overview.jobs}
                      workerStatus={overview.workerStatus}
                      evalSnapshot={overview.evalSnapshot}
                      onOpenSettings={() => handleNavigate('settings')}
                    />
                  )}

                  {section === 'cyber' && (
                    <CyberInvestigationView
                      jobs={overview.jobs}
                      projects={overview.projects}
                      investigations={overview.investigations ?? []}
                      workerStatus={overview.workerStatus}
                      onInvestigationSaved={loadOverview}
                      onInvestigationDeleted={loadOverview}
                    />
                  )}

                  {section === 'history' && (
                    <HistoryView
                      jobs={overview.jobs}
                      onInspectInMonitor={(jobId) => handleNavigate('monitor', jobId)}
                    />
                  )}

                  {section === 'settings' && (
                    <AdvancedSettingsView
                      defaults={overview.advancedDefaults}
                      workerStatus={overview.workerStatus}
                      onSaveDefaults={handleSaveDefaults}
                    />
                  )}
                </motion.div>
              </AnimatePresence>
            ) : null}
          </main>
        </div>

        <ToastStack toasts={toasts} onDismiss={dismissToast} />
      </div>
    </MotionConfig>
  );
}
