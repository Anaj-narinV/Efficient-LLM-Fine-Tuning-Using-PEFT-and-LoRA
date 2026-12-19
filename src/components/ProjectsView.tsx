import { ArrowUpRight, FolderOpen, Plus, Trash2 } from 'lucide-react';
import { formatDomainLabel } from '../lib/domains.ts';
import {
  formatJobStatusLabel,
  formatShortDate,
  type ProjectRecord,
  type TrainingJobRecord,
} from '../types/studio.ts';

interface ProjectsViewProps {
  projects: ProjectRecord[];
  jobs: TrainingJobRecord[];
  onCreateNew: () => void;
  onOpenProject: (project: ProjectRecord) => void;
  onDeleteProject: (projectId: string) => void;
}

function statusClass(status?: string): string {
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
      return 'text-slate-300';
  }
}

export function ProjectsView({
  projects,
  jobs,
  onCreateNew,
  onOpenProject,
  onDeleteProject,
}: ProjectsViewProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-slate-50 tracking-tight">My Projects</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Manage your multi-domain fine-tuning workspaces, datasets, and adapter configurations
          </p>
        </div>
        <button
          type="button"
          onClick={onCreateNew}
          className="btn-primary inline-flex items-center gap-2 text-xs font-medium px-4 py-2 rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Plus className="w-4 h-4" />
          New Project
        </button>
      </div>

      {projects.length === 0 ? (
        <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
          <FolderOpen className="w-8 h-8 text-slate-500 mx-auto" />
          <p className="text-sm font-medium text-slate-200">No projects yet</p>
          <p className="text-xs text-slate-400 max-w-sm mx-auto">
            Create your first project to upload a dataset and configure a custom LoRA adapter.
          </p>
          <button
            type="button"
            onClick={onCreateNew}
            className="btn-primary inline-flex items-center gap-1.5 text-xs font-medium px-4 py-2 rounded-lg cursor-pointer"
          >
            Create New Project
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {projects.map((project) => {
            const latestJob = jobs.find((j) => j.id === project.latestJobId);
            return (
              <div
                key={project.id}
                className="glass-card glass-card-interactive rounded-xl p-5 flex flex-col justify-between gap-5"
              >
                <div className="space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-sm font-semibold text-slate-100 leading-snug">
                      {project.name}
                    </h3>
                    {project.id !== 'proj_seed_smoke_baseline' && (
                      <button
                        type="button"
                        onClick={() => onDeleteProject(project.id)}
                        aria-label={`Delete ${project.name}`}
                        className="text-slate-500 hover:text-rose-400 p-1 rounded-md hover:bg-rose-500/10 transition-colors cursor-pointer shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                  <div className="text-xs font-medium text-indigo-300">
                    {formatDomainLabel(project.domain, project.customDomain)}
                  </div>
                  <p className="text-xs text-slate-400 line-clamp-2 leading-relaxed">
                    {project.description || 'No description provided.'}
                  </p>
                </div>

                <div className="space-y-2 pt-3 border-t border-slate-800/70 text-xs tabular-nums">
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-400">Model</span>
                    <span className="font-mono text-slate-200 truncate">{project.modelId}</span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-400">Dataset</span>
                    <span className="text-slate-200 truncate">
                      {project.dataset
                        ? `${project.dataset.filename} (${project.dataset.recordCount} rows)`
                        : 'Not uploaded'}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-400">Latest status</span>
                    <span className={`font-medium ${statusClass(latestJob?.status)}`}>
                      {latestJob ? formatJobStatusLabel(latestJob.status) : 'Draft'}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-400">Last modified</span>
                    <span className="text-slate-300 font-mono">
                      {formatShortDate(project.updatedAt)}
                    </span>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => onOpenProject(project)}
                  className="btn-secondary w-full inline-flex items-center justify-center gap-1.5 text-xs font-medium py-2 rounded-lg cursor-pointer"
                >
                  Open Project
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
