import React, { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  Bot,
  BrainCircuit,
  Database,
  FileBarChart2,
  LayoutDashboard,
  MessageSquareText,
  Play,
  Settings,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";
import { StatusBadge } from "../components/StatusBadge";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/data", label: "Data Workspace", icon: Database },
  { to: "/agents", label: "Agent Command Center", icon: Bot },
  { to: "/intelligence", label: "Intelligence Center", icon: BrainCircuit },
  { to: "/analyst", label: "AI Analyst", icon: MessageSquareText },
  { to: "/simulation", label: "What-If Simulation", icon: SlidersHorizontal },
  { to: "/reports", label: "Reports", icon: FileBarChart2 },
  { to: "/settings", label: "Settings", icon: Settings },
];

export const AppLayout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { datasets, activeDatasetId, setActiveDatasetId, activeDataset, activeRun, setActiveRunId, refreshAll } =
    useWorkspace();
  const [runningTrigger, setRunningTrigger] = useState(false);

  const handleRunAnalysis = async () => {
    if (!activeDataset) return;
    setRunningTrigger(true);
    try {
      const res = await api.startRun(activeDataset.id, `Autonomous analysis of ${activeDataset.name}`);
      setActiveRunId(res.run_id);
      refreshAll();
    } finally {
      setRunningTrigger(false);
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 bg-white border-r border-slate-200 flex flex-col justify-between sticky top-0 h-screen">
        <div>
          <div className="px-5 py-4 border-b border-slate-100 flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center shadow-sm">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-900">DataMind AI</div>
              <div className="text-[11px] font-medium text-indigo-600">Autonomous Analyst</div>
            </div>
          </div>

          <nav className="p-3 space-y-0.5">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13.5px] font-medium transition-colors ${
                    isActive
                      ? "bg-indigo-50 text-indigo-700"
                      : "text-slate-600 hover:bg-slate-100/70 hover:text-slate-900"
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-100 space-y-2">
          <div className="bg-slate-50 border border-slate-200/80 rounded-lg p-3">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500 uppercase tracking-wider">
              <span>Multi-Agent Engine</span>
              <Activity className="w-3.5 h-3.5 text-indigo-600" />
            </div>
            <div className="mt-1 text-xs text-slate-700 font-medium">10 Specialized Agents</div>
            <div className="mt-0.5 text-[11px] text-slate-500">Built by APEX PROGRAMMERS</div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Context Bar */}
        <header className="h-14 bg-white/95 backdrop-blur border-b border-slate-200 px-6 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <span className="text-xs font-medium text-slate-500 uppercase tracking-wider shrink-0">Active Dataset</span>
            {datasets.length > 0 ? (
              <select
                value={activeDatasetId || ""}
                onChange={(e) => setActiveDatasetId(e.target.value)}
                className="text-sm font-medium bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 text-slate-800 focus:outline-none focus:ring-2 focus:ring-indigo-500/30 max-w-xs truncate"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} (v{d.version} · {d.row_count.toLocaleString()} rows)
                  </option>
                ))}
              </select>
            ) : (
              <span className="text-sm text-slate-400">No dataset uploaded yet</span>
            )}
            {activeDataset?.is_cleaned && <span className="badge-emerald">Cleaned v{activeDataset.version}</span>}
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {activeRun && (
              <div className="hidden md:flex items-center gap-2 text-xs text-slate-600 bg-slate-50 border border-slate-200 px-3 py-1.5 rounded-lg">
                <StatusBadge status={activeRun.status} />
                <span className="font-mono text-[11px] text-slate-500">{activeRun.progress_pct}%</span>
              </div>
            )}
            <button
              onClick={handleRunAnalysis}
              disabled={!activeDataset || runningTrigger || activeRun?.status === "running"}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 transition-colors shadow-sm"
            >
              <Play className="w-3.5 h-3.5" />
              {activeRun?.status === "running" ? "Analyzing..." : "Run Autonomous Analysis"}
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
};
