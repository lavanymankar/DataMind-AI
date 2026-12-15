import React, { useState } from "react";
import { Bot, ChevronDown, ChevronRight, Clock, MessageSquare, Network } from "lucide-react";
import { useWorkspace } from "../hooks/useWorkspace";
import { StatusBadge } from "../components/StatusBadge";

export const AgentCommandPage: React.FC = () => {
  const { activeRun, runs, activeRunId, setActiveRunId } = useWorkspace();
  const [expandedAgent, setExpandedAgent] = useState<string | null>(null);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Agent Command Center</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Live backend execution telemetry across all 10 specialized agents, DAG stages, and inter-agent messages.
          </p>
        </div>
        {runs.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Execution History:</span>
            <select
              value={activeRunId || ""}
              onChange={(e) => setActiveRunId(e.target.value)}
              className="text-xs font-medium bg-white border border-slate-200 rounded-lg px-3 py-1.5"
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {new Date(r.created_at).toLocaleString()} · {r.status} ({r.progress_pct}%)
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {!activeRun ? (
        <div className="card-surface p-10 text-center text-sm text-slate-500">
          Select a dataset and click <strong>Run Autonomous Analysis</strong> to inspect real-time 10-agent execution.
        </div>
      ) : (
        <>
          {/* DAG Stage Pipeline Banner */}
          <div className="card-surface p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                <Network className="w-4 h-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">Autonomous DAG Execution Flow</h2>
              </div>
              <div className="flex items-center gap-3 text-xs text-slate-500">
                <StatusBadge status={activeRun.status} />
                <span>Stage: {activeRun.current_stage}</span>
                {activeRun.duration_ms && <span className="font-mono">{(activeRun.duration_ms / 1000).toFixed(2)}s total</span>}
              </div>
            </div>
            <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
              <div className="h-full bg-indigo-600 transition-all duration-300" style={{ width: `${activeRun.progress_pct}%` }} />
            </div>
          </div>

          {/* All 10 Agents Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {activeRun.agents.map((ag) => {
              const isOpen = expandedAgent === ag.agent_key;
              return (
                <div key={ag.id} className="card-surface p-5 flex flex-col justify-between">
                  <div>
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex items-center gap-2.5">
                        <div className="w-8 h-8 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0">
                          <Bot className="w-4 h-4" />
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-slate-900">{ag.agent_name}</div>
                          <div className="text-[11px] font-mono text-slate-400">
                            Stage {ag.stage_order} · Deps: {ag.dependencies.length ? ag.dependencies.join(", ") : "none"}
                          </div>
                        </div>
                      </div>
                      <StatusBadge status={ag.status} />
                    </div>

                    <p className="mt-2.5 text-xs text-slate-600 leading-relaxed">{ag.responsibility}</p>

                    <div className="mt-3 p-2.5 rounded-lg bg-slate-50 border border-slate-200/70 text-xs space-y-1">
                      <div>
                        <span className="font-medium text-slate-500">Current Task: </span>
                        <span className="text-slate-800">{ag.current_task}</span>
                      </div>
                      {ag.output_summary && (
                        <div>
                          <span className="font-medium text-slate-500">Output Summary: </span>
                          <span className="text-slate-800">{ag.output_summary}</span>
                        </div>
                      )}
                      {ag.error_message && (
                        <div className="text-rose-600 font-medium">Error: {ag.error_message}</div>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 pt-3 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
                    <div className="flex items-center gap-3 font-mono">
                      <span className="inline-flex items-center gap-1">
                        <Clock className="w-3 h-3" />
                        {ag.started_at ? new Date(ag.started_at).toLocaleTimeString() : "—"}
                      </span>
                      <span>→</span>
                      <span>{ag.completed_at ? new Date(ag.completed_at).toLocaleTimeString() : "—"}</span>
                      {ag.duration_ms !== null && <span className="text-indigo-600 font-semibold">{ag.duration_ms}ms</span>}
                    </div>
                    <button
                      onClick={() => setExpandedAgent(isOpen ? null : ag.agent_key)}
                      className="inline-flex items-center gap-1 text-indigo-600 font-medium hover:underline"
                    >
                      {isOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                      Inspect JSON
                    </button>
                  </div>

                  {isOpen && (
                    <pre className="mt-3 p-3 rounded-lg bg-slate-900 text-slate-100 text-[11px] font-mono overflow-x-auto max-h-64">
                      {JSON.stringify(ag.output, null, 2)}
                    </pre>
                  )}
                </div>
              );
            })}
          </div>

          {/* Inter-Agent Structured Communication Log */}
          <div className="card-surface p-5">
            <div className="flex items-center gap-2 mb-3">
              <MessageSquare className="w-4 h-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">Inter-Agent Message Bus ({activeRun.messages.length})</h2>
            </div>
            <div className="space-y-2 max-h-80 overflow-y-auto">
              {activeRun.messages.map((m) => (
                <div key={m.id} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200/70 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-semibold text-indigo-700">{m.sender}</span>
                      <span className="text-slate-400">→</span>
                      <span className="font-mono font-semibold text-violet-700">{m.recipient}</span>
                      <span className="badge-slate text-[10px]">{m.message_type}</span>
                    </div>
                    <div className="text-slate-700">{m.content}</div>
                  </div>
                  <div className="text-[10px] font-mono text-slate-400 shrink-0">
                    {new Date(m.timestamp).toLocaleTimeString()}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
