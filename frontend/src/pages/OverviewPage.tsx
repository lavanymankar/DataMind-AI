import React from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Database,
  Download,
  FileText,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";
import { StatusBadge, VerificationPill } from "../components/StatusBadge";

export const OverviewPage: React.FC = () => {
  const { activeDataset, activeRun, refreshAll, setActiveDatasetId, setActiveRunId } = useWorkspace();

  const detailQuery = useQuery({
    queryKey: ["dataset-detail", activeDataset?.id],
    queryFn: () => (activeDataset ? api.getDataset(activeDataset.id) : Promise.resolve(null)),
    enabled: Boolean(activeDataset?.id),
  });

  const reportsQuery = useQuery({
    queryKey: ["reports", activeDataset?.id],
    queryFn: () => api.listReports(activeDataset?.id),
    refetchInterval: 6000,
  });

  const samplesQuery = useQuery({
    queryKey: ["samples"],
    queryFn: api.listSamples,
  });

  const handleLoadSample = async (filename: string) => {
    const res = await api.loadSample(filename);
    setActiveDatasetId(res.dataset_id);
    if (res.run_id) setActiveRunId(res.run_id);
    refreshAll();
  };

  const profilerOut = activeRun?.agents.find((a) => a.agent_key === "profiler")?.output || detailQuery.data?.profile || {};
  const qualityBreakdown = profilerOut.quality_breakdown || {};
  const qualityComponents = qualityBreakdown.components || {};
  const verifierOut = activeRun?.agents.find((a) => a.agent_key === "verifier")?.output || {};
  const verifiedFindings = (activeRun?.findings || []).filter((f) => f.verification_status === "verified").slice(0, 6);
  const reports = reportsQuery.data || [];

  const qualityChartData = Object.entries(qualityComponents).map(([k, v]: [string, any]) => ({
    pillar: k.replace("_", " ").replace(/\b\w/g, (l) => l.toUpperCase()),
    score: Number(v.score || 0),
  }));

  if (!activeDataset) {
    return (
      <div className="space-y-6">
        <div className="card-surface p-8 text-center max-w-2xl mx-auto mt-8">
          <div className="w-12 h-12 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center mx-auto mb-4">
            <Sparkles className="w-6 h-6" />
          </div>
          <h1 className="text-2xl font-semibold text-slate-900">Welcome to DataMind AI</h1>
          <p className="mt-2 text-sm text-slate-600 max-w-lg mx-auto">
            An autonomous 10-agent data intelligence platform built by APEX PROGRAMMERS. Upload a business dataset
            or launch a built-in sample dataset to begin real statistical, ML, root-cause, and verified analysis.
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
            <Link
              to="/data"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700"
            >
              <Upload className="w-4 h-4" />
              Upload Your Dataset
            </Link>
            {(samplesQuery.data || []).map((s) => (
              <button
                key={s.filename}
                onClick={() => handleLoadSample(s.filename)}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-sm font-medium hover:bg-slate-50"
              >
                <Database className="w-4 h-4 text-indigo-600" />
                Load {s.name}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Welcome & Executive Banner */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Overview Dashboard</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Autonomous intelligence summary for <span className="font-medium text-slate-700">{activeDataset.name}</span>
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link to="/analyst" className="px-3.5 py-2 rounded-lg text-xs font-medium bg-white border border-slate-200 hover:bg-slate-50 text-slate-700">
            Ask AI Analyst
          </Link>
          <Link to="/agents" className="px-3.5 py-2 rounded-lg text-xs font-medium bg-indigo-50 text-indigo-700 hover:bg-indigo-100">
            Inspect 10 Agents
          </Link>
        </div>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card-surface p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>ACTIVE DATASET</span>
            <Database className="w-4 h-4 text-indigo-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900 truncate">{activeDataset.name}</div>
          <div className="mt-1 text-xs text-slate-500">
            {activeDataset.row_count.toLocaleString()} rows × {activeDataset.column_count} columns · v{activeDataset.version}
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>DATA QUALITY SCORE</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            {activeDataset.quality_score ?? "—"} <span className="text-sm font-normal text-slate-400">/ 100</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500 truncate" title={qualityBreakdown.formula}>
            {qualityBreakdown.formula || "Weighted completeness & consistency"}
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>ANOMALIES & VERIFICATION</span>
            <ShieldCheck className="w-4 h-4 text-violet-600" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            {activeRun?.summary?.anomalies_count ?? 0}{" "}
            <span className="text-xs font-medium text-emerald-600 ml-1">
              {verifierOut.verification_pass_rate !== undefined ? `· ${verifierOut.verification_pass_rate}% verified` : ""}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {verifierOut.verified_count ?? 0} verified · {verifierOut.rejected_count ?? 0} rejected
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>PREDICTIVE BENCHMARK</span>
            <Bot className="w-4 h-4 text-indigo-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900 truncate">
            {activeRun?.summary?.best_model?.model_name || "Exploratory / Pending"}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {activeRun?.summary?.best_model?.primary_metric
              ? `${activeRun.summary.best_model.primary_metric} = ${activeRun.summary.best_model.primary_score}`
              : activeRun?.summary?.recommended_target
              ? `Target: ${activeRun.summary.recommended_target}`
              : "Run analysis to evaluate models"}
          </div>
        </div>
      </div>

      {/* Analysis Summary + Quality Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="card-surface p-5 lg:col-span-2 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-900">Autonomous Analysis Summary</h2>
              {activeRun && <StatusBadge status={activeRun.status} />}
            </div>
            <p className="mt-3 text-sm leading-relaxed text-slate-600">
              {activeRun?.summary?.executive_summary ||
                "Click 'Run Autonomous Analysis' in the top bar to coordinate all 10 specialized agents and verify analytical findings."}
            </p>
          </div>

          {/* Live Agent Activity Strip */}
          {activeRun && (
            <div className="mt-5 pt-4 border-t border-slate-100">
              <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
                <span className="font-medium text-slate-700">Agent Pipeline Activity ({activeRun.current_stage})</span>
                <span className="font-mono">{activeRun.progress_pct}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden mb-3">
                <div
                  className="h-full bg-indigo-600 transition-all duration-300"
                  style={{ width: `${activeRun.progress_pct}%` }}
                />
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {activeRun.agents.map((ag) => (
                  <div key={ag.agent_key} className="px-2.5 py-1.5 rounded-lg bg-slate-50 border border-slate-200/70">
                    <div className="text-[11px] font-medium text-slate-700 truncate">{ag.agent_name.replace(" Agent", "")}</div>
                    <div className="mt-0.5 flex items-center justify-between">
                      <span className="text-[10px] text-slate-500 capitalize">{ag.status}</span>
                      {ag.duration_ms && <span className="text-[10px] font-mono text-slate-400">{ag.duration_ms}ms</span>}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Documented Quality Score Chart */}
        <div className="card-surface p-5">
          <h2 className="text-base font-semibold text-slate-900">Data Quality Breakdown</h2>
          <p className="text-xs text-slate-500 mt-0.5">{qualityBreakdown.formula || "Documented weighted scoring"}</p>
          <div className="h-48 mt-4">
            {qualityChartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={qualityChartData} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="pillar" width={105} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="score" fill="#4F46E5" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">No profile metrics yet</div>
            )}
          </div>
          <div className="mt-2 space-y-1">
            {Object.entries(qualityComponents).map(([k, v]: [string, any]) => (
              <div key={k} className="flex items-center justify-between text-xs text-slate-600">
                <span className="capitalize">{k.replace("_", " ")} ({Math.round((v.weight || 0) * 100)}%)</span>
                <span className="font-mono text-slate-800">{v.detail}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Important Verified Findings & Recent Reports */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="card-surface p-5 lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-slate-900">Important Verified Findings</h2>
            <Link to="/intelligence" className="text-xs font-medium text-indigo-600 hover:text-indigo-700 inline-flex items-center gap-1">
              Open Intelligence Center <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
          {verifiedFindings.length > 0 ? (
            <div className="space-y-3">
              {verifiedFindings.map((f) => (
                <div key={f.id} className="p-3.5 rounded-lg bg-slate-50/80 border border-slate-200/70">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="badge-indigo uppercase text-[10px]">{f.category}</span>
                      <span className="text-sm font-semibold text-slate-900">{f.title}</span>
                    </div>
                    <VerificationPill status={f.verification_status} quality={f.evidence_quality} />
                  </div>
                  <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">{f.statement}</p>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-10 text-center text-sm text-slate-400">
              <AlertTriangle className="w-5 h-5 mx-auto mb-2 text-slate-300" />
              No verified findings yet. Run autonomous analysis to populate findings.
            </div>
          )}
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-slate-900">Recent Reports</h2>
            <Link to="/reports" className="text-xs font-medium text-indigo-600 hover:text-indigo-700">
              View all
            </Link>
          </div>
          {reports.length > 0 ? (
            <div className="space-y-3">
              {reports.slice(0, 5).map((r) => (
                <div key={r.id} className="p-3 rounded-lg border border-slate-200/80 bg-white">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <FileText className="w-4 h-4 text-indigo-600 shrink-0" />
                      <span className="text-xs font-semibold text-slate-800 truncate">{r.title}</span>
                    </div>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500 line-clamp-2">{r.executive_summary}</p>
                  <div className="mt-2.5 flex items-center gap-2">
                    {r.has_pdf && (
                      <a
                        href={`/api/reports/${r.id}/download/pdf`}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
                      >
                        <Download className="w-3 h-3" /> PDF
                      </a>
                    )}
                    {r.has_xlsx && (
                      <a
                        href={`/api/reports/${r.id}/download/xlsx`}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                      >
                        <Download className="w-3 h-3" /> Excel
                      </a>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-10 text-center text-xs text-slate-400">Reports appear automatically once an analysis run completes.</div>
          )}
        </div>
      </div>
    </div>
  );
};
