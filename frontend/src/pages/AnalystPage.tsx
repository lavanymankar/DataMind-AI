import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Clock, Send, ShieldCheck, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";
import type { NLQueryResult } from "../types/api";

const SUGGESTED_QUESTIONS = [
  "What are the most important findings in this dataset?",
  "Why did performance decrease in the lowest quartile?",
  "Which segment performs best?",
  "Identify unusual records and statistical anomalies",
  "Predict future performance and top drivers",
  "What happens if marketing spend increases by 15%?",
];

export const AnalystPage: React.FC = () => {
  const { activeDatasetId, activeRunId, activeDataset } = useWorkspace();
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeResult, setActiveResult] = useState<NLQueryResult | null>(null);

  const historyQuery = useQuery({
    queryKey: ["analyst-history", activeDatasetId],
    queryFn: () => (activeDatasetId ? api.getAnalystHistory(activeDatasetId) : Promise.resolve([])),
    enabled: Boolean(activeDatasetId),
  });

  const handleSubmit = async (qText?: string) => {
    const q = (qText ?? question).trim();
    if (!q || !activeDatasetId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.askAnalyst(activeDatasetId, q, activeRunId || undefined);
      setActiveResult(res);
      if (!qText) setQuestion("");
      historyQuery.refetch();
    } catch (err: any) {
      setError(err.message || "Query failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">AI Analyst Workspace</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Controlled tool-based analytical intelligence: every question resolves dataset columns, runs real computations, and passes Evidence Verification.
        </p>
      </div>

      {/* Query Input */}
      <div className="card-surface p-5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSubmit();
          }}
          className="flex flex-col sm:flex-row gap-3"
        >
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={!activeDatasetId || loading}
            placeholder={
              activeDataset
                ? `Ask an analytical question about ${activeDataset.name}...`
                : "Upload or load a dataset first..."
            }
            className="flex-1 px-4 py-2.5 text-sm border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
          />
          <button
            type="submit"
            disabled={!activeDatasetId || loading || !question.trim()}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 disabled:opacity-50"
          >
            <Send className="w-4 h-4" />
            {loading ? "Computing..." : "Investigate"}
          </button>
        </form>

        <div className="mt-3 flex flex-wrap gap-2">
          {SUGGESTED_QUESTIONS.map((sq) => (
            <button
              key={sq}
              type="button"
              disabled={!activeDatasetId || loading}
              onClick={() => handleSubmit(sq)}
              className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-slate-600 hover:bg-indigo-50 hover:text-indigo-700 hover:border-indigo-200 transition-colors"
            >
              {sq}
            </button>
          ))}
        </div>
        {error && <p className="mt-3 text-xs text-rose-600 font-medium">{error}</p>}
      </div>

      {/* Active Result */}
      {activeResult && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 space-y-6">
            <div className="card-surface p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-indigo-600" />
                  <h2 className="text-sm font-semibold text-slate-900">Verified Analytical Answer</h2>
                </div>
                <div className="flex items-center gap-2">
                  <span className="badge-indigo font-mono">{activeResult.intent}</span>
                  <span className="badge-emerald">
                    <ShieldCheck className="w-3 h-3" /> Verified
                  </span>
                </div>
              </div>
              <p className="text-sm text-slate-700 leading-relaxed">{activeResult.answer}</p>

              {/* Dataset References */}
              <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap gap-4 text-[11px] text-slate-500 font-mono">
                <span>Dataset: {activeResult.references.dataset_name}</span>
                <span>Rows: {activeResult.references.rows_analyzed.toLocaleString()}</span>
                <span>Columns: {activeResult.references.columns_referenced.join(", ") || "Auto"}</span>
                <span>Duration: {activeResult.references.total_duration_ms}ms</span>
              </div>
            </div>

            {/* Supporting Chart */}
            {activeResult.chart && activeResult.chart.data?.length > 0 && (
              <div className="card-surface p-5">
                <h3 className="text-sm font-semibold text-slate-900 mb-3">{activeResult.chart.title}</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    {activeResult.chart.type === "line" ? (
                      <LineChart data={activeResult.chart.data}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey={activeResult.chart.x_key} tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey={activeResult.chart.y_key} stroke="#4F46E5" strokeWidth={2} />
                        {activeResult.chart.secondary_y_key && (
                          <Line
                            type="monotone"
                            dataKey={activeResult.chart.secondary_y_key}
                            stroke="#7C3AED"
                            strokeDasharray="5 5"
                            strokeWidth={2}
                          />
                        )}
                      </LineChart>
                    ) : (
                      <BarChart data={activeResult.chart.data}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey={activeResult.chart.x_key} tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey={activeResult.chart.y_key} fill="#4F46E5" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    )}
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Supporting Highlights */}
            {activeResult.verified_findings.length > 0 && (
              <div className="card-surface p-5">
                <h3 className="text-sm font-semibold text-slate-900 mb-3">Supporting Evidence</h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {activeResult.verified_findings.map((vf, i) => (
                    <div key={i} className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-800 truncate">{vf.title}</span>
                        <span className="badge-indigo font-mono shrink-0">{vf.metric}</span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-600">{vf.detail}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Execution Timeline */}
          <div className="card-surface p-5 h-fit">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Analytical Execution Timeline</h3>
            <div className="space-y-3">
              {activeResult.execution_timeline.map((step, i) => (
                <div key={i} className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800">{step.step}</span>
                    <span className="inline-flex items-center gap-1 text-[11px] font-mono text-emerald-700">
                      <CheckCircle2 className="w-3 h-3" /> {step.duration_ms}ms
                    </span>
                  </div>
                  <div className="text-[11px] text-indigo-600 font-medium mt-0.5">{step.agent}</div>
                  <p className="mt-1 text-slate-600">{step.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Query History */}
      {(historyQuery.data || []).length > 0 && (
        <div className="card-surface p-5">
          <div className="flex items-center gap-2 mb-3">
            <Clock className="w-4 h-4 text-slate-500" />
            <h3 className="text-sm font-semibold text-slate-900">Recent Analytical Queries</h3>
          </div>
          <div className="space-y-2">
            {historyQuery.data!.slice(0, 6).map((h) => (
              <button
                key={h.id}
                onClick={() => setActiveResult(h.result)}
                className="w-full text-left p-2.5 rounded-lg border border-slate-200/80 hover:bg-slate-50 flex items-center justify-between gap-3 text-xs"
              >
                <span className="font-medium text-slate-800 truncate">{h.question}</span>
                <span className="badge-slate font-mono shrink-0">{h.intent}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
