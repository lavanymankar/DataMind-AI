import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, FileSpreadsheet, FileText, ShieldCheck } from "lucide-react";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";
import { VerificationPill } from "../components/StatusBadge";

export const ReportsPage: React.FC = () => {
  const { activeDatasetId } = useWorkspace();
  const [selectedReportId, setSelectedReportId] = useState<string | null>(null);

  const reportsQuery = useQuery({
    queryKey: ["reports", activeDatasetId],
    queryFn: () => api.listReports(activeDatasetId || undefined),
  });

  const reports = reportsQuery.data || [];

  useEffect(() => {
    if (reports.length > 0 && (!selectedReportId || !reports.some((r) => r.id === selectedReportId))) {
      setSelectedReportId(reports[0].id);
    }
  }, [reports, selectedReportId]);

  const detailQuery = useQuery({
    queryKey: ["report-detail", selectedReportId],
    queryFn: () => (selectedReportId ? api.getReport(selectedReportId) : Promise.resolve(null)),
    enabled: Boolean(selectedReportId),
  });

  const rep = detailQuery.data?.report;

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Verified Reports</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Executive reports compiled exclusively from Evidence-Verified findings, with PDF and Excel exports.
          </p>
        </div>
        {selectedReportId && (
          <div className="flex items-center gap-2">
            <a
              href={`/api/reports/${selectedReportId}/download/pdf`}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700"
            >
              <Download className="w-3.5 h-3.5" /> Export PDF
            </a>
            <a
              href={`/api/reports/${selectedReportId}/download/xlsx`}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-600 text-white text-xs font-semibold hover:bg-emerald-700"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" /> Export Excel
            </a>
          </div>
        )}
      </div>

      {reports.length === 0 ? (
        <div className="card-surface p-10 text-center text-sm text-slate-500">
          No reports generated yet. Run autonomous analysis on a dataset to generate a verified PDF & Excel report.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
          {/* Report Selector List */}
          <div className="card-surface p-4 space-y-2 h-fit">
            <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Generated Reports</div>
            {reports.map((r) => (
              <button
                key={r.id}
                onClick={() => setSelectedReportId(r.id)}
                className={`w-full text-left p-3 rounded-lg border text-xs transition-colors ${
                  selectedReportId === r.id
                    ? "border-indigo-400 bg-indigo-50/50"
                    : "border-slate-200 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-center gap-2 font-semibold text-slate-900">
                  <FileText className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
                  <span className="truncate">{r.title}</span>
                </div>
                <div className="text-[11px] text-slate-400 mt-1">{new Date(r.created_at).toLocaleString()}</div>
              </button>
            ))}
          </div>

          {/* Report Document */}
          {rep && (
            <div className="lg:col-span-3 space-y-6">
              <div className="card-surface p-6 space-y-5">
                <div className="border-b border-slate-100 pb-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-xl font-semibold text-slate-900">{rep.title}</h2>
                    <span className="badge-emerald">
                      <ShieldCheck className="w-3.5 h-3.5" />
                      {rep.sections?.verification_audit?.pass_rate ?? 100}% Verification Pass
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1">Objective: {rep.objective}</p>
                </div>

                <div>
                  <h3 className="text-sm font-semibold text-slate-900 mb-2">Executive Summary</h3>
                  <p className="text-sm text-slate-700 leading-relaxed">{rep.executive_summary}</p>
                </div>

                {/* KPI Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {Object.entries(rep.kpis || {}).map(([k, v]) => (
                    <div key={k} className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                      <div className="text-[10px] uppercase text-slate-400">{k.replace(/_/g, " ")}</div>
                      <div className="text-xs font-semibold text-slate-900 mt-1">{String(v)}</div>
                    </div>
                  ))}
                </div>

                {/* Verified Findings */}
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 mb-3">
                    Verified Findings ({(rep.verified_findings || []).length})
                  </h3>
                  <div className="space-y-2.5">
                    {(rep.verified_findings || []).map((f: any) => (
                      <div key={f.id} className="p-3 rounded-lg border border-slate-200/80 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-slate-900">{f.title}</span>
                          <VerificationPill status={f.verification_status} quality={f.evidence_quality} />
                        </div>
                        <p className="mt-1 text-slate-600">{f.statement}</p>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Methodology & Limitations */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3 border-t border-slate-100">
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Methodology</h3>
                    <ul className="list-disc pl-4 space-y-1 text-xs text-slate-600">
                      {(rep.methodology || []).map((m: string, i: number) => (
                        <li key={i}>{m}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">Assumptions & Limitations</h3>
                    <ul className="list-disc pl-4 space-y-1 text-xs text-slate-600">
                      {(rep.limitations || []).map((l: string, i: number) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
