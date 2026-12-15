import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Check, Database, FileSpreadsheet, Search, Sparkles, UploadCloud } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";

export const DataWorkspacePage: React.FC = () => {
  const { activeDatasetId, setActiveDatasetId, setActiveRunId, refreshAll } = useWorkspace();
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [filterCol, setFilterCol] = useState("");
  const [filterVal, setFilterVal] = useState("");
  const [selectedCol, setSelectedCol] = useState<string | null>(null);
  const [selectedActions, setSelectedActions] = useState<string[]>([]);
  const [cleaningBusy, setCleaningBusy] = useState(false);
  const [cleaningMsg, setCleaningMsg] = useState<string | null>(null);

  const samplesQuery = useQuery({ queryKey: ["samples"], queryFn: api.listSamples });

  const detailQuery = useQuery({
    queryKey: ["dataset-detail", activeDatasetId],
    queryFn: () => (activeDatasetId ? api.getDataset(activeDatasetId) : Promise.resolve(null)),
    enabled: Boolean(activeDatasetId),
  });

  const previewQuery = useQuery({
    queryKey: ["dataset-preview", activeDatasetId, page, search, filterCol, filterVal],
    queryFn: () =>
      activeDatasetId
        ? api.previewDataset(activeDatasetId, {
            page,
            page_size: 20,
            search: search || undefined,
            filter_column: filterCol || undefined,
            filter_value: filterVal || undefined,
          })
        : Promise.resolve(null),
    enabled: Boolean(activeDatasetId),
  });

  const cleaningQuery = useQuery({
    queryKey: ["cleaning-proposal", activeDatasetId],
    queryFn: () => (activeDatasetId ? api.getCleaningProposal(activeDatasetId) : Promise.resolve(null)),
    enabled: Boolean(activeDatasetId),
  });

  const handleFileUpload = async (file: File) => {
    setUploading(true);
    setUploadError(null);
    try {
      const res = await api.uploadDataset(file, true);
      setActiveDatasetId(res.dataset.id);
      if (res.run_id) setActiveRunId(res.run_id);
      refreshAll();
    } catch (err: any) {
      setUploadError(err.message || "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleLoadSample = async (filename: string) => {
    setUploading(true);
    setUploadError(null);
    try {
      const res = await api.loadSample(filename);
      setActiveDatasetId(res.dataset_id);
      if (res.run_id) setActiveRunId(res.run_id);
      refreshAll();
    } catch (err: any) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const toggleAction = (id: string) => {
    setSelectedActions((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleApplyCleaning = async () => {
    if (!activeDatasetId || selectedActions.length === 0) return;
    setCleaningBusy(true);
    setCleaningMsg(null);
    try {
      const res = await api.applyCleaning(activeDatasetId, selectedActions);
      setActiveDatasetId(res.cleaned_dataset.id);
      setActiveRunId(res.run_id);
      setSelectedActions([]);
      setCleaningMsg(
        `Created cleaned version '${res.cleaned_dataset.name}' (Quality Score: ${res.cleaned_dataset.quality_score}/100). Original dataset preserved.`
      );
      refreshAll();
    } catch (err: any) {
      setCleaningMsg(`Error: ${err.message}`);
    } finally {
      setCleaningBusy(false);
    }
  };

  const columns = detailQuery.data?.columns || [];
  const activeColMeta = columns.find((c) => c.name === selectedCol) || columns[0] || null;
  const proposal = cleaningQuery.data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Data Workspace</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Upload datasets (CSV, XLSX, XLS, JSON), explore column distributions, and review non-destructive cleaning proposals.
        </p>
      </div>

      {/* Upload Dropzone + Samples */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file) handleFileUpload(file);
          }}
          className={`card-surface p-6 lg:col-span-2 border-dashed border-2 transition-colors flex flex-col items-center justify-center text-center ${
            dragging ? "border-indigo-500 bg-indigo-50/40" : "border-slate-300"
          }`}
        >
          <UploadCloud className="w-9 h-9 text-indigo-600 mb-2" />
          <div className="text-sm font-semibold text-slate-900">
            {uploading ? "Uploading & launching autonomous agents..." : "Drag and drop CSV, Excel (.xlsx/.xls), or JSON dataset"}
          </div>
          <p className="text-xs text-slate-500 mt-1">Original uploaded files are stored immutably and never overwritten.</p>
          <label className="mt-4 cursor-pointer px-4 py-2 rounded-lg bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700">
            Browse Files
            <input
              type="file"
              accept=".csv,.xlsx,.xls,.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFileUpload(file);
              }}
            />
          </label>
          {uploadError && <p className="mt-3 text-xs text-rose-600 font-medium">{uploadError}</p>}
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Sparkles className="w-4 h-4 text-indigo-600" />
            Quick-Load Sample Datasets
          </div>
          <p className="text-xs text-slate-500 mt-1">Pre-built realistic datasets with anomalies, missingness, and predictive drivers.</p>
          <div className="mt-4 space-y-2.5">
            {(samplesQuery.data || []).map((s) => (
              <button
                key={s.filename}
                onClick={() => handleLoadSample(s.filename)}
                disabled={uploading}
                className="w-full flex items-center justify-between p-3 rounded-lg border border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/40 text-left transition-colors"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <FileSpreadsheet className="w-4 h-4 text-indigo-600 shrink-0" />
                  <div className="truncate">
                    <div className="text-xs font-semibold text-slate-800 truncate">{s.name}</div>
                    <div className="text-[11px] text-slate-500">{(s.size_bytes / 1024).toFixed(1)} KB</div>
                  </div>
                </div>
                <span className="text-[11px] font-medium text-indigo-600">Load</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {activeDatasetId && (
        <>
          {/* Column Explorer */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="card-surface p-5 lg:col-span-2">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-base font-semibold text-slate-900">Column Explorer ({columns.length})</h2>
                <span className="text-xs text-slate-500">Click any column to inspect distribution</span>
              </div>
              <div className="overflow-x-auto max-h-80">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500 uppercase text-[11px] sticky top-0">
                    <tr>
                      <th className="py-2 px-3">Column</th>
                      <th className="py-2 px-3">Semantic Type</th>
                      <th className="py-2 px-3">Missing</th>
                      <th className="py-2 px-3">Unique</th>
                      <th className="py-2 px-3">Summary</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {columns.map((c) => (
                      <tr
                        key={c.name}
                        onClick={() => setSelectedCol(c.name)}
                        className={`cursor-pointer hover:bg-indigo-50/40 ${
                          activeColMeta?.name === c.name ? "bg-indigo-50/60" : ""
                        }`}
                      >
                        <td className="py-2 px-3 font-medium text-slate-800">{c.name}</td>
                        <td className="py-2 px-3">
                          <span className="badge-slate capitalize">{c.semantic_type}</span>
                        </td>
                        <td className="py-2 px-3 font-mono">{c.missing_count} ({c.missing_pct}%)</td>
                        <td className="py-2 px-3 font-mono">{c.unique_count}</td>
                        <td className="py-2 px-3 text-slate-500 font-mono">
                          {c.stats?.mean !== undefined
                            ? `μ=${Number(c.stats.mean).toFixed(2)}, med=${Number(c.stats.median).toFixed(2)}`
                            : c.top_values?.[0]
                            ? `Top: ${c.top_values[0].value} (${c.top_values[0].pct}%)`
                            : c.pandas_dtype}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card-surface p-5">
              <h2 className="text-base font-semibold text-slate-900">
                {activeColMeta ? `Inspector: ${activeColMeta.name}` : "Column Inspector"}
              </h2>
              {activeColMeta ? (
                <div className="mt-3 space-y-3">
                  <div className="flex items-center gap-2">
                    <span className="badge-indigo capitalize">{activeColMeta.semantic_type}</span>
                    <span className="badge-slate font-mono">{activeColMeta.pandas_dtype}</span>
                  </div>
                  {activeColMeta.histogram && activeColMeta.histogram.length > 0 && (
                    <div className="h-40">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={activeColMeta.histogram}>
                          <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Bar dataKey="count" fill="#6366F1" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                  {activeColMeta.top_values && activeColMeta.top_values.length > 0 && (
                    <div className="space-y-1.5">
                      {activeColMeta.top_values.slice(0, 6).map((tv) => (
                        <div key={tv.value} className="flex items-center justify-between text-xs">
                          <span className="text-slate-700 truncate max-w-[160px]">{tv.value}</span>
                          <span className="font-mono text-slate-500">{tv.count} ({tv.pct}%)</span>
                        </div>
                      ))}
                    </div>
                  )}
                  {activeColMeta.stats && Object.keys(activeColMeta.stats).length > 0 && (
                    <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-100 text-xs">
                      {Object.entries(activeColMeta.stats).slice(0, 8).map(([k, v]) => (
                        <div key={k} className="bg-slate-50 rounded p-2">
                          <div className="text-[10px] uppercase text-slate-400">{k}</div>
                          <div className="font-mono text-slate-800 truncate">{String(v)}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-xs text-slate-400 mt-4">Select a column to inspect statistics.</div>
              )}
            </div>
          </div>

          {/* Dataset Preview with Search & Filtering */}
          <div className="card-surface p-5">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-indigo-600" />
                <h2 className="text-base font-semibold text-slate-900">Dataset Preview</h2>
                <span className="text-xs text-slate-500">
                  ({previewQuery.data?.total_matched?.toLocaleString() ?? 0} matching rows)
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                  <input
                    value={search}
                    onChange={(e) => {
                      setSearch(e.target.value);
                      setPage(1);
                    }}
                    placeholder="Search across rows..."
                    className="pl-8 pr-3 py-1.5 text-xs border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
                  />
                </div>
                <select
                  value={filterCol}
                  onChange={(e) => {
                    setFilterCol(e.target.value);
                    setPage(1);
                  }}
                  className="py-1.5 px-2.5 text-xs border border-slate-200 rounded-lg bg-white"
                >
                  <option value="">Filter column...</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>{c.name}</option>
                  ))}
                </select>
                {filterCol && (
                  <input
                    value={filterVal}
                    onChange={(e) => {
                      setFilterVal(e.target.value);
                      setPage(1);
                    }}
                    placeholder={`Contains in ${filterCol}...`}
                    className="px-2.5 py-1.5 text-xs border border-slate-200 rounded-lg"
                  />
                )}
              </div>
            </div>

            <div className="overflow-x-auto border border-slate-200 rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    {(previewQuery.data?.columns || []).map((col) => (
                      <th key={col} className="py-2 px-3 font-semibold whitespace-nowrap">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(previewQuery.data?.rows || []).map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      {(previewQuery.data?.columns || []).map((col) => (
                        <td key={col} className="py-1.5 px-3 whitespace-nowrap text-slate-700">
                          {row[col] === null || row[col] === undefined ? (
                            <span className="text-rose-400 italic">null</span>
                          ) : (
                            String(row[col])
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
              <span>Page {page}</span>
              <div className="flex gap-2">
                <button
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-2.5 py-1 rounded border border-slate-200 disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  disabled={(previewQuery.data?.rows?.length || 0) < 20}
                  onClick={() => setPage((p) => p + 1)}
                  className="px-2.5 py-1 rounded border border-slate-200 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>

          {/* Non-Destructive Data Cleaning Workspace */}
          <div className="card-surface p-5">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Data Cleaning Workspace (Non-Destructive)</h2>
                <p className="text-xs text-slate-500">
                  Review Agent 3's proposed fixes and approve changes to create a new versioned dataset. Original data is never overwritten.
                </p>
              </div>
              <div className="flex items-center gap-2">
                {proposal && proposal.actions.length > 0 && (
                  <button
                    onClick={() => setSelectedActions(proposal.actions.map((a) => a.action_id))}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 hover:bg-slate-50"
                  >
                    Select All ({proposal.actions.length})
                  </button>
                )}
                <button
                  onClick={handleApplyCleaning}
                  disabled={selectedActions.length === 0 || cleaningBusy}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Check className="w-3.5 h-3.5" />
                  {cleaningBusy ? "Applying..." : `Approve & Create Cleaned Version (${selectedActions.length})`}
                </button>
              </div>
            </div>

            {cleaningMsg && (
              <div className="mb-4 p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-xs text-emerald-800 font-medium">
                {cleaningMsg}
              </div>
            )}

            {proposal && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                  <div className="text-[11px] text-slate-500">Rows (Before → After)</div>
                  <div className="text-sm font-semibold font-mono text-slate-900">
                    {proposal.original_rows} → {proposal.proposed_rows}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                  <div className="text-[11px] text-slate-500">Missing Cells (Before → After)</div>
                  <div className="text-sm font-semibold font-mono text-slate-900">
                    {proposal.original_missing_cells} → {proposal.proposed_missing_cells}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                  <div className="text-[11px] text-slate-500">Duplicate Rows</div>
                  <div className="text-sm font-semibold font-mono text-slate-900">{proposal.duplicate_rows_found}</div>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70">
                  <div className="text-[11px] text-slate-500">Proposed Actions</div>
                  <div className="text-sm font-semibold font-mono text-slate-900">{proposal.actions.length}</div>
                </div>
              </div>
            )}

            {proposal && proposal.actions.length > 0 ? (
              <div className="space-y-2.5">
                {proposal.actions.map((act) => {
                  const checked = selectedActions.includes(act.action_id);
                  return (
                    <label
                      key={act.action_id}
                      className={`flex items-start gap-3 p-3.5 rounded-lg border cursor-pointer transition-colors ${
                        checked ? "border-indigo-400 bg-indigo-50/40" : "border-slate-200 bg-white hover:bg-slate-50"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleAction(act.action_id)}
                        className="mt-1 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                      />
                      <div className="flex-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-semibold text-slate-900">{act.recommended_strategy}</span>
                          {act.column && <span className="badge-indigo font-mono">{act.column}</span>}
                          <span className={act.destructive ? "badge-amber" : "badge-slate"}>
                            {act.destructive ? "Modifies/Removes Rows" : "Non-destructive Impute"}
                          </span>
                          <span className="text-[11px] font-mono text-slate-500">{act.affected_rows} rows affected</span>
                        </div>
                        <p className="mt-1 text-xs text-slate-600">{act.rationale}</p>
                        {(act.preview_before.length > 0 || act.preview_after.length > 0) && (
                          <div className="mt-2 text-[11px] font-mono text-slate-500">
                            Before: {JSON.stringify(act.preview_before)} → After: {JSON.stringify(act.preview_after)}
                          </div>
                        )}
                      </div>
                    </label>
                  );
                })}
              </div>
            ) : (
              <div className="py-6 text-center text-xs text-slate-500">
                No cleaning issues detected — this dataset version is already clean!
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
