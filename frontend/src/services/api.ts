import type {
  AnalysisRunDetail,
  AnalysisRunSummary,
  CleaningProposal,
  DatasetDetail,
  DatasetSummary,
  NLQueryResult,
  ReportSummary,
} from "../types/api";

const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request<{ status: string; app: string; version: string; built_by: string }>("/health"),

  listDatasets: () => request<DatasetSummary[]>("/datasets"),
  getDataset: (id: string) => request<DatasetDetail>(`/datasets/${id}`),
  deleteDataset: (id: string) => request<{ deleted: boolean }>(`/datasets/${id}`, { method: "DELETE" }),

  uploadDataset: (file: File, autoAnalyze = true, targetColumn?: string) => {
    const form = new FormData();
    form.append("file", file);
    const params = new URLSearchParams({ auto_analyze: String(autoAnalyze) });
    if (targetColumn) params.set("target_column", targetColumn);
    return request<{ dataset: DatasetSummary; run_id: string | null }>(`/datasets/upload?${params}`, {
      method: "POST",
      body: form,
    });
  },

  listSamples: () => request<{ filename: string; name: string; size_bytes: number }[]>("/datasets/samples"),
  loadSample: (filename: string) =>
    request<{ dataset_id: string; name: string; run_id: string }>(`/datasets/samples/${filename}/load`, {
      method: "POST",
    }),

  previewDataset: (
    id: string,
    params: { page?: number; page_size?: number; search?: string; filter_column?: string; filter_value?: string }
  ) => {
    const qs = new URLSearchParams();
    if (params.page) qs.set("page", String(params.page));
    if (params.page_size) qs.set("page_size", String(params.page_size));
    if (params.search) qs.set("search", params.search);
    if (params.filter_column) qs.set("filter_column", params.filter_column);
    if (params.filter_value) qs.set("filter_value", params.filter_value);
    return request<{ columns: string[]; rows: Record<string, any>[]; total_matched: number; page: number; page_size: number }>(
      `/datasets/${id}/preview?${qs}`
    );
  },

  getCleaningProposal: (id: string) => request<CleaningProposal>(`/datasets/${id}/cleaning/proposal`),
  applyCleaning: (id: string, approvedActionIds: string[], newVersionName?: string) =>
    request<{ cleaned_dataset: DatasetSummary; run_id: string }>(`/datasets/${id}/cleaning/apply`, {
      method: "POST",
      body: JSON.stringify({
        approved_action_ids: approvedActionIds,
        new_version_name: newVersionName,
        user_confirmed: true,
      }),
    }),

  startRun: (datasetId: string, objective: string, targetColumn?: string) =>
    request<{ run_id: string; status: string }>("/analysis/run", {
      method: "POST",
      body: JSON.stringify({ dataset_id: datasetId, objective, target_column: targetColumn || null }),
    }),
  listRuns: (datasetId?: string) =>
    request<AnalysisRunSummary[]>(datasetId ? `/analysis/runs?dataset_id=${datasetId}` : "/analysis/runs"),
  getRun: (runId: string) => request<AnalysisRunDetail>(`/analysis/runs/${runId}`),

  askAnalyst: (datasetId: string, question: string, runId?: string) =>
    request<NLQueryResult>("/analyst/query", {
      method: "POST",
      body: JSON.stringify({ dataset_id: datasetId, question, run_id: runId || null }),
    }),
  getAnalystHistory: (datasetId: string) =>
    request<{ id: string; question: string; intent: string; result: NLQueryResult; created_at: string }[]>(
      `/analyst/history?dataset_id=${datasetId}`
    ),

  runSimulation: (payload: {
    dataset_id: string;
    run_id?: string;
    target_column?: string;
    adjustments: { feature: string; mode: string; value: number }[];
    sweep_feature?: string;
  }) =>
    request<any>("/simulations/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  predictRecord: (payload: { dataset_id: string; run_id: string; features: Record<string, any> }) =>
    request<any>("/predictions/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listReports: (datasetId?: string) =>
    request<ReportSummary[]>(datasetId ? `/reports?dataset_id=${datasetId}` : "/reports"),
  getReport: (reportId: string) => request<{ id: string; title: string; executive_summary: string; report: any; created_at: string }>(`/reports/${reportId}`),

  getSettings: () => request<{ preferences: any; provider_status: any }>("/settings"),
  updateSettings: (payload: Record<string, any>) =>
    request<{ preferences: any; provider_status: any }>("/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
};
