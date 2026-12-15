import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Lock, Save, Trash2 } from "lucide-react";
import { useWorkspace } from "../hooks/useWorkspace";
import { api } from "../services/api";

export const SettingsPage: React.FC = () => {
  const { datasets, refreshAll } = useWorkspace();
  const [provider, setProvider] = useState("deterministic");
  const [model, setModel] = useState("datamind-deterministic-engine-v1");
  const [allowExternal, setAllowExternal] = useState(false);
  const [autoRun, setAutoRun] = useState(true);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const settingsQuery = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });

  useEffect(() => {
    if (settingsQuery.data?.preferences) {
      const p = settingsQuery.data.preferences;
      setProvider(p.llm_provider);
      setModel(p.selected_model);
      setAllowExternal(Boolean(p.allow_external_llm_data));
      setAutoRun(Boolean(p.auto_run_pipeline_on_upload));
    }
  }, [settingsQuery.data]);

  const handleSave = async () => {
    setSavedMsg(null);
    await api.updateSettings({
      llm_provider: provider,
      selected_model: model,
      allow_external_llm_data: allowExternal,
      auto_run_pipeline_on_upload: autoRun,
    });
    settingsQuery.refetch();
    setSavedMsg("Settings saved securely.");
  };

  const handleDeleteDataset = async (id: string) => {
    await api.deleteDataset(id);
    refreshAll();
  };

  const status = settingsQuery.data?.provider_status;

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Settings & Governance</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Configure AI providers, data privacy gates, model preferences, and dataset lifecycle management.
        </p>
      </div>

      {/* AI Provider & Privacy */}
      <div className="card-surface p-6 space-y-5">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">AI Provider & Model Configuration</h2>
          <span className={status?.external_llm_ready ? "badge-emerald" : "badge-indigo"}>
            {status?.external_llm_ready ? "External LLM Active" : "Deterministic Engine Active"}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Reasoning Provider</label>
            <select
              value={provider}
              onChange={(e) => {
                const next = e.target.value;
                setProvider(next);
                if (next === "deterministic") setModel("datamind-deterministic-engine-v1");
                if (next === "openai") setModel("gpt-4o-mini");
                if (next === "gemini") setModel("gemini-2.0-flash");
              }}
              className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg bg-white"
            >
              <option value="deterministic">Deterministic Local Engine (No API Key Required)</option>
              <option value="openai">OpenAI / OpenAI-Compatible (Ollama, vLLM)</option>
              <option value="gemini">Google Gemini API</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Model Name</label>
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg font-mono"
            />
          </div>
        </div>

        {/* Privacy Gate */}
        <div className="p-4 rounded-lg bg-slate-50 border border-slate-200/80 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <Lock className="w-4 h-4 text-indigo-600" />
            Privacy & Data Sovereignty Controls
          </div>
          <label className="flex items-start gap-2.5 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={allowExternal}
              onChange={(e) => setAllowExternal(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 text-indigo-600"
            />
            <span>
              <strong>Explicit Consent:</strong> Allow sending aggregated, verified summary statistics (never raw rows) to external AI providers when configured.
            </span>
          </label>
          <label className="flex items-start gap-2.5 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={autoRun}
              onChange={(e) => setAutoRun(e.target.checked)}
              className="mt-0.5 rounded border-slate-300 text-indigo-600"
            />
            <span>Automatically launch the 10-agent autonomous pipeline upon dataset upload.</span>
          </label>
        </div>

        {status && (
          <div className="text-xs text-slate-600 bg-indigo-50/50 border border-indigo-200/60 rounded-lg p-3">
            <strong>Provider Status:</strong> {status.status_message} (Keys are managed solely via server environment variables and never exposed.)
          </div>
        )}

        <div className="flex items-center gap-3">
          <button
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700"
          >
            <Save className="w-3.5 h-3.5" /> Save Settings
          </button>
          {savedMsg && (
            <span className="inline-flex items-center gap-1 text-xs text-emerald-700 font-medium">
              <CheckCircle2 className="w-3.5 h-3.5" /> {savedMsg}
            </span>
          )}
        </div>
      </div>

      {/* Dataset Lifecycle Management */}
      <div className="card-surface p-6">
        <h2 className="text-base font-semibold text-slate-900 mb-3">Dataset Management ({datasets.length})</h2>
        {datasets.length > 0 ? (
          <div className="divide-y divide-slate-100">
            {datasets.map((d) => (
              <div key={d.id} className="py-3 flex items-center justify-between gap-3 text-xs">
                <div>
                  <div className="font-semibold text-slate-900">
                    {d.name} <span className="badge-slate ml-1">v{d.version}</span>
                  </div>
                  <div className="text-slate-500 mt-0.5">
                    {d.row_count.toLocaleString()} rows × {d.column_count} cols · Quality {d.quality_score ?? "—"}/100
                  </div>
                </div>
                <button
                  onClick={() => handleDeleteDataset(d.id)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-rose-200 text-rose-600 hover:bg-rose-50"
                >
                  <Trash2 className="w-3.5 h-3.5" /> Delete
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-400">No datasets stored in workspace.</div>
        )}
      </div>
    </div>
  );
};
