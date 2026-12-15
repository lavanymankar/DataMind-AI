import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Play, RotateCcw, SlidersHorizontal } from "lucide-react";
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

export const SimulationPage: React.FC = () => {
  const { activeDatasetId, activeRunId } = useWorkspace();
  const [targetCol, setTargetCol] = useState<string>("");
  const [adjustments, setAdjustments] = useState<Record<string, number>>({});
  const [sweepFeature, setSweepFeature] = useState<string>("");
  const [simResult, setSimResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const detailQuery = useQuery({
    queryKey: ["dataset-detail", activeDatasetId],
    queryFn: () => (activeDatasetId ? api.getDataset(activeDatasetId) : Promise.resolve(null)),
    enabled: Boolean(activeDatasetId),
  });

  const numCols = (detailQuery.data?.columns || [])
    .filter((c) => c.semantic_type === "numerical")
    .map((c) => c.name);

  useEffect(() => {
    if (detailQuery.data?.profile?.recommended_target && numCols.includes(detailQuery.data.profile.recommended_target)) {
      setTargetCol(detailQuery.data.profile.recommended_target);
    } else if (numCols.length > 0 && !targetCol) {
      setTargetCol(numCols[numCols.length - 1]);
    }
  }, [detailQuery.data]);

  const runSim = async (overrideAdj?: Record<string, number>, overrideSweep?: string) => {
    if (!activeDatasetId) return;
    setLoading(true);
    setError(null);
    const adjMap = overrideAdj ?? adjustments;
    const adjList = Object.entries(adjMap)
      .filter(([, val]) => val !== 0)
      .map(([feature, value]) => ({ feature, mode: "percent", value }));

    try {
      const res = await api.runSimulation({
        dataset_id: activeDatasetId,
        run_id: activeRunId || undefined,
        target_column: targetCol || undefined,
        adjustments: adjList,
        sweep_feature: overrideSweep || sweepFeature || undefined,
      });
      setSimResult(res);
      if (!sweepFeature && res.sweep_feature) setSweepFeature(res.sweep_feature);
    } catch (err: any) {
      setError(err.message || "Simulation failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (activeDatasetId && targetCol) {
      runSim({}, "");
    }
  }, [activeDatasetId, targetCol]);

  const comparisonData = simResult
    ? [
        { scenario: "Baseline", mean: simResult.baseline.mean },
        { scenario: "Simulated", mean: simResult.scenario.mean },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">What-If Simulation</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Adjust controllable business levers and recalculate projected outcomes using the fitted predictive pipeline or empirical OLS elasticity.
          </p>
        </div>
        {numCols.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">Target Outcome:</span>
            <select
              value={targetCol}
              onChange={(e) => {
                setTargetCol(e.target.value);
                setAdjustments({});
              }}
              className="text-xs font-medium bg-white border border-slate-200 rounded-lg px-3 py-1.5"
            >
              {numCols.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}
      </div>

      {!activeDatasetId ? (
        <div className="card-surface p-10 text-center text-sm text-slate-500">Select or upload a dataset to run simulations.</div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Adjustable Sliders */}
          <div className="card-surface p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <SlidersHorizontal className="w-4 h-4 text-indigo-600" />
                Controllable Variables
              </div>
              <button
                onClick={() => {
                  setAdjustments({});
                  runSim({});
                }}
                className="text-xs text-slate-500 hover:text-slate-800 inline-flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" /> Reset
              </button>
            </div>

            <div className="space-y-4">
              {(simResult?.controllable_features || []).slice(0, 6).map((feat: any) => {
                const val = adjustments[feat.feature] ?? 0;
                return (
                  <div key={feat.feature} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-800">{feat.feature}</span>
                      <span className={`font-mono font-semibold ${val > 0 ? "text-emerald-600" : val < 0 ? "text-rose-600" : "text-slate-500"}`}>
                        {val > 0 ? `+${val}%` : `${val}%`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-50}
                      max={50}
                      step={5}
                      value={val}
                      onChange={(e) => setAdjustments((prev) => ({ ...prev, [feat.feature]: Number(e.target.value) }))}
                      className="w-full accent-indigo-600"
                    />
                    <div className="text-[10px] font-mono text-slate-400">Baseline mean: {feat.current_mean}</div>
                  </div>
                );
              })}
            </div>

            <button
              onClick={() => runSim()}
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {loading ? "Recalculating..." : "Recalculate Scenario"}
            </button>
            {error && <p className="text-xs text-rose-600">{error}</p>}
          </div>

          {/* Outcomes & Charts */}
          <div className="lg:col-span-2 space-y-6">
            {simResult && (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div className="card-surface p-4">
                    <div className="text-xs text-slate-500">Baseline Mean ({simResult.target_column})</div>
                    <div className="text-xl font-semibold font-mono mt-1">{simResult.baseline.mean.toLocaleString()}</div>
                  </div>
                  <div className="card-surface p-4">
                    <div className="text-xs text-slate-500">Simulated Mean</div>
                    <div className="text-xl font-semibold font-mono text-indigo-700 mt-1">
                      {simResult.scenario.mean.toLocaleString()}
                    </div>
                  </div>
                  <div className="card-surface p-4">
                    <div className="text-xs text-slate-500">Projected Impact</div>
                    <div
                      className={`text-xl font-semibold font-mono mt-1 ${
                        simResult.impact.pct_change >= 0 ? "text-emerald-600" : "text-rose-600"
                      }`}
                    >
                      {simResult.impact.pct_change >= 0 ? "+" : ""}
                      {simResult.impact.pct_change}%
                    </div>
                    <div className="text-[11px] font-mono text-slate-400">
                      Total Δ: {simResult.impact.total_change >= 0 ? "+" : ""}{simResult.impact.total_change.toLocaleString()}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="card-surface p-5">
                    <h3 className="text-sm font-semibold text-slate-900 mb-3">Scenario Comparison</h3>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={comparisonData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                          <XAxis dataKey="scenario" tick={{ fontSize: 11 }} />
                          <YAxis tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Bar dataKey="mean" fill="#4F46E5" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="card-surface p-5">
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="text-sm font-semibold text-slate-900">Sensitivity Analysis</h3>
                      <select
                        value={sweepFeature || simResult.sweep_feature || ""}
                        onChange={(e) => {
                          setSweepFeature(e.target.value);
                          runSim(undefined, e.target.value);
                        }}
                        className="text-[11px] border border-slate-200 rounded px-2 py-1"
                      >
                        {(simResult.controllable_features || []).map((f: any) => (
                          <option key={f.feature} value={f.feature}>{f.feature}</option>
                        ))}
                      </select>
                    </div>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={simResult.sensitivity_curve}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                          <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Line type="monotone" dataKey="projected_mean" stroke="#7C3AED" strokeWidth={2} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                <div className="card-surface p-4 text-xs text-slate-600 space-y-1">
                  <div className="font-semibold text-slate-800">
                    Simulation Engine: {simResult.engine_used} (R² = {simResult.model_r2})
                  </div>
                  <ul className="list-disc pl-5 space-y-0.5">
                    {(simResult.assumptions || []).map((a: string, i: number) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
