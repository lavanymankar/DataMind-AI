import React, { useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, Cpu, GitBranch, Lightbulb, ShieldCheck } from "lucide-react";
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
import { StatusBadge, VerificationPill } from "../components/StatusBadge";

type TabKey = "anomalies" | "statistical" | "predictive" | "root_cause" | "recommendations" | "verification";

export const IntelligencePage: React.FC = () => {
  const { activeRun } = useWorkspace();
  const [tab, setTab] = useState<TabKey>("anomalies");

  if (!activeRun) {
    return (
      <div className="card-surface p-10 text-center text-sm text-slate-500">
        No analysis run selected. Upload a dataset or run autonomous analysis first.
      </div>
    );
  }

  const getOut = (k: string) => activeRun.agents.find((a) => a.agent_key === k)?.output || {};
  const anom = getOut("anomaly");
  const stat = getOut("statistical");
  const pred = getOut("predictive");
  const rc = getOut("root_cause");
  const dec = getOut("decision");
  const ver = getOut("verifier");

  const tabs: { key: TabKey; label: string; icon: React.ElementType }[] = [
    { key: "anomalies", label: `Anomalies (${anom.total_anomalies ?? 0})`, icon: AlertTriangle },
    { key: "statistical", label: "Statistical Intelligence", icon: BarChart3 },
    { key: "predictive", label: "Predictive ML", icon: Cpu },
    { key: "root_cause", label: "Root Cause Analysis", icon: GitBranch },
    { key: "recommendations", label: "Recommendations", icon: Lightbulb },
    { key: "verification", label: "Evidence Verification", icon: ShieldCheck },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Intelligence Center</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Deep analytical workspace across Anomaly Detection, Statistics, ML Benchmarks, Root Cause, Recommendations, and Verification.
        </p>
      </div>

      {/* Sub-navigation tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-200 pb-3">
        {tabs.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            onClick={() => setTab(key)}
            className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium transition-colors ${
              tab === key ? "bg-indigo-600 text-white shadow-sm" : "bg-white border border-slate-200 text-slate-600 hover:bg-slate-50"
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* 1. Anomalies */}
      {tab === "anomalies" && (
        <div className="space-y-6">
          {anom.temporal_series_chart && anom.temporal_series_chart.length > 0 && (
            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-3">
                Temporal Trajectory & Shift Detection ({anom.focus_column})
              </h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={anom.temporal_series_chart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="period" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="value" stroke="#4F46E5" strokeWidth={2} dot={{ r: 3 }} name="Observed" />
                    <Line type="monotone" dataKey="rolling_baseline" stroke="#94A3B8" strokeDasharray="4 4" dot={false} name="Rolling Baseline" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          <div className="card-surface p-5">
            <h2 className="text-sm font-semibold text-slate-900 mb-3">Detected Statistical & Segment Anomalies</h2>
            {(anom.anomalies || []).length > 0 ? (
              <div className="space-y-3">
                {anom.anomalies.map((a: any, idx: number) => (
                  <div key={idx} className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/70">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-slate-900">{a.column}</span>
                        <span className="badge-indigo font-mono">{a.detection_method}</span>
                      </div>
                      <StatusBadge status={a.severity} />
                    </div>
                    <div className="mt-1.5 text-xs text-slate-700">{a.explanation}</div>
                    <div className="mt-2 flex flex-wrap gap-4 text-[11px] font-mono text-slate-500">
                      <span>Observed: {a.observed_value_or_segment}</span>
                      <span>Threshold: {a.threshold}</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-sm text-slate-400 py-8 text-center">No anomalies exceeded configured thresholds.</div>
            )}
          </div>
        </div>
      )}

      {/* 2. Statistical Intelligence */}
      {tab === "statistical" && (
        <div className="space-y-6">
          <div className="p-3.5 rounded-lg bg-indigo-50/70 border border-indigo-200 text-xs text-indigo-900">
            <strong>Causal Discipline:</strong> {stat.causation_disclaimer}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-3">Top Linear Correlations (|Pearson r|)</h2>
              <div className="h-64">
                {(stat.top_correlations_chart || []).length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={stat.top_correlations_chart} layout="vertical" margin={{ left: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="pair" width={140} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="abs_r" fill="#6366F1" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-xs text-slate-400">No numeric pairs available</div>
                )}
              </div>
            </div>

            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-3">Hypothesis Tests (t-test / ANOVA / Chi-Square)</h2>
              <div className="space-y-2.5 max-h-64 overflow-y-auto">
                {(stat.hypothesis_tests || []).map((h: any, i: number) => (
                  <div key={i} className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900">{h.test_name}</span>
                      <span className={h.significant ? "badge-emerald" : "badge-slate"}>
                        p = {h.p_value} {h.significant ? "(Significant)" : "(NS)"}
                      </span>
                    </div>
                    <p className="mt-1 text-slate-600">{h.finding}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {stat.ols_regression?.available && (
            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-1">
                Multivariable OLS Regression on '{stat.ols_regression.target}' (R²={stat.ols_regression.r_squared}, Adj. R²={stat.ols_regression.adjusted_r_squared})
              </h2>
              <p className="text-xs text-slate-500 mb-3">{stat.ols_regression.interpretation_note}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="py-2 px-3">Feature</th>
                      <th className="py-2 px-3">Raw Coefficient</th>
                      <th className="py-2 px-3">Standardized Beta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {stat.ols_regression.coefficients.map((c: any) => (
                      <tr key={c.feature}>
                        <td className="py-2 px-3 font-sans font-medium text-slate-800">{c.feature}</td>
                        <td className="py-2 px-3">{c.raw_coefficient}</td>
                        <td className="py-2 px-3">{c.standardized_beta}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 3. Predictive ML */}
      {tab === "predictive" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="card-surface p-5 lg:col-span-2">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-semibold text-slate-900">
                  Candidate Model Benchmarks ({pred.problem_type?.replace("_", " ")} on '{pred.target_column}')
                </h2>
              </div>
              {(pred.candidate_models || []).length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-500">
                      <tr>
                        <th className="py-2 px-3">Model</th>
                        <th className="py-2 px-3">Primary Metric</th>
                        <th className="py-2 px-3">Train / Test</th>
                        <th className="py-2 px-3">Detailed Metrics</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {pred.candidate_models.map((m: any, idx: number) => (
                        <tr key={m.model_name} className={idx === 0 ? "bg-indigo-50/40" : ""}>
                          <td className="py-2.5 px-3 font-semibold text-slate-900">
                            {m.model_name} {idx === 0 && <span className="badge-emerald ml-1">Best</span>}
                          </td>
                          <td className="py-2.5 px-3 font-mono font-semibold text-indigo-700">
                            {m.primary_metric}: {m.primary_score}
                          </td>
                          <td className="py-2.5 px-3 font-mono text-slate-500">
                            {m.train_size} / {m.test_size}
                          </td>
                          <td className="py-2.5 px-3 font-mono text-[11px] text-slate-600">
                            {Object.entries(m.metrics)
                              .filter(([, v]) => v !== null)
                              .map(([k, v]) => `${k}=${v}`)
                              .join(" · ")}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-xs text-slate-400 py-8 text-center">No supervised model trained for this dataset.</div>
              )}
            </div>

            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-3">Feature Importance</h2>
              {(pred.feature_importance || []).length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={pred.feature_importance.slice(0, 7)} layout="vertical" margin={{ left: 10 }}>
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" width={110} tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="importance" fill="#7C3AED" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="text-xs text-slate-400 py-8 text-center">No feature weights available.</div>
              )}
            </div>
          </div>

          {/* Algorithm Suitability & Time Series */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="card-surface p-5">
              <h2 className="text-sm font-semibold text-slate-900 mb-3">Algorithm Suitability & Leakage Guards</h2>
              <div className="space-y-2">
                {(pred.algorithm_suitability || []).map((a: any, i: number) => (
                  <div key={i} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200/70 text-xs flex items-start gap-2">
                    <span className={a.appropriate ? "badge-emerald shrink-0" : "badge-rose shrink-0"}>
                      {a.appropriate ? "Suitable" : "Skipped"}
                    </span>
                    <div>
                      <div className="font-semibold text-slate-800">{a.algorithm}</div>
                      <div className="text-slate-600">{a.reason}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {pred.time_series?.available && (
              <div className="card-surface p-5">
                <h2 className="text-sm font-semibold text-slate-900 mb-1">
                  Time-Series Forecast ({pred.time_series.target} · RMSE={pred.time_series.holdout_rmse})
                </h2>
                <div className="h-56 mt-3">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={pred.time_series.series}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="period" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="actual" stroke="#4F46E5" strokeWidth={2} name="Actual" />
                      <Line type="monotone" dataKey="forecast" stroke="#7C3AED" strokeDasharray="5 5" strokeWidth={2} name="Forecast" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 4. Root Cause Analysis */}
      {tab === "root_cause" && (
        <div className="space-y-6">
          <div className="card-surface p-5">
            <h2 className="text-sm font-semibold text-slate-900 mb-3">
              Evidence-Ranked Root Cause Hypotheses ({rc.target_investigated || "Target"})
            </h2>
            <div className="space-y-3">
              {(rc.hypotheses || []).map((h: any) => (
                <div key={h.hypothesis_id} className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/70">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-slate-900">{h.title}</span>
                    <span className="badge-indigo font-mono">Evidence Score: {h.evidence_strength_score}/100</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-600">{h.explanation}</p>
                  <div className="mt-2 text-[11px] font-mono text-slate-500">{h.statistical_support}</div>
                </div>
              ))}
            </div>
            {(rc.missing_information || []).length > 0 && (
              <div className="mt-4 p-3 rounded-lg bg-amber-50 border border-amber-200 text-xs text-amber-900">
                <strong>Missing Evidence & Confounding Caveats:</strong>
                <ul className="list-disc pl-5 mt-1 space-y-0.5">
                  {rc.missing_information.map((m: string, i: number) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 5. Recommendations */}
      {tab === "recommendations" && (
        <div className="card-surface p-5">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">Prioritized Actionable Recommendations</h2>
          <div className="space-y-3">
            {(dec.recommendations || []).map((r: any) => (
              <div key={r.id} className="p-4 rounded-lg border border-slate-200 bg-white">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-slate-900">{r.title}</span>
                  <div className="flex items-center gap-2">
                    <span className="badge-indigo">Impact {r.impact_score}/100</span>
                    <span className="badge-emerald">Confidence {Math.round(r.confidence * 100)}%</span>
                  </div>
                </div>
                <p className="mt-1.5 text-xs text-slate-700"><strong>Action:</strong> {r.action}</p>
                <p className="mt-1 text-xs text-slate-600"><strong>Expected Impact:</strong> {r.expected_impact}</p>
                <p className="mt-1 text-xs text-amber-700"><strong>Risk:</strong> {r.business_risk}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 6. Evidence Verification */}
      {tab === "verification" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
            <div className="card-surface p-4">
              <div className="text-xs text-slate-500">Total Audited Claims</div>
              <div className="text-xl font-semibold mt-1">{ver.total_audited ?? 0}</div>
            </div>
            <div className="card-surface p-4">
              <div className="text-xs text-slate-500">Verified</div>
              <div className="text-xl font-semibold text-emerald-600 mt-1">{ver.verified_count ?? 0}</div>
            </div>
            <div className="card-surface p-4">
              <div className="text-xs text-slate-500">Flagged</div>
              <div className="text-xl font-semibold text-amber-600 mt-1">{ver.flagged_count ?? 0}</div>
            </div>
            <div className="card-surface p-4">
              <div className="text-xs text-slate-500">Rejected</div>
              <div className="text-xl font-semibold text-rose-600 mt-1">{ver.rejected_count ?? 0}</div>
            </div>
          </div>

          <div className="card-surface p-5">
            <h2 className="text-sm font-semibold text-slate-900 mb-3">Independent Recalculation Checks</h2>
            <div className="space-y-2 mb-6">
              {(ver.independent_checks || []).map((chk: any, idx: number) => (
                <div key={idx} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200/70 text-xs flex items-center justify-between gap-2">
                  <div>
                    <span className="font-semibold text-slate-800">{chk.check_name}: </span>
                    <span className="text-slate-600">{chk.detail}</span>
                  </div>
                  <span className={chk.passed ? "badge-emerald shrink-0" : "badge-rose shrink-0"}>
                    <CheckCircle2 className="w-3 h-3" /> {chk.passed ? "Passed" : "Failed"}
                  </span>
                </div>
              ))}
            </div>

            <h2 className="text-sm font-semibold text-slate-900 mb-3">Audited Findings Ledger</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500">
                  <tr>
                    <th className="py-2 px-3">Finding</th>
                    <th className="py-2 px-3">Agent</th>
                    <th className="py-2 px-3">Status</th>
                    <th className="py-2 px-3">Verification Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeRun.findings.map((f) => (
                    <tr key={f.id}>
                      <td className="py-2.5 px-3 font-medium text-slate-900">{f.title}</td>
                      <td className="py-2.5 px-3 font-mono text-slate-500">{f.source_agent}</td>
                      <td className="py-2.5 px-3">
                        <VerificationPill status={f.verification_status} quality={f.evidence_quality} />
                      </td>
                      <td className="py-2.5 px-3 text-slate-600">{f.verification_notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
