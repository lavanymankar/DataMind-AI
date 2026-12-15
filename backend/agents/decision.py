"""Agent 8: Decision Intelligence Agent — ranked recommendations and interactive What-If simulation engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from backend.agents.base import BaseAgent
from backend.agents.predictive import get_model_artifact_path
from backend.services.data_loader import coerce_numeric_series, to_python_scalar


def run_what_if_simulation(
    df: pd.DataFrame,
    target_column: Optional[str],
    adjustments: List[Dict[str, Any]],
    run_id: Optional[str] = None,
    sweep_feature: Optional[str] = None,
) -> Dict[str, Any]:
    """Recalculate projected target outcome under user-adjusted feature changes.

    Uses the trained sklearn Pipeline from `run_id` when available and compatible with regression,
    falling back transparently to multivariable OLS elasticity when no regression pipeline is present.
    """
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(coerce_numeric_series(df[c])) and coerce_numeric_series(df[c]).notna().sum() >= 10]
    if not target_column or target_column not in df.columns:
        target_column = numeric_cols[-1] if numeric_cols else None
    if not target_column:
        raise ValueError("No suitable numerical target column found for What-If simulation.")

    work_df = df.copy()
    for c in numeric_cols:
        work_df[c] = coerce_numeric_series(work_df[c])

    # Determine simulation engine (Trained Pipeline vs OLS fallback)
    pipe = None
    feature_num: List[str] = []
    feature_cat: List[str] = []
    engine_used = "Empirical Multivariable OLS Elasticity"
    model_r2 = None

    if run_id:
        art_path = get_model_artifact_path(run_id)
        if art_path.exists():
            art = joblib.load(art_path)
            if art.get("problem_type") == "regression" and art.get("target_column") == target_column:
                pipe = art["pipeline"]
                feature_num = art["feature_num"]
                feature_cat = art["feature_cat"]
                engine_used = f"Trained {art['best_model_info']['model_name']} Pipeline"
                model_r2 = art["best_model_info"]["metrics"].get("r2")

    # Baseline dataset slice
    if pipe is not None:
        sim_base_df = work_df.copy()
        for dt_c in ("__dt_month", "__dt_dayofweek"):
            if dt_c in feature_num and dt_c not in sim_base_df.columns:
                sim_base_df[dt_c] = 6 if dt_c == "__dt_month" else 2
        usable_cols = [c for c in feature_num + feature_cat if c in sim_base_df.columns]
        base_X = sim_base_df[usable_cols].copy()
        baseline_preds = pipe.predict(base_X)
        baseline_mean = float(np.mean(baseline_preds))
        baseline_total = float(np.sum(baseline_preds))

        scenario_X = base_X.copy()
        applied_changes: List[Dict[str, Any]] = []
        for adj in adjustments:
            feat = adj["feature"]
            if feat not in scenario_X.columns or feat not in feature_num:
                continue
            mode = adj.get("mode", "percent")
            val = float(adj["value"])
            orig_mean = float(scenario_X[feat].mean())
            if mode == "percent":
                scenario_X[feat] = scenario_X[feat] * (1.0 + val / 100.0)
            else:
                scenario_X[feat] = scenario_X[feat] + val
            new_mean = float(scenario_X[feat].mean())
            applied_changes.append(
                {
                    "feature": feat,
                    "mode": mode,
                    "adjustment": val,
                    "baseline_mean": round(orig_mean, 4),
                    "scenario_mean": round(new_mean, 4),
                }
            )

        scenario_preds = pipe.predict(scenario_X)
        scenario_mean = float(np.mean(scenario_preds))
        scenario_total = float(np.sum(scenario_preds))

        # Sensitivity sweep across [-30%, +30%] for sweep_feature
        sweep_target = sweep_feature if (sweep_feature and sweep_feature in feature_num) else (
            applied_changes[0]["feature"] if applied_changes else next((c for c in feature_num if not c.startswith("__dt_")), None)
        )
        sensitivity_curve: List[Dict[str, Any]] = []
        if sweep_target and sweep_target in base_X.columns:
            for pct in (-30, -20, -10, 0, 10, 20, 30):
                tmp_X = base_X.copy()
                tmp_X[sweep_target] = tmp_X[sweep_target] * (1.0 + pct / 100.0)
                p_vals = pipe.predict(tmp_X)
                p_mean = float(np.mean(p_vals))
                sensitivity_curve.append(
                    {
                        "pct_change": pct,
                        "label": f"{pct:+d}%",
                        "projected_mean": round(p_mean, 4),
                        "delta_pct": round((p_mean - baseline_mean) / max(abs(baseline_mean), 1e-9) * 100.0, 2),
                    }
                )
    else:
        # Clean OLS fallback
        from sklearn.linear_model import LinearRegression

        predictors = [c for c in numeric_cols if c != target_column]
        reg_df = work_df[[target_column] + predictors].dropna()
        if len(reg_df) < 10 or not predictors:
            raise ValueError("Insufficient numeric predictors for simulation.")
        X = reg_df[predictors].copy()
        y = reg_df[target_column].to_numpy(dtype=float)
        ols = LinearRegression().fit(X, y)
        model_r2 = round(float(ols.score(X, y)), 4)

        baseline_preds = ols.predict(X)
        baseline_mean = float(np.mean(baseline_preds))
        baseline_total = float(np.sum(baseline_preds))

        scenario_X = X.copy()
        applied_changes = []
        for adj in adjustments:
            feat = adj["feature"]
            if feat not in scenario_X.columns:
                continue
            mode = adj.get("mode", "percent")
            val = float(adj["value"])
            orig_mean = float(scenario_X[feat].mean())
            if mode == "percent":
                scenario_X[feat] = scenario_X[feat] * (1.0 + val / 100.0)
            else:
                scenario_X[feat] = scenario_X[feat] + val
            applied_changes.append(
                {
                    "feature": feat,
                    "mode": mode,
                    "adjustment": val,
                    "baseline_mean": round(orig_mean, 4),
                    "scenario_mean": round(float(scenario_X[feat].mean()), 4),
                }
            )
        scenario_preds = ols.predict(scenario_X)
        scenario_mean = float(np.mean(scenario_preds))
        scenario_total = float(np.sum(scenario_preds))

        sweep_target = sweep_feature if (sweep_feature and sweep_feature in predictors) else (
            applied_changes[0]["feature"] if applied_changes else predictors[0]
        )
        sensitivity_curve = []
        for pct in (-30, -20, -10, 0, 10, 20, 30):
            tmp_X = X.copy()
            tmp_X[sweep_target] = tmp_X[sweep_target] * (1.0 + pct / 100.0)
            p_mean = float(np.mean(ols.predict(tmp_X)))
            sensitivity_curve.append(
                {
                    "pct_change": pct,
                    "label": f"{pct:+d}%",
                    "projected_mean": round(p_mean, 4),
                    "delta_pct": round((p_mean - baseline_mean) / max(abs(baseline_mean), 1e-9) * 100.0, 2),
                }
            )

    delta_mean = scenario_mean - baseline_mean
    delta_pct = delta_mean / max(abs(baseline_mean), 1e-9) * 100.0
    delta_total = scenario_total - baseline_total

    # Available controllable numeric variables
    controllable_features = [
        {
            "feature": c,
            "current_mean": to_python_scalar(work_df[c].mean()),
            "min": to_python_scalar(work_df[c].min()),
            "max": to_python_scalar(work_df[c].max()),
        }
        for c in numeric_cols
        if c != target_column and not c.startswith("__dt_")
    ]

    return {
        "target_column": target_column,
        "engine_used": engine_used,
        "model_r2": model_r2,
        "baseline": {
            "mean": round(baseline_mean, 4),
            "total": round(baseline_total, 2),
        },
        "scenario": {
            "mean": round(scenario_mean, 4),
            "total": round(scenario_total, 2),
        },
        "impact": {
            "mean_change": round(delta_mean, 4),
            "pct_change": round(delta_pct, 2),
            "total_change": round(delta_total, 2),
        },
        "applied_changes": applied_changes,
        "controllable_features": controllable_features[:12],
        "sweep_feature": sweep_target,
        "sensitivity_curve": sensitivity_curve,
        "assumptions": [
            "Assumes historical feature-outcome relationships remain stable under simulated interventions (ceteris paribus).",
            "Non-adjusted covariates are held at their observed empirical distributions.",
            "Large extrapolations (>30%) carry higher structural uncertainty.",
        ],
    }


class DecisionIntelligenceAgent(BaseAgent):
    agent_key = "decision"
    agent_name = "Decision Intelligence Agent"
    responsibility = (
        "Convert analytical, statistical, predictive, and root-cause outputs into prioritized "
        "business recommendations with impact/confidence rankings, explicit assumptions, risks, "
        "and baseline What-If scenario simulations."
    )
    stage_order = 5
    dependencies = ["statistical", "predictive", "root_cause"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler = context.get("profiler", {})
        stat_data = context.get("statistical", {})
        pred_data = context.get("predictive", {})
        rc_data = context.get("root_cause", {})
        anomaly_data = context.get("anomaly", {})
        run_id = context.get("run_id")

        target_col = context.get("requested_target") or profiler.get("recommended_target")
        recommendations: List[Dict[str, Any]] = []

        # 1. Recommendation from top statistical/OLS driver
        ols = stat_data.get("ols_regression", {})
        if ols.get("available") and ols.get("coefficients"):
            top_coef = ols["coefficients"][0]
            feat = top_coef["feature"]
            direction = "increasing" if top_coef["standardized_beta"] > 0 else "optimizing/reducing"
            recommendations.append(
                {
                    "id": "rec_top_driver",
                    "title": f"Prioritize lever '{feat}' to improve '{ols['target']}'",
                    "action": f"Test a controlled +10% to +15% shift via {direction} '{feat}' in underperforming segments.",
                    "expected_impact": f"High — '{feat}' carries the largest standardized beta ({top_coef['standardized_beta']:+.3f}) in multivariable OLS (R²={ols['r_squared']:.3f}).",
                    "impact_score": 88,
                    "confidence": round(min(0.92, 0.55 + abs(top_coef["standardized_beta"]) * 0.4), 2),
                    "business_risk": "Observational elasticity may attenuate if diminishing returns or budget saturation occur.",
                    "assumptions": [f"Holding other numeric covariates constant, linear marginal effect ≈ {top_coef['raw_coefficient']:.4g} per unit of '{feat}'."],
                }
            )

        # 2. Recommendation from segment hypothesis test gaps
        for h in stat_data.get("hypothesis_tests", []):
            if h.get("significant") and h.get("group_means"):
                means = h["group_means"]
                top_g = max(means, key=means.get)
                bot_g = min(means, key=means.get)
                gap_pct = (means[top_g] - means[bot_g]) / max(abs(means[bot_g]), 1e-9) * 100.0
                recommendations.append(
                    {
                        "id": f"rec_seg_{h['grouping_column']}",
                        "title": f"Replicate '{top_g}' playbook in lagging '{bot_g}' ({h['grouping_column']})",
                        "action": f"Audit operational differences between '{top_g}' (mean={means[top_g]}) and '{bot_g}' (mean={means[bot_g]}) in '{h['grouping_column']}'.",
                        "expected_impact": f"Closing 50% of the {gap_pct:.1f}% segment gap in '{h['metric']}' yields substantial lift.",
                        "impact_score": 82,
                        "confidence": 0.84,
                        "business_risk": "Segment differences may partially reflect customer mix or regional constraints.",
                        "assumptions": [f"Statistically significant difference verified by {h['test_name']} (p={h['p_value']:.4g})."],
                    }
                )
                break

        # 3. Recommendation from critical/high anomalies
        high_anoms = [a for a in anomaly_data.get("anomalies", []) if a["severity"] in ("critical", "high")]
        if high_anoms:
            top_a = high_anoms[0]
            recommendations.append(
                {
                    "id": "rec_anomaly_triage",
                    "title": f"Investigate and guard against anomalies in '{top_a['column']}'",
                    "action": f"Set automated monitoring thresholds ({top_a['threshold']}) and audit flagged records ({top_a['observed_value_or_segment']}).",
                    "expected_impact": "Reduces revenue leakage, reporting distortion, and tail-risk exposure.",
                    "impact_score": 78,
                    "confidence": 0.86,
                    "business_risk": "False positives if seasonal spikes are legitimate promotional events.",
                    "assumptions": ["Flagged outliers represent operational errors or abnormal risk events rather than planned shifts."],
                }
            )

        # 4. Data Quality & Cleaning recommendation
        q_score = profiler.get("quality_score", 100.0)
        if q_score < 92.0:
            recommendations.append(
                {
                    "id": "rec_data_hygiene",
                    "title": "Approve proposed data cleaning pipeline before production deployment",
                    "action": "Review and approve proposed imputation, duplicate removal, and category standardization in Data Workspace.",
                    "expected_impact": f"Improves Data Quality Score from {q_score}/100 toward >95/100 and stabilizes model inference.",
                    "impact_score": 74,
                    "confidence": 0.91,
                    "business_risk": "Dropping duplicates or capping outliers should be reviewed with domain owners.",
                    "assumptions": ["Cleaning actions will be saved as a new versioned dataset leaving original data intact."],
                }
            )

        # 5. Predictive deployment recommendation
        best_model = pred_data.get("best_model", {})
        if best_model:
            recommendations.append(
                {
                    "id": "rec_ml_deploy",
                    "title": f"Deploy '{best_model['model_name']}' for proactive scoring on '{pred_data.get('target_column')}'",
                    "action": f"Operationalize out-of-sample scoring ({best_model['primary_metric']}={best_model['primary_score']}) focusing on top drivers.",
                    "expected_impact": "Enables early-warning interventions rather than reactive reporting.",
                    "impact_score": 76,
                    "confidence": 0.8,
                    "business_risk": "Model drift if feature distributions shift over future quarters.",
                    "assumptions": ["Production inputs maintain the same schema and leakage exclusions used during validation."],
                }
            )

        recommendations.sort(key=lambda r: (r["impact_score"], r["confidence"]), reverse=True)

        # Default What-If Simulation (+15% on top numeric driver)
        default_sim: Dict[str, Any] = {"available": False}
        try:
            top_driver = None
            if ols.get("available") and ols.get("coefficients"):
                top_driver = ols["coefficients"][0]["feature"]
            elif pred_data.get("feature_importance"):
                for fi in pred_data["feature_importance"]:
                    if fi["feature"] in df.columns and pd.api.types.is_numeric_dtype(coerce_numeric_series(df[fi["feature"]])):
                        top_driver = fi["feature"]
                        break
            if top_driver and target_col and pd.api.types.is_numeric_dtype(coerce_numeric_series(df[target_col])):
                sim_res = run_what_if_simulation(
                    df=df,
                    target_column=target_col,
                    adjustments=[{"feature": top_driver, "mode": "percent", "value": 15.0}],
                    run_id=str(run_id) if run_id else None,
                    sweep_feature=top_driver,
                )
                default_sim = {"available": True, **sim_res}
        except Exception:
            default_sim = {"available": False}

        summary = (
            f"Formulated {len(recommendations)} impact-ranked recommendations"
            + (
                f" and computed baseline +15% What-If simulation on '{default_sim['sweep_feature']}' "
                f"(projected {default_sim['impact']['pct_change']:+.2f}% change in '{default_sim['target_column']}')."
                if default_sim.get("available")
                else "."
            )
        )

        return {
            "summary": summary,
            "warnings": [],
            "data": {
                "recommendations": recommendations,
                "default_simulation": default_sim,
            },
        }
