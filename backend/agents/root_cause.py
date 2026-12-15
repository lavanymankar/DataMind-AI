"""Agent 7: Root Cause Analysis Agent — cohort comparison, driver attribution, ranked hypotheses, and causal discipline."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from backend.agents.base import BaseAgent
from backend.services.data_loader import coerce_numeric_series


class RootCauseAnalysisAgent(BaseAgent):
    agent_key = "root_cause"
    agent_name = "Root Cause Analysis Agent"
    responsibility = (
        "Investigate unusual anomalies or target underperformance, compare affected vs unaffected "
        "segments, identify contributing variables, rank hypotheses by statistical evidence, "
        "flag missing information, and avoid unverified causal claims."
    )
    stage_order = 4
    dependencies = ["anomaly", "statistical", "predictive"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler = context.get("profiler", {})
        anomaly_data = context.get("anomaly", {})
        stat_data = context.get("statistical", {})
        pred_data = context.get("predictive", {})

        cols_meta = profiler.get("columns", [])
        num_cols = [c["name"] for c in cols_meta if c["semantic_type"] == "numerical"]
        cat_cols = [c["name"] for c in cols_meta if c["semantic_type"] in ("categorical", "boolean") and 2 <= c["unique_count"] <= 20]
        target_col = context.get("requested_target") or profiler.get("recommended_target") or (num_cols[0] if num_cols else None)

        hypotheses: List[Dict[str, Any]] = []
        affected_vs_unaffected: Dict[str, Any] = {}
        missing_information: List[str] = [
            "Observational tabular records alone cannot rule out unmeasured confounding factors (e.g., competitor pricing, macro seasonality, or external marketing shifts).",
            "Randomized experiments or quasi-experimental time controls are required to upgrade statistical drivers to verified causal mechanisms.",
        ]

        # Build affected vs unaffected cohorts based on target column
        if target_col and target_col in df.columns:
            t_meta = next((c for c in cols_meta if c["name"] == target_col), {})
            t_sem = t_meta.get("semantic_type", "numerical")

            if t_sem == "numerical":
                target_s = coerce_numeric_series(df[target_col])
                valid_mask = target_s.notna()
                clean_df = df[valid_mask].copy()
                clean_target = target_s[valid_mask]

                if len(clean_df) >= 16:
                    # Define affected cohort as bottom quartile (underperforming / severe drop) vs rest
                    q25 = float(clean_target.quantile(0.25))
                    affected_mask = clean_target <= q25
                    affected_label = f"Bottom Quartile '{target_col}' (≤ {q25:.4g})"
                    unaffected_label = f"Rest of Dataset '{target_col}' (> {q25:.4g})"

                    affected_vs_unaffected = {
                        "target": target_col,
                        "affected_cohort": affected_label,
                        "affected_count": int(affected_mask.sum()),
                        "affected_mean": round(float(clean_target[affected_mask].mean()), 4),
                        "unaffected_cohort": unaffected_label,
                        "unaffected_count": int((~affected_mask).sum()),
                        "unaffected_mean": round(float(clean_target[~affected_mask].mean()), 4),
                        "driver_comparisons": [],
                    }

                    # Numeric driver comparisons (Cohen's d + Welch t-test)
                    for nc in num_cols:
                        if nc == target_col:
                            continue
                        s_nc = coerce_numeric_series(clean_df[nc])
                        g_aff = s_nc[affected_mask].dropna()
                        g_unaff = s_nc[~affected_mask].dropna()
                        if len(g_aff) < 5 or len(g_unaff) < 5:
                            continue
                        pooled_sd = float(np.sqrt(((g_aff.std(ddof=1) ** 2) + (g_unaff.std(ddof=1) ** 2)) / 2.0))
                        if pooled_sd <= 1e-9:
                            continue
                        cohens_d = float((g_aff.mean() - g_unaff.mean()) / pooled_sd)
                        _, p_val = stats.ttest_ind(g_aff, g_unaff, equal_var=False)
                        rel_pct = float((g_aff.mean() - g_unaff.mean()) / max(abs(g_unaff.mean()), 1e-9) * 100.0)

                        affected_vs_unaffected["driver_comparisons"].append(
                            {
                                "driver": nc,
                                "affected_mean": round(float(g_aff.mean()), 4),
                                "unaffected_mean": round(float(g_unaff.mean()), 4),
                                "pct_difference": round(rel_pct, 2),
                                "cohens_d": round(cohens_d, 4),
                                "p_value": round(float(p_val), 6),
                            }
                        )

                        if p_val < 0.05 and abs(cohens_d) >= 0.25:
                            direction = "lower" if cohens_d < 0 else "higher"
                            evidence_score = min(95.0, round(abs(cohens_d) * 35.0 + (20.0 if p_val < 0.001 else 10.0), 1))
                            hypotheses.append(
                                {
                                    "hypothesis_id": f"rc_num_{nc}",
                                    "title": f"Variation in '{nc}' is associated with low '{target_col}' outcomes",
                                    "contributing_variable": nc,
                                    "evidence_strength_score": evidence_score,
                                    "statistical_support": f"Cohen's d = {cohens_d:.2f}, p = {p_val:.4g}; affected cohort averages {g_aff.mean():.4g} vs {g_unaff.mean():.4g} ({rel_pct:+.1f}%).",
                                    "explanation": (
                                        f"Records in the bottom quartile of '{target_col}' show significantly {direction} '{nc}' "
                                        f"({rel_pct:+.1f}% vs baseline). This suggests '{nc}' is a primary contributing covariate, "
                                        "though observational confounding cannot be excluded."
                                    ),
                                    "causal_status": "correlational_evidence_only",
                                }
                            )

                    # Categorical segment risk concentration
                    for cc in cat_cols:
                        ct = pd.crosstab(clean_df[cc].astype(str).str.strip(), affected_mask)
                        if ct.shape[0] >= 2 and ct.shape[1] == 2:
                            chi2, p_val, _, _ = stats.chi2_contingency(ct)
                            if p_val < 0.05:
                                rates = (ct[True] / ct.sum(axis=1)).sort_values(ascending=False)
                                worst_seg = str(rates.index[0])
                                worst_rate = float(rates.iloc[0] * 100.0)
                                base_rate = float(affected_mask.mean() * 100.0)
                                risk_ratio = worst_rate / max(base_rate, 1e-6)
                                evidence_score = min(92.0, round(risk_ratio * 25.0 + (15.0 if p_val < 0.001 else 5.0), 1))
                                hypotheses.append(
                                    {
                                        "hypothesis_id": f"rc_cat_{cc}",
                                        "title": f"Segment '{cc}={worst_seg}' concentrates underperformance in '{target_col}'",
                                        "contributing_variable": cc,
                                        "evidence_strength_score": evidence_score,
                                        "statistical_support": f"χ² = {chi2:.2f}, p = {p_val:.4g}; '{worst_seg}' has {worst_rate:.1f}% affected rate vs {base_rate:.1f}% baseline ({risk_ratio:.2f}× concentration).",
                                        "explanation": (
                                            f"The segment '{cc}={worst_seg}' exhibits a {risk_ratio:.2f}× higher incidence of bottom-quartile "
                                            f"'{target_col}' outcomes compared to the dataset baseline."
                                        ),
                                        "causal_status": "segment_concentration_evidence",
                                    }
                                )
            else:
                # Categorical target (e.g., Churn = Yes / No)
                y_str = df[target_col].dropna().astype(str).str.strip()
                vc = y_str.value_counts()
                if len(vc) >= 2:
                    # Minority / adverse class or explicitly named adverse class
                    adverse_lbl = next(
                        (lbl for lbl in vc.index if lbl.lower() in ("yes", "true", "1", "churned", "default", "fraud", "failed")),
                        str(vc.index[-1]),
                    )
                    affected_mask = df[target_col].astype(str).str.strip() == adverse_lbl
                    affected_vs_unaffected = {
                        "target": target_col,
                        "affected_cohort": f"{target_col} = '{adverse_lbl}'",
                        "affected_count": int(affected_mask.sum()),
                        "unaffected_cohort": f"{target_col} != '{adverse_lbl}'",
                        "unaffected_count": int((~affected_mask).sum()),
                        "driver_comparisons": [],
                    }
                    for nc in num_cols:
                        s_nc = coerce_numeric_series(df[nc])
                        g_aff = s_nc[affected_mask].dropna()
                        g_unaff = s_nc[~affected_mask].dropna()
                        if len(g_aff) < 5 or len(g_unaff) < 5:
                            continue
                        pooled_sd = float(np.sqrt(((g_aff.std(ddof=1) ** 2) + (g_unaff.std(ddof=1) ** 2)) / 2.0))
                        if pooled_sd <= 1e-9:
                            continue
                        cohens_d = float((g_aff.mean() - g_unaff.mean()) / pooled_sd)
                        _, p_val = stats.ttest_ind(g_aff, g_unaff, equal_var=False)
                        rel_pct = float((g_aff.mean() - g_unaff.mean()) / max(abs(g_unaff.mean()), 1e-9) * 100.0)
                        affected_vs_unaffected["driver_comparisons"].append(
                            {
                                "driver": nc,
                                "affected_mean": round(float(g_aff.mean()), 4),
                                "unaffected_mean": round(float(g_unaff.mean()), 4),
                                "pct_difference": round(rel_pct, 2),
                                "cohens_d": round(cohens_d, 4),
                                "p_value": round(float(p_val), 6),
                            }
                        )
                        if p_val < 0.05 and abs(cohens_d) >= 0.2:
                            evidence_score = min(94.0, round(abs(cohens_d) * 35.0 + 18.0, 1))
                            hypotheses.append(
                                {
                                    "hypothesis_id": f"rc_cls_{nc}",
                                    "title": f"'{nc}' strongly differentiates '{target_col}={adverse_lbl}' cases",
                                    "contributing_variable": nc,
                                    "evidence_strength_score": evidence_score,
                                    "statistical_support": f"Cohen's d = {cohens_d:.2f}, p = {p_val:.4g}; mean {g_aff.mean():.4g} vs {g_unaff.mean():.4g}.",
                                    "explanation": (
                                        f"Affected cases ({target_col}='{adverse_lbl}') differ significantly in '{nc}' ({rel_pct:+.1f}% vs unaffected)."
                                    ),
                                    "causal_status": "correlational_evidence_only",
                                }
                            )

        # Incorporate top feature importance & critical anomalies as corroborating hypotheses
        for imp in pred_data.get("feature_importance", [])[:3]:
            if not any(h["contributing_variable"] == imp["feature"] for h in hypotheses):
                hypotheses.append(
                    {
                        "hypothesis_id": f"rc_ml_{imp['feature']}",
                        "title": f"Predictive model identifies '{imp['feature']}' as key outcome driver",
                        "contributing_variable": imp["feature"],
                        "evidence_strength_score": round(min(85.0, imp["importance"] * 100.0 + 25.0), 1),
                        "statistical_support": f"Model relative importance = {imp['importance']*100:.1f}%.",
                        "explanation": f"Out-of-sample predictive models rely heavily on '{imp['feature']}' when forecasting '{target_col}'.",
                        "causal_status": "predictive_association",
                    }
                )

        if anomaly_data.get("total_anomalies", 0) > 0:
            missing_information.append(
                f"Root-level incident logs/timestamps for the {anomaly_data['total_anomalies']} flagged statistical anomalies are not present in the dataset."
            )

        hypotheses.sort(key=lambda h: h["evidence_strength_score"], reverse=True)
        if affected_vs_unaffected.get("driver_comparisons"):
            affected_vs_unaffected["driver_comparisons"].sort(key=lambda d: abs(d["cohens_d"]), reverse=True)

        summary = (
            f"Generated {len(hypotheses)} evidence-ranked root-cause hypotheses"
            + (f" explaining variance in '{target_col}'." if target_col else ".")
            + (f" Top candidate driver: '{hypotheses[0]['contributing_variable']}'." if hypotheses else "")
        )

        return {
            "summary": summary,
            "warnings": ["Hypotheses reflect observational statistical drivers; causal confirmation requires controlled testing."],
            "data": {
                "target_investigated": target_col,
                "affected_vs_unaffected": affected_vs_unaffected,
                "hypotheses": hypotheses[:10],
                "missing_information": missing_information,
                "causal_claim_policy": "Strict non-causal attribution unless randomized or quasi-experimental evidence is supplied.",
            },
        }
