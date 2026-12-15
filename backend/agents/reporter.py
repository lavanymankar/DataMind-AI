"""Agent 10: Report Generation Agent — compiles verified outputs and generates PDF & Excel deliverables."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from backend.agents.base import BaseAgent
from backend.core.llm_provider import LLMProviderAdapter
from backend.services.export_service import generate_excel_report, generate_pdf_report


class ReportGenerationAgent(BaseAgent):
    agent_key = "reporter"
    agent_name = "Report Generation Agent"
    responsibility = (
        "Collect strictly verified agent outputs, synthesize an executive summary and detailed "
        "methodology/limitations narrative, and generate downloadable PDF and Excel reports."
    )
    stage_order = 7
    dependencies = ["verifier"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler = context.get("profiler", {})
        cleaner = context.get("cleaner", {})
        anomaly_data = context.get("anomaly", {})
        stat_data = context.get("statistical", {})
        pred_data = context.get("predictive", {})
        rc_data = context.get("root_cause", {})
        dec_data = context.get("decision", {})
        verifier = context.get("verifier", {})

        dataset_name = str(context.get("dataset_name", "Dataset"))
        run_id = str(context.get("run_id", "report"))
        objective = str(context.get("objective", "Autonomous Business Intelligence Analysis"))

        # Filter ONLY verified findings (plus clearly marked flagged caveats, never rejected)
        all_audited = verifier.get("audited_findings", [])
        verified_findings = [f for f in all_audited if f.get("verification_status") == "verified"]

        dims = profiler.get("dimensions", {})
        q_score = profiler.get("quality_score", 0)
        best_model = pred_data.get("best_model", {})
        top_corr = stat_data.get("correlations", [{}])[0] if stat_data.get("correlations") else {}
        top_rec = dec_data.get("recommendations", [{}])[0] if dec_data.get("recommendations") else {}

        # Deterministic executive summary strictly grounded in verified values
        summary_parts = [
            f"DataMind AI completed an autonomous multi-agent investigation of '{dataset_name}' "
            f"({dims.get('rows', len(df)):,} rows × {dims.get('columns', len(df.columns))} columns) "
            f"for objective: {objective}.",
            f"Dataset Quality Score is {q_score}/100 ({profiler.get('missing_cells', 0):,} missing cells, "
            f"{profiler.get('duplicate_rows', 0):,} duplicate rows).",
            f"Anomaly Detection identified {anomaly_data.get('total_anomalies', 0)} statistical anomalies; "
            f"Evidence Verification independently audited {verifier.get('total_audited', 0)} claims with a "
            f"{verifier.get('verification_pass_rate', 100)}% verification pass rate.",
        ]
        if top_corr.get("feature_a"):
            summary_parts.append(
                f"Strongest observed numeric relationship: '{top_corr['feature_a']}' & '{top_corr['feature_b']}' "
                f"(Pearson r={top_corr['pearson_r']}, p={top_corr['pearson_p']})."
            )
        if best_model.get("model_name"):
            summary_parts.append(
                f"Top predictive pipeline on '{pred_data.get('target_column')}': {best_model['model_name']} "
                f"achieving {best_model['primary_metric']}={best_model['primary_score']} on holdout validation."
            )
        if top_rec.get("title"):
            summary_parts.append(f"Top recommended action: {top_rec['title']} — {top_rec.get('action', '')}")

        deterministic_summary = " ".join(summary_parts)

        # Optionally enhance phrasing via configured LLM provider (if user consented & key exists)
        llm = LLMProviderAdapter()
        narrative_res = llm.synthesize_narrative(
            prompt=f"Write a concise 4-sentence executive summary for dataset '{dataset_name}' and objective '{objective}'.",
            computed_context={
                "dimensions": dims,
                "quality_score": q_score,
                "anomalies_count": anomaly_data.get("total_anomalies", 0),
                "top_correlation": top_corr,
                "best_model": best_model,
                "top_recommendations": dec_data.get("recommendations", [])[:3],
                "verification_pass_rate": verifier.get("verification_pass_rate"),
            },
            fallback_text=deterministic_summary,
            provider_override=context.get("llm_provider"),
            model_override=context.get("selected_model"),
            allow_external_override=context.get("allow_external_llm_data"),
        )

        methodology = [
            "Data Profiling: Semantic type classification, missingness/duplicate audit, and weighted 4-pillar Data Quality Score.",
            "Non-Destructive Cleaning: Proposed imputation, type coercion, and category standardization gated behind explicit user approval.",
            "Anomaly Detection: 1.5×IQR fencing, Robust Modified Z-score (MAD > 3.5), temporal rolling shift checks, and segment Z-tests.",
            "Statistical Intelligence: Pearson/Spearman correlation with significance testing, Welch t-test / ANOVA / Chi-square, and standardized OLS.",
            "Predictive Modeling: Leakage-guarded ColumnTransformer Pipelines with stratified/holdout train-test splitting and multi-model benchmarking.",
            "Root Cause & Decision Intelligence: Cohort disparity comparison (Cohen's d), evidence-ranked hypotheses, and What-If sensitivity modeling.",
            "Evidence Verification: Independent recomputation of dimensions, IQR bounds, correlations, and split integrity prior to reporting.",
        ]

        limitations = [
            "Statistical correlations and regression weights indicate observational associations rather than proven causal mechanisms.",
            "What-If simulations assume structural relationships remain stable across simulated interventions.",
            *rc_data.get("missing_information", [])[:2],
        ]

        kpis = {
            "rows": dims.get("rows", len(df)),
            "columns": dims.get("columns", len(df.columns)),
            "data_quality_score": f"{q_score} / 100",
            "anomalies_detected": anomaly_data.get("total_anomalies", 0),
            "verified_findings": len(verified_findings),
            "verification_pass_rate": f"{verifier.get('verification_pass_rate', 100)}%",
            "best_model": f"{best_model.get('model_name', 'N/A')} ({best_model.get('primary_metric', '')}={best_model.get('primary_score', 'N/A')})"
            if best_model
            else "Unsupervised / Exploratory",
        }

        report_payload: Dict[str, Any] = {
            "report_id": run_id,
            "title": f"Autonomous Intelligence Report — {dataset_name}",
            "dataset_name": dataset_name,
            "objective": objective,
            "executive_summary": narrative_res["text"],
            "narrative_mode": narrative_res["mode"],
            "kpis": kpis,
            "verified_findings": verified_findings,
            "sections": {
                "quality_breakdown": profiler.get("quality_breakdown", {}),
                "cleaning_summary": cleaner.get("before_after_summary", {}),
                "anomalies": anomaly_data.get("anomalies", []),
                "correlations": stat_data.get("correlations", []),
                "hypothesis_tests": stat_data.get("hypothesis_tests", []),
                "models": pred_data.get("candidate_models", []),
                "feature_importance": pred_data.get("feature_importance", []),
                "root_causes": rc_data.get("hypotheses", []),
                "recommendations": dec_data.get("recommendations", []),
                "default_simulation": dec_data.get("default_simulation", {}),
                "verification_audit": {
                    "pass_rate": verifier.get("verification_pass_rate", 100),
                    "verified_count": verifier.get("verified_count", 0),
                    "flagged_count": verifier.get("flagged_count", 0),
                    "rejected_count": verifier.get("rejected_count", 0),
                    "independent_checks": verifier.get("independent_checks", []),
                },
            },
            "methodology": methodology,
            "limitations": limitations,
        }

        pdf_path = generate_pdf_report(run_id, report_payload)
        xlsx_path = generate_excel_report(run_id, report_payload, df)
        report_payload["pdf_path"] = str(pdf_path)
        report_payload["xlsx_path"] = str(xlsx_path)

        return {
            "summary": (
                f"Compiled verified executive report ({len(verified_findings)} verified findings) and exported "
                f"PDF ({pdf_path.name}) & Excel ({xlsx_path.name})."
            ),
            "warnings": [],
            "data": report_payload,
        }
