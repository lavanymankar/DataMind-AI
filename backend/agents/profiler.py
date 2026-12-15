"""Agent 2: Data Profiler Agent — real structural, statistical, and quality profiling."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.agents.base import BaseAgent
from backend.services.data_loader import coerce_numeric_series, infer_semantic_types, to_python_scalar

TARGET_HINT_KEYWORDS = (
    "revenue",
    "sales",
    "profit",
    "churn",
    "target",
    "label",
    "outcome",
    "conversion",
    "converted",
    "default",
    "fraud",
    "price",
    "amount",
    "mrr",
    "ltv",
    "rating",
    "score",
    "delay",
)


class DataProfilerAgent(BaseAgent):
    agent_key = "profiler"
    agent_name = "Data Profiler Agent"
    responsibility = (
        "Identify dataset dimensions, classify column types, analyze missingness and duplicates, "
        "compute descriptive statistics, detect inconsistent types, identify candidate targets, "
        "and compute a documented dataset quality score."
    )
    stage_order = 1
    dependencies = []

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        rows, cols = df.shape
        total_cells = max(rows * cols, 1)
        type_info = infer_semantic_types(df)

        missing_cells = int(df.isna().sum().sum())
        missing_pct_overall = round((missing_cells / total_cells) * 100.0, 2)
        duplicate_rows = int(df.duplicated().sum())
        duplicate_pct = round((duplicate_rows / max(rows, 1)) * 100.0, 2)
        memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

        columns_profile: List[Dict[str, Any]] = []
        inconsistent_columns: List[Dict[str, Any]] = []
        type_counts = {"numerical": 0, "categorical": 0, "datetime": 0, "boolean": 0, "text": 0, "identifier": 0}
        constant_columns: List[str] = []
        validity_penalties = 0.0

        for col in df.columns:
            meta = type_info[col]
            sem_type = meta["semantic_type"]
            type_counts[sem_type] = type_counts.get(sem_type, 0) + 1
            series = df[col]
            stats: Dict[str, Any] = {}
            histogram: List[Dict[str, Any]] = []
            top_values: List[Dict[str, Any]] = []

            if meta["unique_count"] <= 1 and rows > 1:
                constant_columns.append(col)
                validity_penalties += 3.0

            if meta["inconsistent_type_count"] > 0:
                inconsistent_columns.append(
                    {
                        "column": col,
                        "expected_type": sem_type,
                        "inconsistent_values": meta["inconsistent_type_count"],
                    }
                )

            if sem_type == "numerical":
                num_s = coerce_numeric_series(series).dropna()
                if len(num_s) > 0:
                    q1 = float(num_s.quantile(0.25))
                    q3 = float(num_s.quantile(0.75))
                    iqr = q3 - q1
                    stats = {
                        "mean": to_python_scalar(num_s.mean()),
                        "median": to_python_scalar(num_s.median()),
                        "std": to_python_scalar(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0,
                        "min": to_python_scalar(num_s.min()),
                        "q1": to_python_scalar(q1),
                        "q3": to_python_scalar(q3),
                        "iqr": to_python_scalar(iqr),
                        "max": to_python_scalar(num_s.max()),
                        "skewness": to_python_scalar(num_s.skew()) if len(num_s) > 2 else 0.0,
                        "zeros_count": int((num_s == 0).sum()),
                        "negative_count": int((num_s < 0).sum()),
                    }
                    # Build 10-bin histogram for frontend charts
                    if num_s.nunique() > 1:
                        counts, edges = np.histogram(num_s.to_numpy(dtype=float), bins=min(10, int(num_s.nunique())))
                        for i in range(len(counts)):
                            histogram.append(
                                {
                                    "bin": f"{edges[i]:.2g}–{edges[i+1]:.2g}",
                                    "count": int(counts[i]),
                                }
                            )
            elif sem_type in ("categorical", "boolean", "text"):
                vc = series.dropna().astype(str).str.strip().value_counts().head(8)
                top_values = [
                    {
                        "value": str(idx),
                        "count": int(cnt),
                        "pct": round(float(cnt / max(len(series.dropna()), 1) * 100.0), 2),
                    }
                    for idx, cnt in vc.items()
                ]
                # Check whitespace/casing inconsistencies
                raw_non_null = series.dropna().astype(str)
                normalized_unique = raw_non_null.str.strip().str.lower().nunique()
                raw_unique = raw_non_null.nunique()
                if raw_unique > normalized_unique:
                    validity_penalties += 2.5
            elif sem_type == "datetime":
                dt_s = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
                if len(dt_s) > 0:
                    stats = {
                        "min_date": dt_s.min().isoformat(),
                        "max_date": dt_s.max().isoformat(),
                        "span_days": int((dt_s.max() - dt_s.min()).days),
                    }

            columns_profile.append(
                {
                    "name": col,
                    **meta,
                    "stats": stats,
                    "histogram": histogram,
                    "top_values": top_values,
                }
            )

        # Potential target variable ranking
        candidate_targets: List[Dict[str, Any]] = []
        for cprof in columns_profile:
            cname = cprof["name"]
            sem = cprof["semantic_type"]
            if sem in ("identifier", "datetime", "text") or cprof["unique_count"] <= 1:
                continue
            score = 0.0
            reasons: List[str] = []
            lower = cname.lower()
            for kw in TARGET_HINT_KEYWORDS:
                if kw in lower:
                    score += 45.0
                    reasons.append(f"Name matches analytical KPI keyword '{kw}'")
                    break
            if sem == "numerical" and cprof["unique_count"] >= 5:
                score += 20.0
                reasons.append("Continuous numerical distribution suitable for regression")
            elif sem in ("categorical", "boolean") and 2 <= cprof["unique_count"] <= 10:
                score += 22.0
                reasons.append(f"Low-cardinality classes ({cprof['unique_count']}) suitable for classification")
            if cprof["missing_pct"] < 5.0:
                score += 10.0
                reasons.append("High completeness (<5% missing)")
            if score >= 25.0:
                problem_hint = "regression" if sem == "numerical" else "classification"
                candidate_targets.append(
                    {
                        "column": cname,
                        "semantic_type": sem,
                        "problem_type": problem_hint,
                        "suitability_score": round(min(score, 100.0), 1),
                        "reasons": reasons,
                    }
                )

        candidate_targets.sort(key=lambda x: x["suitability_score"], reverse=True)

        # Documented Data Quality Score (0-100)
        completeness_score = max(0.0, 100.0 - missing_pct_overall * 1.5)
        uniqueness_score = max(0.0, 100.0 - duplicate_pct * 2.0)
        inconsistent_col_ratio = len(inconsistent_columns) / max(cols, 1)
        type_consistency_score = max(0.0, 100.0 - inconsistent_col_ratio * 100.0)
        validity_score = max(0.0, 100.0 - min(validity_penalties, 40.0) * 1.5)

        quality_score = round(
            0.35 * completeness_score
            + 0.20 * uniqueness_score
            + 0.25 * type_consistency_score
            + 0.20 * validity_score,
            2,
        )

        quality_breakdown = {
            "overall_score": quality_score,
            "formula": "0.35*Completeness + 0.20*Uniqueness + 0.25*TypeConsistency + 0.20*Validity",
            "components": {
                "completeness": {"score": round(completeness_score, 2), "weight": 0.35, "detail": f"{missing_pct_overall}% missing cells"},
                "uniqueness": {"score": round(uniqueness_score, 2), "weight": 0.20, "detail": f"{duplicate_rows} duplicate rows ({duplicate_pct}%)"},
                "type_consistency": {"score": round(type_consistency_score, 2), "weight": 0.25, "detail": f"{len(inconsistent_columns)} columns with mixed/invalid types"},
                "validity": {"score": round(validity_score, 2), "weight": 0.20, "detail": f"{len(constant_columns)} constant columns & formatting checks"},
            },
        }

        recommended_target = context.get("requested_target")
        if not recommended_target or recommended_target not in df.columns:
            recommended_target = candidate_targets[0]["column"] if candidate_targets else None

        summary = (
            f"Profiled {rows:,} rows × {cols} columns ({memory_kb} KB). "
            f"Data Quality Score: {quality_score}/100 ({missing_cells:,} missing cells, {duplicate_rows:,} duplicate rows). "
            + (f"Recommended target: '{recommended_target}'." if recommended_target else "Unsupervised/exploratory structure detected.")
        )

        return {
            "summary": summary,
            "warnings": (
                [f"High missingness ({missing_pct_overall}%) detected across dataset."]
                if missing_pct_overall > 10
                else []
            ),
            "data": {
                "dimensions": {"rows": rows, "columns": cols, "total_cells": total_cells, "memory_kb": memory_kb},
                "type_counts": type_counts,
                "missing_cells": missing_cells,
                "missing_pct": missing_pct_overall,
                "duplicate_rows": duplicate_rows,
                "duplicate_pct": duplicate_pct,
                "inconsistent_columns": inconsistent_columns,
                "constant_columns": constant_columns,
                "quality_score": quality_score,
                "quality_breakdown": quality_breakdown,
                "candidate_targets": candidate_targets,
                "recommended_target": recommended_target,
                "columns": columns_profile,
            },
        }
