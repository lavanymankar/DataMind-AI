"""Agent 3: Data Cleaning Agent — non-destructive proposal engine + user-approved applicator."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.agents.base import BaseAgent
from backend.services.data_loader import coerce_numeric_series, infer_semantic_types, to_python_scalar


def generate_cleaning_proposal(df: pd.DataFrame, dataset_id: str = "") -> Dict[str, Any]:
    """Inspect dataset and produce a non-destructive cleaning plan with before/after previews."""
    type_info = infer_semantic_types(df)
    actions: List[Dict[str, Any]] = []
    simulated_df = df.copy()

    # 1. Duplicate rows check
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        actions.append(
            {
                "action_id": "drop_duplicates",
                "column": None,
                "issue_type": "duplicates",
                "severity": "high" if dup_count / max(len(df), 1) > 0.05 else "medium",
                "affected_rows": dup_count,
                "recommended_strategy": "Remove exact duplicate rows while keeping first occurrence",
                "rationale": f"Found {dup_count} exact duplicate records that inflate aggregate counts and bias statistical weights.",
                "preview_before": [f"{len(df)} total rows ({dup_count} duplicates)"],
                "preview_after": [f"{len(df) - dup_count} unique rows"],
                "destructive": True,
            }
        )
        simulated_df = simulated_df.drop_duplicates().reset_index(drop=True)

    # 2. Per-column checks
    for col in df.columns:
        meta = type_info[col]
        sem = meta["semantic_type"]
        series = df[col]
        missing_cnt = int(series.isna().sum())

        # Mixed numeric formatting (e.g. "$1,250.50" or "N/A")
        if sem == "numerical" and not pd.api.types.is_numeric_dtype(series):
            coerced = coerce_numeric_series(series)
            bad_mask = series.notna() & coerced.isna()
            bad_cnt = int(bad_mask.sum())
            before_samples = [to_python_scalar(v) for v in series[series.notna()].head(4).tolist()]
            after_samples = [to_python_scalar(v) for v in coerced[series.notna()].head(4).tolist()]
            actions.append(
                {
                    "action_id": f"coerce_numeric::{col}",
                    "column": col,
                    "issue_type": "invalid_numeric",
                    "severity": "high" if bad_cnt > 0 else "medium",
                    "affected_rows": int(series.notna().sum()),
                    "recommended_strategy": "Strip currency/formatting symbols and parse as floating-point numbers",
                    "rationale": (
                        f"Column '{col}' contains numeric values stored as text"
                        + (f" ({bad_cnt} unparseable entries coerced to null)." if bad_cnt else ".")
                    ),
                    "preview_before": before_samples,
                    "preview_after": after_samples,
                    "destructive": bad_cnt > 0,
                }
            )
            simulated_df[col] = coerced

        # Inconsistent categorical whitespace / casing
        if sem in ("categorical", "boolean"):
            non_null = series.dropna().astype(str)
            trimmed = non_null.str.strip()
            has_ws = bool((non_null != trimmed).any())
            lower_uniq = trimmed.str.lower().nunique()
            raw_uniq = non_null.nunique()
            if has_ws or raw_uniq > lower_uniq:
                # Canonicalize to Title Case or most frequent form per lowercase key
                canonical_map: Dict[str, str] = {}
                for low_val, grp in trimmed.groupby(trimmed.str.lower()):
                    canonical_map[str(low_val)] = str(grp.mode().iloc[0])
                sample_diff_mask = non_null != non_null.str.strip().str.lower().map(canonical_map)
                diff_count = int(sample_diff_mask.sum())
                if diff_count > 0:
                    before_samples = non_null[sample_diff_mask].head(4).tolist()
                    after_samples = [canonical_map[s.strip().lower()] for s in before_samples]
                    actions.append(
                        {
                            "action_id": f"standardize_category::{col}",
                            "column": col,
                            "issue_type": "inconsistent_categories",
                            "severity": "medium",
                            "affected_rows": diff_count,
                            "recommended_strategy": "Trim whitespace and unify casing variants to canonical labels",
                            "rationale": f"Detected {raw_uniq - lower_uniq} casing/whitespace variants across {diff_count} values in '{col}'.",
                            "preview_before": before_samples,
                            "preview_after": after_samples,
                            "destructive": False,
                        }
                    )
                    simulated_df[col] = simulated_df[col].apply(
                        lambda v: canonical_map.get(str(v).strip().lower(), v) if pd.notna(v) else v
                    )

        # Missing value imputation
        if missing_cnt > 0:
            if sem == "numerical":
                num_s = coerce_numeric_series(simulated_df[col]).dropna()
                if len(num_s) > 0:
                    skew = abs(float(num_s.skew())) if len(num_s) > 2 else 0.0
                    use_median = skew > 1.0
                    fill_val = float(num_s.median() if use_median else num_s.mean())
                    strategy = f"Impute with {'median' if use_median else 'mean'} ({fill_val:.4g})"
                    rationale = (
                        f"'{col}' has {missing_cnt} missing values ({meta['missing_pct']}%). "
                        + ("Distribution is skewed; median preserves central tendency." if use_median else "Distribution is near-symmetric; mean imputation recommended.")
                    )
                    simulated_df[col] = coerce_numeric_series(simulated_df[col]).fillna(fill_val)
                    actions.append(
                        {
                            "action_id": f"impute_numeric::{col}",
                            "column": col,
                            "issue_type": "missing_values",
                            "severity": "high" if meta["missing_pct"] > 15 else "medium",
                            "affected_rows": missing_cnt,
                            "recommended_strategy": strategy,
                            "rationale": rationale,
                            "preview_before": [None] * min(missing_cnt, 3),
                            "preview_after": [round(fill_val, 4)] * min(missing_cnt, 3),
                            "destructive": False,
                        }
                    )
            elif sem in ("categorical", "boolean"):
                non_null_cat = simulated_df[col].dropna()
                mode_val = str(non_null_cat.mode().iloc[0]) if len(non_null_cat) > 0 and meta["missing_pct"] < 15 else "Unknown"
                strategy = f"Impute missing entries with '{mode_val}'"
                simulated_df[col] = simulated_df[col].fillna(mode_val)
                actions.append(
                    {
                        "action_id": f"impute_categorical::{col}",
                        "column": col,
                        "issue_type": "missing_values",
                        "severity": "medium",
                        "affected_rows": missing_cnt,
                        "recommended_strategy": strategy,
                        "rationale": f"'{col}' has {missing_cnt} missing values ({meta['missing_pct']}%). Preserves row integrity for downstream grouping.",
                        "preview_before": [None] * min(missing_cnt, 3),
                        "preview_after": [mode_val] * min(missing_cnt, 3),
                        "destructive": False,
                    }
                )

        # Extreme outlier capping (IQR winsorization recommendation for extreme skew/outliers)
        if sem == "numerical":
            num_s = coerce_numeric_series(simulated_df[col]).dropna()
            if len(num_s) >= 20:
                q1, q3 = float(num_s.quantile(0.25)), float(num_s.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower_b, upper_b = q1 - 3.0 * iqr, q3 + 3.0 * iqr  # 3*IQR extreme fence
                    extreme_mask = (num_s < lower_b) | (num_s > upper_b)
                    ext_cnt = int(extreme_mask.sum())
                    if ext_cnt > 0:
                        extreme_vals = [to_python_scalar(v) for v in num_s[extreme_mask].head(3).tolist()]
                        capped_vals = [to_python_scalar(np.clip(v, lower_b, upper_b)) for v in num_s[extreme_mask].head(3).tolist()]
                        actions.append(
                            {
                                "action_id": f"winsorize_outliers::{col}",
                                "column": col,
                                "issue_type": "outlier_cap",
                                "severity": "low",
                                "affected_rows": ext_cnt,
                                "recommended_strategy": f"Winsorize extreme values beyond 3×IQR [{lower_b:.4g}, {upper_b:.4g}] (optional)",
                                "rationale": f"Found {ext_cnt} extreme values (>3×IQR) in '{col}'. Winsorizing stabilizes linear models while preserving row count.",
                                "preview_before": extreme_vals,
                                "preview_after": capped_vals,
                                "destructive": True,
                            }
                        )

    orig_missing = int(df.isna().sum().sum())
    prop_missing = int(simulated_df.isna().sum().sum())

    return {
        "dataset_id": dataset_id,
        "original_rows": int(len(df)),
        "proposed_rows": int(len(simulated_df)),
        "original_missing_cells": orig_missing,
        "proposed_missing_cells": prop_missing,
        "duplicate_rows_found": dup_count,
        "actions": actions,
        "before_after_summary": {
            "rows_before": int(len(df)),
            "rows_after": int(len(simulated_df)),
            "missing_cells_before": orig_missing,
            "missing_cells_after": prop_missing,
            "duplicates_removed": dup_count,
            "actions_count": len(actions),
        },
    }


def apply_cleaning_actions(df: pd.DataFrame, approved_action_ids: List[str]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply ONLY user-approved cleaning actions on a copy of `df` and log exact history."""
    cleaned = df.copy()
    history: List[Dict[str, Any]] = []
    approved_set = set(approved_action_ids)

    if "drop_duplicates" in approved_set:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        history.append({"action_id": "drop_duplicates", "rows_removed": before - len(cleaned)})

    for action_id in approved_action_ids:
        if "::" not in action_id:
            continue
        kind, col = action_id.split("::", 1)
        if col not in cleaned.columns:
            continue

        if kind == "coerce_numeric":
            cleaned[col] = coerce_numeric_series(cleaned[col])
            history.append({"action_id": action_id, "column": col, "effect": "Coerced to numeric"})
        elif kind == "standardize_category":
            non_null = cleaned[col].dropna().astype(str).str.strip()
            canonical_map: Dict[str, str] = {}
            for low_val, grp in non_null.groupby(non_null.str.lower()):
                canonical_map[str(low_val)] = str(grp.mode().iloc[0])
            cleaned[col] = cleaned[col].apply(
                lambda v: canonical_map.get(str(v).strip().lower(), v) if pd.notna(v) else v
            )
            history.append({"action_id": action_id, "column": col, "effect": "Standardized category labels"})
        elif kind == "impute_numeric":
            num_s = coerce_numeric_series(cleaned[col])
            non_null = num_s.dropna()
            if len(non_null) > 0:
                skew = abs(float(non_null.skew())) if len(non_null) > 2 else 0.0
                fill_val = float(non_null.median() if skew > 1.0 else non_null.mean())
                null_cnt = int(num_s.isna().sum())
                cleaned[col] = num_s.fillna(fill_val)
                history.append({"action_id": action_id, "column": col, "filled_count": null_cnt, "fill_value": round(fill_val, 4)})
        elif kind == "impute_categorical":
            non_null = cleaned[col].dropna()
            missing_pct = float(cleaned[col].isna().mean() * 100.0)
            mode_val = str(non_null.mode().iloc[0]) if len(non_null) > 0 and missing_pct < 15 else "Unknown"
            null_cnt = int(cleaned[col].isna().sum())
            cleaned[col] = cleaned[col].fillna(mode_val)
            history.append({"action_id": action_id, "column": col, "filled_count": null_cnt, "fill_value": mode_val})
        elif kind == "winsorize_outliers":
            num_s = coerce_numeric_series(cleaned[col])
            non_null = num_s.dropna()
            if len(non_null) >= 20:
                q1, q3 = float(non_null.quantile(0.25)), float(non_null.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower_b, upper_b = q1 - 3.0 * iqr, q3 + 3.0 * iqr
                    capped_cnt = int(((num_s < lower_b) | (num_s > upper_b)).sum())
                    cleaned[col] = num_s.clip(lower=lower_b, upper=upper_b)
                    history.append({"action_id": action_id, "column": col, "capped_count": capped_cnt, "bounds": [round(lower_b, 4), round(upper_b, 4)]})

    return cleaned, history


class DataCleaningAgent(BaseAgent):
    agent_key = "cleaner"
    agent_name = "Data Cleaning Agent"
    responsibility = (
        "Detect missing values, duplicates, invalid formats, inconsistent categorical values, "
        "and extreme outliers; propose non-destructive cleaning actions with before-and-after "
        "comparison requiring explicit user approval."
    )
    stage_order = 2
    dependencies = ["profiler"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        dataset_id = str(context.get("dataset_id", ""))
        proposal = generate_cleaning_proposal(df, dataset_id=dataset_id)
        actions = proposal["actions"]
        summary = (
            f"Generated non-destructive cleaning plan with {len(actions)} recommended action(s) "
            f"({proposal['original_missing_cells']} missing cells, {proposal['duplicate_rows_found']} duplicates). "
            "Original dataset preserved; awaiting user approval to create a cleaned version."
        )
        return {
            "summary": summary,
            "warnings": [],
            "data": proposal,
        }
