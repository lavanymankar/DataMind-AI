"""Agent 4: Anomaly Detection Agent — IQR, Z-score, Robust MAD Z-score, trend shifts, and abnormal segments."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.agents.base import BaseAgent
from backend.services.data_loader import coerce_numeric_series, to_python_scalar


class AnomalyDetectionAgent(BaseAgent):
    agent_key = "anomaly"
    agent_name = "Anomaly Detection Agent"
    responsibility = (
        "Detect statistical outliers using IQR, Z-score, and robust MAD methods, identify sudden "
        "temporal/sequential shifts, and flag abnormal business segments with explicit severity."
    )
    stage_order = 3
    dependencies = ["profiler", "cleaner"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler_data = context.get("profiler", {})
        columns_meta = profiler_data.get("columns", [])
        num_cols = [c["name"] for c in columns_meta if c["semantic_type"] == "numerical"]
        cat_cols = [c["name"] for c in columns_meta if c["semantic_type"] == "categorical" and 2 <= c["unique_count"] <= 20]
        dt_cols = [c["name"] for c in columns_meta if c["semantic_type"] == "datetime"]

        anomalies: List[Dict[str, Any]] = []
        outlier_summary_by_column: List[Dict[str, Any]] = []

        # 1. Statistical Outliers per numeric column (IQR + Z-score + Robust Modified Z-score)
        for col in num_cols:
            series = coerce_numeric_series(df[col]).dropna()
            if len(series) < 10 or series.nunique() <= 3:
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            mean = float(series.mean())
            std = float(series.std(ddof=1))
            median = float(series.median())
            mad = float(np.median(np.abs(series.to_numpy(dtype=float) - median)))

            iqr_count = 0
            if iqr > 0:
                low_f, high_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                iqr_mask = (series < low_f) | (series > high_f)
                iqr_count = int(iqr_mask.sum())
                if iqr_count > 0:
                    worst_idx = (series[iqr_mask] - median).abs().idxmax()
                    worst_val = float(series.loc[worst_idx])
                    pct_out = iqr_count / len(series) * 100.0
                    severity = "high" if pct_out >= 5.0 or abs(worst_val - median) > 4.0 * iqr else ("medium" if iqr_count >= 3 else "low")
                    anomalies.append(
                        {
                            "column": col,
                            "observed_value_or_segment": f"{to_python_scalar(worst_val)} (and {iqr_count} total IQR outliers)",
                            "detection_method": "IQR (1.5×IQR fence)",
                            "threshold": f"[{low_f:.4g}, {high_f:.4g}]",
                            "outlier_count": iqr_count,
                            "sample_row_indices": [int(i) for i in series[iqr_mask].index[:5].tolist()],
                            "explanation": (
                                f"{iqr_count} record(s) ({pct_out:.1f}%) in '{col}' fall outside the IQR fence "
                                f"[{low_f:.4g}, {high_f:.4g}]. Most extreme observed value is {worst_val:.4g} vs median {median:.4g}."
                            ),
                            "severity": severity,
                        }
                    )

            # Robust Modified Z-score (Iglewicz & Hoaglin) when MAD > 0, else standard Z-score
            if mad > 0:
                mod_z = 0.6745 * (series - median) / mad
                mz_mask = mod_z.abs() > 3.5
                mz_count = int(mz_mask.sum())
                if mz_count > 0 and mz_count != iqr_count:
                    worst_idx = mod_z[mz_mask].abs().idxmax()
                    worst_val = float(series.loc[worst_idx])
                    worst_z = float(mod_z.loc[worst_idx])
                    anomalies.append(
                        {
                            "column": col,
                            "observed_value_or_segment": f"{to_python_scalar(worst_val)} (Modified Z={worst_z:.2f})",
                            "detection_method": "Robust Modified Z-score (MAD)",
                            "threshold": "|Modified Z| > 3.5",
                            "outlier_count": mz_count,
                            "sample_row_indices": [int(i) for i in series[mz_mask].index[:5].tolist()],
                            "explanation": (
                                f"Robust MAD analysis flagged {mz_count} extreme point(s) in '{col}' exceeding |Modified Z| > 3.5 "
                                f"(peak |Z| = {abs(worst_z):.2f} at row {int(worst_idx)})."
                            ),
                            "severity": "critical" if abs(worst_z) > 6.0 else "high",
                        }
                    )
            elif std > 0:
                z_scores = (series - mean) / std
                z_mask = z_scores.abs() > 3.0
                z_count = int(z_mask.sum())
                if z_count > 0:
                    worst_idx = z_scores[z_mask].abs().idxmax()
                    worst_val = float(series.loc[worst_idx])
                    worst_z = float(z_scores.loc[worst_idx])
                    anomalies.append(
                        {
                            "column": col,
                            "observed_value_or_segment": f"{to_python_scalar(worst_val)} (Z={worst_z:.2f})",
                            "detection_method": "Standard Z-score",
                            "threshold": "|Z| > 3.0",
                            "outlier_count": z_count,
                            "sample_row_indices": [int(i) for i in series[z_mask].index[:5].tolist()],
                            "explanation": (
                                f"Standard Z-score detected {z_count} point(s) in '{col}' beyond 3 standard deviations "
                                f"from mean {mean:.4g}."
                            ),
                            "severity": "high" if abs(worst_z) > 4.0 else "medium",
                        }
                    )

            outlier_summary_by_column.append(
                {
                    "column": col,
                    "iqr_outliers": iqr_count,
                    "iqr_pct": round(iqr_count / len(series) * 100.0, 2),
                    "median": to_python_scalar(median),
                    "q1": to_python_scalar(q1),
                    "q3": to_python_scalar(q3),
                }
            )

        # 2. Sudden temporal / sequential shifts
        target_col = profiler_data.get("recommended_target")
        focus_num = target_col if target_col in num_cols else (num_cols[0] if num_cols else None)
        temporal_series_chart: List[Dict[str, Any]] = []

        if dt_cols and focus_num:
            dt_col = dt_cols[0]
            tmp = df[[dt_col, focus_num]].copy()
            tmp[dt_col] = pd.to_datetime(tmp[dt_col], errors="coerce", format="mixed")
            tmp[focus_num] = coerce_numeric_series(tmp[focus_num])
            tmp = tmp.dropna().sort_values(dt_col)
            if len(tmp) >= 8:
                # Aggregate by period (month if span > 60 days, else day)
                span_days = (tmp[dt_col].max() - tmp[dt_col].min()).days
                freq = "ME" if span_days > 90 else "D"
                agg = tmp.set_index(dt_col)[focus_num].resample(freq).mean().dropna()
                if len(agg) >= 5:
                    pct_chg = agg.pct_change()
                    roll_mean = agg.rolling(window=min(4, max(2, len(agg) // 3)), min_periods=2).mean().shift(1)
                    roll_std = agg.rolling(window=min(4, max(2, len(agg) // 3)), min_periods=2).std().shift(1)
                    for ts, val in agg.items():
                        prev_m = roll_mean.loc[ts]
                        prev_s = roll_std.loc[ts]
                        chg = pct_chg.loc[ts]
                        is_anom = False
                        if pd.notna(prev_s) and prev_s > 0 and abs(val - prev_m) > 2.5 * prev_s:
                            is_anom = True
                        elif pd.notna(chg) and abs(chg) > 0.35:
                            is_anom = True

                        temporal_series_chart.append(
                            {
                                "period": ts.strftime("%Y-%m-%d"),
                                "value": to_python_scalar(val),
                                "rolling_baseline": to_python_scalar(prev_m) if pd.notna(prev_m) else None,
                                "is_anomaly": is_anom,
                            }
                        )
                        if is_anom and pd.notna(chg):
                            direction = "spike" if chg > 0 else "drop"
                            anomalies.append(
                                {
                                    "column": f"{focus_num} (over {dt_col})",
                                    "observed_value_or_segment": f"{ts.strftime('%Y-%m-%d')}: {val:.4g} ({chg*100:+.1f}% change)",
                                    "detection_method": "Temporal Rolling Shift & Period-over-Period Change",
                                    "threshold": "|Period Δ| > 35% or |Rolling Z| > 2.5",
                                    "outlier_count": 1,
                                    "sample_row_indices": [],
                                    "explanation": (
                                        f"Detected sudden {direction} of {chg*100:+.1f}% in '{focus_num}' on {ts.strftime('%Y-%m-%d')} "
                                        f"(observed {val:.4g})."
                                    ),
                                    "severity": "critical" if abs(chg) > 0.5 else "high",
                                }
                            )

        # 3. Abnormal Segment Detection (categorical segments deviating sharply from global mean)
        if focus_num and cat_cols:
            num_vals = coerce_numeric_series(df[focus_num])
            global_mean = float(num_vals.mean())
            global_std = float(num_vals.std(ddof=1)) if num_vals.notna().sum() > 1 else 0.0
            if global_std > 0:
                for ccol in cat_cols[:4]:
                    grouped = (
                        pd.DataFrame({"seg": df[ccol].astype(str).str.strip(), "val": num_vals})
                        .dropna()
                        .groupby("seg")["val"]
                        .agg(["count", "mean", "std"])
                    )
                    grouped = grouped[grouped["count"] >= 5]
                    for seg_name, row in grouped.iterrows():
                        se = global_std / np.sqrt(row["count"])
                        z_seg = (float(row["mean"]) - global_mean) / max(se, 1e-9)
                        rel_diff = (float(row["mean"]) - global_mean) / max(abs(global_mean), 1e-9) * 100.0
                        if abs(z_seg) > 3.0 and abs(rel_diff) > 20.0:
                            anomalies.append(
                                {
                                    "column": f"{focus_num} by {ccol}",
                                    "observed_value_or_segment": f"{ccol}='{seg_name}' (mean={row['mean']:.4g}, {rel_diff:+.1f}% vs baseline)",
                                    "detection_method": "Segment Mean Deviation Z-test",
                                    "threshold": "|Segment Z| > 3.0 and |Δ| > 20%",
                                    "outlier_count": int(row["count"]),
                                    "sample_row_indices": [],
                                    "explanation": (
                                        f"Segment {ccol}='{seg_name}' (n={int(row['count'])}) exhibits an abnormal mean of "
                                        f"{row['mean']:.4g} compared to overall baseline {global_mean:.4g} ({rel_diff:+.1f}%, Z={z_seg:.2f})."
                                    ),
                                    "severity": "high" if abs(rel_diff) > 40 else "medium",
                                }
                            )

        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        anomalies.sort(key=lambda a: severity_order.get(a["severity"], 4))

        severity_counts = {
            sev: sum(1 for a in anomalies if a["severity"] == sev)
            for sev in ("critical", "high", "medium", "low")
        }

        summary = (
            f"Detected {len(anomalies)} verified statistical anomalies across {len(num_cols)} numeric columns "
            f"({severity_counts['critical']} critical, {severity_counts['high']} high, {severity_counts['medium']} medium)."
        )

        return {
            "summary": summary,
            "warnings": [],
            "data": {
                "total_anomalies": len(anomalies),
                "severity_counts": severity_counts,
                "anomalies": anomalies,
                "outlier_summary_by_column": outlier_summary_by_column,
                "temporal_series_chart": temporal_series_chart,
                "focus_column": focus_num,
            },
        }
