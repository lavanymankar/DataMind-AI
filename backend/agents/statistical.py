"""Agent 5: Statistical Intelligence Agent — correlations, distributions, hypothesis tests, and OLS regression."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from backend.agents.base import BaseAgent
from backend.services.data_loader import coerce_numeric_series, to_python_scalar


class StatisticalIntelligenceAgent(BaseAgent):
    agent_key = "statistical"
    agent_name = "Statistical Intelligence Agent"
    responsibility = (
        "Perform correlation analysis (Pearson & Spearman), distribution normality tests, "
        "Welch t-test / ANOVA / Chi-square hypothesis testing, OLS multivariable regression, "
        "and clearly distinguish correlation from causation."
    )
    stage_order = 3
    dependencies = ["profiler", "cleaner"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler_data = context.get("profiler", {})
        cols_meta = profiler_data.get("columns", [])
        num_cols = [c["name"] for c in cols_meta if c["semantic_type"] == "numerical"]
        cat_cols = [c["name"] for c in cols_meta if c["semantic_type"] in ("categorical", "boolean") and 2 <= c["unique_count"] <= 15]
        target_col = context.get("requested_target") or profiler_data.get("recommended_target")

        # Prepare numeric DataFrame
        num_df = pd.DataFrame({c: coerce_numeric_series(df[c]) for c in num_cols})

        # 1. Pairwise Correlations (Pearson + Spearman + p-values)
        correlations: List[Dict[str, Any]] = []
        correlation_matrix: List[Dict[str, Any]] = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                pair = num_df[[c1, c2]].dropna()
                if len(pair) < 8 or pair[c1].nunique() <= 1 or pair[c2].nunique() <= 1:
                    continue
                r, p_val = stats.pearsonr(pair[c1], pair[c2])
                rho, sp_p = stats.spearmanr(pair[c1], pair[c2])
                strength = (
                    "strong" if abs(r) >= 0.6 else ("moderate" if abs(r) >= 0.35 else "weak")
                )
                correlations.append(
                    {
                        "feature_a": c1,
                        "feature_b": c2,
                        "pearson_r": round(float(r), 4),
                        "pearson_p": round(float(p_val), 6),
                        "spearman_rho": round(float(rho), 4),
                        "spearman_p": round(float(sp_p), 6),
                        "sample_size": int(len(pair)),
                        "statistically_significant": bool(p_val < 0.05),
                        "strength": strength,
                        "direction": "positive" if r >= 0 else "negative",
                        "causation_note": "Statistical association only; correlation does not prove causation.",
                    }
                )
                correlation_matrix.append({"pair": f"{c1} ↔ {c2}", "r": round(float(r), 4), "abs_r": round(abs(float(r)), 4)})

        correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
        correlation_matrix.sort(key=lambda x: x["abs_r"], reverse=True)

        # 2. Distribution Analysis
        distributions: List[Dict[str, Any]] = []
        for col in num_cols[:12]:
            s = num_df[col].dropna()
            if len(s) < 8 or s.nunique() <= 2:
                continue
            skew = float(s.skew())
            kurt = float(s.kurtosis())
            norm_p = None
            if len(s) <= 5000:
                _, norm_p = stats.shapiro(s.sample(min(len(s), 500), random_state=42))
            else:
                _, norm_p = stats.normaltest(s)
            shape = (
                "approximately normal"
                if (norm_p is not None and norm_p > 0.05 and abs(skew) < 0.5)
                else ("right-skewed" if skew > 0.5 else ("left-skewed" if skew < -0.5 else "non-normal / heavy-tailed"))
            )
            distributions.append(
                {
                    "column": col,
                    "n": int(len(s)),
                    "mean": to_python_scalar(s.mean()),
                    "median": to_python_scalar(s.median()),
                    "std": to_python_scalar(s.std(ddof=1)),
                    "skewness": round(skew, 4),
                    "kurtosis": round(kurt, 4),
                    "normality_p": round(float(norm_p), 6) if norm_p is not None else None,
                    "shape": shape,
                }
            )

        # 3. Hypothesis Tests (Segment Comparisons via Welch's t-test / ANOVA + Chi-square)
        hypothesis_tests: List[Dict[str, Any]] = []
        focus_num = target_col if target_col in num_cols else (num_cols[0] if num_cols else None)
        if focus_num:
            for ccol in cat_cols[:6]:
                sub = pd.DataFrame({"cat": df[ccol].astype(str).str.strip(), "val": num_df[focus_num]}).dropna()
                groups = [grp["val"].to_numpy(dtype=float) for _, grp in sub.groupby("cat") if len(grp) >= 5]
                group_names = [str(name) for name, grp in sub.groupby("cat") if len(grp) >= 5]
                if len(groups) < 2:
                    continue
                if len(groups) == 2:
                    stat_val, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
                    test_name = "Welch Two-Sample t-test"
                else:
                    stat_val, p_val = stats.f_oneway(*groups)
                    test_name = "One-Way ANOVA"

                means = {gname: round(float(np.mean(g)), 4) for gname, g in zip(group_names, groups)}
                top_grp = max(means, key=means.get)
                bot_grp = min(means, key=means.get)
                hypothesis_tests.append(
                    {
                        "test_name": test_name,
                        "metric": focus_num,
                        "grouping_column": ccol,
                        "groups_tested": len(groups),
                        "statistic": round(float(stat_val), 4),
                        "p_value": round(float(p_val), 6),
                        "significant": bool(p_val < 0.05),
                        "group_means": means,
                        "finding": (
                            f"Significant difference in '{focus_num}' across '{ccol}' (p={p_val:.4g}): "
                            f"highest='{top_grp}' ({means[top_grp]}), lowest='{bot_grp}' ({means[bot_grp]})."
                            if p_val < 0.05
                            else f"No statistically significant difference in '{focus_num}' across '{ccol}' (p={p_val:.4g})."
                        ),
                    }
                )

        # Categorical vs Categorical Chi-Square
        for i in range(min(len(cat_cols), 4)):
            for j in range(i + 1, min(len(cat_cols), 4)):
                c1, c2 = cat_cols[i], cat_cols[j]
                ct = pd.crosstab(df[c1].astype(str), df[c2].astype(str))
                if ct.shape[0] >= 2 and ct.shape[1] >= 2 and ct.values.sum() >= 20:
                    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
                    n_obs = ct.values.sum()
                    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
                    cramers_v = float(np.sqrt(chi2 / max(n_obs * max(min_dim, 1), 1)))
                    hypothesis_tests.append(
                        {
                            "test_name": "Chi-Square Independence Test",
                            "metric": c1,
                            "grouping_column": c2,
                            "groups_tested": int(ct.shape[0] * ct.shape[1]),
                            "statistic": round(float(chi2), 4),
                            "p_value": round(float(p_val), 6),
                            "cramers_v": round(cramers_v, 4),
                            "significant": bool(p_val < 0.05),
                            "finding": (
                                f"Significant categorical association between '{c1}' and '{c2}' (χ²={chi2:.2f}, Cramér's V={cramers_v:.3f}, p={p_val:.4g})."
                                if p_val < 0.05
                                else f"No significant association between '{c1}' and '{c2}' (p={p_val:.4g})."
                            ),
                        }
                    )

        hypothesis_tests.sort(key=lambda h: h["p_value"])

        # 4. Multivariable OLS Standardized Regression (on numeric predictors for target)
        ols_analysis: Dict[str, Any] = {"available": False}
        if focus_num and len(num_cols) >= 2:
            predictors = [c for c in num_cols if c != focus_num]
            reg_df = num_df[[focus_num] + predictors].dropna()
            if len(reg_df) >= max(15, len(predictors) + 5):
                X = reg_df[predictors].to_numpy(dtype=float)
                y = reg_df[focus_num].to_numpy(dtype=float)
                scaler = StandardScaler()
                X_std = scaler.fit_transform(X)
                y_std = (y - y.mean()) / max(y.std(ddof=0), 1e-9)

                reg_raw = LinearRegression().fit(X, y)
                reg_std = LinearRegression().fit(X_std, y_std)
                r2 = float(reg_raw.score(X, y))
                n_obs, p_feats = X.shape
                adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - p_feats - 1, 1)

                coefs = []
                for idx, fname in enumerate(predictors):
                    coefs.append(
                        {
                            "feature": fname,
                            "raw_coefficient": round(float(reg_raw.coef_[idx]), 5),
                            "standardized_beta": round(float(reg_std.coef_[idx]), 4),
                            "abs_beta": round(abs(float(reg_std.coef_[idx])), 4),
                        }
                    )
                coefs.sort(key=lambda c: c["abs_beta"], reverse=True)
                ols_analysis = {
                    "available": True,
                    "target": focus_num,
                    "sample_size": int(n_obs),
                    "r_squared": round(r2, 4),
                    "adjusted_r_squared": round(float(adj_r2), 4),
                    "intercept": round(float(reg_raw.intercept_), 4),
                    "coefficients": coefs,
                    "interpretation_note": "Standardized beta coefficients reflect linear partial association holding other numeric predictors constant, not causal proof.",
                }

        sig_corr = sum(1 for c in correlations if c["statistically_significant"])
        sig_hyp = sum(1 for h in hypothesis_tests if h["significant"])
        summary = (
            f"Evaluated {len(correlations)} numeric correlation pairs ({sig_corr} significant at p<0.05) and "
            f"{len(hypothesis_tests)} hypothesis tests ({sig_hyp} significant). "
            + (f"Top linear association: {correlations[0]['feature_a']} & {correlations[0]['feature_b']} (r={correlations[0]['pearson_r']})." if correlations else "")
        )

        return {
            "summary": summary,
            "warnings": [],
            "data": {
                "focus_target": focus_num,
                "correlations": correlations,
                "top_correlations_chart": correlation_matrix[:10],
                "distributions": distributions,
                "hypothesis_tests": hypothesis_tests,
                "ols_regression": ols_analysis,
                "causation_disclaimer": (
                    "All statistical associations, correlations, and regression weights represent observational "
                    "co-variation and do not establish causality without controlled experimentation or causal identification."
                ),
            },
        }
