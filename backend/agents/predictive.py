"""Agent 6: Predictive Intelligence Agent — leakage-safe ML pipelines, algorithm suitability, benchmarking, and forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.agents.base import BaseAgent
from backend.core.config import DATA_DIR
from backend.services.data_loader import coerce_numeric_series, to_python_scalar

MODEL_ARTIFACT_DIR = DATA_DIR / "models"
MODEL_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def get_model_artifact_path(run_id: str) -> Path:
    return MODEL_ARTIFACT_DIR / f"model_{run_id}.joblib"


class PredictiveIntelligenceAgent(BaseAgent):
    agent_key = "predictive"
    agent_name = "Predictive Intelligence Agent"
    responsibility = (
        "Identify suitable prediction tasks (regression, classification, clustering, or time-series), "
        "explain algorithm appropriateness, prevent data leakage via strict train/test pipeline separation, "
        "compare candidate models, and extract feature drivers."
    )
    stage_order = 3
    dependencies = ["profiler", "cleaner"]

    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        profiler_data = context.get("profiler", {})
        cols_meta = profiler_data.get("columns", [])
        meta_by_col = {c["name"]: c for c in cols_meta}
        target_col = context.get("requested_target") or profiler_data.get("recommended_target")
        run_id = str(context.get("run_id", "latest"))

        num_cols = [c["name"] for c in cols_meta if c["semantic_type"] == "numerical"]
        cat_cols = [c["name"] for c in cols_meta if c["semantic_type"] in ("categorical", "boolean") and 2 <= c["unique_count"] <= 25]
        dt_cols = [c["name"] for c in cols_meta if c["semantic_type"] == "datetime"]
        id_cols = [c["name"] for c in cols_meta if c["semantic_type"] in ("identifier", "text")]

        algorithm_suitability: List[Dict[str, Any]] = []
        leakage_guards: List[str] = []
        if id_cols:
            leakage_guards.append(f"Excluded high-cardinality/identifier columns from features to prevent memorization leakage: {', '.join(id_cols)}")

        # Determine problem type
        problem_type = "unsupervised_clustering"
        if target_col and target_col in df.columns:
            t_meta = meta_by_col.get(target_col, {})
            t_sem = t_meta.get("semantic_type", "numerical")
            t_uniq = int(df[target_col].dropna().nunique())
            if t_sem == "numerical" and t_uniq > 10:
                problem_type = "regression"
            elif t_uniq == 2:
                problem_type = "binary_classification"
            elif 2 < t_uniq <= 12:
                problem_type = "multiclass_classification"
            elif t_sem == "numerical":
                problem_type = "regression"

        if len(df) < 25:
            return {
                "summary": f"Dataset has {len(df)} rows (<25 minimum for reliable train/test split); skipped supervised modeling.",
                "warnings": ["Insufficient sample size (<25 rows) for generalizable supervised ML."],
                "data": {
                    "problem_type": "insufficient_data",
                    "target_column": target_col,
                    "candidate_models": [],
                    "algorithm_suitability": [
                        {
                            "algorithm": "All Supervised Models",
                            "appropriate": False,
                            "reason": f"Only {len(df)} rows available; splitting into train/test would yield statistically unstable metrics.",
                        }
                    ],
                    "clustering": {"available": False},
                    "time_series": {"available": False},
                    "leakage_guards": leakage_guards,
                },
            }

        # Build feature list (excluding target, identifiers, free text, datetime raw strings)
        feature_num = [c for c in num_cols if c != target_col]
        feature_cat = [c for c in cat_cols if c != target_col]
        work_df = df.copy()

        # Coerce numeric columns cleanly
        for nc in feature_num:
            work_df[nc] = coerce_numeric_series(work_df[nc])

        # Extract safe calendar features if datetime exists (only when not forecasting leakage)
        derived_dt_cols: List[str] = []
        if dt_cols:
            dt_col = dt_cols[0]
            parsed_dt = pd.to_datetime(work_df[dt_col], errors="coerce", format="mixed")
            if parsed_dt.notna().sum() >= len(work_df) * 0.7:
                work_df["__dt_month"] = parsed_dt.dt.month
                work_df["__dt_dayofweek"] = parsed_dt.dt.dayofweek
                derived_dt_cols = ["__dt_month", "__dt_dayofweek"]
                feature_num.extend(derived_dt_cols)

        # Check potential near-duplicate/perfect-correlation target leakage
        if problem_type == "regression" and target_col:
            y_check = coerce_numeric_series(work_df[target_col])
            clean_feature_num = []
            for fc in feature_num:
                pair = pd.concat([work_df[fc], y_check], axis=1).dropna()
                if len(pair) >= 10 and pair[fc].nunique() > 1 and pair[target_col].nunique() > 1:
                    corr = abs(float(pair[fc].corr(pair[target_col])))
                    if corr > 0.995:
                        leakage_guards.append(
                            f"Flagged '{fc}' (|r|={corr:.4f} with target '{target_col}') as potential deterministic leakage; excluded from modeling."
                        )
                        continue
                clean_feature_num.append(fc)
            feature_num = clean_feature_num

        all_features = feature_num + feature_cat
        candidate_models: List[Dict[str, Any]] = []
        best_model_info: Dict[str, Any] = {}
        feature_importance: List[Dict[str, Any]] = []
        sample_predictions: List[Dict[str, Any]] = []

        if problem_type in ("regression", "binary_classification", "multiclass_classification") and all_features:
            if problem_type == "regression":
                work_df[target_col] = coerce_numeric_series(work_df[target_col])
                model_df = work_df[all_features + [target_col]].dropna(subset=[target_col]).copy()
                X = model_df[all_features]
                y = model_df[target_col].astype(float)

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                preprocessor = self._build_preprocessor(feature_num, feature_cat)

                estimators = [
                    ("Linear Regression", LinearRegression(), "Appropriate baseline assuming approximately linear feature-target relationships."),
                    ("Decision Tree Regressor", DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42), "Appropriate for capturing non-linear threshold rules and interaction effects."),
                    ("Random Forest Regressor", RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=3, random_state=42), "Appropriate ensemble reducing variance across mixed numeric/categorical features."),
                    ("Gradient Boosting Regressor", GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42), "Appropriate boosted tree model for high tabular predictive accuracy."),
                ]
                algorithm_suitability.extend(
                    [
                        {"algorithm": "Logistic Regression", "appropriate": False, "reason": f"Target '{target_col}' is continuous numerical; Logistic Regression requires discrete classes."},
                        {"algorithm": "K-Means Clustering", "appropriate": True, "reason": "Useful as secondary unsupervised segmentation alongside supervised regression."},
                    ]
                )

                best_pipe = None
                best_r2 = -np.inf
                for name, est, rationale in estimators:
                    algorithm_suitability.append({"algorithm": name, "appropriate": True, "reason": rationale})
                    pipe = Pipeline([("prep", preprocessor), ("model", est)])
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_test)
                    rmse = float(root_mean_squared_error(y_test, preds))
                    mae = float(mean_absolute_error(y_test, preds))
                    r2 = float(r2_score(y_test, preds))
                    cv_folds = min(5, max(2, len(X_train) // 10))
                    cv_r2 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring="r2"))) if len(X_train) >= 20 else r2

                    candidate_models.append(
                        {
                            "model_name": name,
                            "task": "regression",
                            "primary_metric": "R²",
                            "primary_score": round(r2, 4),
                            "metrics": {
                                "r2": round(r2, 4),
                                "cv_r2": round(cv_r2, 4),
                                "rmse": round(rmse, 4),
                                "mae": round(mae, 4),
                            },
                            "train_size": int(len(X_train)),
                            "test_size": int(len(X_test)),
                        }
                    )
                    if r2 > best_r2:
                        best_r2 = r2
                        best_pipe = pipe
                        best_model_info = candidate_models[-1]

                candidate_models.sort(key=lambda m: m["metrics"]["r2"], reverse=True)
                best_model_info = candidate_models[0]

                if best_pipe is not None:
                    feature_importance = self._extract_feature_importance(best_pipe, feature_num, feature_cat)
                    preds_best = best_pipe.predict(X_test)
                    for i in range(min(10, len(X_test))):
                        sample_predictions.append(
                            {
                                "row_index": int(X_test.index[i]),
                                "actual": to_python_scalar(y_test.iloc[i]),
                                "predicted": round(float(preds_best[i]), 4),
                                "residual": round(float(y_test.iloc[i] - preds_best[i]), 4),
                            }
                        )
                    self._save_model_artifact(run_id, best_pipe, problem_type, target_col, feature_num, feature_cat, best_model_info)

            else:
                # Classification
                model_df = work_df[all_features + [target_col]].dropna(subset=[target_col]).copy()
                X = model_df[all_features]
                y_raw = model_df[target_col].astype(str).str.strip()
                # Filter ultra-rare classes (<2 samples) for stratified split safety
                vc = y_raw.value_counts()
                valid_classes = vc[vc >= 2].index
                mask = y_raw.isin(valid_classes)
                X, y_raw = X[mask], y_raw[mask]

                if y_raw.nunique() >= 2 and len(X) >= 20:
                    strat = y_raw if y_raw.value_counts().min() >= 2 else None
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y_raw, test_size=0.2, random_state=42, stratify=strat
                    )
                    preprocessor = self._build_preprocessor(feature_num, feature_cat)

                    estimators = [
                        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), "Appropriate interpretable linear classifier estimating class probabilities."),
                        ("Decision Tree Classifier", DecisionTreeClassifier(max_depth=6, min_samples_leaf=4, random_state=42), "Appropriate rule-based classifier for threshold segments."),
                        ("Random Forest Classifier", RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=3, random_state=42), "Appropriate robust ensemble classifier across heterogeneous features."),
                        ("Gradient Boosting Classifier", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.06, random_state=42), "Appropriate boosted tree classifier for complex non-linear decision boundaries."),
                    ]
                    algorithm_suitability.append(
                        {"algorithm": "Linear Regression", "appropriate": False, "reason": f"Target '{target_col}' is categorical ({y_raw.nunique()} classes); OLS linear regression can output out-of-range predictions."}
                    )

                    best_pipe = None
                    best_f1 = -np.inf
                    is_binary = y_raw.nunique() == 2
                    classes = sorted(y_raw.unique().tolist())

                    for name, est, rationale in estimators:
                        algorithm_suitability.append({"algorithm": name, "appropriate": True, "reason": rationale})
                        pipe = Pipeline([("prep", preprocessor), ("model", est)])
                        pipe.fit(X_train, y_train)
                        preds = pipe.predict(X_test)
                        acc = float(accuracy_score(y_test, preds))
                        avg_mode = "binary" if is_binary else "weighted"
                        pos_lbl = classes[-1] if is_binary else None
                        f1 = float(
                            f1_score(y_test, preds, pos_label=pos_lbl, average=avg_mode, zero_division=0)
                            if is_binary
                            else f1_score(y_test, preds, average="weighted", zero_division=0)
                        )
                        prec = float(
                            precision_score(y_test, preds, pos_label=pos_lbl, average=avg_mode, zero_division=0)
                            if is_binary
                            else precision_score(y_test, preds, average="weighted", zero_division=0)
                        )
                        rec = float(
                            recall_score(y_test, preds, pos_label=pos_lbl, average=avg_mode, zero_division=0)
                            if is_binary
                            else recall_score(y_test, preds, average="weighted", zero_division=0)
                        )
                        roc_auc = None
                        if is_binary and hasattr(pipe, "predict_proba"):
                            try:
                                proba = pipe.predict_proba(X_test)[:, list(pipe.classes_).index(pos_lbl)]
                                y_bin = (y_test == pos_lbl).astype(int)
                                if y_bin.nunique() == 2:
                                    roc_auc = round(float(roc_auc_score(y_bin, proba)), 4)
                            except Exception:
                                roc_auc = None

                        candidate_models.append(
                            {
                                "model_name": name,
                                "task": problem_type,
                                "primary_metric": "F1",
                                "primary_score": round(f1, 4),
                                "metrics": {
                                    "accuracy": round(acc, 4),
                                    "precision": round(prec, 4),
                                    "recall": round(rec, 4),
                                    "f1": round(f1, 4),
                                    "roc_auc": roc_auc,
                                },
                                "train_size": int(len(X_train)),
                                "test_size": int(len(X_test)),
                            }
                        )
                        if f1 > best_f1:
                            best_f1 = f1
                            best_pipe = pipe

                    candidate_models.sort(key=lambda m: m["metrics"]["f1"], reverse=True)
                    best_model_info = candidate_models[0]
                    if best_pipe is not None:
                        feature_importance = self._extract_feature_importance(best_pipe, feature_num, feature_cat)
                        preds_best = best_pipe.predict(X_test)
                        for i in range(min(10, len(X_test))):
                            sample_predictions.append(
                                {
                                    "row_index": int(X_test.index[i]),
                                    "actual": str(y_test.iloc[i]),
                                    "predicted": str(preds_best[i]),
                                    "correct": bool(str(y_test.iloc[i]) == str(preds_best[i])),
                                }
                            )
                        self._save_model_artifact(run_id, best_pipe, problem_type, target_col, feature_num, feature_cat, best_model_info)

        # Unsupervised Clustering (always evaluate when >=2 numeric features exist)
        clustering_res: Dict[str, Any] = {"available": False}
        pure_num = [c for c in num_cols if c not in derived_dt_cols]
        if len(pure_num) >= 2 and len(work_df) >= 20:
            clust_df = work_df[pure_num].dropna()
            if len(clust_df) >= 20:
                scaled = StandardScaler().fit_transform(clust_df.to_numpy(dtype=float))
                best_k, best_sil = 3, -1.0
                best_labels = None
                for k in range(2, min(6, len(clust_df) // 5 + 1)):
                    km = KMeans(n_clusters=k, n_init=10, random_state=42)
                    lbls = km.fit_predict(scaled)
                    sil = float(silhouette_score(scaled, lbls))
                    if sil > best_sil:
                        best_sil = sil
                        best_k = k
                        best_labels = lbls
                if best_labels is not None:
                    clust_out = clust_df.copy()
                    clust_out["cluster"] = best_labels
                    profiles = []
                    for cid, grp in clust_out.groupby("cluster"):
                        means = {col: round(float(grp[col].mean()), 3) for col in pure_num[:5]}
                        profiles.append({"cluster_id": int(cid), "size": int(len(grp)), "pct": round(len(grp) / len(clust_out) * 100.0, 1), "feature_means": means})
                    clustering_res = {
                        "available": True,
                        "optimal_k": best_k,
                        "silhouette_score": round(best_sil, 4),
                        "clusters": profiles,
                    }

        # Time-Series Forecasting (chronological train/test split when datetime + numeric target exist)
        ts_res: Dict[str, Any] = {"available": False}
        ts_target = target_col if (target_col and target_col in pure_num) else (pure_num[0] if pure_num else None)
        if dt_cols and ts_target:
            dt_col = dt_cols[0]
            ts_df = pd.DataFrame(
                {
                    "dt": pd.to_datetime(df[dt_col], errors="coerce", format="mixed"),
                    "val": coerce_numeric_series(df[ts_target]),
                }
            ).dropna().sort_values("dt")
            if len(ts_df) >= 12:
                span_days = (ts_df["dt"].max() - ts_df["dt"].min()).days
                freq = "ME" if span_days > 120 else "D"
                agg = ts_df.set_index("dt")["val"].resample(freq).mean().dropna()
                if len(agg) >= 8:
                    # Chronological lag + trend regression (strict no future leakage)
                    ts_frame = pd.DataFrame({"y": agg.values}, index=agg.index)
                    ts_frame["t"] = np.arange(len(ts_frame))
                    ts_frame["lag1"] = ts_frame["y"].shift(1)
                    ts_frame["lag2"] = ts_frame["y"].shift(2)
                    ts_frame = ts_frame.dropna()
                    if len(ts_frame) >= 6:
                        split_idx = max(4, int(len(ts_frame) * 0.8))
                        tr, te = ts_frame.iloc[:split_idx], ts_frame.iloc[split_idx:]
                        feat_cols = ["t", "lag1", "lag2"]
                        ts_model = Ridge(alpha=1.0).fit(tr[feat_cols], tr["y"])
                        te_preds = ts_model.predict(te[feat_cols]) if len(te) > 0 else np.array([])
                        ts_rmse = float(root_mean_squared_error(te["y"], te_preds)) if len(te) > 0 else 0.0

                        # Forecast 3 future periods autoregressively
                        history_vals = agg.values.tolist()
                        future_points: List[Dict[str, Any]] = []
                        last_dt = agg.index[-1]
                        step_offset = pd.DateOffset(months=1) if freq == "ME" else pd.DateOffset(days=1)
                        residual_std = float(np.std(tr["y"] - ts_model.predict(tr[feat_cols]))) if len(tr) > 3 else 0.0
                        for step in range(1, 4):
                            next_t = len(ts_frame) + 1 + step
                            x_next = pd.DataFrame([[next_t, history_vals[-1], history_vals[-2]]], columns=feat_cols)
                            y_hat = float(ts_model.predict(x_next)[0])
                            history_vals.append(y_hat)
                            next_dt = last_dt + step_offset * step
                            future_points.append(
                                {
                                    "period": next_dt.strftime("%Y-%m-%d"),
                                    "actual": None,
                                    "forecast": round(y_hat, 3),
                                    "lower_ci": round(y_hat - 1.96 * residual_std, 3),
                                    "upper_ci": round(y_hat + 1.96 * residual_std, 3),
                                }
                            )
                        historical_points = [
                            {"period": idx.strftime("%Y-%m-%d"), "actual": round(float(v), 3), "forecast": None}
                            for idx, v in agg.tail(18).items()
                        ]
                        ts_res = {
                            "available": True,
                            "target": ts_target,
                            "date_column": dt_col,
                            "frequency": "monthly" if freq == "ME" else "daily",
                            "periods_observed": int(len(agg)),
                            "holdout_rmse": round(ts_rmse, 4),
                            "forecast_horizon": 3,
                            "series": historical_points + future_points,
                        }
                        algorithm_suitability.append(
                            {"algorithm": "Chronological Lag-Trend Time-Series Forecast", "appropriate": True, "reason": f"Detected {len(agg)} ordered {ts_res['frequency']} periods for '{ts_target}'."}
                        )
        if not ts_res["available"]:
            algorithm_suitability.append(
                {"algorithm": "Time-Series Forecasting", "appropriate": False, "reason": "Insufficient ordered temporal periods (<8 aggregated timestamps) or no datetime column."}
            )

        summary = (
            f"Evaluated {len(candidate_models)} supervised models for {problem_type.replace('_', ' ')} "
            + (f"on '{target_col}'. Best: {best_model_info['model_name']} ({best_model_info['primary_metric']}={best_model_info['primary_score']})." if best_model_info else "and clustering segmentation.")
        )

        return {
            "summary": summary,
            "warnings": leakage_guards,
            "data": {
                "problem_type": problem_type,
                "target_column": target_col,
                "features_used": [f for f in all_features if not f.startswith("__dt_")],
                "leakage_guards": leakage_guards,
                "algorithm_suitability": algorithm_suitability,
                "candidate_models": candidate_models,
                "best_model": best_model_info,
                "feature_importance": feature_importance[:12],
                "sample_predictions": sample_predictions,
                "clustering": clustering_res,
                "time_series": ts_res,
            },
        }

    def _build_preprocessor(self, num_features: List[str], cat_features: List[str]) -> ColumnTransformer:
        transformers = []
        if num_features:
            transformers.append(
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_features)
            )
        if cat_features:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cat_features,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _extract_feature_importance(
        self, pipe: Pipeline, num_features: List[str], cat_features: List[str]
    ) -> List[Dict[str, Any]]:
        prep: ColumnTransformer = pipe.named_steps["prep"]
        model = pipe.named_steps["model"]
        names: List[str] = []
        if num_features:
            names.extend(num_features)
        if cat_features and "cat" in prep.named_transformers_:
            ohe = prep.named_transformers_["cat"].named_steps["ohe"]
            names.extend([str(n) for n in ohe.get_feature_names_out(cat_features)])

        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            return []

        total = float(np.sum(raw_imp)) or 1.0
        items = []
        for idx, val in enumerate(raw_imp):
            fname = names[idx] if idx < len(names) else f"feature_{idx}"
            if fname.startswith("__dt_"):
                fname = fname.replace("__dt_", "date_")
            items.append({"feature": fname, "importance": round(float(val / total), 4)})
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items

    def _save_model_artifact(
        self,
        run_id: str,
        pipe: Pipeline,
        problem_type: str,
        target_col: Optional[str],
        feature_num: List[str],
        feature_cat: List[str],
        best_model_info: Dict[str, Any],
    ) -> None:
        artifact = {
            "pipeline": pipe,
            "problem_type": problem_type,
            "target_column": target_col,
            "feature_num": feature_num,
            "feature_cat": feature_cat,
            "best_model_info": best_model_info,
        }
        joblib.dump(artifact, get_model_artifact_path(run_id))


def predict_single_record(run_id: str, features: Dict[str, Any], reference_df: pd.DataFrame) -> Dict[str, Any]:
    """Run leakage-safe single-record prediction using the persisted Pipeline for `run_id`."""
    artifact_path = get_model_artifact_path(run_id)
    if not artifact_path.exists():
        raise FileNotFoundError("Trained model artifact not found for this analysis run.")
    artifact = joblib.load(artifact_path)
    pipe: Pipeline = artifact["pipeline"]
    feature_num: List[str] = artifact["feature_num"]
    feature_cat: List[str] = artifact["feature_cat"]

    row_data: Dict[str, Any] = {}
    for col in feature_num:
        if col.startswith("__dt_"):
            row_data[col] = 1
        elif col in features and features[col] not in (None, ""):
            row_data[col] = float(features[col])
        elif col in reference_df.columns:
            s = coerce_numeric_series(reference_df[col]).dropna()
            row_data[col] = float(s.median()) if len(s) > 0 else 0.0
        else:
            row_data[col] = 0.0

    for col in feature_cat:
        if col in features and features[col] not in (None, ""):
            row_data[col] = str(features[col])
        elif col in reference_df.columns and reference_df[col].dropna().shape[0] > 0:
            row_data[col] = str(reference_df[col].dropna().mode().iloc[0])
        else:
            row_data[col] = "Unknown"

    input_df = pd.DataFrame([row_data])
    pred = pipe.predict(input_df)[0]
    probabilities: Optional[Dict[str, float]] = None
    if hasattr(pipe, "predict_proba"):
        try:
            probs = pipe.predict_proba(input_df)[0]
            probabilities = {str(cls): round(float(p), 4) for cls, p in zip(pipe.classes_, probs)}
        except Exception:
            probabilities = None

    return {
        "target_column": artifact["target_column"],
        "problem_type": artifact["problem_type"],
        "model_name": artifact["best_model_info"]["model_name"],
        "prediction": to_python_scalar(pred) if not isinstance(pred, str) else pred,
        "probabilities": probabilities,
        "inputs_used": {k: v for k, v in row_data.items() if not k.startswith("__dt_")},
    }
