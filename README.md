# DataMind AI — Autonomous Multi-Agent Data Analyst

> **Built by APEX PROGRAMMERS**

DataMind AI is an autonomous multi-agent data intelligence platform where 10 specialized agents independently profile, clean, audit, model, investigate, simulate, verify, and report on business datasets using real Python computations (`pandas`, `NumPy`, `SciPy`, `scikit-learn`).

## Multi-Agent Architecture

1. **Orchestrator Agent** — DAG task scheduler supporting sequential & parallel stages, retries, timeouts, and structured inter-agent messages.
2. **Data Profiler Agent** — Dimensions, semantic types, missingness, duplicates, descriptive statistics, candidate targets, and documented 4-pillar Data Quality Score.
3. **Data Cleaning Agent** — Non-destructive cleaning proposals with before/after diffs; original data is never overwritten without explicit user approval.
4. **Anomaly Detection Agent** — IQR fencing, Robust Modified Z-score (MAD), Z-score, temporal shift detection, and abnormal segment Z-tests.
5. **Statistical Intelligence Agent** — Pearson & Spearman correlations, normality tests, Welch t-test / ANOVA / Chi-square hypothesis tests, and standardized OLS regression.
6. **Predictive Intelligence Agent** — Leakage-safe `ColumnTransformer` pipelines (Linear/Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Means Clustering, Time-Series forecasting) with suitability explanations.
7. **Root Cause Analysis Agent** — Affected vs unaffected cohort comparisons, Cohen's d & risk concentration, ranked hypotheses, and explicit missing-evidence caveats.
8. **Decision Intelligence Agent** — Impact/confidence-ranked recommendations and interactive What-If sensitivity simulations.
9. **Evidence Verification Agent** — Independent recalculation of dimensions, IQR counts, Pearson correlations, and split integrity; detects contradictions and rejects unsupported claims.
10. **Report Generation Agent** — Synthesizes verified findings and exports styled PDF (`reportlab`) and multi-sheet Excel (`.xlsx`) reports.

## Quick Start

### 1. Backend
```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend (Development)
```powershell
cd frontend
npm install
npm run dev
```

### 3. Production Build (Served by FastAPI on Port 8000)
```powershell
cd frontend
npm run build
cd ..
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### 4. Run Automated Tests
```powershell
python -m pytest backend/tests -v
```

## License

This project is licensed under the MIT License.

Copyright (c) 2026 APEX PROGRAMMERS.

See the [LICENSE](LICENSE) file for complete license terms.

Third-party libraries, frameworks, fonts, and external assets included or referenced by this project remain under their respective licenses and copyright notices.

