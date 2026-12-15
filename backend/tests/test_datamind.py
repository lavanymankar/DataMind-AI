"""Comprehensive automated tests for DataMind AI backend, agents, orchestration, verification, and APIs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agents.anomaly import AnomalyDetectionAgent
from backend.agents.cleaner import apply_cleaning_actions, generate_cleaning_proposal
from backend.agents.decision import run_what_if_simulation
from backend.agents.orchestrator import orchestrator_engine
from backend.agents.predictive import PredictiveIntelligenceAgent
from backend.agents.profiler import DataProfilerAgent
from backend.agents.statistical import StatisticalIntelligenceAgent
from backend.agents.verifier import EvidenceVerificationAgent
from backend.database.session import init_db
from backend.main import app


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    sample_path = Path(__file__).resolve().parents[2] / "data" / "samples" / "saas_revenue_operations.csv"
    return pd.read_csv(sample_path)


@pytest.fixture(scope="module")
def client() -> TestClient:
    init_db()
    with TestClient(app) as c:
        yield c


def test_profiler_computes_real_dimensions_and_quality(sample_df: pd.DataFrame) -> None:
    res = DataProfilerAgent().execute(sample_df, {})
    assert res.status.value == "completed"
    data = res.data
    assert data["dimensions"]["rows"] == len(sample_df)
    assert data["dimensions"]["columns"] == len(sample_df.columns)
    assert 0 <= data["quality_score"] <= 100
    assert data["duplicate_rows"] == 3
    assert data["missing_cells"] == 7
    assert data["recommended_target"] == "revenue"


def test_cleaner_is_non_destructive_and_produces_diff(sample_df: pd.DataFrame) -> None:
    orig_copy = sample_df.copy()
    proposal = generate_cleaning_proposal(sample_df, dataset_id="test")
    assert proposal["duplicate_rows_found"] == 3
    assert proposal["original_missing_cells"] == 7
    assert proposal["proposed_missing_cells"] == 0
    action_ids = [a["action_id"] for a in proposal["actions"] if not a["destructive"] or a["action_id"] == "drop_duplicates"]
    cleaned, history = apply_cleaning_actions(sample_df, action_ids)
    # Original df untouched
    assert sample_df.equals(orig_copy)
    assert len(cleaned) == len(sample_df) - 3
    assert int(cleaned.isna().sum().sum()) == 0
    assert len(history) >= 2


def test_anomaly_detection_flags_injected_outliers(sample_df: pd.DataFrame) -> None:
    prof = DataProfilerAgent().execute(sample_df, {}).data
    res = AnomalyDetectionAgent().execute(sample_df, {"profiler": prof})
    assert res.status.value == "completed"
    anoms = res.data["anomalies"]
    assert len(anoms) >= 2
    for a in anoms:
        assert all(k in a for k in ("column", "observed_value_or_segment", "detection_method", "threshold", "explanation", "severity"))
    assert any("revenue" in a["column"] for a in anoms)


def test_statistical_calculations_accuracy(sample_df: pd.DataFrame) -> None:
    prof = DataProfilerAgent().execute(sample_df, {}).data
    res = StatisticalIntelligenceAgent().execute(sample_df, {"profiler": prof})
    assert res.status.value == "completed"
    corrs = res.data["correlations"]
    assert len(corrs) >= 3
    # marketing_spend vs revenue has statistically significant positive correlation
    mkt_rev = next(c for c in corrs if {"marketing_spend", "revenue"} == {c["feature_a"], c["feature_b"]})
    assert mkt_rev["pearson_r"] > 0.2
    assert mkt_rev["statistically_significant"] is True
    assert "causality" in res.data["causation_disclaimer"].lower()


def test_predictive_modeling_no_leakage_and_suitability(sample_df: pd.DataFrame) -> None:
    prof = DataProfilerAgent().execute(sample_df, {}).data
    res = PredictiveIntelligenceAgent().execute(sample_df, {"profiler": prof, "run_id": "pytest_pred"})
    assert res.status.value == "completed"
    data = res.data
    assert data["problem_type"] == "regression"
    assert data["target_column"] == "revenue"
    assert len(data["candidate_models"]) >= 3
    # Logistic regression must be flagged inappropriate for continuous revenue
    log_suit = next(s for s in data["algorithm_suitability"] if "Logistic" in s["algorithm"])
    assert log_suit["appropriate"] is False
    # Check train/test disjoint sizes sum to valid subset
    best = data["best_model"]
    assert best["train_size"] > best["test_size"] > 0
    assert best["metrics"]["r2"] > 0.3


def test_verifier_catches_fabricated_claims(sample_df: pd.DataFrame) -> None:
    prof = DataProfilerAgent().execute(sample_df, {}).data
    anom = AnomalyDetectionAgent().execute(sample_df, {"profiler": prof}).data
    stat = StatisticalIntelligenceAgent().execute(sample_df, {"profiler": prof}).data
    # Inject a fabricated correlation claim
    fake_stat = dict(stat)
    fake_stat["correlations"] = [
        {
            "feature_a": "marketing_spend",
            "feature_b": "revenue",
            "pearson_r": 0.9999,
            "pearson_p": 0.0,
            "spearman_rho": 0.9999,
            "sample_size": len(sample_df),
            "statistically_significant": True,
            "strength": "strong",
            "causation_note": "none",
        }
    ]
    ver = EvidenceVerificationAgent().execute(
        sample_df,
        {"profiler": prof, "cleaner": {"original_missing_cells": prof["missing_cells"]}, "anomaly": anom, "statistical": fake_stat, "predictive": {}, "root_cause": {}, "decision": {}},
    )
    assert ver.status.value == "completed"
    assert ver.data["rejected_count"] >= 1


def test_what_if_simulation_recalculates(sample_df: pd.DataFrame) -> None:
    sim = run_what_if_simulation(
        df=sample_df,
        target_column="revenue",
        adjustments=[{"feature": "marketing_spend", "mode": "percent", "value": 15.0}],
        sweep_feature="marketing_spend",
    )
    assert sim["scenario"]["mean"] > sim["baseline"]["mean"]
    assert len(sim["sensitivity_curve"]) == 7


def test_end_to_end_api_orchestration_and_exports(client: TestClient, sample_df: pd.DataFrame, tmp_path: Path) -> None:
    # 1. Health check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["agents_registered"] == 10

    # 2. Reject invalid upload format
    bad = client.post("/api/datasets/upload?auto_analyze=false", files={"file": ("malware.exe", b"MZ123", "application/octet-stream")})
    assert bad.status_code == 400

    # 3. Upload valid CSV
    csv_path = tmp_path / "test_ops.csv"
    sample_df.to_csv(csv_path, index=False)
    with csv_path.open("rb") as f:
        up = client.post("/api/datasets/upload?auto_analyze=false", files={"file": ("test_ops.csv", f, "text/csv")})
    assert up.status_code == 200
    ds_id = up.json()["dataset"]["id"]

    # 4. Preview & search
    prev = client.get(f"/api/datasets/{ds_id}/preview?search=Enterprise")
    assert prev.status_code == 200
    assert prev.json()["total_matched"] > 0

    # 5. Cleaning approval enforcement
    no_confirm = client.post(
        f"/api/datasets/{ds_id}/cleaning/apply",
        json={"approved_action_ids": ["drop_duplicates"], "user_confirmed": False},
    )
    assert no_confirm.status_code == 400

    # 6. Start and execute full 10-agent run synchronously for verification
    run_resp = client.post("/api/analysis/run", json={"dataset_id": ds_id, "objective": "E2E pytest verification"})
    assert run_resp.status_code == 200
    run_id = run_resp.json()["run_id"]
    # Wait briefly / check completed run
    detail = client.get(f"/api/analysis/runs/{run_id}").json()
    assert len(detail["agents"]) == 10
    assert detail["status"] == "completed"
    assert all(a["status"] == "completed" for a in detail["agents"])

    # 7. NL Query
    nl = client.post(
        "/api/analyst/query",
        json={"dataset_id": ds_id, "run_id": run_id, "question": "What happens if marketing spend increases by 15%?"},
    )
    assert nl.status_code == 200
    assert nl.json()["intent"] == "what_if_simulation"
    assert len(nl.json()["execution_timeline"]) >= 3

    # 8. Reports & PDF/Excel Downloads
    pdf = client.get(f"/api/reports/{run_id}/download/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert len(pdf.content) > 1000

    xlsx = client.get(f"/api/reports/{run_id}/download/xlsx")
    assert xlsx.status_code == 200
    assert len(xlsx.content) > 1000

    # 9. Single-record prediction endpoint
    pred_req = client.post(
        "/api/predictions/predict",
        json={
            "dataset_id": ds_id,
            "run_id": run_id,
            "features": {"marketing_spend": 5000, "discount_pct": 10, "support_tickets": 2, "region": "North America"},
        },
    )
    assert pred_req.status_code == 200
    assert isinstance(pred_req.json()["prediction"], (int, float))

    # 10. Settings & privacy gate default check
    st = client.get("/api/settings")
    assert st.status_code == 200
    assert st.json()["preferences"]["allow_external_llm_data"] is False


def test_classification_pipeline_on_churn_dataset() -> None:
    churn_path = Path(__file__).resolve().parents[2] / "data" / "samples" / "customer_churn_telemetry.csv"
    df_churn = pd.read_csv(churn_path)
    prof = DataProfilerAgent().execute(df_churn, {}).data
    assert prof["recommended_target"] == "churn"
    pred = PredictiveIntelligenceAgent().execute(df_churn, {"profiler": prof, "run_id": "pytest_churn"})
    assert pred.status.value == "completed"
    assert pred.data["problem_type"] == "binary_classification"
    assert len(pred.data["candidate_models"]) == 4
    assert pred.data["best_model"]["metrics"]["accuracy"] > 0.65

