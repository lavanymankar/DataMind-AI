"""Pydantic schemas for runs, NL queries, simulations, predictions, and settings."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class StartAnalysisRequest(BaseModel):
    dataset_id: str
    objective: str = "Perform autonomous multi-agent business intelligence analysis"
    target_column: Optional[str] = None


class NLQueryRequest(BaseModel):
    dataset_id: str
    question: str = Field(..., min_length=3, max_length=1500)
    run_id: Optional[str] = None


class SimulationAdjustment(BaseModel):
    feature: str
    mode: str = "percent"  # percent | absolute
    value: float


class SimulationRequest(BaseModel):
    dataset_id: str
    run_id: Optional[str] = None
    target_column: Optional[str] = None
    adjustments: List[SimulationAdjustment] = Field(default_factory=list)
    sweep_feature: Optional[str] = None


class PredictionInputRequest(BaseModel):
    dataset_id: str
    run_id: str
    features: Dict[str, Any]


class AppSettingsUpdate(BaseModel):
    llm_provider: Optional[str] = None
    selected_model: Optional[str] = None
    allow_external_llm_data: Optional[bool] = None
    auto_run_pipeline_on_upload: Optional[bool] = None
    default_confidence_threshold: Optional[float] = None


class AuthRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    email: Optional[str] = None


class AuthLoginRequest(BaseModel):
    username: str
    password: str
