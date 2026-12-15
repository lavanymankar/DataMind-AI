"""Database ORM models for datasets, runs, agents, findings, reports, and settings."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex


class UserAccount(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    email: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    hashed_password: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(32), default="analyst")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, default="local-analyst")
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    file_format: Mapped[str] = mapped_column(String(16))
    file_path: Mapped[str] = mapped_column(String(512))
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)

    # Versioning & immutability support
    version: Mapped[int] = mapped_column(Integer, default=1)
    parent_dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    is_cleaned: Mapped[bool] = mapped_column(Boolean, default=False)
    cleaning_history_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)

    # Basic cached metadata
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    column_count: Mapped[int] = mapped_column(Integer, default=0)
    columns_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    quality_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    profile_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    runs: Mapped[List["AnalysisRun"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, default="local-analyst")
    objective: Mapped[str] = mapped_column(Text, default="Comprehensive autonomous business intelligence analysis")
    target_column: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    current_stage: Mapped[str] = mapped_column(String(64), default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)

    execution_state_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    messages_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["DatasetRecord"] = relationship(back_populates="runs")
    agent_executions: Mapped[List["AgentExecution"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    findings: Mapped[List["VerifiedFinding"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    reports: Mapped[List["ReportRecord"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class AgentExecution(Base):
    __tablename__ = "agent_executions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("analysis_runs.id", ondelete="CASCADE"), index=True)
    agent_key: Mapped[str] = mapped_column(String(64), index=True)
    agent_name: Mapped[str] = mapped_column(String(128))
    responsibility: Mapped[str] = mapped_column(Text)
    stage_order: Mapped[int] = mapped_column(Integer, default=1)
    dependencies_json: Mapped[List[str]] = mapped_column(JSON, default=list)

    status: Mapped[str] = mapped_column(String(32), default="pending")
    current_task: Mapped[str] = mapped_column(Text, default="Awaiting execution")
    attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    output_summary: Mapped[str] = mapped_column(Text, default="")
    output_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    run: Mapped["AnalysisRun"] = relationship(back_populates="agent_executions")


class VerifiedFinding(Base):
    __tablename__ = "verified_findings"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("analysis_runs.id", ondelete="CASCADE"), index=True)
    source_agent: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64))  # quality | anomaly | statistical | predictive | root_cause | decision
    title: Mapped[str] = mapped_column(String(255))
    statement: Mapped[str] = mapped_column(Text)
    severity_or_impact: Mapped[str] = mapped_column(String(32), default="medium")
    metric_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    metric_value: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    evidence_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    verification_status: Mapped[str] = mapped_column(String(32), default="pending")  # verified | flagged | rejected
    evidence_quality: Mapped[str] = mapped_column(String(32), default="medium")  # high | medium | low | insufficient
    verification_notes: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    run: Mapped["AnalysisRun"] = relationship(back_populates="findings")


class ReportRecord(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("analysis_runs.id", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, default="local-analyst")
    title: Mapped[str] = mapped_column(String(255))
    executive_summary: Mapped[str] = mapped_column(Text)
    report_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    pdf_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    xlsx_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped["AnalysisRun"] = relationship(back_populates="reports")


class QueryHistory(Base):
    __tablename__ = "query_history"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, default="local-analyst")
    question: Mapped[str] = mapped_column(Text)
    intent: Mapped[str] = mapped_column(String(64))
    plan_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    answer_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AppPreference(Base):
    __tablename__ = "app_preferences"

    owner_id: Mapped[str] = mapped_column(String(64), primary_key=True, default="local-analyst")
    llm_provider: Mapped[str] = mapped_column(String(32), default="deterministic")
    selected_model: Mapped[str] = mapped_column(String(128), default="datamind-deterministic-engine-v1")
    allow_external_llm_data: Mapped[bool] = mapped_column(Boolean, default=False)
    auto_run_pipeline_on_upload: Mapped[bool] = mapped_column(Boolean, default=True)
    default_confidence_threshold: Mapped[float] = mapped_column(Float, default=0.05)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
