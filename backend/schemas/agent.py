"""Structured Pydantic message contracts for multi-agent communication."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    RETRYING = "retrying"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentMessage(BaseModel):
    """Structured message exchanged between Orchestrator and specialized agents."""

    id: str
    run_id: str
    sender: str
    recipient: str
    message_type: str  # task_assignment | handoff | result | conflict_resolution | verification_audit | error
    content: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AgentTask(BaseModel):
    """Task assignment dispatched by the Orchestrator Agent."""

    task_id: str
    agent_key: str
    objective: str
    target_column: Optional[str] = None
    dependencies: List[str] = Field(default_factory=list)
    parameters: Dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Standardized output envelope returned by every specialized agent."""

    agent_key: str
    agent_name: str
    status: AgentStatus
    summary: str
    data: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    started_at: str
    completed_at: str
    duration_ms: int


class FindingItem(BaseModel):
    """Structured analytical claim subjected to Evidence Verification."""

    id: str
    source_agent: str
    category: str
    title: str
    statement: str
    severity_or_impact: str = "medium"
    metric_name: Optional[str] = None
    metric_value: Optional[str] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)
    verification_status: str = "pending"
    evidence_quality: str = "medium"
    verification_notes: str = ""
    confidence: float = 0.7
