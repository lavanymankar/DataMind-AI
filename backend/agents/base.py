"""Base class and shared execution envelope for all DataMind AI agents."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

from backend.schemas.agent import AgentResult, AgentStatus
from backend.services.data_loader import sanitize_for_json


class BaseAgent(ABC):
    """Abstract base for all specialized analytical agents."""

    agent_key: str = "base"
    agent_name: str = "Base Agent"
    responsibility: str = ""
    stage_order: int = 1
    dependencies: List[str] = []

    def execute(self, df: pd.DataFrame, context: Dict[str, Any]) -> AgentResult:
        started_dt = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        try:
            raw_output = self.run(df, context)
            elapsed_ms = max(int((time.perf_counter() - t0) * 1000), 1)
            completed_dt = datetime.now(timezone.utc)
            safe_data = sanitize_for_json(raw_output.get("data", {}))
            summary = str(raw_output.get("summary", f"{self.agent_name} completed."))
            warnings = [str(w) for w in raw_output.get("warnings", [])]
            return AgentResult(
                agent_key=self.agent_key,
                agent_name=self.agent_name,
                status=AgentStatus.COMPLETED,
                summary=summary,
                data=safe_data,
                warnings=warnings,
                error=None,
                started_at=started_dt.isoformat(),
                completed_at=completed_dt.isoformat(),
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = max(int((time.perf_counter() - t0) * 1000), 1)
            completed_dt = datetime.now(timezone.utc)
            return AgentResult(
                agent_key=self.agent_key,
                agent_name=self.agent_name,
                status=AgentStatus.FAILED,
                summary=f"{self.agent_name} encountered an error.",
                data={},
                warnings=[],
                error=str(exc),
                started_at=started_dt.isoformat(),
                completed_at=completed_dt.isoformat(),
                duration_ms=elapsed_ms,
            )

    @abstractmethod
    def run(self, df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
        """Perform real computation on `df` using upstream `context` and return {'summary', 'data', 'warnings'}."""
