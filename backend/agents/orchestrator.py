"""Agent 1: Orchestrator Agent & Autonomous DAG Execution Engine."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import anyio
import pandas as pd
from sqlalchemy.orm import Session

from backend.agents.anomaly import AnomalyDetectionAgent
from backend.agents.base import BaseAgent
from backend.agents.cleaner import DataCleaningAgent
from backend.agents.decision import DecisionIntelligenceAgent
from backend.agents.predictive import PredictiveIntelligenceAgent
from backend.agents.profiler import DataProfilerAgent
from backend.agents.reporter import ReportGenerationAgent
from backend.agents.root_cause import RootCauseAnalysisAgent
from backend.agents.statistical import StatisticalIntelligenceAgent
from backend.agents.verifier import EvidenceVerificationAgent
from backend.core.config import get_settings
from backend.database.models import (
    AgentExecution,
    AnalysisRun,
    AppPreference,
    DatasetRecord,
    ReportRecord,
    VerifiedFinding,
)
from backend.database.session import SessionLocal
from backend.schemas.agent import AgentMessage, AgentResult, AgentStatus
from backend.services.data_loader import load_dataframe, sanitize_for_json

AGENT_CATALOG = [
    {
        "agent_key": "orchestrator",
        "agent_name": "Orchestrator Agent",
        "responsibility": "Central intelligence coordinator managing DAG scheduling, parallel execution, retries, inter-agent messaging, conflict resolution, and final synthesis.",
        "stage_order": 0,
        "dependencies": [],
    },
    DataProfilerAgent,
    DataCleaningAgent,
    AnomalyDetectionAgent,
    StatisticalIntelligenceAgent,
    PredictiveIntelligenceAgent,
    RootCauseAnalysisAgent,
    DecisionIntelligenceAgent,
    EvidenceVerificationAgent,
    ReportGenerationAgent,
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get_agent_definitions() -> List[Dict[str, Any]]:
    defs = []
    for item in AGENT_CATALOG:
        if isinstance(item, dict):
            defs.append(item)
        else:
            defs.append(
                {
                    "agent_key": item.agent_key,
                    "agent_name": item.agent_name,
                    "responsibility": item.responsibility,
                    "stage_order": item.stage_order,
                    "dependencies": item.dependencies,
                }
            )
    return defs


class OrchestratorEngine:
    """Autonomous multi-agent DAG execution engine backed by real database state."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.agents: Dict[str, BaseAgent] = {
            "profiler": DataProfilerAgent(),
            "cleaner": DataCleaningAgent(),
            "anomaly": AnomalyDetectionAgent(),
            "statistical": StatisticalIntelligenceAgent(),
            "predictive": PredictiveIntelligenceAgent(),
            "root_cause": RootCauseAnalysisAgent(),
            "decision": DecisionIntelligenceAgent(),
            "verifier": EvidenceVerificationAgent(),
            "reporter": ReportGenerationAgent(),
        }

    def initialize_run_records(
        self,
        db: Session,
        dataset: DatasetRecord,
        objective: str,
        owner_id: str,
        target_column: Optional[str] = None,
    ) -> AnalysisRun:
        """Create AnalysisRun and initial pending AgentExecution rows for all 10 agents."""
        run = AnalysisRun(
            dataset_id=dataset.id,
            owner_id=owner_id,
            objective=objective,
            target_column=target_column,
            status="queued",
            current_stage="initializing",
            progress_pct=0,
            execution_state_json={
                "stages": [
                    {"stage": 1, "agents": ["profiler"], "mode": "sequential"},
                    {"stage": 2, "agents": ["cleaner"], "mode": "sequential"},
                    {"stage": 3, "agents": ["anomaly", "statistical", "predictive"], "mode": "parallel"},
                    {"stage": 4, "agents": ["root_cause"], "mode": "sequential"},
                    {"stage": 5, "agents": ["decision"], "mode": "sequential"},
                    {"stage": 6, "agents": ["verifier"], "mode": "sequential"},
                    {"stage": 7, "agents": ["reporter"], "mode": "sequential"},
                ]
            },
            messages_json=[],
        )
        db.add(run)
        db.flush()

        for defn in get_agent_definitions():
            exec_row = AgentExecution(
                run_id=run.id,
                agent_key=defn["agent_key"],
                agent_name=defn["agent_name"],
                responsibility=defn["responsibility"],
                stage_order=defn["stage_order"],
                dependencies_json=defn["dependencies"],
                status=AgentStatus.PENDING.value,
                current_task="Queued by Orchestrator",
            )
            db.add(exec_row)

        db.commit()
        db.refresh(run)
        return run

    async def execute_run(self, run_id: str) -> None:
        """Execute the full 10-agent DAG asynchronously with real status & message persistence."""
        run_t0 = time.perf_counter()
        messages: List[Dict[str, Any]] = []
        context: Dict[str, Any] = {"run_id": run_id}

        def _append_msg(sender: str, recipient: str, msg_type: str, content: str, payload: Optional[Dict[str, Any]] = None) -> None:
            msg = AgentMessage(
                id=uuid.uuid4().hex[:12],
                run_id=run_id,
                sender=sender,
                recipient=recipient,
                message_type=msg_type,
                content=content,
                payload=sanitize_for_json(payload or {}),
            )
            messages.append(msg.model_dump())

        with SessionLocal() as db:
            run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
            if not run:
                return
            dataset = db.query(DatasetRecord).filter(DatasetRecord.id == run.dataset_id).first()
            if not dataset:
                run.status = "failed"
                run.error_message = "Associated dataset not found."
                db.commit()
                return

            pref = db.query(AppPreference).filter(AppPreference.owner_id == run.owner_id).first()
            context["dataset_id"] = dataset.id
            context["dataset_name"] = dataset.name
            context["objective"] = run.objective
            context["requested_target"] = run.target_column
            if pref:
                context["llm_provider"] = pref.llm_provider
                context["selected_model"] = pref.selected_model
                context["allow_external_llm_data"] = pref.allow_external_llm_data

            run.status = "running"
            run.current_stage = "orchestrating"
            run.started_at = _utcnow()
            run.progress_pct = 5

            orch_exec = (
                db.query(AgentExecution)
                .filter(AgentExecution.run_id == run_id, AgentExecution.agent_key == "orchestrator")
                .first()
            )
            if orch_exec:
                orch_exec.status = AgentStatus.RUNNING.value
                orch_exec.started_at = _utcnow()
                orch_exec.attempt_count = 1
                orch_exec.current_task = f"Decomposing objective '{run.objective}' and scheduling 9 worker agents"

            _append_msg(
                "orchestrator",
                "all",
                "task_assignment",
                f"Initiating autonomous DAG execution for '{dataset.name}' ({run.objective}).",
                {"dataset_id": dataset.id, "target_column": run.target_column},
            )
            run.messages_json = messages
            db.commit()

            try:
                df = await anyio.to_thread.run_sync(load_dataframe, dataset.file_path)
            except Exception as exc:
                run.status = "failed"
                run.error_message = f"Failed to load dataset: {exc}"
                run.completed_at = _utcnow()
                if orch_exec:
                    orch_exec.status = AgentStatus.FAILED.value
                    orch_exec.error_message = str(exc)
                    orch_exec.completed_at = _utcnow()
                db.commit()
                return

        async def _run_agent_node(agent_key: str, task_desc: str) -> AgentResult:
            agent = self.agents[agent_key]
            _append_msg("orchestrator", agent_key, "task_assignment", task_desc)
            with SessionLocal() as db:
                row = (
                    db.query(AgentExecution)
                    .filter(AgentExecution.run_id == run_id, AgentExecution.agent_key == agent_key)
                    .first()
                )
                if row:
                    row.status = AgentStatus.RUNNING.value
                    row.current_task = task_desc
                    row.started_at = _utcnow()
                    row.attempt_count += 1
                    db.commit()

            result: Optional[AgentResult] = None
            max_attempts = 1 + self.settings.agent_max_retries
            for attempt in range(1, max_attempts + 1):
                try:
                    result = await asyncio.wait_for(
                        anyio.to_thread.run_sync(agent.execute, df, dict(context)),
                        timeout=self.settings.agent_timeout_seconds,
                    )
                    if result.status == AgentStatus.COMPLETED or attempt == max_attempts:
                        break
                except asyncio.TimeoutError:
                    result = AgentResult(
                        agent_key=agent.agent_key,
                        agent_name=agent.agent_name,
                        status=AgentStatus.FAILED,
                        summary=f"{agent.agent_name} timed out after {self.settings.agent_timeout_seconds}s.",
                        data={},
                        error=f"Timeout after {self.settings.agent_timeout_seconds}s",
                        started_at=_utcnow().isoformat(),
                        completed_at=_utcnow().isoformat(),
                        duration_ms=self.settings.agent_timeout_seconds * 1000,
                    )
                with SessionLocal() as db:
                    row = (
                        db.query(AgentExecution)
                        .filter(AgentExecution.run_id == run_id, AgentExecution.agent_key == agent_key)
                        .first()
                    )
                    if row and attempt < max_attempts:
                        row.status = AgentStatus.RETRYING.value
                        row.attempt_count += 1
                        row.current_task = f"Retrying ({attempt}/{max_attempts}): {task_desc}"
                        db.commit()

            assert result is not None
            context[agent_key] = result.data
            _append_msg(
                agent_key,
                "orchestrator",
                "result" if result.status == AgentStatus.COMPLETED else "error",
                result.summary if result.status == AgentStatus.COMPLETED else (result.error or "Failed"),
                {"duration_ms": result.duration_ms, "warnings": result.warnings},
            )

            with SessionLocal() as db:
                row = (
                    db.query(AgentExecution)
                    .filter(AgentExecution.run_id == run_id, AgentExecution.agent_key == agent_key)
                    .first()
                )
                if row:
                    row.status = result.status.value
                    row.current_task = "Completed" if result.status == AgentStatus.COMPLETED else "Failed"
                    row.output_summary = result.summary
                    row.output_json = sanitize_for_json(result.data)
                    row.error_message = result.error
                    row.completed_at = _utcnow()
                    row.duration_ms = result.duration_ms
                run_row = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
                if run_row:
                    run_row.messages_json = sanitize_for_json(messages)
                db.commit()
            return result

        def _update_run_progress(stage_label: str, pct: int) -> None:
            with SessionLocal() as db:
                run_row = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
                if run_row:
                    run_row.current_stage = stage_label
                    run_row.progress_pct = pct
                    run_row.messages_json = sanitize_for_json(messages)
                    db.commit()

        # Stage 1: Data Profiler
        _update_run_progress("Stage 1/7: Data Profiling", 12)
        prof_res = await _run_agent_node("profiler", "Profile schema, dimensions, missingness, descriptive stats, and quality score")
        with SessionLocal() as db:
            ds_row = db.query(DatasetRecord).filter(DatasetRecord.id == context["dataset_id"]).first()
            if ds_row and prof_res.status == AgentStatus.COMPLETED:
                ds_row.quality_score = prof_res.data.get("quality_score")
                ds_row.profile_json = sanitize_for_json(prof_res.data)
                ds_row.columns_json = sanitize_for_json(prof_res.data.get("columns", []))
                db.commit()

        # Stage 2: Data Cleaning (non-destructive proposal)
        _update_run_progress("Stage 2/7: Data Quality & Cleaning Proposal", 25)
        await _run_agent_node("cleaner", "Inspect quality defects and generate non-destructive cleaning proposal")

        # Stage 3: Parallel Analytics (Anomaly + Statistical + Predictive)
        _update_run_progress("Stage 3/7: Parallel Anomaly, Statistical & Predictive Intelligence", 45)
        await asyncio.gather(
            _run_agent_node("anomaly", "Detect IQR, robust Z-score, temporal shift, and segment anomalies"),
            _run_agent_node("statistical", "Compute correlations, normality, hypothesis tests, and OLS relationships"),
            _run_agent_node("predictive", "Benchmark leakage-safe ML models, clustering, and time-series forecasting"),
        )

        # Stage 4: Root Cause Analysis
        _update_run_progress("Stage 4/7: Root Cause Investigation", 65)
        await _run_agent_node("root_cause", "Compare affected vs unaffected cohorts and rank evidence-based hypotheses")

        # Stage 5: Decision Intelligence
        _update_run_progress("Stage 5/7: Decision Intelligence & What-If Modeling", 78)
        await _run_agent_node("decision", "Generate prioritized recommendations and baseline What-If sensitivity simulation")

        # Stage 6: Evidence Verification
        _update_run_progress("Stage 6/7: Independent Evidence Verification", 88)
        ver_res = await _run_agent_node("verifier", "Independently recalculate metrics, detect contradictions, and audit findings")
        if ver_res.data.get("contradictions"):
            _append_msg(
                "orchestrator",
                "reporter",
                "conflict_resolution",
                f"Resolved {len(ver_res.data['contradictions'])} cross-agent contradiction(s); only verified findings forwarded.",
                {"contradictions": ver_res.data["contradictions"]},
            )

        # Stage 7: Report Generation
        _update_run_progress("Stage 7/7: Verified Executive Report Generation", 95)
        rep_res = await _run_agent_node("reporter", "Synthesize verified analytical report and export PDF/Excel artifacts")

        total_ms = max(int((time.perf_counter() - run_t0) * 1000), 1)
        _append_msg(
            "orchestrator",
            "user",
            "result",
            f"Autonomous analysis completed in {total_ms / 1000:.2f}s across 10 agents.",
            {"total_duration_ms": total_ms},
        )

        # Persist VerifiedFindings, ReportRecord, and final Orchestrator state
        with SessionLocal() as db:
            run_row = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
            if not run_row:
                return

            for f in ver_res.data.get("audited_findings", []):
                db.add(
                    VerifiedFinding(
                        id=f.get("id") or uuid.uuid4().hex[:12],
                        run_id=run_id,
                        source_agent=f.get("source_agent", "unknown"),
                        category=f.get("category", "general"),
                        title=f.get("title", "Finding"),
                        statement=f.get("statement", ""),
                        severity_or_impact=f.get("severity_or_impact", "medium"),
                        metric_name=f.get("metric_name"),
                        metric_value=f.get("metric_value"),
                        evidence_json=sanitize_for_json(f.get("evidence", {})),
                        verification_status=f.get("verification_status", "verified"),
                        evidence_quality=f.get("evidence_quality", "medium"),
                        verification_notes=f.get("verification_notes", ""),
                        confidence=float(f.get("confidence", 0.7)),
                    )
                )

            if rep_res.status == AgentStatus.COMPLETED:
                rep_data = rep_res.data
                db.add(
                    ReportRecord(
                        id=run_id,
                        run_id=run_id,
                        dataset_id=run_row.dataset_id,
                        owner_id=run_row.owner_id,
                        title=rep_data.get("title", "Analytical Report"),
                        executive_summary=rep_data.get("executive_summary", ""),
                        report_json=sanitize_for_json(rep_data),
                        pdf_path=rep_data.get("pdf_path"),
                        xlsx_path=rep_data.get("xlsx_path"),
                    )
                )

            orch_exec = (
                db.query(AgentExecution)
                .filter(AgentExecution.run_id == run_id, AgentExecution.agent_key == "orchestrator")
                .first()
            )
            if orch_exec:
                orch_exec.status = AgentStatus.COMPLETED.value
                orch_exec.current_task = "Completed all 7 DAG stages"
                orch_exec.completed_at = _utcnow()
                orch_exec.duration_ms = total_ms
                orch_exec.output_summary = (
                    f"Coordinated 9 specialized agents in {total_ms / 1000:.2f}s. "
                    f"Verified {ver_res.data.get('verified_count', 0)}/{ver_res.data.get('total_audited', 0)} findings."
                )
                orch_exec.output_json = sanitize_for_json(
                    {
                        "total_duration_ms": total_ms,
                        "verification_pass_rate": ver_res.data.get("verification_pass_rate", 100),
                        "quality_score": prof_res.data.get("quality_score"),
                    }
                )

            run_row.status = "completed"
            run_row.current_stage = "completed"
            run_row.progress_pct = 100
            run_row.completed_at = _utcnow()
            run_row.duration_ms = total_ms
            run_row.messages_json = sanitize_for_json(messages)
            run_row.summary_json = sanitize_for_json(
                {
                    "quality_score": prof_res.data.get("quality_score"),
                    "recommended_target": prof_res.data.get("recommended_target"),
                    "anomalies_count": context.get("anomaly", {}).get("total_anomalies", 0),
                    "best_model": context.get("predictive", {}).get("best_model", {}),
                    "verification_pass_rate": ver_res.data.get("verification_pass_rate", 100),
                    "executive_summary": rep_res.data.get("executive_summary", ""),
                }
            )
            db.commit()


orchestrator_engine = OrchestratorEngine()
