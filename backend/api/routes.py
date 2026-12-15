"""FastAPI REST endpoints for DataMind AI."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.agents.cleaner import apply_cleaning_actions, generate_cleaning_proposal
from backend.agents.decision import run_what_if_simulation
from backend.agents.orchestrator import get_agent_definitions, orchestrator_engine
from backend.agents.predictive import predict_single_record
from backend.agents.profiler import DataProfilerAgent
from backend.core.config import SAMPLE_DIR, UPLOAD_DIR, get_settings
from backend.core.llm_provider import LLMProviderAdapter
from backend.core.security import (
    create_access_token,
    get_current_workspace_owner,
    hash_password,
    validate_upload_metadata,
    verify_password,
)
from backend.database.models import (
    AgentExecution,
    AnalysisRun,
    AppPreference,
    DatasetRecord,
    QueryHistory,
    ReportRecord,
    UserAccount,
    VerifiedFinding,
)
from backend.database.session import get_db
from backend.schemas.analysis import (
    AppSettingsUpdate,
    AuthLoginRequest,
    AuthRegisterRequest,
    NLQueryRequest,
    PredictionInputRequest,
    SimulationRequest,
    StartAnalysisRequest,
)
from backend.schemas.dataset import ApplyCleaningRequest
from backend.services.data_loader import load_dataframe, preview_dataframe, sanitize_for_json

router = APIRouter(prefix="/api")


def _get_or_create_prefs(db: Session, owner_id: str) -> AppPreference:
    pref = db.query(AppPreference).filter(AppPreference.owner_id == owner_id).first()
    if not pref:
        cfg = get_settings()
        pref = AppPreference(
            owner_id=owner_id,
            llm_provider=cfg.llm_provider,
            selected_model=cfg.openai_model if cfg.llm_provider == "openai" else (cfg.gemini_model if cfg.llm_provider == "gemini" else "datamind-deterministic-engine-v1"),
            allow_external_llm_data=cfg.allow_external_llm_data,
        )
        db.add(pref)
        db.commit()
        db.refresh(pref)
    return pref


def _get_owned_dataset(db: Session, dataset_id: str, owner_id: str) -> DatasetRecord:
    ds = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id, DatasetRecord.owner_id == owner_id).first()
    if not ds:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found or access denied.")
    return ds


def _get_owned_run(db: Session, run_id: str, owner_id: str) -> AnalysisRun:
    run = db.query(AnalysisRun).filter(AnalysisRun.id == run_id, AnalysisRun.owner_id == owner_id).first()
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis run not found.")
    return run


# ─── Health & System ─────────────────────────────────────────────────────────
@router.get("/health")
def health_check() -> Dict[str, Any]:
    cfg = get_settings()
    return {
        "status": "ok",
        "app": cfg.app_name,
        "version": cfg.app_version,
        "built_by": cfg.built_by,
        "agents_registered": len(get_agent_definitions()),
    }


# ─── Authentication (Optional Enterprise Auth) ───────────────────────────────
@router.post("/auth/register")
def register_user(payload: AuthRegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    existing = db.query(UserAccount).filter(UserAccount.username == payload.username).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists.")
    user = UserAccount(
        username=payload.username,
        email=payload.email,
        hashed_password=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    token = create_access_token(user.username)
    return {"access_token": token, "token_type": "bearer", "username": user.username}


@router.post("/auth/login")
def login_user(payload: AuthLoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    user = db.query(UserAccount).filter(UserAccount.username == payload.username).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
    token = create_access_token(user.username)
    return {"access_token": token, "token_type": "bearer", "username": user.username}


# ─── Datasets & Data Workspace ───────────────────────────────────────────────
@router.get("/datasets")
def list_datasets(
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    rows = db.query(DatasetRecord).filter(DatasetRecord.owner_id == owner_id).order_by(DatasetRecord.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "original_filename": r.original_filename,
            "file_format": r.file_format,
            "file_size_bytes": r.file_size_bytes,
            "version": r.version,
            "parent_dataset_id": r.parent_dataset_id,
            "is_cleaned": r.is_cleaned,
            "cleaning_history": r.cleaning_history_json,
            "row_count": r.row_count,
            "column_count": r.column_count,
            "quality_score": r.quality_score,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/datasets/upload")
async def upload_dataset(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    auto_analyze: bool = Query(default=True),
    target_column: Optional[str] = Query(default=None),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    safe_name = validate_upload_metadata(file.filename or "dataset.csv", len(raw_bytes))
    ext = Path(safe_name).suffix.lower()
    stored_name = f"{secrets.token_hex(8)}_{safe_name}"
    dest_path = UPLOAD_DIR / stored_name
    dest_path.write_bytes(raw_bytes)

    try:
        df = load_dataframe(dest_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to parse dataset safely: {exc}")

    if df.empty or len(df.columns) == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Dataset contains no rows or columns.")

    # Quick initial profile
    prof_res = DataProfilerAgent().execute(df, {})
    prof_data = prof_res.data

    ds = DatasetRecord(
        owner_id=owner_id,
        name=Path(safe_name).stem.replace("_", " ").title(),
        original_filename=safe_name,
        file_format=ext.lstrip("."),
        file_path=str(dest_path),
        file_size_bytes=len(raw_bytes),
        version=1,
        is_cleaned=False,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns_json=sanitize_for_json(prof_data.get("columns", [])),
        quality_score=prof_data.get("quality_score"),
        profile_json=sanitize_for_json(prof_data),
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    run_id = None
    if auto_analyze:
        run = orchestrator_engine.initialize_run_records(
            db=db,
            dataset=ds,
            objective=f"Autonomous multi-agent analysis of {ds.name}",
            owner_id=owner_id,
            target_column=target_column,
        )
        run_id = run.id
        background_tasks.add_task(orchestrator_engine.execute_run, run.id)

    return {
        "dataset": {
            "id": ds.id,
            "name": ds.name,
            "row_count": ds.row_count,
            "column_count": ds.column_count,
            "quality_score": ds.quality_score,
            "version": ds.version,
        },
        "run_id": run_id,
    }


@router.get("/datasets/samples")
def list_sample_datasets() -> List[Dict[str, Any]]:
    samples = []
    for p in sorted(SAMPLE_DIR.glob("*.csv")):
        samples.append({"filename": p.name, "name": p.stem.replace("_", " ").title(), "size_bytes": p.stat().st_size})
    return samples


@router.post("/datasets/samples/{filename}/load")
def load_sample_dataset(
    filename: str,
    background_tasks: BackgroundTasks,
    auto_analyze: bool = Query(default=True),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    safe_name = Path(filename).name
    src = SAMPLE_DIR / safe_name
    if not src.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sample dataset not found.")

    dest_path = UPLOAD_DIR / f"{secrets.token_hex(6)}_{safe_name}"
    dest_path.write_bytes(src.read_bytes())
    df = load_dataframe(dest_path)
    prof_data = DataProfilerAgent().execute(df, {}).data

    ds = DatasetRecord(
        owner_id=owner_id,
        name=src.stem.replace("_", " ").title(),
        original_filename=safe_name,
        file_format="csv",
        file_path=str(dest_path),
        file_size_bytes=dest_path.stat().st_size,
        version=1,
        is_cleaned=False,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns_json=sanitize_for_json(prof_data.get("columns", [])),
        quality_score=prof_data.get("quality_score"),
        profile_json=sanitize_for_json(prof_data),
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    run_id = None
    if auto_analyze:
        run = orchestrator_engine.initialize_run_records(
            db=db,
            dataset=ds,
            objective=f"Autonomous multi-agent analysis of {ds.name}",
            owner_id=owner_id,
        )
        run_id = run.id
        background_tasks.add_task(orchestrator_engine.execute_run, run.id)

    return {"dataset_id": ds.id, "name": ds.name, "run_id": run_id}


@router.get("/datasets/{dataset_id}")
def get_dataset_detail(
    dataset_id: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, dataset_id, owner_id)
    return {
        "id": ds.id,
        "name": ds.name,
        "original_filename": ds.original_filename,
        "file_format": ds.file_format,
        "file_size_bytes": ds.file_size_bytes,
        "version": ds.version,
        "parent_dataset_id": ds.parent_dataset_id,
        "is_cleaned": ds.is_cleaned,
        "cleaning_history": ds.cleaning_history_json,
        "row_count": ds.row_count,
        "column_count": ds.column_count,
        "quality_score": ds.quality_score,
        "profile": ds.profile_json,
        "columns": ds.columns_json,
        "created_at": ds.created_at.isoformat(),
    }


@router.get("/datasets/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=200),
    search: Optional[str] = Query(default=None),
    filter_column: Optional[str] = Query(default=None),
    filter_value: Optional[str] = Query(default=None),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, dataset_id, owner_id)
    df = load_dataframe(ds.file_path)
    rows, total = preview_dataframe(df, page=page, page_size=page_size, search=search, filter_column=filter_column, filter_value=filter_value)
    return {
        "dataset_id": ds.id,
        "columns": [str(c) for c in df.columns],
        "rows": rows,
        "total_matched": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/datasets/{dataset_id}/cleaning/proposal")
def get_cleaning_proposal(
    dataset_id: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, dataset_id, owner_id)
    df = load_dataframe(ds.file_path)
    return sanitize_for_json(generate_cleaning_proposal(df, dataset_id=ds.id))


@router.post("/datasets/{dataset_id}/cleaning/apply")
def apply_cleaning_with_approval(
    dataset_id: str,
    payload: ApplyCleaningRequest,
    background_tasks: BackgroundTasks,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not payload.user_confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit user approval (`user_confirmed=true`) is required before applying cleaning changes.",
        )
    if not payload.approved_action_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least one cleaning action to apply.")

    ds = _get_owned_dataset(db, dataset_id, owner_id)
    orig_df = load_dataframe(ds.file_path)
    cleaned_df, history = apply_cleaning_actions(orig_df, payload.approved_action_ids)

    new_version = ds.version + 1
    clean_filename = f"{secrets.token_hex(6)}_v{new_version}_{Path(ds.original_filename).stem}.csv"
    clean_path = UPLOAD_DIR / clean_filename
    cleaned_df.to_csv(clean_path, index=False)

    prof_data = DataProfilerAgent().execute(cleaned_df, {}).data
    new_name = payload.new_version_name or f"{ds.name} (Cleaned v{new_version})"

    cleaned_ds = DatasetRecord(
        owner_id=owner_id,
        name=new_name,
        original_filename=ds.original_filename,
        file_format="csv",
        file_path=str(clean_path),
        file_size_bytes=clean_path.stat().st_size,
        version=new_version,
        parent_dataset_id=ds.id,
        is_cleaned=True,
        cleaning_history_json=sanitize_for_json([*ds.cleaning_history_json, *history]),
        row_count=int(len(cleaned_df)),
        column_count=int(len(cleaned_df.columns)),
        columns_json=sanitize_for_json(prof_data.get("columns", [])),
        quality_score=prof_data.get("quality_score"),
        profile_json=sanitize_for_json(prof_data),
    )
    db.add(cleaned_ds)
    db.commit()
    db.refresh(cleaned_ds)

    # Trigger fresh autonomous analysis on cleaned version
    run = orchestrator_engine.initialize_run_records(
        db=db,
        dataset=cleaned_ds,
        objective=f"Post-cleaning verification & autonomous analysis of {cleaned_ds.name}",
        owner_id=owner_id,
    )
    background_tasks.add_task(orchestrator_engine.execute_run, run.id)

    return {
        "original_dataset_id": ds.id,
        "cleaned_dataset": {
            "id": cleaned_ds.id,
            "name": cleaned_ds.name,
            "version": cleaned_ds.version,
            "row_count": cleaned_ds.row_count,
            "column_count": cleaned_ds.column_count,
            "quality_score": cleaned_ds.quality_score,
            "before_quality_score": ds.quality_score,
            "cleaning_history": cleaned_ds.cleaning_history_json,
        },
        "run_id": run.id,
    }


@router.delete("/datasets/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, dataset_id, owner_id)
    Path(ds.file_path).unlink(missing_ok=True)
    db.delete(ds)
    db.commit()
    return {"deleted": True, "dataset_id": dataset_id}


# ─── Autonomous Analysis Runs & Agent Command Center ─────────────────────────
@router.post("/analysis/run")
def start_analysis_run(
    payload: StartAnalysisRequest,
    background_tasks: BackgroundTasks,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, payload.dataset_id, owner_id)
    run = orchestrator_engine.initialize_run_records(
        db=db,
        dataset=ds,
        objective=payload.objective,
        owner_id=owner_id,
        target_column=payload.target_column,
    )
    background_tasks.add_task(orchestrator_engine.execute_run, run.id)
    return {"run_id": run.id, "status": run.status, "dataset_id": ds.id}


@router.get("/analysis/runs")
def list_analysis_runs(
    dataset_id: Optional[str] = Query(default=None),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    q = db.query(AnalysisRun).filter(AnalysisRun.owner_id == owner_id)
    if dataset_id:
        q = q.filter(AnalysisRun.dataset_id == dataset_id)
    runs = q.order_by(AnalysisRun.created_at.desc()).limit(30).all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "objective": r.objective,
            "target_column": r.target_column,
            "status": r.status,
            "current_stage": r.current_stage,
            "progress_pct": r.progress_pct,
            "duration_ms": r.duration_ms,
            "summary": r.summary_json,
            "created_at": r.created_at.isoformat(),
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in runs
    ]


@router.get("/analysis/runs/{run_id}")
def get_analysis_run_detail(
    run_id: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    run = _get_owned_run(db, run_id, owner_id)
    agents = (
        db.query(AgentExecution)
        .filter(AgentExecution.run_id == run_id)
        .order_by(AgentExecution.stage_order.asc())
        .all()
    )
    findings = db.query(VerifiedFinding).filter(VerifiedFinding.run_id == run_id).all()
    return {
        "id": run.id,
        "dataset_id": run.dataset_id,
        "objective": run.objective,
        "target_column": run.target_column,
        "status": run.status,
        "current_stage": run.current_stage,
        "progress_pct": run.progress_pct,
        "execution_state": run.execution_state_json,
        "messages": run.messages_json,
        "summary": run.summary_json,
        "error_message": run.error_message,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "duration_ms": run.duration_ms,
        "agents": [
            {
                "id": a.id,
                "agent_key": a.agent_key,
                "agent_name": a.agent_name,
                "responsibility": a.responsibility,
                "stage_order": a.stage_order,
                "dependencies": a.dependencies_json,
                "status": a.status,
                "current_task": a.current_task,
                "attempt_count": a.attempt_count,
                "output_summary": a.output_summary,
                "output": a.output_json,
                "error_message": a.error_message,
                "started_at": a.started_at.isoformat() if a.started_at else None,
                "completed_at": a.completed_at.isoformat() if a.completed_at else None,
                "duration_ms": a.duration_ms,
            }
            for a in agents
        ],
        "findings": [
            {
                "id": f.id,
                "source_agent": f.source_agent,
                "category": f.category,
                "title": f.title,
                "statement": f.statement,
                "severity_or_impact": f.severity_or_impact,
                "metric_name": f.metric_name,
                "metric_value": f.metric_value,
                "evidence": f.evidence_json,
                "verification_status": f.verification_status,
                "evidence_quality": f.evidence_quality,
                "verification_notes": f.verification_notes,
                "confidence": f.confidence,
            }
            for f in findings
        ],
    }


@router.get("/agents/catalog")
def get_agents_catalog() -> List[Dict[str, Any]]:
    return get_agent_definitions()


# ─── Natural Language AI Analyst ─────────────────────────────────────────────
@router.post("/analyst/query")
def ask_nl_analyst(
    payload: NLQueryRequest,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    from backend.services.nl_analyst import answer_analytical_question

    ds = _get_owned_dataset(db, payload.dataset_id, owner_id)
    df = load_dataframe(ds.file_path)

    cached_outputs: Dict[str, Any] = {}
    run_id = payload.run_id
    if not run_id:
        latest_run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.dataset_id == ds.id, AnalysisRun.status == "completed")
            .order_by(AnalysisRun.created_at.desc())
            .first()
        )
        if latest_run:
            run_id = latest_run.id

    if run_id:
        agent_rows = db.query(AgentExecution).filter(AgentExecution.run_id == run_id).all()
        for ar in agent_rows:
            if ar.output_json:
                cached_outputs[ar.agent_key] = ar.output_json

    pref = _get_or_create_prefs(db, owner_id)
    llm_prefs = {
        "llm_provider": pref.llm_provider,
        "selected_model": pref.selected_model,
        "allow_external_llm_data": pref.allow_external_llm_data,
    }

    result = answer_analytical_question(
        df=df,
        question=payload.question,
        dataset_name=ds.name,
        run_id=run_id,
        cached_outputs=cached_outputs,
        llm_prefs=llm_prefs,
    )

    hist = QueryHistory(
        dataset_id=ds.id,
        run_id=run_id,
        owner_id=owner_id,
        question=payload.question,
        intent=result["intent"],
        plan_json=sanitize_for_json(result["execution_timeline"]),
        answer_json=sanitize_for_json(result),
    )
    db.add(hist)
    db.commit()
    return result


@router.get("/analyst/history")
def get_nl_history(
    dataset_id: str = Query(...),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    _get_owned_dataset(db, dataset_id, owner_id)
    rows = (
        db.query(QueryHistory)
        .filter(QueryHistory.dataset_id == dataset_id, QueryHistory.owner_id == owner_id)
        .order_by(QueryHistory.created_at.desc())
        .limit(20)
        .all()
    )
    return [
        {
            "id": r.id,
            "question": r.question,
            "intent": r.intent,
            "result": r.answer_json,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


# ─── What-If Simulation & Interactive ML Prediction ──────────────────────────
@router.post("/simulations/run")
def execute_what_if_simulation(
    payload: SimulationRequest,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, payload.dataset_id, owner_id)
    df = load_dataframe(ds.file_path)
    run_id = payload.run_id
    if not run_id:
        latest_run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.dataset_id == ds.id, AnalysisRun.status == "completed")
            .order_by(AnalysisRun.created_at.desc())
            .first()
        )
        run_id = latest_run.id if latest_run else None

    try:
        res = run_what_if_simulation(
            df=df,
            target_column=payload.target_column,
            adjustments=[a.model_dump() for a in payload.adjustments],
            run_id=run_id,
            sweep_feature=payload.sweep_feature,
        )
        return sanitize_for_json(res)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/predictions/predict")
def predict_record(
    payload: PredictionInputRequest,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = _get_owned_dataset(db, payload.dataset_id, owner_id)
    _get_owned_run(db, payload.run_id, owner_id)
    df = load_dataframe(ds.file_path)
    try:
        return sanitize_for_json(predict_single_record(payload.run_id, payload.features, df))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Prediction error: {exc}")


# ─── Reports & Downloads ─────────────────────────────────────────────────────
@router.get("/reports")
def list_reports(
    dataset_id: Optional[str] = Query(default=None),
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    q = db.query(ReportRecord).filter(ReportRecord.owner_id == owner_id)
    if dataset_id:
        q = q.filter(ReportRecord.dataset_id == dataset_id)
    rows = q.order_by(ReportRecord.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "run_id": r.run_id,
            "dataset_id": r.dataset_id,
            "title": r.title,
            "executive_summary": r.executive_summary,
            "kpis": r.report_json.get("kpis", {}),
            "has_pdf": bool(r.pdf_path and Path(r.pdf_path).exists()),
            "has_xlsx": bool(r.xlsx_path and Path(r.xlsx_path).exists()),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.get("/reports/{report_id}")
def get_report_detail(
    report_id: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    rep = db.query(ReportRecord).filter(ReportRecord.id == report_id, ReportRecord.owner_id == owner_id).first()
    if not rep:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    return {
        "id": rep.id,
        "run_id": rep.run_id,
        "dataset_id": rep.dataset_id,
        "title": rep.title,
        "executive_summary": rep.executive_summary,
        "report": rep.report_json,
        "created_at": rep.created_at.isoformat(),
    }


@router.get("/reports/{report_id}/download/{fmt}")
def download_report_file(
    report_id: str,
    fmt: str,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> FileResponse:
    rep = db.query(ReportRecord).filter(ReportRecord.id == report_id, ReportRecord.owner_id == owner_id).first()
    if not rep:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")

    fmt_low = fmt.lower()
    if fmt_low == "pdf" and rep.pdf_path and Path(rep.pdf_path).exists():
        return FileResponse(
            rep.pdf_path,
            media_type="application/pdf",
            filename=f"DataMind_Report_{report_id}.pdf",
        )
    if fmt_low in ("xlsx", "excel") and rep.xlsx_path and Path(rep.xlsx_path).exists():
        return FileResponse(
            rep.xlsx_path,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=f"DataMind_Report_{report_id}.xlsx",
        )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Export format '{fmt}' not available.")


# ─── Settings & AI Provider Configuration ────────────────────────────────────
@router.get("/settings")
def get_app_settings(
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    pref = _get_or_create_prefs(db, owner_id)
    llm_status = LLMProviderAdapter().get_status(
        override_provider=pref.llm_provider,
        override_model=pref.selected_model,
        override_consent=pref.allow_external_llm_data,
    )
    return {
        "preferences": {
            "llm_provider": pref.llm_provider,
            "selected_model": pref.selected_model,
            "allow_external_llm_data": pref.allow_external_llm_data,
            "auto_run_pipeline_on_upload": pref.auto_run_pipeline_on_upload,
            "default_confidence_threshold": pref.default_confidence_threshold,
        },
        "provider_status": llm_status,
    }


@router.put("/settings")
def update_app_settings(
    payload: AppSettingsUpdate,
    owner_id: str = Depends(get_current_workspace_owner),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    pref = _get_or_create_prefs(db, owner_id)
    if payload.llm_provider is not None:
        if payload.llm_provider not in ("deterministic", "openai", "gemini"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported LLM provider.")
        pref.llm_provider = payload.llm_provider
    if payload.selected_model is not None:
        pref.selected_model = payload.selected_model
    if payload.allow_external_llm_data is not None:
        pref.allow_external_llm_data = payload.allow_external_llm_data
    if payload.auto_run_pipeline_on_upload is not None:
        pref.auto_run_pipeline_on_upload = payload.auto_run_pipeline_on_upload
    if payload.default_confidence_threshold is not None:
        pref.default_confidence_threshold = payload.default_confidence_threshold
    db.commit()
    db.refresh(pref)
    return get_app_settings(owner_id=owner_id, db=db)
