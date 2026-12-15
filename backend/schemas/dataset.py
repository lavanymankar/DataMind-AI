"""Pydantic schemas for datasets, profiling, cleaning proposals, and previews."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CleaningActionItem(BaseModel):
    action_id: str
    column: Optional[str] = None
    issue_type: str  # missing_values | duplicates | inconsistent_categories | invalid_numeric | outlier_cap | whitespace
    severity: str
    affected_rows: int
    recommended_strategy: str
    rationale: str
    preview_before: List[Any] = Field(default_factory=list)
    preview_after: List[Any] = Field(default_factory=list)
    destructive: bool = False


class CleaningProposal(BaseModel):
    dataset_id: str
    original_rows: int
    proposed_rows: int
    original_missing_cells: int
    proposed_missing_cells: int
    duplicate_rows_found: int
    actions: List[CleaningActionItem] = Field(default_factory=list)
    before_after_summary: Dict[str, Any] = Field(default_factory=dict)


class ApplyCleaningRequest(BaseModel):
    approved_action_ids: List[str] = Field(default_factory=list)
    new_version_name: Optional[str] = None
    user_confirmed: bool = False


class DatasetSummaryOut(BaseModel):
    id: str
    name: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    version: int
    parent_dataset_id: Optional[str] = None
    is_cleaned: bool
    row_count: int
    column_count: int
    quality_score: Optional[float] = None
    created_at: str
