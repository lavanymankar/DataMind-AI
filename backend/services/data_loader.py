"""Safe dataset loading, parsing, querying, and JSON-safe conversion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def to_python_scalar(val: Any) -> Any:
    """Convert numpy/pandas values to strict JSON-serializable Python types."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return round(float(val), 6)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    if pd.isna(val):
        return None
    return val


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert dicts/lists containing numpy/NaN/Inf into JSON-safe structures."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    return to_python_scalar(obj)


def load_dataframe(file_path: str | Path) -> pd.DataFrame:
    """Safely parse CSV, Excel, or JSON files into a pandas DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(path, encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError:
                continue
        else:
            df = pd.read_csv(path, encoding="utf-8", errors="replace", low_memory=False)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl" if ext == ".xlsx" else None)
    elif ext == ".json":
        try:
            df = pd.read_json(path)
        except ValueError:
            df = pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported dataset format: {ext}")

    # Normalize column names cleanly while keeping them unique
    seen: Dict[str, int] = {}
    cleaned_cols: List[str] = []
    for col in df.columns:
        c = str(col).strip() or "column"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 1
        cleaned_cols.append(c)
    df.columns = cleaned_cols
    return df


def infer_semantic_types(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Classify each column into numerical, categorical, datetime, boolean, text, or identifier."""
    n = max(len(df), 1)
    result: Dict[str, Dict[str, Any]] = {}

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        nunique = int(non_null.nunique())
        unique_ratio = nunique / max(len(non_null), 1)
        col_lower = col.lower()

        semantic_type = "categorical"
        inconsistent_count = 0
        parsed_numeric_ratio = 0.0
        parsed_date_ratio = 0.0

        if pd.api.types.is_bool_dtype(series):
            semantic_type = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            if nunique <= 2 and set(non_null.unique()).issubset({0, 1}):
                semantic_type = "boolean"
            elif (
                ("id" in col_lower or col_lower.endswith("_key") or col_lower == "key")
                and unique_ratio > 0.9
                and n > 15
            ):
                semantic_type = "identifier"
            else:
                semantic_type = "numerical"
        elif pd.api.types.is_datetime64_any_dtype(series):
            semantic_type = "datetime"
        else:
            # Object / string inspection
            as_str = non_null.astype(str).str.strip()
            if len(as_str) > 0:
                # Check if mostly numeric (with possible currency symbols / commas)
                cleaned_num = as_str.str.replace(r"[,$€£%\s]", "", regex=True)
                num_vals = pd.to_numeric(cleaned_num, errors="coerce")
                parsed_numeric_ratio = float(num_vals.notna().mean())

                # Check if mostly datetime
                looks_like_date = any(
                    tok in col_lower for tok in ("date", "time", "month", "year", "day", "created", "updated")
                ) or as_str.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", regex=True).mean() > 0.5
                if looks_like_date and parsed_numeric_ratio < 0.8:
                    dt_vals = pd.to_datetime(as_str, errors="coerce", format="mixed")
                    parsed_date_ratio = float(dt_vals.notna().mean())

                if parsed_date_ratio >= 0.8:
                    semantic_type = "datetime"
                    inconsistent_count = int(dt_vals.isna().sum())
                elif parsed_numeric_ratio >= 0.8:
                    semantic_type = "numerical"
                    inconsistent_count = int(num_vals.isna().sum())
                elif ("id" in col_lower or col_lower.endswith("_code")) and unique_ratio > 0.85 and n > 15:
                    semantic_type = "identifier"
                elif unique_ratio > 0.65 and as_str.str.len().mean() > 24:
                    semantic_type = "text"
                elif nunique <= 2 and set(as_str.str.lower().unique()).issubset({"true", "false", "yes", "no", "0", "1", "y", "n"}):
                    semantic_type = "boolean"
                else:
                    semantic_type = "categorical"

        result[col] = {
            "pandas_dtype": str(series.dtype),
            "semantic_type": semantic_type,
            "non_null_count": int(len(non_null)),
            "missing_count": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 2),
            "unique_count": nunique,
            "unique_ratio": round(float(unique_ratio), 4),
            "inconsistent_type_count": inconsistent_count,
            "parsed_numeric_ratio": round(parsed_numeric_ratio, 4),
            "parsed_date_ratio": round(parsed_date_ratio, 4),
        }

    return result


def coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Safely coerce a numeric-like object series (stripping $, %, commas) to float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.replace(r"[,$€£%\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def preview_dataframe(
    df: pd.DataFrame,
    page: int = 1,
    page_size: int = 25,
    search: Optional[str] = None,
    filter_column: Optional[str] = None,
    filter_value: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return filtered, paginated JSON-safe rows and total matched count."""
    filtered = df
    if filter_column and filter_column in filtered.columns and filter_value not in (None, ""):
        mask = filtered[filter_column].astype(str).str.contains(str(filter_value), case=False, na=False)
        filtered = filtered[mask]

    if search and search.strip():
        q = search.strip()
        row_mask = pd.Series(False, index=filtered.index)
        for col in filtered.columns:
            row_mask = row_mask | filtered[col].astype(str).str.contains(q, case=False, regex=False, na=False)
        filtered = filtered[row_mask]

    total = int(len(filtered))
    start = max((page - 1) * page_size, 0)
    end = start + page_size
    page_df = filtered.iloc[start:end]

    records: List[Dict[str, Any]] = []
    for idx, row in page_df.iterrows():
        rec = {"__row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx)}
        for col in page_df.columns:
            rec[str(col)] = to_python_scalar(row[col])
        records.append(rec)

    return records, total
