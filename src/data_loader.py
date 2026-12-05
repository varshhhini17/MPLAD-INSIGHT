"""
Data Loader Module for MPLAD-Insight.

Handles CSV ingestion, raw value preservation, leading-zero retention,
provenance metadata capture, and canonical column mapping.
"""

from __future__ import annotations
import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd


class DataIngestionError(Exception):
    """Custom exception raised for unparseable, empty, or malformed data files."""
    pass


# Comprehensive canonical fields definition
CANONICAL_FIELDS: Dict[str, Dict[str, Any]] = {
    "project_id": {"required": False, "type": "string", "desc": "Unique project identifier (leading zeros preserved)"},
    "work_name": {"required": True, "type": "string", "desc": "Project/work description"},
    "project_type": {"required": False, "type": "string", "desc": "Sector or work category"},
    "district": {"required": False, "type": "string", "desc": "District location"},
    "locality": {"required": False, "type": "string", "desc": "Block, village, ward, or taluk"},
    "sanctioned_amount": {"required": False, "type": "float", "desc": "Sanctioned amount in Lakhs/INR"},
    "expenditure": {"required": True, "type": "float", "desc": "Actual expenditure/disbursed amount"},
    "quantity": {"required": False, "type": "float", "desc": "Physical work quantity (optional, never assumed)"},
    "quantity_unit": {"required": False, "type": "string", "desc": "Physical unit (e.g. km, meters, units)"},
    "start_date": {"required": False, "type": "date", "desc": "Sanction or commencement date"},
    "completion_date": {"required": False, "type": "date", "desc": "Actual completion date"},
    "status": {"required": False, "type": "string", "desc": "Current project status"},
    "source_name": {"required": False, "type": "string", "desc": "Data source provenance"},
    "retrieved_at": {"required": False, "type": "datetime", "desc": "Timestamp of ingestion/snapshot"},
    "is_synthetic": {"required": False, "type": "bool", "desc": "Whether record is synthetic demo data"},
}

# Objective mandatory requirements
OBJECTIVE_REQUIREMENTS: Dict[str, List[str]] = {
    "O1_COST": ["expenditure"],
    "O2_DUPLICATE": ["work_name"],
    "O3_TIMELINE": ["start_date"],
    "O4_AI": ["expenditure"],
}

# Flexible synonyms dictionary for mapping raw header columns
DEFAULT_HEADER_MAPPINGS: Dict[str, str] = {
    # project_id
    "project_id": "project_id",
    "project id": "project_id",
    "project code": "project_id",
    "project_code": "project_id",
    "work_id": "project_id",
    "work id": "project_id",
    "id": "project_id",
    "scheme_id": "project_id",
    "scheme id": "project_id",
    "work code": "project_id",
    "work_code": "project_id",
    "workcode": "project_id",
    # work_name
    "work_name": "work_name",
    "work name": "work_name",
    "work_desc": "work_name",
    "work description": "work_name",
    "project_name": "work_name",
    "project name": "work_name",
    "description": "work_name",
    "name of work": "work_name",
    "work_title": "work_name",
    "title of work": "work_name",
    # project_type
    "project_type": "project_type",
    "project type": "project_type",
    "sector": "project_type",
    "category": "project_type",
    "work_type": "project_type",
    "work type": "project_type",
    "work category": "project_type",
    # district
    "district": "district",
    "district_name": "district",
    "district name": "district",
    # locality
    "locality": "locality",
    "block": "locality",
    "village": "locality",
    "ward": "locality",
    "panchayat": "locality",
    "taluk": "locality",
    # sanctioned_amount
    "sanctioned_amount": "sanctioned_amount",
    "sanctioned amount": "sanctioned_amount",
    "sanction_amount": "sanctioned_amount",
    "sanction amount": "sanctioned_amount",
    "sanctioned_cost": "sanctioned_amount",
    "sanctioned cost": "sanctioned_amount",
    "estimated_cost": "sanctioned_amount",
    # expenditure
    "expenditure": "expenditure",
    "actual_expenditure": "expenditure",
    "actual expenditure": "expenditure",
    "spent": "expenditure",
    "amount_spent": "expenditure",
    "amount spent": "expenditure",
    "cost": "expenditure",
    "disbursed_amount": "expenditure",
    "disbursed amount": "expenditure",
    # quantity & unit
    "quantity": "quantity",
    "work_quantity": "quantity",
    "qty": "quantity",
    "quantity_unit": "quantity_unit",
    "unit": "quantity_unit",
    "measurement_unit": "quantity_unit",
    # start_date
    "start_date": "start_date",
    "start date": "start_date",
    "sanction_date": "start_date",
    "sanction date": "start_date",
    "commencement_date": "start_date",
    "commencement date": "start_date",
    # completion_date
    "completion_date": "completion_date",
    "completion date": "completion_date",
    "actual_completion_date": "completion_date",
    "actual completion date": "completion_date",
    "end_date": "completion_date",
    "end date": "completion_date",
    # status
    "status": "status",
    "project_status": "status",
    "work_status": "status",
    # provenance
    "source_name": "source_name",
    "source": "source_name",
    "retrieved_at": "retrieved_at",
    "retrieval_date": "retrieved_at",
    "is_synthetic": "is_synthetic",
}


MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload size limit
MAX_CSV_ROWS = 100_000


def _sanitize_filename(raw_name: str) -> str:
    """Extracts a safe basename without directory traversal segments."""
    cleaned = Path(str(raw_name).replace("\\", "/")).name.strip()
    return cleaned or "upload.csv"


def _validate_csv_extension(file_name: str) -> None:
    """Rejects explicit non-CSV file extensions."""
    suffix = Path(file_name).suffix.lower()
    if suffix and suffix != ".csv":
        raise DataIngestionError(f"Unsupported file type '{suffix}'. Only .csv files are permitted.")


def _get_stream_size(source: Any) -> Optional[int]:
    """Determines byte length of a file-like upload stream safely."""
    if hasattr(source, "size") and isinstance(getattr(source, "size"), int):
        return int(source.size)
    if hasattr(source, "getbuffer"):
        try:
            return int(len(source.getbuffer()))
        except Exception:
            pass
    if hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            cur = source.tell()
            source.seek(0, 2)
            end_pos = int(source.tell())
            source.seek(cur)
            return end_pos
        except Exception:
            pass
    return None


def _read_csv_with_fallback(source: Union[str, Path, Any]) -> pd.DataFrame:
    """Reads CSV using UTF-8-SIG (strips Excel BOM) with Latin-1 fallback."""
    last_exc: Exception | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, dtype=str, keep_default_na=False, encoding=enc)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    return pd.read_csv(source, dtype=str, keep_default_na=False)


def load_csv_data(
    source: Union[str, Path, Any],
    custom_mappings: Optional[Dict[str, str]] = None,
    default_source_name: str = "Uploaded CSV",
    is_synthetic: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Ingests a CSV file or buffer, returning:
    1. raw_df: Unmodified original dataframe preserving original columns, values, and leading zeros.
    2. mapped_df: Standardized dataframe with canonical column names.
    3. metadata: Provenance and diagnostic load metadata.

    Raises DataIngestionError if file is empty or malformed.
    """
    # 1. Inspect source & validate emptiness
    if isinstance(source, (str, Path)):
        file_path = Path(source)
        file_name = _sanitize_filename(file_path.name)
        _validate_csv_extension(file_name)
        if not file_path.exists():
            raise DataIngestionError(f"File not found at path: {source}")
        file_size = file_path.stat().st_size
        if file_size == 0:
            raise DataIngestionError("Provided CSV file is completely empty (0 bytes).")
        if file_size > MAX_UPLOAD_BYTES:
            raise DataIngestionError("Provided CSV file exceeds the 25 MB safety limit.")
        try:
            # Read all columns as string to preserve leading zeros and prevent silent float conversions
            raw_df = _read_csv_with_fallback(source)
        except Exception as exc:
            raise DataIngestionError(f"Malformed CSV file could not be parsed: {str(exc)}") from exc
    elif isinstance(source, StringIO):
        file_name = "string_buffer.csv"
        content = source.getvalue().strip()
        if not content:
            raise DataIngestionError("Provided CSV content is empty.")
        if len(source.getvalue().encode("utf-8", errors="ignore")) > MAX_UPLOAD_BYTES:
            raise DataIngestionError("Provided CSV content exceeds the 25 MB safety limit.")
        source.seek(0)
        try:
            raw_df = pd.read_csv(source, dtype=str, keep_default_na=False)
        except Exception as exc:
            raise DataIngestionError(f"Malformed CSV buffer could not be parsed: {str(exc)}") from exc
    else:
        # Buffer-like (e.g. Streamlit UploadedFile)
        file_name = _sanitize_filename(getattr(source, "name", "upload.csv"))
        _validate_csv_extension(file_name)
        try:
            stream_size = _get_stream_size(source)
            if stream_size == 0:
                raise DataIngestionError("Uploaded CSV file is completely empty (0 bytes).")
            if stream_size is not None and stream_size > MAX_UPLOAD_BYTES:
                raise DataIngestionError("Uploaded CSV file exceeds the 25 MB safety limit.")
            raw_df = _read_csv_with_fallback(source)
        except DataIngestionError:
            raise
        except Exception as exc:
            raise DataIngestionError(f"Malformed CSV input: {str(exc)}") from exc

    if len(raw_df) == 0:
        raise DataIngestionError("CSV file contains headers but no data rows.")
    if len(raw_df) > MAX_CSV_ROWS:
        raise DataIngestionError(f"CSV file contains {len(raw_df):,} rows, exceeding the {MAX_CSV_ROWS:,}-row safety limit.")

    # 2. Normalize raw column names (strip whitespace and collapse spaces)
    normalized_source_cols: Dict[str, str] = {}
    for col in raw_df.columns:
        norm_key = " ".join(str(col).strip().lower().split())
        normalized_source_cols[norm_key] = col

    # 3. Build Column Mapping
    mapping: Dict[str, str] = {}
    for norm_key, canon_col in DEFAULT_HEADER_MAPPINGS.items():
        if norm_key in normalized_source_cols:
            orig_col = normalized_source_cols[norm_key]
            if canon_col not in mapping.values():
                mapping[orig_col] = canon_col

    # Apply custom user overrides if provided
    if custom_mappings:
        for orig_col, canon_col in custom_mappings.items():
            if orig_col in raw_df.columns:
                mapping[orig_col] = canon_col

    # 4. Create Mapped DataFrame
    mapped_df = raw_df.rename(columns=mapping).copy()

    # Populate canonical columns that weren't present in source with None
    for canon_col in CANONICAL_FIELDS:
        if canon_col not in mapped_df.columns:
            mapped_df[canon_col] = None

    # 5. Provenance & Metadata Management
    current_timestamp = datetime.datetime.now().isoformat()
    if "retrieved_at" not in raw_df.columns or mapped_df["retrieved_at"].isna().all() or (mapped_df["retrieved_at"] == "").all():
        mapped_df["retrieved_at"] = current_timestamp

    if "source_name" not in raw_df.columns or mapped_df["source_name"].isna().all() or (mapped_df["source_name"] == "").all():
        mapped_df["source_name"] = default_source_name

    # Determine synthetic status
    if "is_synthetic" in raw_df.columns and not (mapped_df["is_synthetic"].isna().all() or (mapped_df["is_synthetic"] == "").all()):
        synth_series = mapped_df["is_synthetic"].astype(str).str.strip().str.lower()
        mapped_df["is_synthetic"] = synth_series.isin(["true", "1", "yes", "t"])
    else:
        mapped_df["is_synthetic"] = is_synthetic

    metadata: Dict[str, Any] = {
        "file_name": file_name,
        "loaded_at": current_timestamp,
        "total_raw_rows": len(raw_df),
        "total_raw_cols": len(raw_df.columns),
        "mapped_columns": mapping,
        "unmapped_columns": [c for c in raw_df.columns if c not in mapping],
        "is_synthetic": bool(mapped_df["is_synthetic"].iloc[0]) if len(mapped_df) > 0 else is_synthetic,
        "source_name": str(mapped_df["source_name"].iloc[0]) if len(mapped_df) > 0 else default_source_name,
    }

    return raw_df, mapped_df, metadata


def validate_objective_columns(
    mapped_df: pd.DataFrame,
    objective: str,
) -> Tuple[bool, List[str]]:
    """
    Validates whether required columns for a specific objective exist and contain non-empty data.
    Objective codes: 'O1_COST', 'O2_DUPLICATE', 'O3_TIMELINE', 'O4_AI'.
    Returns (is_ready, list_of_missing_or_empty_columns).
    """
    req_cols = OBJECTIVE_REQUIREMENTS.get(objective.upper(), [])
    missing: List[str] = []

    for col in req_cols:
        if col not in mapped_df.columns:
            missing.append(f"{col} (column missing)")
        else:
            series = mapped_df[col]
            valid_count = series.dropna().replace("", None).count()
            if valid_count == 0:
                missing.append(f"{col} (no valid values)")

    return len(missing) == 0, missing
