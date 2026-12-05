"""
Data Cleaning and Schema Validation Module for MPLAD-Insight.

Handles type conversion, text normalization, date parsing without silent coercion,
preservation of leading zeros, duplicate identifier checks, and generation of
comprehensive QA diagnostic reports.
"""

from __future__ import annotations
import datetime
import re
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


_EXPLICIT_DATE_FORMATS = (
    ("%Y-%m-%d", re.compile(r"^\d{4}-\d{2}-\d{2}$")),
    ("%Y/%m/%d", re.compile(r"^\d{4}/\d{2}/\d{2}$")),
    ("%Y-%m-%d %H:%M:%S", re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")),
    ("%d-%m-%Y", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")),
    ("%d/%m/%Y", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("%d.%m.%Y", re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}$")),
    ("%d-%b-%Y", re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}$")),
    ("%d %b %Y", re.compile(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{4}$")),
    ("%d-%B-%Y", re.compile(r"^\d{1,2}-[A-Za-z]+-\d{4}$")),
    ("%d %B %Y", re.compile(r"^\d{1,2}\s+[A-Za-z]+\s+\d{4}$")),
)


def parse_explicit_indian_dates(series: pd.Series) -> pd.Series:
    """
    Parses dates using explicit deterministic formats, preferring ISO year-first
    (YYYY-MM-DD, YYYY/MM/DD) and Indian day-first numeric formats (DD-MM-YYYY, DD/MM/YYYY,
    DD.MM.YYYY, DD-Mon-YYYY) while returning NaT for invalid or unrecognized strings.
    """
    parsed_vals: List[pd.Timestamp] = []
    for raw in series:
        if raw is None or pd.isna(raw):
            parsed_vals.append(pd.NaT)
            continue
        s = str(raw).strip()
        if not s or s.lower() in {"none", "nan", "nat", "null"}:
            parsed_vals.append(pd.NaT)
            continue

        matched_dt = pd.NaT
        # Handle ISO 8601 datetime prefix cleanly (e.g. 2023-05-01T10:30:00)
        if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", s):
            try:
                matched_dt = pd.Timestamp(datetime.datetime.fromisoformat(s[:19]))
            except ValueError:
                matched_dt = pd.NaT
        else:
            for fmt, pat in _EXPLICIT_DATE_FORMATS:
                if pat.match(s):
                    try:
                        matched_dt = pd.Timestamp(datetime.datetime.strptime(s, fmt))
                    except ValueError:
                        matched_dt = pd.NaT
                    break
        parsed_vals.append(matched_dt)

    return pd.Series(parsed_vals, index=series.index, dtype="datetime64[ns]")


def normalize_text(text: Any) -> str:
    """
    Normalizes text for consistent comparison:
    - Lowercase
    - Strips punctuation and symbols
    - Normalizes multiple spaces to single space
    """
    if pd.isna(text) or text is None:
        return ""
    text_str = str(text).lower()
    text_clean = re.sub(r"[^a-z0-9\s]", " ", text_str)
    text_clean = re.sub(r"\s+", " ", text_clean).strip()
    return text_clean


def clean_and_validate_data(
    mapped_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans canonical dataframe and generates a data quality report.

    Features:
    - Retains leading zeros in project_id.
    - Preserves original raw strings in *_raw columns.
    - Identifies invalid amounts and dates explicitly without silent fallback.
    - Audits duplicate IDs, negative expenditure, and missing dates.
    - Distinguishes sanctioned_amount from expenditure.

    Returns:
        cleaned_df: Enriched dataframe with typed columns and audit features.
        qa_report: Diagnostic report detailing completeness and data issues.
    """
    df = mapped_df.copy()
    total_records = len(df)
    qa_issues: List[Dict[str, Any]] = []

    # 1. Project Identifier Cleaning (Strict String, preserve leading zeros)
    df["project_id_raw"] = df["project_id"]
    if "project_id" not in df.columns or df["project_id"].isna().all() or (df["project_id"] == "").all():
        df["project_id"] = [f"ROW_{i+1:04d}" for i in range(total_records)]
    else:
        # Fill empty strings or nulls with indexed fallback while preserving existing strings
        missing_id_mask = df["project_id"].isna() | (df["project_id"].astype(str).str.strip() == "")
        for idx in df[missing_id_mask].index:
            df.at[idx, "project_id"] = f"AUTO_ID_{idx+1:04d}"
        df["project_id"] = df["project_id"].astype(str).str.strip()

    # Duplicate Project ID Audit
    duplicate_id_series = df[df["project_id"].duplicated(keep=False)]["project_id"]
    duplicate_ids_count = int(df["project_id"].duplicated().sum())
    duplicate_id_samples = sorted(duplicate_id_series.unique().tolist())[:10]

    if duplicate_ids_count > 0:
        qa_issues.append({
            "type": "duplicate_project_ids",
            "count": duplicate_ids_count,
            "samples": duplicate_id_samples,
            "message": f"Found {duplicate_ids_count} duplicate project_id instances (e.g. {duplicate_id_samples}).",
        })

    # 2. Text Normalization
    df["work_name_raw"] = df["work_name"]
    df["work_name"] = df["work_name"].fillna("").astype(str).str.strip()
    df["work_name_clean"] = df["work_name"].apply(normalize_text)

    df["project_type"] = df["project_type"].fillna("Unspecified Sector").astype(str).str.strip()
    df["district"] = df["district"].fillna("Unspecified District").astype(str).str.strip()
    df["locality"] = df["locality"].fillna("").astype(str).str.strip()
    df["status"] = df["status"].fillna("Unknown").astype(str).str.strip()

    # 3. Numeric Amount Parsing (Without Silent Coercion)
    def _clean_numeric_series(s: pd.Series) -> pd.Series:
        cleaned = (
            s.astype(str)
            .str.replace("₹", "", regex=False)
            .str.replace(r"(?i)\brs\.?", "", regex=True)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")

    df["sanctioned_amount_raw"] = df["sanctioned_amount"]
    df["sanctioned_amount"] = _clean_numeric_series(df["sanctioned_amount"])

    df["expenditure_raw"] = df["expenditure"]
    df["expenditure"] = _clean_numeric_series(df["expenditure"])

    # Detect unparseable / malformed amounts that were non-empty
    raw_exp_str = df["expenditure_raw"].astype(str).str.strip()
    invalid_exp_mask = (raw_exp_str != "") & (raw_exp_str.str.lower() != "none") & (raw_exp_str.str.lower() != "nan") & df["expenditure"].isna()
    invalid_exp_records = df[invalid_exp_mask][["project_id", "expenditure_raw"]].to_dict(orient="records")

    if invalid_exp_records:
        qa_issues.append({
            "type": "malformed_expenditure",
            "count": len(invalid_exp_records),
            "samples": invalid_exp_records[:5],
            "message": f"{len(invalid_exp_records)} records contained non-numeric expenditure text that could not be parsed.",
        })

    missing_expenditure_count = int(df["expenditure"].isna().sum())
    negative_expenditure_count = int((df["expenditure"] < 0).sum())
    zero_expenditure_count = int((df["expenditure"] == 0).sum())

    if missing_expenditure_count > 0:
        qa_issues.append({
            "type": "missing_expenditure",
            "count": missing_expenditure_count,
            "message": f"{missing_expenditure_count} records have missing expenditure.",
        })
    if negative_expenditure_count > 0:
        qa_issues.append({
            "type": "negative_expenditure",
            "count": negative_expenditure_count,
            "message": f"{negative_expenditure_count} records have negative expenditure.",
        })

    # 4. Optional Quantity Handling (Never Assumed)
    if "quantity" in df.columns:
        df["quantity_raw"] = df["quantity"]
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    else:
        df["quantity"] = np.nan

    if "quantity_unit" in df.columns:
        df["quantity_unit"] = df["quantity_unit"].fillna("").astype(str).str.strip()
    else:
        df["quantity_unit"] = ""

    # 5. Date Parsing (Explicit ISO & Indian DD/MM/YYYY formats without silent coercion)
    df["start_date_raw"] = df["start_date"]
    df["start_date_parsed"] = parse_explicit_indian_dates(df["start_date"])

    raw_start_str = df["start_date_raw"].astype(str).str.strip()
    invalid_start_mask = (raw_start_str != "") & (raw_start_str.str.lower() != "none") & (raw_start_str.str.lower() != "nan") & df["start_date_parsed"].isna()
    invalid_start_records = df[invalid_start_mask][["project_id", "start_date_raw"]].to_dict(orient="records")

    df["completion_date_raw"] = df["completion_date"]
    df["completion_date_parsed"] = parse_explicit_indian_dates(df["completion_date"])

    raw_comp_str = df["completion_date_raw"].astype(str).str.strip()
    invalid_comp_mask = (raw_comp_str != "") & (raw_comp_str.str.lower() != "none") & (raw_comp_str.str.lower() != "nan") & df["completion_date_parsed"].isna()
    invalid_comp_records = df[invalid_comp_mask][["project_id", "completion_date_raw"]].to_dict(orient="records")

    if invalid_start_records or invalid_comp_records:
        qa_issues.append({
            "type": "malformed_dates",
            "count": len(invalid_start_records) + len(invalid_comp_records),
            "invalid_start_samples": invalid_start_records[:5],
            "invalid_comp_samples": invalid_comp_records[:5],
            "message": f"Found {len(invalid_start_records)} unparseable start dates and {len(invalid_comp_records)} unparseable completion dates.",
        })

    missing_start_dates = int(df["start_date_parsed"].isna().sum())
    missing_completion_dates = int(df["completion_date_parsed"].isna().sum())

    # Build QA Diagnostic Report
    qa_report: Dict[str, Any] = {
        "total_records": total_records,
        "duplicate_id_count": duplicate_ids_count,
        "duplicate_id_samples": duplicate_id_samples,
        "missing_expenditure_count": missing_expenditure_count,
        "malformed_expenditure_count": len(invalid_exp_records),
        "negative_expenditure_count": negative_expenditure_count,
        "zero_expenditure_count": zero_expenditure_count,
        "missing_start_dates": missing_start_dates,
        "missing_completion_dates": missing_completion_dates,
        "malformed_date_count": len(invalid_start_records) + len(invalid_comp_records),
        "distinct_project_types": int(df["project_type"].nunique()),
        "distinct_districts": int(df["district"].nunique()),
        "issues": qa_issues,
        "is_ready_for_o1": bool(missing_expenditure_count < total_records and (df["expenditure"].notna()).sum() >= 4),
        "is_ready_for_o2": bool((df["work_name_clean"] != "").any()),
        "is_ready_for_o3": bool((df["start_date_parsed"].notna()).any()),
        "is_ready_for_o4": bool((df["expenditure"].notna()).sum() >= 10),
    }

    return df, qa_report
