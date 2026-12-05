"""
Comprehensive unit tests for Data Ingestion, Schema Mapping, and Cleaning Layer.

Verifies:
- Valid CSV ingestion and canonical mapping.
- Empty CSV error handling.
- Header-only CSV error handling.
- Missing columns & objective readiness validation.
- Preservation of leading zeros in project identifiers.
- Malformed date tracking without silent coercion.
- Non-numeric / missing amounts and QA issue auditing.
- Strict separation of sanctioned_amount and expenditure.
"""

from io import StringIO
import pytest
import pandas as pd

from src.data_loader import (
    DataIngestionError,
    load_csv_data,
    validate_objective_columns,
)
from src.data_cleaning import clean_and_validate_data, normalize_text


def test_normalize_text():
    raw_title = "  Construction of Community Hall, Phase - 2 (Ward #12)!!  "
    clean = normalize_text(raw_title)
    assert clean == "construction of community hall phase 2 ward 12"


def test_empty_csv_raises_ingestion_error():
    empty_buffer = StringIO("")
    with pytest.raises(DataIngestionError, match="empty"):
        load_csv_data(empty_buffer)


def test_header_only_csv_raises_ingestion_error():
    header_only = StringIO("project_id,work_name,expenditure\n")
    with pytest.raises(DataIngestionError, match="headers but no data rows"):
        load_csv_data(header_only)


def test_preserve_leading_zeros_in_identifiers():
    csv_content = StringIO(
        "project_id,work_name,expenditure\n"
        "00124,Construction of CC Road,15.50\n"
        "00007,Installation of Handpump,4.20\n"
    )
    raw_df, mapped_df, meta = load_csv_data(csv_content)
    cleaned_df, qa = clean_and_validate_data(mapped_df)

    assert cleaned_df.loc[0, "project_id"] == "00124"
    assert cleaned_df.loc[1, "project_id"] == "00007"
    assert cleaned_df["project_id"].dtype in [object, "string", "str"] or isinstance(cleaned_df["project_id"].dtype, pd.StringDtype)


def test_objective_readiness_on_missing_columns():
    # Only work_name provided; expenditure and dates are missing
    csv_content = StringIO(
        "work_name,district\n"
        "Construction of Culvert,District A\n"
        "Community Hall Renovation,District B\n"
    )
    raw_df, mapped_df, meta = load_csv_data(csv_content)

    # O2 (Duplicate detection) only requires work_name
    o2_ready, o2_missing = validate_objective_columns(mapped_df, "O2_DUPLICATE")
    assert o2_ready is True
    assert len(o2_missing) == 0

    # O1 (Cost analysis) requires expenditure
    o1_ready, o1_missing = validate_objective_columns(mapped_df, "O1_COST")
    assert o1_ready is False
    assert any("expenditure" in m for m in o1_missing)

    # O3 (Timeline) requires start_date
    o3_ready, o3_missing = validate_objective_columns(mapped_df, "O3_TIMELINE")
    assert o3_ready is False
    assert any("start_date" in m for m in o3_missing)


def test_malformed_dates_tracked_in_qa_without_silent_coercion():
    csv_content = StringIO(
        "project_id,work_name,expenditure,start_date,completion_date\n"
        "P1,Work One,10.0,2023-01-15,2023-05-20\n"
        "P2,Work Two,12.0,INVALID_DATE_STRING,2023-06-10\n"
        "P3,Work Three,14.0,2023-02-01,9999-99-99\n"
    )
    raw_df, mapped_df, meta = load_csv_data(csv_content)
    cleaned_df, qa = clean_and_validate_data(mapped_df)

    # Raw values preserved
    assert cleaned_df.loc[1, "start_date_raw"] == "INVALID_DATE_STRING"
    assert cleaned_df.loc[2, "completion_date_raw"] == "9999-99-99"

    # Parsed dates are NaT, not silently converted to valid dates
    assert pd.isna(cleaned_df.loc[1, "start_date_parsed"])
    assert pd.isna(cleaned_df.loc[2, "completion_date_parsed"])

    # Logged in QA report
    assert qa["malformed_date_count"] >= 2
    date_issues = [iss for iss in qa["issues"] if iss["type"] == "malformed_dates"]
    assert len(date_issues) > 0


def test_missing_and_negative_amounts_audited():
    csv_content = StringIO(
        "project_id,work_name,sanctioned_amount,expenditure\n"
        "P1,Work A,25.0,24.0\n"
        "P2,Work B,30.0,-5.0\n"
        "P3,Work C,15.0,NOT_A_NUMBER\n"
        "P4,Work D,10.0,\n"
    )
    raw_df, mapped_df, meta = load_csv_data(csv_content)
    cleaned_df, qa = clean_and_validate_data(mapped_df)

    assert qa["negative_expenditure_count"] == 1
    assert qa["malformed_expenditure_count"] == 1
    assert qa["missing_expenditure_count"] >= 2


def test_distinguish_sanctioned_amount_from_expenditure():
    csv_content = StringIO(
        "project_id,work_name,sanctioned_amount,expenditure\n"
        "P1,Work A,100.0,45.0\n"
        "P2,Work B,50.0,\n"
    )
    raw_df, mapped_df, meta = load_csv_data(csv_content)
    cleaned_df, qa = clean_and_validate_data(mapped_df)

    # Sanctioned amount must NEVER be copied into expenditure
    assert cleaned_df.loc[0, "sanctioned_amount"] == 100.0
    assert cleaned_df.loc[0, "expenditure"] == 45.0

    assert cleaned_df.loc[1, "sanctioned_amount"] == 50.0
    assert pd.isna(cleaned_df.loc[1, "expenditure"])


def test_explicit_indian_dd_mm_yyyy_and_dd_mmyyyy_date_parsing():
    csv_content = StringIO(
        "project_id,work_name,expenditure,start_date,completion_date\n"
        "D1,Work Indian Slash,10.0,04/11/2023,12/12/2023\n"
        "D2,Work Indian Dash,10.0,09-09-2022,06-12-2022\n"
        "D3,Work Bad Calendar,10.0,31/02/2023,2023-13-45\n"
    )
    _, mapped_df, _ = load_csv_data(csv_content)
    cleaned_df, qa = clean_and_validate_data(mapped_df)

    # Ambiguous DD/MM/YYYY and DD-MM-YYYY resolve deterministically day-first (Nov 4, Dec 6)
    assert cleaned_df.loc[0, "start_date_parsed"] == pd.Timestamp("2023-11-04")
    assert cleaned_df.loc[0, "completion_date_parsed"] == pd.Timestamp("2023-12-12")
    assert cleaned_df.loc[1, "start_date_parsed"] == pd.Timestamp("2022-09-09")
    assert cleaned_df.loc[1, "completion_date_parsed"] == pd.Timestamp("2022-12-06")

    # Invalid calendar dates remain NaT and are logged in QA
    assert pd.isna(cleaned_df.loc[2, "start_date_parsed"])
    assert pd.isna(cleaned_df.loc[2, "completion_date_parsed"])
    assert qa["malformed_date_count"] == 2
