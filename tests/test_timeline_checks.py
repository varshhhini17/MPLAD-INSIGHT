"""Unit tests for Objective 3: Project Timeline Anomaly Detection."""

import pandas as pd
from src.features import compute_derived_features
from src.timeline_checks import detect_timeline_anomalies


def test_completion_before_start():
    df = pd.DataFrame([
        {
            "project_id": "T1",
            "start_date_parsed": pd.to_datetime("2023-05-01"),
            "completion_date_parsed": pd.to_datetime("2022-12-01"),
            "status": "Completed",
            "project_type": "Education",
            "expenditure": 15.0,
        }
    ])
    feat_df = compute_derived_features(df)
    res = detect_timeline_anomalies(feat_df)
    assert bool(res.iloc[0]["is_timeline_anomaly"]) is True
    assert res.iloc[0]["timeline_flag_type"] == "COMPLETION_BEFORE_START"


def test_suspiciously_short_duration():
    df = pd.DataFrame([
        {
            "project_id": "T2",
            "start_date_parsed": pd.to_datetime("2023-01-15"),
            "completion_date_parsed": pd.to_datetime("2023-01-16"),
            "status": "Completed",
            "project_type": "Education",
            "expenditure": 18.0,
        }
    ])
    feat_df = compute_derived_features(df)
    res = detect_timeline_anomalies(feat_df)
    assert bool(res.iloc[0]["is_timeline_anomaly"]) is True
    assert res.iloc[0]["timeline_flag_type"] == "SUSPICIOUSLY_SHORT"


def test_invalid_date_format_flagged():
    df = pd.DataFrame([
        {
            "project_id": "T_BAD",
            "start_date_raw": "INVALID_DATE_STRING",
            "completion_date_raw": "2023-06-10",
            "start_date_parsed": pd.NaT,
            "completion_date_parsed": pd.to_datetime("2023-06-10"),
            "status": "Completed",
            "project_type": "Education",
            "expenditure": 10.0,
        }
    ])
    feat_df = compute_derived_features(df)
    res = detect_timeline_anomalies(feat_df)
    assert bool(res.iloc[0]["is_timeline_anomaly"]) is True
    assert res.iloc[0]["timeline_flag_type"] == "INVALID_DATE_FORMAT"


def test_ongoing_missing_completion_not_flagged_and_status_mismatch_flagged():
    df = pd.DataFrame([
        {
            "project_id": "T_ONG",
            "start_date_raw": "2023-03-10",
            "completion_date_raw": "",
            "start_date_parsed": pd.to_datetime("2023-03-10"),
            "completion_date_parsed": pd.NaT,
            "status": "In Progress",
            "project_type": "Education",
            "expenditure": 12.0,
        },
        {
            "project_id": "T_MISMATCH",
            "start_date_raw": "2023-03-10",
            "completion_date_raw": "2023-08-15",
            "start_date_parsed": pd.to_datetime("2023-03-10"),
            "completion_date_parsed": pd.to_datetime("2023-08-15"),
            "status": "In Progress",
            "project_type": "Education",
            "expenditure": 12.0,
        },
        {
            "project_id": "T_COMP_NO_DATE",
            "start_date_raw": "2023-03-10",
            "completion_date_raw": "",
            "start_date_parsed": pd.to_datetime("2023-03-10"),
            "completion_date_parsed": pd.NaT,
            "status": "Completed",
            "project_type": "Education",
            "expenditure": 12.0,
        },
    ])
    feat_df = compute_derived_features(df)
    res = detect_timeline_anomalies(feat_df)

    assert bool(res[res["project_id"] == "T_ONG"].iloc[0]["is_timeline_anomaly"]) is False
    assert res[res["project_id"] == "T_MISMATCH"].iloc[0]["timeline_flag_type"] == "STATUS_DATE_MISMATCH"
    assert res[res["project_id"] == "T_COMP_NO_DATE"].iloc[0]["timeline_flag_type"] == "MISSING_DATE_COMPLETED"
