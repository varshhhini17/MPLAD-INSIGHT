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
