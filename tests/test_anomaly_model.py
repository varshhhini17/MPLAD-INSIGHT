"""Unit tests for Objective 4: AI Isolation Forest Model."""

import pandas as pd
from src.features import compute_derived_features
from src.anomaly_model import run_isolation_forest_detection


def test_isolation_forest_execution():
    # Create sample of 20 projects with 1 extreme multi-attribute outlier
    data = []
    for i in range(19):
        data.append({
            "project_id": f"P_{i}",
            "sanctioned_amount": 16.0,
            "expenditure": 15.0 + (i % 3),
            "start_date_parsed": pd.to_datetime("2023-01-01"),
            "completion_date_parsed": pd.to_datetime("2023-04-01"),
            "project_type": "Roads & Bridges",
        })
    # Extreme multi-attribute anomaly: huge expenditure, 1 day duration
    data.append({
        "project_id": "P_OUTLIER",
        "sanctioned_amount": 20.0,
        "expenditure": 250.0,
        "start_date_parsed": pd.to_datetime("2023-01-01"),
        "completion_date_parsed": pd.to_datetime("2023-01-02"),
        "project_type": "Roads & Bridges",
    })

    df = pd.DataFrame(data)
    feat_df = compute_derived_features(df)
    res, meta = run_isolation_forest_detection(feat_df, contamination=0.10, random_state=42)

    assert meta["status"] == "ACTIVE"
    assert "ai_anomaly_score" in res.columns
    assert "ai_anomaly_rank" in res.columns
    assert "log_sanctioned_amount" in meta["features_used"]
    assert "cost_ratio" in meta["features_used"]
    assert "score_cutoff" in meta
    outlier_row = res[res["project_id"] == "P_OUTLIER"].iloc[0]
    assert outlier_row["ai_anomaly_rank"] <= 2
    assert "nan" not in str(outlier_row["ai_flag_reason"]).lower()


def test_isolation_forest_graceful_fallback():
    # Only 4 records; should not fail, should set status to DISABLED
    df = pd.DataFrame([{"project_id": "P1", "expenditure": 10.0}] * 4)
    feat_df = compute_derived_features(df)
    res, meta = run_isolation_forest_detection(feat_df, min_samples=10)
    assert meta["status"] == "DISABLED"
    assert not res["is_ai_anomaly"].any()


def test_isolation_forest_handles_all_nan_safely():
    df = pd.DataFrame([{"project_id": f"N_{i}", "expenditure": float("nan")} for i in range(12)])
    feat_df = compute_derived_features(df)
    res, meta = run_isolation_forest_detection(feat_df, min_samples=10)
    assert meta["status"] == "DISABLED"
    assert not res["is_ai_anomaly"].any()
