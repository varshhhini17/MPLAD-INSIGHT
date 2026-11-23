"""Unit tests for Objective 1: Unusual Cost / Expenditure Detection."""

import pandas as pd
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies


def test_detect_high_cost_anomaly():
    df = pd.DataFrame([
        {"project_id": "P1", "expenditure": 25.0, "district": "Varanasi", "project_type": "Community Halls"},
        {"project_id": "P2", "expenditure": 24.5, "district": "Varanasi", "project_type": "Community Halls"},
        {"project_id": "P3", "expenditure": 26.0, "district": "Varanasi", "project_type": "Community Halls"},
        {"project_id": "P4", "expenditure": 25.5, "district": "Varanasi", "project_type": "Community Halls"},
        {"project_id": "P5", "expenditure": 185.0, "district": "Varanasi", "project_type": "Community Halls"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)

    p5_res = res[res["project_id"] == "P5"].iloc[0]
    assert bool(p5_res["is_cost_anomaly"]) is True
    assert p5_res["cost_flag_type"] == "HIGH_OUTLIER"
    assert "peer median" in p5_res["cost_flag_reason"]


def test_insufficient_peer_group_suppresses_flag():
    # Only 2 records in peer group; should not falsely trigger high outlier
    df = pd.DataFrame([
        {"project_id": "P1", "expenditure": 50.0, "district": "Remote", "project_type": "Airport"},
        {"project_id": "P2", "expenditure": 150.0, "district": "Remote", "project_type": "Airport"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)

    assert not res["is_cost_anomaly"].any()
    assert "Insufficient baseline" in res.iloc[0]["cost_flag_reason"]
