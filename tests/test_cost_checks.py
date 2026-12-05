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
    # Only 2 records in peer group and category; should not falsely trigger high outlier
    df = pd.DataFrame([
        {"project_id": "P1", "expenditure": 50.0, "district": "Remote", "project_type": "Airport"},
        {"project_id": "P2", "expenditure": 150.0, "district": "Remote", "project_type": "Airport"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)

    assert not res["is_cost_anomaly"].any()
    assert "Insufficient baseline" in res.iloc[0]["cost_flag_reason"]


def test_category_fallback_when_district_group_small():
    # Same project_type across districts reaches min_peer_group_size=4
    df = pd.DataFrame([
        {"project_id": "C1", "expenditure": 10.0, "district": "D1", "project_type": "Solar Lights", "status": "Completed"},
        {"project_id": "C2", "expenditure": 10.5, "district": "D2", "project_type": "Solar Lights", "status": "Completed"},
        {"project_id": "C3", "expenditure": 9.8, "district": "D3", "project_type": "Solar Lights", "status": "Completed"},
        {"project_id": "C4", "expenditure": 10.2, "district": "D4", "project_type": "Solar Lights", "status": "Completed"},
        {"project_id": "C5", "expenditure": 60.0, "district": "D5", "project_type": "Solar Lights", "status": "Completed"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)

    c5 = res[res["project_id"] == "C5"].iloc[0]
    assert bool(c5["is_cost_anomaly"]) is True
    assert c5["cost_flag_type"] == "HIGH_OUTLIER"
    assert "Category: Solar Lights" in c5["cost_peer_group"]


def test_ongoing_low_or_zero_expenditure_not_flagged():
    df = pd.DataFrame([
        {"project_id": "O1", "expenditure": 20.0, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "Completed"},
        {"project_id": "O2", "expenditure": 21.0, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "Completed"},
        {"project_id": "O3", "expenditure": 19.5, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "Completed"},
        {"project_id": "O4", "expenditure": 20.5, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "Completed"},
        {"project_id": "ONG_LOW", "expenditure": 1.0, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "In Progress"},
        {"project_id": "ONG_ZERO", "expenditure": 0.0, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "Sanctioned"},
        {"project_id": "ONG_NEG", "expenditure": -5.0, "sanctioned_amount": 20.0, "district": "D1", "project_type": "Roads", "status": "In Progress"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)

    assert bool(res[res["project_id"] == "ONG_LOW"].iloc[0]["is_cost_anomaly"]) is False
    assert bool(res[res["project_id"] == "ONG_ZERO"].iloc[0]["is_cost_anomaly"]) is False
    assert bool(res[res["project_id"] == "ONG_NEG"].iloc[0]["is_cost_anomaly"]) is True


def test_supplementary_sanctioned_comparison():
    df = pd.DataFrame([
        {"project_id": "S1", "expenditure": 25.0, "sanctioned_amount": 25.0, "district": "D1", "project_type": "Halls", "status": "Completed"},
        {"project_id": "S2", "expenditure": 26.0, "sanctioned_amount": 25.0, "district": "D1", "project_type": "Halls", "status": "Completed"},
        {"project_id": "S3", "expenditure": 24.0, "sanctioned_amount": 25.0, "district": "D1", "project_type": "Halls", "status": "Completed"},
        {"project_id": "S4", "expenditure": 25.5, "sanctioned_amount": 25.0, "district": "D1", "project_type": "Halls", "status": "Completed"},
        {"project_id": "S_OVER", "expenditure": 100.0, "sanctioned_amount": 25.0, "district": "D1", "project_type": "Halls", "status": "Completed"},
    ])
    feat_df = compute_derived_features(df)
    res = detect_cost_anomalies(feat_df, min_peer_group_size=4)
    s_over = res[res["project_id"] == "S_OVER"].iloc[0]
    assert s_over["cost_sanction_status"] == "Over Sanction"
    assert "exceeds sanctioned amount" in s_over["cost_flag_reason"]
