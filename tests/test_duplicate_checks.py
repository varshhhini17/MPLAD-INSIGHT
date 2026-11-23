"""Unit tests for Objective 2: Duplicate Project Detection."""

import pandas as pd
from src.duplicate_checks import detect_duplicate_projects


def test_detect_exact_duplicate_ids():
    df = pd.DataFrame([
        {"project_id": "DUP-001", "work_name": "Test A", "work_name_clean": "test a", "district": "D1", "expenditure": 10.0},
        {"project_id": "DUP-001", "work_name": "Test B", "work_name_clean": "test b", "district": "D1", "expenditure": 12.0},
    ])
    res, pairs = detect_duplicate_projects(df)
    assert res["is_duplicate_flag"].all()
    assert res.iloc[0]["duplicate_type"] == "EXACT_ID"


def test_detect_potential_fuzzy_duplicates():
    df = pd.DataFrame([
        {
            "project_id": "P1",
            "work_name": "Construction of CC Road from Main Gate to Primary School",
            "work_name_clean": "construction of cc road from main gate to primary school",
            "district": "Gorakhpur",
            "locality": "Pipraich",
            "expenditure": 15.0,
        },
        {
            "project_id": "P2",
            "work_name": "Const of CC road from Main gate to Primary school",
            "work_name_clean": "const of cc road from main gate to primary school",
            "district": "Gorakhpur",
            "locality": "Pipraich",
            "expenditure": 15.0,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert len(pairs) >= 1
    assert pairs[0]["similarity_score"] >= 0.75
    assert res["is_duplicate_flag"].all()
