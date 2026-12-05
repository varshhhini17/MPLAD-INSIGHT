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
    assert len(pairs) == 1
    assert pairs[0]["match_type"] == "EXACT_ID"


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


def test_similar_titles_in_different_localities_not_flagged():
    df = pd.DataFrame([
        {
            "project_id": "S1",
            "work_name": "Installation of Solar Street Lights Ward 12",
            "work_name_clean": "installation of solar street lights ward 12",
            "district": "Lucknow",
            "locality": "Ward 12",
            "expenditure": 9.8,
        },
        {
            "project_id": "S2",
            "work_name": "Installation of Solar Street Lights Ward 14",
            "work_name_clean": "installation of solar street lights ward 14",
            "district": "Lucknow",
            "locality": "Ward 14",
            "expenditure": 9.75,
        },
        {
            "project_id": "S3",
            "work_name": "Renovation of Primary Health Centre Ward 3",
            "work_name_clean": "renovation of primary health centre ward 3",
            "district": "Lucknow",
            "locality": "",
            "expenditure": 29.1,
        },
        {
            "project_id": "S4",
            "work_name": "Renovation of Primary Health Centre Ward 5",
            "work_name_clean": "renovation of primary health centre ward 5",
            "district": "Lucknow",
            "locality": "",
            "expenditure": 29.0,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert not res["is_duplicate_flag"].any()
    assert len(pairs) == 0


def test_shared_boilerplate_prefix_different_landmarks_not_flagged():
    df = pd.DataFrame([
        {
            "project_id": "B1",
            "work_name": "Construction of Community Hall at Ward 14 (Subhash Marg #0279)",
            "work_name_clean": "construction of community hall at ward 14 subhash marg 0279",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Ward 14",
            "expenditure": 25.4,
        },
        {
            "project_id": "B2",
            "work_name": "Construction of Community Hall at Ward 14 (Bus Stand #0119)",
            "work_name_clean": "construction of community hall at ward 14 bus stand 0119",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Ward 14",
            "expenditure": 28.9,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert not res["is_duplicate_flag"].any()
    assert len(pairs) == 0


def test_paraphrased_abbreviated_duplicate_missing_locality_flagged():
    df = pd.DataFrame([
        {
            "project_id": "F1",
            "work_name": "Construction of Community Hall near Temple Road Block 16",
            "work_name_clean": "construction of community hall near temple road block 16",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Rampur",
            "expenditure": 25.0,
        },
        {
            "project_id": "F2",
            "work_name": "Community Bhawan Construction Temple Marg Blk 16",
            "work_name_clean": "community bhawan construction temple marg blk 16",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "",
            "expenditure": 26.75,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert res["is_duplicate_flag"].all()
    assert len(pairs) == 1
    assert pairs[0]["match_type"] == "POTENTIAL_MATCH"


def test_description_similarity_alone_across_districts_not_flagged():
    df = pd.DataFrame([
        {
            "project_id": "D1",
            "work_name": "Construction of Community Hall in Main Bazar",
            "work_name_clean": "construction of community hall in main bazar",
            "district": "Varanasi",
            "locality": "Main Bazar",
            "expenditure": 25.0,
        },
        {
            "project_id": "D2",
            "work_name": "Construction of Community Hall in Main Bazar",
            "work_name_clean": "construction of community hall in main bazar",
            "district": "Kanpur",
            "locality": "Main Bazar",
            "expenditure": 25.0,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert not res["is_duplicate_flag"].any()
    assert len(pairs) == 0


def test_shared_boilerplate_prefix_different_landmarks_not_flagged():
    df = pd.DataFrame([
        {
            "project_id": "B1",
            "work_name": "Construction of Community Hall at Ward 14 (Subhash Marg #0279)",
            "work_name_clean": "construction of community hall at ward 14 subhash marg 0279",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Ward 14",
            "expenditure": 25.4,
        },
        {
            "project_id": "B2",
            "work_name": "Construction of Community Hall at Ward 14 (Bus Stand #0119)",
            "work_name_clean": "construction of community hall at ward 14 bus stand 0119",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Ward 14",
            "expenditure": 28.9,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert not res["is_duplicate_flag"].any()
    assert len(pairs) == 0


def test_paraphrased_abbreviated_duplicate_missing_locality_flagged():
    df = pd.DataFrame([
        {
            "project_id": "F1",
            "work_name": "Construction of Community Hall near Temple Road Block 16",
            "work_name_clean": "construction of community hall near temple road block 16",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "Rampur",
            "expenditure": 25.0,
        },
        {
            "project_id": "F2",
            "work_name": "Community Bhawan Construction Temple Marg Blk 16",
            "work_name_clean": "community bhawan construction temple marg blk 16",
            "project_type": "Community Halls",
            "district": "Varanasi",
            "locality": "",
            "expenditure": 26.75,
        },
    ])
    res, pairs = detect_duplicate_projects(df, fuzzy_threshold=0.75)
    assert res["is_duplicate_flag"].all()
    assert len(pairs) == 1
    assert pairs[0]["match_type"] == "POTENTIAL_MATCH"
