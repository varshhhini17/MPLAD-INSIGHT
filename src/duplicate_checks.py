"""
Objective 2: Exact and Potential Duplicate Project Detection.

Identifies:
1. Exact duplicates: identical IDs or identical normalized descriptions & amounts.
2. Candidate / potential duplicates: fuzzy text similarity with matching locations/amounts.
Returns detailed similarity evidence and comparison reasons.
"""

from __future__ import annotations
from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple
import pandas as pd


def string_similarity(a: str, b: str) -> float:
    """Computes normalized string similarity ratio between 0.0 and 1.0."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def detect_duplicate_projects(
    df: pd.DataFrame,
    fuzzy_threshold: float = 0.75,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Detects exact duplicate groups and potential duplicate candidate pairs.

    Returns:
    - enriched_df: DataFrame with duplicate flags:
        - is_duplicate_flag: bool
        - duplicate_type: 'EXACT_ID' | 'EXACT_RECORD' | 'POTENTIAL_MATCH' | 'NONE'
        - duplicate_reason: str
        - duplicate_match_ids: str (comma separated IDs of matched projects)
    - candidate_pairs: List of dicts representing detailed pairwise match evidence for review.
    """
    res = df.copy()
    n = len(res)

    res["is_duplicate_flag"] = False
    res["duplicate_type"] = "NONE"
    res["duplicate_reason"] = ""
    res["duplicate_match_ids"] = ""

    candidate_pairs: List[Dict[str, Any]] = []

    # 1. Exact Duplicate IDs check
    if "project_id" in res.columns:
        id_counts = res["project_id"].value_counts()
        dup_ids = id_counts[id_counts > 1].index.tolist()
        for dup_id in dup_ids:
            matching_indices = res[res["project_id"] == dup_id].index
            for idx in matching_indices:
                res.at[idx, "is_duplicate_flag"] = True
                res.at[idx, "duplicate_type"] = "EXACT_ID"
                res.at[idx, "duplicate_reason"] = (
                    f"Duplicate project_id '{dup_id}' appears {id_counts[dup_id]} times in dataset."
                )
                res.at[idx, "duplicate_match_ids"] = dup_id

    # 2. Pairwise Analysis for Exact Records & Potential Matches
    records = res.to_dict(orient="records")

    for i in range(n):
        for j in range(i + 1, n):
            row_a = records[i]
            row_b = records[j]

            id_a = str(row_a.get("project_id", f"ROW_{i}"))
            id_b = str(row_b.get("project_id", f"ROW_{j}"))

            name_a = str(row_a.get("work_name_clean", "")).strip()
            name_b = str(row_b.get("work_name_clean", "")).strip()

            if not name_a or not name_b:
                continue

            dist_a = str(row_a.get("district", "")).strip().lower()
            dist_b = str(row_b.get("district", "")).strip().lower()

            loc_a = str(row_a.get("locality", "")).strip().lower()
            loc_b = str(row_b.get("locality", "")).strip().lower()

            exp_a = row_a.get("expenditure")
            exp_b = row_b.get("expenditure")

            text_sim = string_similarity(name_a, name_b)

            # Check for exact duplicate record
            is_exact_record = False
            if name_a == name_b and dist_a == dist_b and pd.notna(exp_a) and pd.notna(exp_b):
                if abs(float(exp_a) - float(exp_b)) < 0.01:
                    is_exact_record = True

            # Calculate composite similarity score for candidates
            dist_match = (dist_a != "" and dist_a == dist_b)
            loc_match = (loc_a != "" and loc_a == loc_b)
            exp_match = False
            if pd.notna(exp_a) and pd.notna(exp_b) and float(exp_a) > 0:
                cost_diff_pct = abs(float(exp_a) - float(exp_b)) / max(float(exp_a), float(exp_b))
                exp_match = cost_diff_pct <= 0.05

            composite_score = text_sim
            if dist_match:
                composite_score += 0.10
            if loc_match:
                composite_score += 0.10
            if exp_match:
                composite_score += 0.10
            composite_score = min(1.0, composite_score)

            if is_exact_record:
                evidence = (
                    f"Exact duplicate: identical normalized work description, district '{row_a.get('district')}', "
                    f"and identical expenditure ({exp_a:.2f})."
                )
                candidate_pairs.append({
                    "id_a": id_a,
                    "id_b": id_b,
                    "name_a": row_a.get("work_name", ""),
                    "name_b": row_b.get("work_name", ""),
                    "match_type": "EXACT_RECORD",
                    "similarity_score": 1.0,
                    "evidence": evidence,
                })

                # Update row flags if not already marked as exact ID
                for target_idx, matched_with in [(i, id_b), (j, id_a)]:
                    if res.at[target_idx, "duplicate_type"] != "EXACT_ID":
                        res.at[target_idx, "is_duplicate_flag"] = True
                        res.at[target_idx, "duplicate_type"] = "EXACT_RECORD"
                        res.at[target_idx, "duplicate_reason"] = evidence
                        existing_matches = res.at[target_idx, "duplicate_match_ids"]
                        res.at[target_idx, "duplicate_match_ids"] = (
                            f"{existing_matches}, {matched_with}".strip(", ")
                        )

            elif composite_score >= fuzzy_threshold and text_sim >= 0.65:
                # Potential / candidate duplicate
                evidence = (
                    f"Potential duplicate ({composite_score:.0%} confidence): text similarity {text_sim:.0%}, "
                    f"{'same district' if dist_match else 'different district'}, "
                    f"{'same locality' if loc_match else 'different/blank locality'}, "
                    f"{'matching expenditure' if exp_match else 'differing expenditure'}."
                )

                candidate_pairs.append({
                    "id_a": id_a,
                    "id_b": id_b,
                    "name_a": row_a.get("work_name", ""),
                    "name_b": row_b.get("work_name", ""),
                    "match_type": "POTENTIAL_MATCH",
                    "similarity_score": composite_score,
                    "evidence": evidence,
                })

                for target_idx, matched_with in [(i, id_b), (j, id_a)]:
                    if res.at[target_idx, "duplicate_type"] not in ("EXACT_ID", "EXACT_RECORD"):
                        res.at[target_idx, "is_duplicate_flag"] = True
                        res.at[target_idx, "duplicate_type"] = "POTENTIAL_MATCH"
                        res.at[target_idx, "duplicate_reason"] = evidence
                        existing_matches = res.at[target_idx, "duplicate_match_ids"]
                        res.at[target_idx, "duplicate_match_ids"] = (
                            f"{existing_matches}, {matched_with}".strip(", ")
                        )

    return res, candidate_pairs
