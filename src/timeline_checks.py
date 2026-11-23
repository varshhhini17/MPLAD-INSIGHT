"""
Objective 3: Project Timeline Anomaly Detection.

Identifies:
1. Chronological sequencing errors (completion date before start date).
2. Unusually short durations (e.g. <= 1 day for complex civil infrastructure).
3. Extreme prolonged durations (> 5 years or statistical upper outlier against peer group).
4. Status inconsistencies (marked 'Completed' but missing completion date).
"""

from __future__ import annotations
from typing import Any, Dict
import numpy as np
import pandas as pd


def detect_timeline_anomalies(
    df: pd.DataFrame,
    min_peer_group_size: int = 4,
    extreme_duration_days_threshold: int = 1825,  # 5 years
) -> pd.DataFrame:
    """
    Evaluates projects for chronological and duration anomalies.

    Returns enriched dataframe with:
    - is_timeline_anomaly: bool
    - timeline_flag_type: 'COMPLETION_BEFORE_START' | 'SUSPICIOUSLY_SHORT' | 'EXTREME_DURATION' | 'MISSING_DATE_COMPLETED' | 'NONE'
    - timeline_flag_reason: str
    - timeline_peer_median_days: float
    """
    res = df.copy()

    res["is_timeline_anomaly"] = False
    res["timeline_flag_type"] = "NONE"
    res["timeline_flag_reason"] = ""
    res["timeline_peer_median_days"] = np.nan

    # Calculate peer duration medians for valid durations
    valid_durations = res[
        (res["duration_days"].notna()) & (res["duration_days"] >= 0)
    ]
    peer_medians: Dict[str, float] = {}

    grouped = valid_durations.groupby("project_type")
    for ptype, gdata in grouped:
        if len(gdata) >= min_peer_group_size:
            peer_medians[ptype] = float(gdata["duration_days"].median())

    for idx, row in res.iterrows():
        s_date = row.get("start_date_parsed")
        c_date = row.get("completion_date_parsed")
        duration = row.get("duration_days")
        status_str = str(row.get("status", "")).strip().lower()
        ptype = row.get("project_type", "General Sector")

        peer_med = peer_medians.get(ptype, np.nan)
        res.at[idx, "timeline_peer_median_days"] = peer_med

        # Check 1: Inconsistency between status and completion date
        if status_str in ("completed", "finished") and pd.isna(c_date):
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "MISSING_DATE_COMPLETED"
            res.at[idx, "timeline_flag_reason"] = (
                "Project marked as 'Completed' but lacks a valid recorded completion date."
            )
            continue

        # Check 2: Dates missing or ongoing
        if pd.isna(s_date) or pd.isna(c_date) or pd.isna(duration):
            if status_str in ("in progress", "sanctioned", "ongoing"):
                res.at[idx, "timeline_flag_reason"] = "Ongoing/in-progress work; completion date not yet applicable."
            else:
                res.at[idx, "timeline_flag_reason"] = "Insufficient date data to calculate timeline duration."
            continue

        # Check 3: Completion before start date
        if duration < 0:
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "COMPLETION_BEFORE_START"
            s_str = s_date.strftime("%Y-%m-%d") if pd.notna(s_date) else "Unknown"
            c_str = c_date.strftime("%Y-%m-%d") if pd.notna(c_date) else "Unknown"
            res.at[idx, "timeline_flag_reason"] = (
                f"Invalid date chronology: completion date ({c_str}) precedes start date ({s_str}) by {abs(int(duration))} days."
            )
            continue

        # Check 4: Suspiciously short duration for non-procurement civil works
        # If duration is 0 or 1 day and cost is non-trivial (> 2 Lakhs)
        exp = row.get("expenditure", 0)
        if duration <= 1 and (pd.notna(exp) and exp > 2.0):
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "SUSPICIOUSLY_SHORT"
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} day(s) is unrealistically short for project with expenditure of {exp:.2f}L. "
                "Verify whether dates represent disbursement rather than physical execution."
            )
            continue

        # Check 5: Extreme prolonged duration
        if duration > extreme_duration_days_threshold:
            years = duration / 365.25
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "EXTREME_DURATION"
            res.at[idx, "timeline_flag_reason"] = (
                f"Recorded duration of {int(duration)} days ({years:.1f} years) exceeds the 5-year threshold. "
                "Check for legacy stalled work or administrative reporting lag."
            )
            continue

        # Check 6: Relative duration outlier compared to peer group
        if pd.notna(peer_med) and peer_med > 10 and duration > (peer_med * 4.0):
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "EXTREME_DURATION"
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} days is 4x longer than sector median ({int(peer_med)} days) "
                f"for '{ptype}'. Review milestone progress."
            )
        else:
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} days is within standard range."
            )

    return res
