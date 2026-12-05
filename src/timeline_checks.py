"""
Objective 3: Project Timeline Anomaly Detection.

Identifies:
1. Invalid/unparseable date formats preserved in raw inputs.
2. Status vs date inconsistencies (e.g. 'Completed' missing dates, or 'In Progress' having completion date).
3. Chronological sequencing errors (completion date preceding start date).
4. Unusually short durations (<= 1 day for non-trivial expenditure > 2L).
5. Extreme prolonged durations (> 5 years or > 4x category median duration).
Never flags ongoing projects solely for missing completion dates, and never claims missed deadlines
unless an expected deadline exists.
"""

from __future__ import annotations
from typing import Any, Dict
import numpy as np
import pandas as pd

COMPLETED_STATUSES = {"completed", "finished", "closed"}
ONGOING_STATUSES = {"in progress", "ongoing", "sanctioned", "not started", "under execution", "approved"}


def _is_nonempty_raw(val: Any) -> bool:
    if val is None or pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s not in ("", "none", "nan", "nat", "null")


def detect_timeline_anomalies(
    df: pd.DataFrame,
    min_peer_group_size: int = 4,
    extreme_duration_days_threshold: int = 1825,  # 5 years
) -> pd.DataFrame:
    """
    Evaluates projects for invalid date formats, status/date mismatches, and duration anomalies.

    Returns enriched dataframe with:
    - is_timeline_anomaly: bool
    - timeline_flag_type: 'INVALID_DATE_FORMAT' | 'STATUS_DATE_MISMATCH' | 'MISSING_DATE_COMPLETED'
                          | 'COMPLETION_BEFORE_START' | 'SUSPICIOUSLY_SHORT' | 'EXTREME_DURATION' | 'NONE'
    - timeline_flag_reason: str
    - timeline_peer_median_days: float
    """
    res = df.copy()

    res["is_timeline_anomaly"] = False
    res["timeline_flag_type"] = "NONE"
    res["timeline_flag_reason"] = ""
    res["timeline_peer_median_days"] = np.nan

    # Calculate category duration medians for valid non-negative durations
    peer_medians: Dict[str, float] = {}
    if "duration_days" in res.columns and "project_type" in res.columns:
        valid_durations = res[(res["duration_days"].notna()) & (res["duration_days"] >= 0)]
        for ptype, gdata in valid_durations.groupby("project_type"):
            ptype_str = str(ptype).strip()
            if ptype_str.lower() not in ("", "unspecified sector", "general sector") and len(gdata) >= min_peer_group_size:
                peer_medians[ptype_str] = float(gdata["duration_days"].median())

    for idx, row in res.iterrows():
        s_date = row.get("start_date_parsed")
        c_date = row.get("completion_date_parsed")
        s_raw = row.get("start_date_raw", row.get("start_date"))
        c_raw = row.get("completion_date_raw", row.get("completion_date"))
        duration = row.get("duration_days")
        status_raw = str(row.get("status", "")).strip()
        status_str = status_raw.lower()
        ptype = str(row.get("project_type", "General Sector")).strip()

        peer_med = peer_medians.get(ptype, np.nan)
        res.at[idx, "timeline_peer_median_days"] = peer_med

        # Check 1: Unparseable / invalid raw date strings
        invalid_start = _is_nonempty_raw(s_raw) and pd.isna(s_date)
        invalid_comp = _is_nonempty_raw(c_raw) and pd.isna(c_date)
        if invalid_start or invalid_comp:
            bad_parts = []
            if invalid_start:
                bad_parts.append(f"start_date='{s_raw}'")
            if invalid_comp:
                bad_parts.append(f"completion_date='{c_raw}'")
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "INVALID_DATE_FORMAT"
            res.at[idx, "timeline_flag_reason"] = (
                f"Invalid or unparseable date format detected ({', '.join(bad_parts)})."
            )
            continue

        # Check 2: Status vs date inconsistencies
        if status_str in COMPLETED_STATUSES and (pd.isna(c_date) or pd.isna(s_date)):
            missing_field = "completion date" if pd.isna(c_date) else "start date"
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "MISSING_DATE_COMPLETED"
            res.at[idx, "timeline_flag_reason"] = (
                f"Project marked as '{status_raw}' but lacks a valid recorded {missing_field}."
            )
            continue

        if status_str in ONGOING_STATUSES and pd.notna(c_date):
            c_fmt = c_date.strftime("%Y-%m-%d")
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "STATUS_DATE_MISMATCH"
            res.at[idx, "timeline_flag_reason"] = (
                f"Status is recorded as '{status_raw}', yet a completion date ({c_fmt}) is present."
            )
            continue

        # Check 3: Dates missing for ongoing/incomplete records
        if pd.isna(s_date) or pd.isna(c_date) or pd.isna(duration):
            if status_str in ONGOING_STATUSES:
                res.at[idx, "timeline_flag_reason"] = (
                    f"Ongoing/non-completed work (status '{status_raw}'); missing completion date is not flagged."
                )
            else:
                res.at[idx, "timeline_flag_reason"] = "Insufficient date data to calculate timeline duration."
            continue

        # Check 4: Completion before start date
        if duration < 0:
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "COMPLETION_BEFORE_START"
            s_str = s_date.strftime("%Y-%m-%d")
            c_str = c_date.strftime("%Y-%m-%d")
            res.at[idx, "timeline_flag_reason"] = (
                f"Invalid date chronology: completion date ({c_str}) precedes start date ({s_str}) by {abs(int(duration))} days."
            )
            continue

        # Check 5: Suspiciously short duration for non-trivial spend
        exp = row.get("expenditure", 0)
        if duration <= 1 and pd.notna(exp) and float(exp) > 2.0:
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "SUSPICIOUSLY_SHORT"
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} day(s) is unusually short for recorded expenditure of {float(exp):.2f}L. "
                "Verify whether recorded dates reflect payment disbursement rather than execution period."
            )
            continue

        # Check 6: Extreme prolonged duration
        if duration > extreme_duration_days_threshold:
            years = duration / 365.25
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "EXTREME_DURATION"
            res.at[idx, "timeline_flag_reason"] = (
                f"Recorded duration of {int(duration)} days ({years:.1f} years) exceeds the {extreme_duration_days_threshold}-day benchmark range."
            )
            continue

        # Check 7: Category-relative prolonged duration outlier
        if pd.notna(peer_med) and peer_med > 10 and duration > (peer_med * 4.0):
            res.at[idx, "is_timeline_anomaly"] = True
            res.at[idx, "timeline_flag_type"] = "EXTREME_DURATION"
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} days exceeds 4x the sector median ({int(peer_med)} days) for '{ptype}'."
            )
        else:
            res.at[idx, "timeline_flag_reason"] = (
                f"Duration of {int(duration)} days falls within expected category range."
            )

    return res
