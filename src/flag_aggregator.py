"""
Flag Aggregator and Review State Module for MPLAD-Insight.

Unifies flags and explanations across Objectives 1, 2, 3, and 4,
attributing each flag to its originating detector, and manages
human review workflow statuses.
"""

from __future__ import annotations
from typing import Any, Dict, List
import pandas as pd

REVIEW_STATUSES = [
    "New",
    "Reviewing",
    "Confirmed data issue",
    "Not an issue",
    "Follow-up required",
]


def aggregate_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges flags from O1, O2, O3, and O4 into unified review attributes:
    - has_any_flag: bool
    - total_flags_count: int
    - active_detectors: str (e.g. 'O1 (Cost), O4 (AI)')
    - unified_flag_summary: str
    - review_status: str (New, Reviewing, Confirmed data issue, etc.)
    """
    res = df.copy()

    has_any = []
    total_counts = []
    detectors_list = []
    summaries = []
    review_status_init = []

    for idx, row in res.iterrows():
        active = []
        reasons = []

        # Check O1: Cost
        if row.get("is_cost_anomaly", False):
            active.append("O1 (Cost Outlier)")
            r = row.get("cost_flag_reason", "")
            if r:
                reasons.append(f"[O1 Cost]: {r}")

        # Check O2: Duplicates
        if row.get("is_duplicate_flag", False):
            active.append("O2 (Duplicate Work)")
            r = row.get("duplicate_reason", "")
            if r:
                reasons.append(f"[O2 Duplicate]: {r}")

        # Check O3: Timeline
        if row.get("is_timeline_anomaly", False):
            active.append("O3 (Timeline Anomaly)")
            r = row.get("timeline_flag_reason", "")
            if r:
                reasons.append(f"[O3 Timeline]: {r}")

        # Check O4: AI
        if row.get("is_ai_anomaly", False):
            active.append("O4 (AI Isolation Forest)")
            r = row.get("ai_flag_reason", "")
            if r:
                reasons.append(f"[O4 AI Model]: {r}")

        count = len(active)
        is_flagged = count > 0

        has_any.append(is_flagged)
        total_counts.append(count)
        detectors_list.append(", ".join(active) if active else "None")
        summaries.append(" | ".join(reasons) if reasons else "Compliant / No flags")

        # Initial review status
        if "review_status" in row and pd.notna(row["review_status"]) and row["review_status"] in REVIEW_STATUSES:
            review_status_init.append(row["review_status"])
        else:
            review_status_init.append("New" if is_flagged else "Not an issue")

    res["has_any_flag"] = has_any
    res["total_flags_count"] = total_counts
    res["active_detectors"] = detectors_list
    res["unified_flag_summary"] = summaries
    res["review_status"] = review_status_init

    return res


def get_detection_summary_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates high-level portfolio KPI summary metrics."""
    total = len(df)
    flagged = int(df["has_any_flag"].sum()) if "has_any_flag" in df.columns else 0

    return {
        "total_records": total,
        "total_flagged_records": flagged,
        "flagged_percentage": (flagged / total * 100) if total > 0 else 0.0,
        "o1_cost_flags": int(df["is_cost_anomaly"].sum()) if "is_cost_anomaly" in df.columns else 0,
        "o2_duplicate_flags": int(df["is_duplicate_flag"].sum()) if "is_duplicate_flag" in df.columns else 0,
        "o3_timeline_flags": int(df["is_timeline_anomaly"].sum()) if "is_timeline_anomaly" in df.columns else 0,
        "o4_ai_flags": int(df["is_ai_anomaly"].sum()) if "is_ai_anomaly" in df.columns else 0,
        "multi_flag_records": int((df["total_flags_count"] >= 2).sum()) if "total_flags_count" in df.columns else 0,
    }
