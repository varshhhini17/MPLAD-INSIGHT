"""
Objective 1: Unusual Project Cost / Expenditure Detection.

Identifies expenditure outliers compared against peer groups (district & project type)
using robust statistical thresholds (IQR / MAD / Percentiles), suppressing false alarms
when comparison baselines are insufficient.
"""

from __future__ import annotations
from typing import Any, Dict, List
import numpy as np
import pandas as pd


def detect_cost_anomalies(
    df: pd.DataFrame,
    min_peer_group_size: int = 4,
    high_cost_iqr_multiplier: float = 1.5,
    extreme_ratio_threshold: float = 2.5,
) -> pd.DataFrame:
    """
    Evaluates projects for expenditure anomalies within peer groups.

    Returns a copy of the dataframe with added columns:
    - is_cost_anomaly: bool
    - cost_flag_type: 'HIGH_OUTLIER' | 'LOW_OUTLIER' | 'NEGATIVE_ZERO' | 'NONE'
    - cost_peer_group: str
    - cost_peer_size: int
    - cost_peer_median: float
    - cost_flag_reason: str
    """
    res = df.copy()

    # Initialize columns
    res["is_cost_anomaly"] = False
    res["cost_flag_type"] = "NONE"
    res["cost_peer_group"] = res.get("peer_group_key", "General")
    res["cost_peer_size"] = 0
    res["cost_peer_median"] = np.nan
    res["cost_flag_reason"] = ""

    # Group by peer group to calculate baseline statistics
    # Fallback to project_type if peer_group_key has too few items
    peer_stats: Dict[str, Dict[str, Any]] = {}
    grouped = res.groupby("cost_peer_group")

    for group_name, group_data in grouped:
        valid_exp = group_data["expenditure"].dropna()
        valid_exp = valid_exp[valid_exp > 0]  # Only consider positive for normal distribution
        count = len(valid_exp)

        if count >= min_peer_group_size:
            q25 = float(np.percentile(valid_exp, 25))
            median = float(np.median(valid_exp))
            q75 = float(np.percentile(valid_exp, 75))
            iqr = q75 - q25
            upper_threshold = q75 + (high_cost_iqr_multiplier * iqr)
            lower_threshold = max(0.0, q25 - (high_cost_iqr_multiplier * iqr))
            p95 = float(np.percentile(valid_exp, 95))

            peer_stats[group_name] = {
                "count": count,
                "median": median,
                "q25": q25,
                "q75": q75,
                "upper_threshold": max(upper_threshold, median * extreme_ratio_threshold),
                "lower_threshold": lower_threshold,
                "p95": p95,
            }
        else:
            peer_stats[group_name] = {
                "count": count,
                "median": float(valid_exp.median()) if count > 0 else np.nan,
                "insufficient_data": True,
            }

    # Evaluate each row
    for idx, row in res.iterrows():
        exp = row.get("expenditure")
        group_name = row.get("cost_peer_group", "General")
        stats = peer_stats.get(group_name, {})
        peer_size = stats.get("count", 0)

        res.at[idx, "cost_peer_size"] = peer_size
        res.at[idx, "cost_peer_median"] = stats.get("median", np.nan)

        # Check negative or zero
        if pd.isna(exp):
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "MISSING_DATA"
            res.at[idx, "cost_flag_reason"] = "Expenditure value is missing; cannot establish cost compliance."
            continue

        if exp <= 0:
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "NEGATIVE_ZERO"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure is recorded as {exp:.2f}. Zero or negative recorded expenditure warrants administrative verification."
            )
            continue

        if stats.get("insufficient_data", False) or peer_size < min_peer_group_size:
            res.at[idx, "cost_flag_reason"] = (
                f"Peer group '{group_name}' has only {peer_size} records. Insufficient baseline to reliably flag expenditure."
            )
            continue

        median_val = stats["median"]
        upper_limit = stats["upper_threshold"]
        lower_limit = stats["lower_threshold"]

        if exp > upper_limit:
            ratio = exp / median_val if median_val > 0 else 0
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "HIGH_OUTLIER"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure of {exp:.2f} is {ratio:.1f}x the peer median ({median_val:.2f}) "
                f"for group '{group_name}' (n={peer_size}, baseline cap={upper_limit:.2f})."
            )
        elif lower_limit > 0 and exp < lower_limit and (exp / median_val < 0.15):
            ratio = (exp / median_val) if median_val > 0 else 0
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "LOW_OUTLIER"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure of {exp:.2f} is unusually low ({ratio:.1%} of peer median {median_val:.2f}) "
                f"for group '{group_name}' (n={peer_size}). Check for partial disbursement or incomplete records."
            )
        else:
            res.at[idx, "cost_flag_reason"] = (
                f"Normal within peer group '{group_name}' (expenditure {exp:.2f} vs median {median_val:.2f}, n={peer_size})."
            )

    return res
