"""
Objective 1: Unusual Project Cost / Expenditure Detection.

Identifies expenditure outliers compared against peer groups (district & project type,
falling back to project category when district-level sample size is insufficient)
using robust statistical thresholds (IQR & median ratios), respecting ongoing project status
and retaining sanctioned vs expenditure comparison as a supplementary financial check.
"""

from __future__ import annotations
from typing import Any, Dict
import numpy as np
import pandas as pd

ONGOING_STATUSES = {
    "in progress",
    "ongoing",
    "sanctioned",
    "not started",
    "under execution",
    "approved",
}


def _compute_group_stats(
    valid_exp: pd.Series,
    min_peer_group_size: int,
    high_cost_iqr_multiplier: float,
    extreme_ratio_threshold: float,
) -> Dict[str, Any]:
    """Computes robust IQR & median statistics for a positive-expenditure peer series."""
    count = len(valid_exp)
    if count >= min_peer_group_size:
        q25 = float(np.percentile(valid_exp, 25))
        median = float(np.median(valid_exp))
        q75 = float(np.percentile(valid_exp, 75))
        iqr = q75 - q25
        upper_threshold = q75 + (high_cost_iqr_multiplier * iqr)
        lower_threshold = max(0.0, q25 - (high_cost_iqr_multiplier * iqr))
        p95 = float(np.percentile(valid_exp, 95))
        return {
            "count": count,
            "median": median,
            "q25": q25,
            "q75": q75,
            "upper_threshold": max(upper_threshold, median * extreme_ratio_threshold),
            "lower_threshold": lower_threshold,
            "p95": p95,
            "insufficient_data": False,
        }
    return {
        "count": count,
        "median": float(valid_exp.median()) if count > 0 else np.nan,
        "insufficient_data": True,
    }


def _sanction_supplementary_note(exp: Any, sanctioned: Any) -> tuple[str, str]:
    """Generates a supplementary expenditure-vs-sanctioned check status and note."""
    if pd.isna(exp) or pd.isna(sanctioned):
        return "Not Available", ""
    try:
        exp_val = float(exp)
        sanc_val = float(sanctioned)
    except (ValueError, TypeError):
        return "Not Available", ""
    if sanc_val <= 0:
        return "Not Available", ""

    ratio = exp_val / sanc_val
    if exp_val > sanc_val * 1.05:
        over_pct = (ratio - 1.0) * 100.0
        return (
            "Over Sanction",
            f" Supplementary check: expenditure ({exp_val:.2f}) exceeds sanctioned amount ({sanc_val:.2f}) by {over_pct:.1f}%.",
        )
    return (
        "Within Sanction",
        f" Supplementary check: {ratio:.0%} of sanctioned amount ({sanc_val:.2f}).",
    )


def detect_cost_anomalies(
    df: pd.DataFrame,
    min_peer_group_size: int = 4,
    high_cost_iqr_multiplier: float = 1.5,
    extreme_ratio_threshold: float = 2.5,
) -> pd.DataFrame:
    """
    Evaluates projects for expenditure anomalies within category & location peer groups.

    Returns a copy of the dataframe with added columns:
    - is_cost_anomaly: bool
    - cost_flag_type: 'HIGH_OUTLIER' | 'LOW_OUTLIER' | 'NEGATIVE_ZERO' | 'MISSING_DATA' | 'NONE'
    - cost_peer_group: str
    - cost_peer_size: int
    - cost_peer_median: float
    - cost_sanction_status: str ('Over Sanction' | 'Within Sanction' | 'Not Available')
    - cost_flag_reason: str
    """
    res = df.copy()

    res["is_cost_anomaly"] = False
    res["cost_flag_type"] = "NONE"
    res["cost_peer_group"] = res["peer_group_key"] if "peer_group_key" in res.columns else "General"
    res["cost_peer_size"] = 0
    res["cost_peer_median"] = np.nan
    res["cost_sanction_status"] = "Not Available"
    res["cost_flag_reason"] = ""

    # 1. Primary Peer Group Stats (District :: Project Type)
    peer_stats: Dict[str, Dict[str, Any]] = {}
    for group_name, group_data in res.groupby("cost_peer_group"):
        valid_exp = group_data["expenditure"].dropna()
        valid_exp = valid_exp[valid_exp > 0]
        peer_stats[str(group_name)] = _compute_group_stats(
            valid_exp, min_peer_group_size, high_cost_iqr_multiplier, extreme_ratio_threshold
        )

    # 2. Category-Level Fallback Stats (Project Type across districts when district+category < min_peer_group_size)
    category_stats: Dict[str, Dict[str, Any]] = {}
    if "project_type" in res.columns:
        for ptype_name, ptype_data in res.groupby("project_type"):
            ptype_str = str(ptype_name).strip()
            if ptype_str.lower() in ("", "unspecified sector", "general sector", "nan"):
                continue
            valid_exp = ptype_data["expenditure"].dropna()
            valid_exp = valid_exp[valid_exp > 0]
            category_stats[ptype_str] = _compute_group_stats(
                valid_exp, min_peer_group_size, high_cost_iqr_multiplier, extreme_ratio_threshold
            )

    # 3. Evaluate each record
    for idx, row in res.iterrows():
        exp = row.get("expenditure")
        sanctioned = row.get("sanctioned_amount")
        status_raw = str(row.get("status", "")).strip()
        status_lower = status_raw.lower()
        is_ongoing = status_lower in ONGOING_STATUSES

        sanc_status, sanc_note = _sanction_supplementary_note(exp, sanctioned)
        res.at[idx, "cost_sanction_status"] = sanc_status

        group_name = str(row.get("cost_peer_group", "General"))
        stats = peer_stats.get(group_name, {"count": 0, "insufficient_data": True})
        effective_group_name = group_name

        # Fallback to category-level baseline only when district+category lacks sample size
        if stats.get("insufficient_data", False) and "project_type" in res.columns:
            ptype_key = str(row.get("project_type", "")).strip()
            cat_stat = category_stats.get(ptype_key)
            if cat_stat and not cat_stat.get("insufficient_data", False):
                stats = cat_stat
                effective_group_name = f"Category: {ptype_key}"
                res.at[idx, "cost_peer_group"] = effective_group_name

        peer_size = int(stats.get("count", 0))
        res.at[idx, "cost_peer_size"] = peer_size
        res.at[idx, "cost_peer_median"] = stats.get("median", np.nan)

        if pd.isna(exp):
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "MISSING_DATA"
            res.at[idx, "cost_flag_reason"] = (
                "Expenditure value is missing; cannot establish cost compliance." + sanc_note
            )
            continue

        if exp < 0:
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "NEGATIVE_ZERO"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure is recorded as {exp:.2f}. Negative expenditure warrants verification." + sanc_note
            )
            continue

        if exp == 0:
            if is_ongoing:
                res.at[idx, "cost_flag_reason"] = (
                    f"Zero expenditure on ongoing/non-completed work (status '{status_raw}') is not automatically flagged."
                    + sanc_note
                )
            else:
                res.at[idx, "is_cost_anomaly"] = True
                res.at[idx, "cost_flag_type"] = "NEGATIVE_ZERO"
                res.at[idx, "cost_flag_reason"] = (
                    f"Expenditure is recorded as 0.00 on status '{status_raw or 'Unknown'}'; verify disbursement."
                    + sanc_note
                )
            continue

        if stats.get("insufficient_data", False) or peer_size < min_peer_group_size:
            res.at[idx, "cost_flag_reason"] = (
                f"Peer group '{effective_group_name}' has only {peer_size} records. "
                "Insufficient baseline to reliably flag expenditure." + sanc_note
            )
            continue

        median_val = float(stats["median"])
        q25 = float(stats["q25"])
        upper_limit = float(stats["upper_threshold"])
        lower_limit = float(stats["lower_threshold"])

        if exp > upper_limit:
            ratio = exp / median_val if median_val > 0 else 0.0
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "HIGH_OUTLIER"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure of {exp:.2f} is {ratio:.1f}x the peer median ({median_val:.2f}) "
                f"for group '{effective_group_name}' (n={peer_size}, baseline cap={upper_limit:.2f})."
                + sanc_note
            )
        elif not is_ongoing and median_val > 0 and (
            (lower_limit > 0 and exp < lower_limit and (exp / median_val < 0.20))
            or (lower_limit == 0 and exp < median_val * 0.15 and exp < q25)
        ):
            ratio = exp / median_val
            res.at[idx, "is_cost_anomaly"] = True
            res.at[idx, "cost_flag_type"] = "LOW_OUTLIER"
            res.at[idx, "cost_flag_reason"] = (
                f"Expenditure of {exp:.2f} is unusually low ({ratio:.1%} of peer median {median_val:.2f}) "
                f"for group '{effective_group_name}' (n={peer_size}). Check for partial disbursement or incomplete records."
                + sanc_note
            )
        elif is_ongoing and median_val > 0 and (exp / median_val < 0.15):
            res.at[idx, "cost_flag_reason"] = (
                f"Low partial expenditure ({exp:.2f} vs peer median {median_val:.2f}) on ongoing work "
                f"(status '{status_raw}') is not flagged as an anomaly." + sanc_note
            )
        else:
            res.at[idx, "cost_flag_reason"] = (
                f"Within expected peer range for '{effective_group_name}' (expenditure {exp:.2f} vs median {median_val:.2f}, n={peer_size})."
                + sanc_note
            )

    return res
