"""
Feature Engineering Module for MPLAD-Insight.

Computes derived numerical, temporal, and categorical baseline features
required for the rule-based and AI anomaly detection objectives.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches cleaned dataframe with derived analytical features:
    - duration_days: Calendar duration in days (can be negative if invalid).
    - peer_group_key: Combined district and project category baseline group.
    - cost_ratio: expenditure / sanctioned_amount (if available).
    - cost_difference: expenditure - sanctioned_amount.
    - log_expenditure: Log-transformed expenditure for machine learning.
    """
    feat_df = df.copy()

    # 1. Timeline Duration Feature
    if "start_date_parsed" in feat_df.columns and "completion_date_parsed" in feat_df.columns:
        feat_df["duration_days"] = (
            feat_df["completion_date_parsed"] - feat_df["start_date_parsed"]
        ).dt.days
    else:
        feat_df["duration_days"] = np.nan

    # 2. Peer Group Baseline Key
    # If district or project_type are missing, fallback gracefully
    if "district" in feat_df.columns:
        dist = feat_df["district"].fillna("General District").astype(str).str.strip()
    else:
        dist = pd.Series(["General District"] * len(feat_df), index=feat_df.index)

    if "project_type" in feat_df.columns:
        ptype = feat_df["project_type"].fillna("General Sector").astype(str).str.strip()
    else:
        ptype = pd.Series(["General Sector"] * len(feat_df), index=feat_df.index)

    feat_df["peer_group_key"] = dist + " :: " + ptype

    # 3. Cost Relations (if sanctioned_amount is present)
    if "sanctioned_amount" in feat_df.columns and "expenditure" in feat_df.columns:
        # Avoid division by zero
        sanctioned_valid = feat_df["sanctioned_amount"].replace(0, np.nan)
        feat_df["cost_ratio"] = feat_df["expenditure"] / sanctioned_valid
        feat_df["cost_difference"] = feat_df["expenditure"] - feat_df["sanctioned_amount"]
    else:
        feat_df["cost_ratio"] = np.nan
        feat_df["cost_difference"] = np.nan

    # 4. Log Transforms for ML
    if "expenditure" in feat_df.columns:
        safe_exp = feat_df["expenditure"].fillna(0).clip(lower=0)
        feat_df["log_expenditure"] = np.log1p(safe_exp)
    else:
        feat_df["log_expenditure"] = 0.0

    return feat_df
