"""
Objective 4: AI-Based Anomaly Detection using Isolation Forest.

Unsupervised machine learning model evaluating numerical and valid categorical
project features (log expenditure, log sanctioned amount, expenditure-to-sanction ratio,
duration, and sector indicators) to surface multi-attribute outliers without using
identifiers or rule/ground-truth labels.
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def run_isolation_forest_detection(
    df: pd.DataFrame,
    contamination: float = 0.10,
    random_state: int = 42,
    min_samples: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fits and scores an Isolation Forest model on validated numerical & sector features.

    Returns:
    - enriched_df: DataFrame with model outputs:
        - is_ai_anomaly: bool
        - ai_anomaly_score: float (0.0 to 1.0, higher = more anomalous)
        - ai_anomaly_rank: int (1 = highest priority anomaly)
        - ai_flag_reason: str
    - model_metadata: Dictionary with parameters, threshold info, features used, and status.
    """
    res = df.copy()

    res["is_ai_anomaly"] = False
    res["ai_anomaly_score"] = 0.0
    res["ai_anomaly_rank"] = 0
    res["ai_flag_reason"] = ""

    total_rows = len(res)
    if total_rows < min_samples:
        metadata = {
            "status": "DISABLED",
            "message": f"Sample size ({total_rows}) is below minimum threshold ({min_samples}). Model disabled.",
            "contamination": contamination,
            "random_state": random_state,
            "features_used": [],
        }
        res["ai_flag_reason"] = "AI model disabled: dataset too small for reliable unsupervised scoring."
        return res, metadata

    # Build validated feature matrix (explicitly excluding project_id, work_name, and flag labels)
    feature_cols: List[str] = []
    X_dict: Dict[str, np.ndarray] = {}

    # Feature 1: Log Expenditure
    if "expenditure" in res.columns and res["expenditure"].notna().sum() >= 3:
        exp_num = pd.to_numeric(res["expenditure"], errors="coerce")
        exp_med = exp_num.median()
        fill_exp = float(exp_med) if pd.notna(exp_med) else 0.0
        exp_clean = exp_num.fillna(fill_exp).clip(lower=0.0)
        if exp_clean.nunique() > 1:
            X_dict["log_expenditure"] = np.log1p(exp_clean.to_numpy(dtype=float))
            feature_cols.append("log_expenditure")

    # Feature 2: Log Sanctioned Amount (when available & non-constant)
    if "sanctioned_amount" in res.columns and res["sanctioned_amount"].notna().sum() >= 3:
        sanc_num = pd.to_numeric(res["sanctioned_amount"], errors="coerce")
        sanc_med = sanc_num.median()
        fill_sanc = float(sanc_med) if pd.notna(sanc_med) else 0.0
        sanc_clean = sanc_num.fillna(fill_sanc).clip(lower=0.0)
        if sanc_clean.nunique() > 1:
            X_dict["log_sanctioned_amount"] = np.log1p(sanc_clean.to_numpy(dtype=float))
            feature_cols.append("log_sanctioned_amount")

    # Feature 3: Expenditure-to-Sanction Ratio
    if "cost_ratio" in res.columns and res["cost_ratio"].notna().sum() >= 3:
        ratio_num = pd.to_numeric(res["cost_ratio"], errors="coerce")
        ratio_med = ratio_num.median()
        fill_ratio = float(ratio_med) if pd.notna(ratio_med) else 1.0
        ratio_clean = ratio_num.fillna(fill_ratio).clip(lower=0.0, upper=20.0)
        if ratio_clean.nunique() > 1:
            X_dict["cost_ratio"] = ratio_clean.to_numpy(dtype=float)
            feature_cols.append("cost_ratio")

    # Feature 4: Project Duration (impute ONLY missing NaNs; preserve negative errors)
    if "duration_days" in res.columns and res["duration_days"].notna().sum() >= 3:
        dur_num = pd.to_numeric(res["duration_days"], errors="coerce")
        valid_pos = dur_num[dur_num >= 0]
        dur_med = float(valid_pos.median()) if len(valid_pos) > 0 else 90.0
        dur_clean = dur_num.fillna(dur_med)
        if dur_clean.nunique() > 1:
            X_dict["duration_days_clean"] = dur_clean.to_numpy(dtype=float)
            feature_cols.append("duration_days_clean")

    # Feature 5: Bounded One-Hot Sector Encoding (avoids rarity bias of frequency encoding)
    if "project_type" in res.columns:
        sector_series = res["project_type"].fillna("Unspecified Sector").astype(str).str.strip()
        sector_counts = sector_series.value_counts()
        eligible_sectors = [
            sec for sec, cnt in sector_counts.items()
            if cnt >= 2 and sec.lower() not in ("", "unspecified sector", "general sector")
        ]
        if len(eligible_sectors) > 1:
            for sec in sorted(eligible_sectors)[:8]:
                col_name = "sector_" + "".join(ch if ch.isalnum() else "_" for ch in sec.lower()).strip("_")
                X_dict[col_name] = (sector_series == sec).astype(float).to_numpy()
                feature_cols.append(col_name)

    if not feature_cols:
        metadata = {
            "status": "DISABLED",
            "message": "No usable non-constant numeric or categorical features available.",
            "contamination": contamination,
            "random_state": random_state,
            "features_used": [],
        }
        res["ai_flag_reason"] = "AI model disabled: insufficient feature variance across records."
        return res, metadata

    # Assemble, sanitize, and standardize matrix
    X = np.column_stack([X_dict[f] for f in feature_cols])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
    )
    predictions = iso_forest.fit_predict(X_scaled)  # -1 = anomaly, 1 = unflagged
    raw_scores = iso_forest.decision_function(X_scaled)

    # Normalize score so 1.0 = highest anomaly score, 0.0 = lowest (screening metric, not probability)
    min_score, max_score = float(raw_scores.min()), float(raw_scores.max())
    score_range = max_score - min_score if max_score > min_score else 1.0
    normalized_anomaly_scores = (max_score - raw_scores) / score_range

    res["ai_anomaly_score"] = np.round(normalized_anomaly_scores, 4)
    res["is_ai_anomaly"] = predictions == -1

    ranked_indices = np.argsort(-normalized_anomaly_scores)
    ranks = np.empty_like(ranked_indices)
    ranks[ranked_indices] = np.arange(1, len(ranked_indices) + 1)
    res["ai_anomaly_rank"] = ranks

    flagged_norm_scores = normalized_anomaly_scores[predictions == -1]
    score_cutoff = float(flagged_norm_scores.min()) if len(flagged_norm_scores) > 0 else 1.0

    # Generate evidence-grounded, non-causal explanations using standardized deviations
    row_labels = list(res.index)
    for pos, idx in enumerate(row_labels):
        is_anom = bool(res.at[idx, "is_ai_anomaly"])
        score = float(res.at[idx, "ai_anomaly_score"])
        rank = int(res.at[idx, "ai_anomaly_rank"])

        if is_anom:
            z_vals = X_scaled[pos]
            deviations = [
                (abs(float(z_vals[j])), feature_cols[j], float(z_vals[j]))
                for j in range(len(feature_cols))
                if not feature_cols[j].startswith("sector_") and abs(float(z_vals[j])) >= 1.5
            ]
            deviations.sort(reverse=True)
            if deviations:
                dev_text = ", ".join(f"{fname} (z={z:+.2f})" for _, fname, z in deviations[:3])
                detail = f"Elevated standardized feature deviations: {dev_text}."
            else:
                detail = "Joint multi-feature profile ranked within configured contamination cutoff."

            res.at[idx, "ai_flag_reason"] = (
                f"Flagged by Isolation Forest (Score: {score:.3f} >= {score_cutoff:.3f}, Rank #{rank}). "
                f"{detail} Screening indicator only; requires human review."
            )
        else:
            res.at[idx, "ai_flag_reason"] = (
                f"Unflagged by Isolation Forest (Score: {score:.3f}, Rank #{rank}; contamination cutoff {contamination:.0%})."
            )

    metadata = {
        "status": "ACTIVE",
        "contamination": contamination,
        "score_cutoff": round(score_cutoff, 4),
        "random_state": random_state,
        "n_estimators": 100,
        "features_used": feature_cols,
        "total_evaluated": total_rows,
        "anomalies_detected": int((predictions == -1).sum()),
    }

    return res, metadata
