"""
Objective 4: AI-Based Anomaly Detection using Isolation Forest.

Unsupervised machine learning model that evaluates multi-dimensional combinations
of project features (expenditure, duration, cost variance, sector) to identify
unusual multi-attribute anomalies.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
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
    Fits and scores an Isolation Forest model on numerical and encoded features.

    Returns:
    - enriched_df: DataFrame with model outputs:
        - is_ai_anomaly: bool
        - ai_anomaly_score: float (0.0 to 1.0, higher = more anomalous)
        - ai_anomaly_rank: int (1 = highest priority anomaly)
        - ai_flag_reason: str
    - model_metadata: Dictionary with parameters, features used, and status.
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

    # Build feature matrix
    feature_cols: List[str] = []
    X_dict: Dict[str, np.ndarray] = {}

    # Feature 1: Log Expenditure
    if "expenditure" in res.columns:
        valid_exp = res["expenditure"].fillna(res["expenditure"].median() or 0).clip(lower=0)
        X_dict["log_expenditure"] = np.log1p(valid_exp.to_numpy())
        feature_cols.append("log_expenditure")

    # Feature 2: Project Duration (imputed median for ongoing/missing)
    if "duration_days" in res.columns:
        dur = res["duration_days"].to_numpy().astype(float)
        valid_dur_mask = ~np.isnan(dur) & (dur >= 0)
        dur_median = np.median(dur[valid_dur_mask]) if np.any(valid_dur_mask) else 90.0
        # Impute missing or invalid with median
        imputed_dur = np.where(valid_dur_mask, dur, dur_median)
        X_dict["duration_days_imputed"] = imputed_dur
        feature_cols.append("duration_days_imputed")

    # Feature 3: Cost Ratio (if sanctioned_amount exists)
    if "cost_ratio" in res.columns and res["cost_ratio"].notna().sum() > 3:
        valid_ratio = res["cost_ratio"].fillna(1.0).clip(lower=0.1, upper=10.0)
        X_dict["cost_ratio"] = valid_ratio.to_numpy()
        feature_cols.append("cost_ratio")

    # Feature 4: Categorical Sector Frequency Encoding
    if "project_type" in res.columns:
        freq = res["project_type"].value_counts(normalize=True).to_dict()
        X_dict["project_type_freq"] = res["project_type"].map(freq).fillna(0.0).to_numpy()
        feature_cols.append("project_type_freq")

    if not feature_cols:
        metadata = {
            "status": "DISABLED",
            "message": "No usable numeric or categorical features available.",
            "contamination": contamination,
            "features_used": [],
        }
        return res, metadata

    # Assemble and scale matrix
    X = np.column_stack([X_dict[f] for f in feature_cols])

    # Standard scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit Isolation Forest
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
    )
    predictions = iso_forest.fit_predict(X_scaled)  # -1 for anomalies, 1 for normal
    # Decision function: lower values mean more anomalous
    raw_scores = iso_forest.decision_function(X_scaled)

    # Invert and normalize score so higher = more anomalous (0.0 to 1.0)
    # raw_scores typically range from -0.5 to 0.5
    min_score, max_score = raw_scores.min(), raw_scores.max()
    score_range = max_score - min_score if max_score > min_score else 1.0
    normalized_anomaly_scores = (max_score - raw_scores) / score_range

    res["ai_anomaly_score"] = np.round(normalized_anomaly_scores, 4)
    res["is_ai_anomaly"] = predictions == -1

    # Rank anomalies (1 = most anomalous)
    ranked_indices = np.argsort(-normalized_anomaly_scores)
    ranks = np.empty_like(ranked_indices)
    ranks[ranked_indices] = np.arange(1, len(ranked_indices) + 1)
    res["ai_anomaly_rank"] = ranks

    # Generate explanations
    for idx in range(total_rows):
        is_anom = res.at[idx, "is_ai_anomaly"]
        score = res.at[idx, "ai_anomaly_score"]
        rank = res.at[idx, "ai_anomaly_rank"]
        exp_val = res.at[idx, "expenditure"]
        dur_val = res.at[idx, "duration_days"]

        if is_anom:
            res.at[idx, "ai_flag_reason"] = (
                f"Flagged by Isolation Forest (Anomaly Score: {score:.3f}, Priority Rank #{rank}). "
                f"Multi-feature combination of expenditure ({exp_val:.2f}L) and duration ({dur_val} days) "
                "deviates significantly from reference pattern."
            )
        else:
            res.at[idx, "ai_flag_reason"] = (
                f"Standard multivariate pattern (Score: {score:.3f}, Rank #{rank})."
            )

    metadata = {
        "status": "ACTIVE",
        "contamination": contamination,
        "random_state": random_state,
        "n_estimators": 100,
        "features_used": feature_cols,
        "total_evaluated": total_rows,
        "anomalies_detected": int((predictions == -1).sum()),
    }

    return res, metadata
