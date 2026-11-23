"""
Reporting and Export Module for MPLAD-Insight.

Formats review lists, summary statistics, and audit reports for download.
Preserves original source fields while appending objective findings.
"""

from __future__ import annotations
import datetime
from typing import Any, Dict
import pandas as pd


def prepare_export_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Prepares clean review export preserving original data alongside findings."""
    export_cols = [
        "project_id",
        "work_name",
        "district",
        "locality",
        "project_type",
        "sanctioned_amount",
        "expenditure",
        "start_date",
        "completion_date",
        "status",
        "has_any_flag",
        "active_detectors",
        "unified_flag_summary",
        "review_status",
        "is_cost_anomaly",
        "cost_flag_reason",
        "is_duplicate_flag",
        "duplicate_reason",
        "is_timeline_anomaly",
        "timeline_flag_reason",
        "is_ai_anomaly",
        "ai_anomaly_score",
        "ai_flag_reason",
        "source_name",
        "is_synthetic",
    ]
    # Filter to columns that exist
    available = [c for c in export_cols if c in df.columns]
    return df[available].copy()


def generate_audit_summary_report(
    summary_metrics: Dict[str, Any],
    qa_report: Dict[str, Any],
    model_metadata: Dict[str, Any],
    source_name: str,
    is_synthetic: bool,
) -> str:
    """Generates a structured textual review report for transparency."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""# MPLAD-Insight Audit & Anomaly Review Report
Generated at: {timestamp}
Dataset Provenance: {source_name} (Synthetic Demo: {is_synthetic})

---

## 1. Executive Summary
- Total Project Records Evaluated: {summary_metrics.get('total_records', 0)}
- Records Flagged for Human Review: {summary_metrics.get('total_flagged_records', 0)} ({summary_metrics.get('flagged_percentage', 0.0):.1f}%)
- Multi-Objective Anomalies (>= 2 Flags): {summary_metrics.get('multi_flag_records', 0)}

---

## 2. Objective Breakdown
- Objective 1 (Cost / Expenditure Outliers): {summary_metrics.get('o1_cost_flags', 0)} records flagged
- Objective 2 (Duplicate / Candidate Projects): {summary_metrics.get('o2_duplicate_flags', 0)} records flagged
- Objective 3 (Timeline & Chronology Anomalies): {summary_metrics.get('o3_timeline_flags', 0)} records flagged
- Objective 4 (AI Isolation Forest Outliers): {summary_metrics.get('o4_ai_flags', 0)} records flagged

---

## 3. Data Quality & Preprocessing Checks
- Duplicate Project IDs: {qa_report.get('duplicate_id_count', 0)}
- Missing / Non-numeric Expenditure: {qa_report.get('missing_expenditure_count', 0)}
- Negative / Zero Expenditure: {qa_report.get('negative_expenditure_count', 0)}
- Missing Start Dates: {qa_report.get('missing_start_dates', 0)}
- Missing Completion Dates: {qa_report.get('missing_completion_dates', 0)}

---

## 4. Machine Learning Model Configuration
- Algorithm: scikit-learn IsolationForest
- Status: {model_metadata.get('status', 'N/A')}
- Contamination Rate: {model_metadata.get('contamination', 'N/A')}
- Random Seed: {model_metadata.get('random_state', 'N/A')}
- Features Used: {', '.join(model_metadata.get('features_used', []))}

---

## 5. Non-Fraud & Legal Disclaimer
Flagged records indicate statistical anomalies, data collection discrepancies, or candidate duplicates
requiring administrative verification. An anomaly flag does NOT constitute evidence or proof of corruption,
fraud, or legal non-compliance.
"""
    return report
