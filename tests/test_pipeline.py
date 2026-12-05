"""Integration tests for end-to-end MPLAD-Insight pipeline."""

from pathlib import Path
from src.data_loader import load_csv_data
from src.data_cleaning import clean_and_validate_data
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies
from src.duplicate_checks import detect_duplicate_projects
from src.timeline_checks import detect_timeline_anomalies
from src.anomaly_model import run_isolation_forest_detection
from src.flag_aggregator import aggregate_flags, get_detection_summary_metrics
from src.reporting import prepare_export_dataset, generate_audit_summary_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline_on_synthetic_demo():
    # 1. Load
    raw_df, mapped_df, meta = load_csv_data(PROJECT_ROOT / "data" / "synthetic_demo.csv")
    assert len(raw_df) == 30

    # 2. Clean & Validate
    cleaned_df, qa = clean_and_validate_data(mapped_df)
    assert qa["is_ready_for_o1"] is True

    # 3. Features
    feat_df = compute_derived_features(cleaned_df)

    # 4. Objective 1
    o1_df = detect_cost_anomalies(feat_df)
    assert o1_df["is_cost_anomaly"].sum() > 0

    # 5. Objective 2
    o2_df, candidate_pairs = detect_duplicate_projects(o1_df)
    assert len(candidate_pairs) > 0

    # 6. Objective 3
    o3_df = detect_timeline_anomalies(o2_df)
    assert o3_df["is_timeline_anomaly"].sum() > 0

    # 7. Objective 4
    o4_df, model_meta = run_isolation_forest_detection(o3_df, contamination=0.10, random_state=42)
    assert model_meta["status"] == "ACTIVE"

    # 8. Aggregator
    final_df = aggregate_flags(o4_df)
    summary_metrics = get_detection_summary_metrics(final_df)
    assert summary_metrics["total_flagged_records"] > 0
    assert summary_metrics["o1_cost_flags"] > 0
    assert summary_metrics["o2_duplicate_flags"] > 0
    assert summary_metrics["o3_timeline_flags"] > 0
    assert summary_metrics["o4_ai_flags"] > 0

    # 9. Reporting
    export_df = prepare_export_dataset(final_df)
    assert len(export_df) == 30

    report = generate_audit_summary_report(
        summary_metrics=summary_metrics,
        qa_report=qa,
        model_metadata=model_meta,
        source_name=meta["source_name"],
        is_synthetic=meta["is_synthetic"],
    )
    assert "Executive Summary" in report
    assert "Non-Fraud & Legal Disclaimer" in report
