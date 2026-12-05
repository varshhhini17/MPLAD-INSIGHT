"""Phase 4 tests: benchmark evaluation, cross-page/report consistency, and custom CSV upload edge cases."""

from __future__ import annotations
import io
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data_loader import load_csv_data
from src.data_cleaning import clean_and_validate_data
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies
from src.duplicate_checks import detect_duplicate_projects
from src.timeline_checks import detect_timeline_anomalies
from src.anomaly_model import run_isolation_forest_detection
from src.flag_aggregator import aggregate_flags, get_detection_summary_metrics
from src.reporting import prepare_export_dataset, generate_audit_summary_report
from src.evaluate import evaluate_benchmark, evaluate_across_seeds
from src.generate_extended_dataset import generate_extended_synthetic_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "src" / "app.py")
PAGES_DIR = PROJECT_ROOT / "src" / "pages"


class _NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def test_benchmark_evaluation_metrics_and_label_separation():
    results = evaluate_benchmark(
        dataset_path=PROJECT_ROOT / "data" / "synthetic_demo.csv",
        ground_truth_path=PROJECT_ROOT / "data" / "synthetic_ground_truth.csv",
        contamination=0.10,
        random_state=42,
    )
    assert results["total_records"] == 30
    assert results["candidate_duplicate_pairs"] == 4
    assert results["model_status"] == "ACTIVE"

    mods = results["modules"]
    assert mods["O1_Cost"]["confusion_matrix"] == [[28, 0], [0, 2]]
    assert mods["O2_Duplicate (Record-Level)"]["confusion_matrix"] == [[25, 0], [0, 5]]
    assert mods["O3_Timeline"]["confusion_matrix"] == [[27, 0], [0, 3]]
    assert mods["O4_IsolationForest"]["confusion_matrix"] == [[26, 0], [1, 3]]
    assert mods["Combined_System"]["confusion_matrix"] == [[20, 0], [0, 10]]
    assert mods["O4_IsolationForest"]["recall"] == 0.75


def test_dashboard_pages_and_exports_counts_match():
    _, mapped_df, meta = load_csv_data(PROJECT_ROOT / "data" / "synthetic_demo.csv", is_synthetic=True)
    cleaned_df, qa = clean_and_validate_data(mapped_df)
    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(o3_df, contamination=0.10, random_state=42)
    final_df = aggregate_flags(o4_df)
    metrics = get_detection_summary_metrics(final_df)

    # Export scope checks
    all_export = prepare_export_dataset(final_df)
    flagged_export = prepare_export_dataset(final_df[final_df["has_any_flag"]])
    assert len(all_export) == metrics["total_records"] == 30
    assert len(flagged_export) == metrics["total_flagged_records"] == 10
    assert int(all_export["is_cost_anomaly"].sum()) == metrics["o1_cost_flags"] == 2
    assert int(all_export["is_duplicate_flag"].sum()) == metrics["o2_duplicate_flags"] == 5
    assert int(all_export["is_timeline_anomaly"].sum()) == metrics["o3_timeline_flags"] == 3
    assert int(all_export["is_ai_anomaly"].sum()) == metrics["o4_ai_flags"] == 3
    assert len(pairs) == 4

    report = generate_audit_summary_report(
        summary_metrics=metrics,
        qa_report=qa,
        model_metadata=model_meta,
        source_name=meta["source_name"],
        is_synthetic=meta["is_synthetic"],
    )
    assert "Total Project Records Inspected: 30" in report
    assert "Unique Records Flagged for Review: 10" in report
    assert "Objective 1 (Cost / Expenditure Outliers): 2" in report
    assert "Objective 2 (Duplicate / Candidate Projects): 5" in report
    assert "Objective 3 (Timeline & Chronology Anomalies): 3" in report
    assert "Objective 4 (AI Isolation Forest Outliers): 3" in report


def test_custom_csv_upload_with_bom_currency_and_missing_fields():
    # Simulates Excel UTF-8 BOM, INR commas/symbols, mixed dates, and missing optional fields
    csv_text = (
        "\ufeffProject Code,Name of Work,Category,District Name,Sanction Amount,Amount Spent,Start Date,Completion Date,Work Status\n"
        "00101,School Roof Repair,Education,Lucknow,\"Rs. 15,00,000\",\"₹ 14,50,000\",15-01-2023,2023-05-20,Completed\n"
        "00102,Solar Light Ward 2,Energy,Lucknow,10.00,,2023-02-01,,In Progress\n"
        "00103,Handpump Installation,Water,Kanpur,5.00,4.80,INVALID_DATE,2023-04-10,Completed\n"
    )
    stream = _NamedBytesIO(csv_text.encode("utf-8"), "custom_excel_export.csv")

    raw_df, mapped_df, meta = load_csv_data(stream, default_source_name="Uploaded CSV", is_synthetic=False)
    assert meta["file_name"] == "custom_excel_export.csv"
    assert meta["is_synthetic"] is False
    assert list(raw_df.columns)[0] == "Project Code"

    cleaned_df, qa = clean_and_validate_data(mapped_df)
    assert cleaned_df.loc[0, "project_id"] == "00101"
    assert cleaned_df.loc[0, "expenditure"] == 1450000.0
    assert cleaned_df.loc[0, "sanctioned_amount"] == 1500000.0
    assert pd.isna(cleaned_df.loc[1, "expenditure"])
    assert qa["missing_expenditure_count"] == 1
    assert qa["malformed_date_count"] == 1

    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(o3_df)
    final_df = aggregate_flags(o4_df)

    # Small upload disables Isolation Forest cleanly, while O3 catches invalid date
    assert model_meta["status"] == "DISABLED"
    assert bool(final_df.loc[2, "is_timeline_anomaly"]) is True
    assert final_df.loc[2, "timeline_flag_type"] == "INVALID_DATE_FORMAT"


def test_streamlit_custom_upload_session_and_missing_data_pages():
    csv_bytes = (
        "project_id,work_name,district,project_type,start_date,status\n"
        "U01,Village Drain Work,Agra,Sanitation,2023-02-01,In Progress\n"
        "U02,Village Drain Work,Agra,Sanitation,2023-02-01,In Progress\n"
    ).encode("utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.session_state["authenticated"] = True
    at.session_state["data_source_mode"] = "Upload Custom CSV"
    at.session_state["uploaded_csv_bytes"] = csv_bytes
    at.session_state["uploaded_csv_name"] = "missing_cost_upload.csv"
    at.session_state["uploaded_is_synthetic"] = False
    at.run()

    assert len(at.exception) == 0
    assert len(at.warning) >= 1  # Readiness warning for missing expenditure & disabled O4
    md_text = "\n".join(m.value for m in at.markdown)
    assert "missing_cost_upload.csv" in md_text
    assert "SYNTHETIC BENCHMARK DATA" not in md_text
    assert ">nan<" not in md_text.lower()

    # Check all subpages handle this partial dataset without crashing or NaN leakage
    for page_name in (
        "1_Project_Records.py",
        "2_Cost_Analysis.py",
        "3_Duplicate_Detection.py",
        "4_Timeline_Analysis.py",
        "5_AI_Anomaly_Explorer.py",
        "6_Reports_Export.py",
    ):
        ap = AppTest.from_file(str(PAGES_DIR / page_name), default_timeout=15)
        for k, v in at.session_state.items():
            ap.session_state[k] = v
        ap.run()
        assert len(ap.exception) == 0, f"{page_name} crashed on missing-cost upload"
        sub_md = "\n".join(m.value for m in ap.markdown)
        assert "missing_cost_upload.csv" in sub_md
        assert ">nan<" not in sub_md.lower()


def test_project_records_view_button_syncs_inspector_and_export_downloads():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["authenticated"] = True
    at.run()
    assert len(at.exception) == 0

    p1 = AppTest.from_file(str(PAGES_DIR / "1_Project_Records.py"), default_timeout=20)
    for k, v in at.session_state.items():
        p1.session_state[k] = v
    p1.run()
    assert len(p1.exception) == 0

    # Click View on MPLAD-2023-005 (row 5 on page 1) and verify inspector selectbox follows
    view_005 = [b for b in p1.button if b.key == "btn_v_MPLAD-2023-005_4"]
    assert len(view_005) == 1
    view_005[0].click().run()
    assert len(p1.exception) == 0
    assert p1.session_state["selected_record_id"] == "MPLAD-2023-005"
    assert p1.session_state["inspector_record_select"] == "MPLAD-2023-005"

    # Verify Reports & Export download controls & scope radio
    p6 = AppTest.from_file(str(PAGES_DIR / "6_Reports_Export.py"), default_timeout=20)
    for k, v in at.session_state.items():
        p6.session_state[k] = v
    p6.run()
    assert len(p6.exception) == 0
    assert len(p6.get("download_button")) == 2
    p6.radio[0].set_value("All Project Records").run()
    assert len(p6.exception) == 0
    assert "30 Rows" in p6.get("download_button")[1].label


def test_extended_dataset_generator_reproducibility_and_evaluation():
    df_a, gt_a = generate_extended_synthetic_dataset(n_records=1000, seed=2026)
    df_b, gt_b = generate_extended_synthetic_dataset(n_records=1000, seed=2026)
    assert len(df_a) == 1000
    assert len(gt_a) == 1000
    assert df_a.equals(df_b)
    assert gt_a.equals(gt_b)
    assert int(gt_a["gt_any_anomaly"].sum()) == 166
    # Ensure ground-truth columns never appear in raw dataset features
    assert not any(c.startswith("gt_") for c in df_a.columns)

    ext_res = evaluate_benchmark(
        dataset_path=PROJECT_ROOT / "data" / "synthetic_extended_1000.csv",
        ground_truth_path=PROJECT_ROOT / "data" / "synthetic_extended_ground_truth.csv",
        contamination=0.10,
        random_state=42,
    )
    assert ext_res["total_records"] == 1000
    assert ext_res["model_status"] == "ACTIVE"
    assert ext_res["execution_time_seconds"] > 0
    for mod_metrics in ext_res["modules"].values():
        assert 0.0 <= mod_metrics["accuracy"] <= 1.0
        assert 0.0 <= mod_metrics["precision"] <= 1.0
        assert 0.0 <= mod_metrics["recall"] <= 1.0
        assert 0.0 <= mod_metrics["f1_score"] <= 1.0

    multi_seed = evaluate_across_seeds(
        dataset_path=PROJECT_ROOT / "data" / "synthetic_extended_1000.csv",
        ground_truth_path=PROJECT_ROOT / "data" / "synthetic_extended_ground_truth.csv",
        seeds=(42, 101, 2026),
        regenerate_per_seed=False,
    )
    assert len(multi_seed["per_seed"]) == 3
    assert "O4_IsolationForest" in multi_seed["summary"]
