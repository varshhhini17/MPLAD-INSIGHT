"""
MPLAD-Insight: AI Anomaly Detection in MPLADS Project Records
Main Streamlit Application Dashboard.
"""

from __future__ import annotations
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_csv_data, DataIngestionError
from src.data_cleaning import clean_and_validate_data
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies
from src.duplicate_checks import detect_duplicate_projects
from src.timeline_checks import detect_timeline_anomalies
from src.anomaly_model import run_isolation_forest_detection
from src.flag_aggregator import aggregate_flags, get_detection_summary_metrics
from src.reporting import generate_audit_summary_report, prepare_export_dataset

# Set Page Config
st.set_page_config(
    page_title="MPLAD-Insight | AI Anomaly Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for polished look
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #1E3A8A;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .disclaimer-box {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 14px;
        font-size: 0.9rem;
        color: #1e3a8a;
        margin-bottom: 20px;
    }
    .badge-synthetic {
        background-color: #fef3c7;
        color: #92400e;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def process_pipeline(raw_bytes_or_path, is_synthetic_override=False, contamination=0.10):
    raw_df, mapped_df, meta = load_csv_data(
        raw_bytes_or_path,
        is_synthetic=is_synthetic_override,
    )
    cleaned_df, qa = clean_and_validate_data(mapped_df)
    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, candidate_pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(o3_df, contamination=contamination)
    final_df = aggregate_flags(o4_df)
    metrics = get_detection_summary_metrics(final_df)
    return raw_df, final_df, qa, metrics, model_meta, meta, candidate_pairs


# --- Sidebar ---
with st.sidebar:
    st.title("MPLAD-Insight 🔍")
    st.caption("AI-Powered Anomaly Detection in MPLADS Records")
    st.markdown("---")

    data_source_mode = st.radio(
        "Select Data Source:",
        ["Synthetic Demo Benchmark", "Upload Custom CSV"],
        index=0,
    )

    uploaded_file = None
    is_synthetic = True
    if data_source_mode == "Upload Custom CSV":
        uploaded_file = st.file_uploader("Upload MPLADS CSV File", type=["csv"])
        is_synthetic = st.checkbox("Mark as Synthetic / Simulation Data", value=False)
    else:
        demo_path = Path("data/synthetic_demo.csv")
        if not demo_path.exists():
            st.error("Demo dataset not found at data/synthetic_demo.csv")

    st.markdown("---")
    st.subheader("Model Settings")
    contamination_rate = st.slider(
        "Isolation Forest Contamination:",
        min_value=0.01,
        max_value=0.30,
        value=0.10,
        step=0.01,
        help="Proportion of outliers expected in dataset.",
    )

# --- Ingestion & Pipeline Run ---
if data_source_mode == "Upload Custom CSV" and uploaded_file is None:
    st.info("👋 Please upload a CSV file or switch to 'Synthetic Demo Benchmark' in the sidebar.")
    st.stop()

try:
    with st.spinner("Processing records through detection engine..."):
        source_target = uploaded_file if uploaded_file is not None else "data/synthetic_demo.csv"
        raw_df, df, qa, metrics, model_meta, meta, candidate_pairs = process_pipeline(
            source_target,
            is_synthetic_override=is_synthetic,
            contamination=contamination_rate,
        )
except DataIngestionError as err:
    st.error(f"⚠️ Data Ingestion Failed: {str(err)}")
    st.info("Please verify that your CSV is not empty, possesses valid headers, and conforms to expected structure.")
    st.stop()
except Exception as exc:
    st.error(f"⚠️ Unexpected error while reading file: {str(exc)}")
    st.stop()

# Store in session state for child pages
st.session_state["df"] = df
st.session_state["raw_df"] = raw_df
st.session_state["qa"] = qa
st.session_state["metrics"] = metrics
st.session_state["model_meta"] = model_meta
st.session_state["meta"] = meta
st.session_state["candidate_pairs"] = candidate_pairs

# --- Header & Disclaimer ---
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("Portfolio Overview Dashboard")
    st.write(
        f"Auditing **{metrics['total_records']}** project records from **{meta['file_name']}**."
    )
with col_head2:
    if meta.get("is_synthetic", False):
        st.markdown(
            '<div style="text-align: right; padding-top: 15px;"><span class="badge-synthetic">SYNTHETIC BENCHMARK DATA</span></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>⚖️ Non-Fraud & Legal Notice:</strong>
        This system flags statistical outliers, data entry discrepancies, and duplicate candidates for 
        human administrative verification. <em>An anomaly score or flag does not prove or imply fraud, 
        corruption, or criminality.</em> Variations occur due to legitimate terrain, scope, and procurement differences.
    </div>
    """,
    unsafe_allow_html=True,
)

# --- KPI Metric Cards ---
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.metric("Total Records", f"{metrics['total_records']}")
with c2:
    st.metric("Flagged Records", f"{metrics['total_flagged_records']}", delta=f"{metrics['flagged_percentage']:.1f}%")
with c3:
    st.metric("O1 Cost Outliers", f"{metrics['o1_cost_flags']}")
with c4:
    st.metric("O2 Duplicate Flags", f"{metrics['o2_duplicate_flags']}")
with c5:
    st.metric("O3 Timeline Flags", f"{metrics['o3_timeline_flags']}")
with c6:
    st.metric("O4 AI Anomalies", f"{metrics['o4_ai_flags']}")

st.markdown("---")

# --- Visual Insights ---
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("Flags by Detection Objective")
    obj_data = pd.DataFrame({
        "Objective": [
            "O1: Cost Outliers",
            "O2: Duplicates",
            "O3: Timelines",
            "O4: AI Isolation Forest",
        ],
        "Count": [
            metrics["o1_cost_flags"],
            metrics["o2_duplicate_flags"],
            metrics["o3_timeline_flags"],
            metrics["o4_ai_flags"],
        ],
    })
    fig_bar = px.bar(
        obj_data,
        x="Objective",
        y="Count",
        color="Objective",
        color_discrete_sequence=["#1E3A8A", "#2563EB", "#0284C7", "#38BDF8"],
    )
    fig_bar.update_layout(showlegend=False, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

with col_chart2:
    st.subheader("Cost vs. Duration Scatter Matrix")
    scatter_df = df.dropna(subset=["expenditure", "duration_days"]).copy()
    scatter_df["Status Label"] = scatter_df["has_any_flag"].map({True: "Flagged Anomaly", False: "Normal Baseline"})

    fig_scatter = px.scatter(
        scatter_df,
        x="duration_days",
        y="expenditure",
        color="Status Label",
        hover_data=["project_id", "work_name", "district", "active_detectors"],
        color_discrete_map={"Flagged Anomaly": "#DC2626", "Normal Baseline": "#10B981"},
        labels={"duration_days": "Execution Duration (Days)", "expenditure": "Expenditure (Lakhs)"},
    )
    fig_scatter.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- Recent Flagged Records Table ---
st.subheader("Priority Flagged Projects for Administrative Review")
flagged_subset = df[df["has_any_flag"]].copy()

if not flagged_subset.empty:
    display_cols = [
        "project_id",
        "work_name",
        "district",
        "project_type",
        "expenditure",
        "active_detectors",
        "unified_flag_summary",
        "review_status",
    ]
    st.dataframe(
        flagged_subset[display_cols],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("🎉 No anomalies detected in current dataset.")

# --- Data Quality Footnote ---
with st.expander("📋 Data Ingestion & Quality Summary (QA Report)"):
    q1, q2, q3, q4 = st.columns(4)
    q1.write(f"**Duplicate IDs:** {qa['duplicate_id_count']}")
    q2.write(f"**Missing Expenditure:** {qa['missing_expenditure_count']}")
    q3.write(f"**Negative/Zero Cost:** {qa['negative_expenditure_count'] + qa['zero_expenditure_count']}")
    q4.write(f"**Missing Dates:** {qa['missing_start_dates'] + qa['missing_completion_dates']}")
    if qa["issues"]:
        st.write("**Identified Quality Issues:**")
        for issue in qa["issues"]:
            st.warning(issue["message"])
