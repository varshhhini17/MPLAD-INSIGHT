"""Page 6: Reports & Export."""

import streamlit as st
import pandas as pd
from src.reporting import prepare_export_dataset, generate_audit_summary_report

st.set_page_config(page_title="Reports & Export | MPLAD-Insight", page_icon="📑", layout="wide")

if "df" not in st.session_state:
    st.warning("Please load data from Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
metrics = st.session_state["metrics"]
qa = st.session_state["qa"]
model_meta = st.session_state["model_meta"]
meta = st.session_state["meta"]

st.title("📑 Reports & Export")
st.markdown("Generate and export comprehensive review lists, anomaly audit summaries, and diagnostic reports.")

# Export options
export_filter = st.radio("Export Dataset Scope:", ["Flagged Records Only", "All Project Records"])

export_base = df[df["has_any_flag"]] if export_filter == "Flagged Records Only" else df
clean_export_df = prepare_export_dataset(export_base)

csv_data = clean_export_df.to_csv(index=False).encode("utf-8")
audit_report_text = generate_audit_summary_report(
    summary_metrics=metrics,
    qa_report=qa,
    model_metadata=model_meta,
    source_name=meta.get("source_name", "Unknown"),
    is_synthetic=meta.get("is_synthetic", False),
)

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        label="📥 Download Clean Review CSV",
        data=csv_data,
        file_name=f"mplad_insight_review_{export_filter.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )
with c2:
    st.download_button(
        label="📄 Download Comprehensive Audit Report (Markdown)",
        data=audit_report_text.encode("utf-8"),
        file_name="mplad_insight_audit_report.md",
        mime="text/markdown",
    )

st.markdown("---")
st.subheader("Audit Report Preview")
st.markdown(audit_report_text)
