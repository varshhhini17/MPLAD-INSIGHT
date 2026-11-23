"""Page 1: Project Records Explorer."""

import streamlit as st
import pandas as pd

st.set_page_config(page_title="Project Records | MPLAD-Insight", page_icon="📁", layout="wide")

if "df" not in st.session_state:
    st.warning("Please load data from the main Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

st.title("📁 Project Records Explorer")
st.write("Browse, search, and inspect individual project records and anomaly justifications.")

# Filters
col_f1, col_f2, col_f3, col_f4 = st.columns(4)
with col_f1:
    search_query = st.text_input("Search Description / ID:", "")
with col_f2:
    all_districts = ["All Districts"] + sorted(df["district"].dropna().unique().tolist())
    selected_district = st.selectbox("District:", all_districts)
with col_f3:
    all_types = ["All Sectors"] + sorted(df["project_type"].dropna().unique().tolist())
    selected_type = st.selectbox("Sector / Type:", all_types)
with col_f4:
    flag_filter = st.selectbox("Anomaly Status:", ["All Records", "Flagged Only", "Clean Only"])

filtered_df = df.copy()

if search_query:
    q = search_query.lower()
    filtered_df = filtered_df[
        filtered_df["work_name"].astype(str).str.lower().str.contains(q)
        | filtered_df["project_id"].astype(str).str.lower().str.contains(q)
    ]

if selected_district != "All Districts":
    filtered_df = filtered_df[filtered_df["district"] == selected_district]

if selected_type != "All Sectors":
    filtered_df = filtered_df[filtered_df["project_type"] == selected_type]

if flag_filter == "Flagged Only":
    filtered_df = filtered_df[filtered_df["has_any_flag"]]
elif flag_filter == "Clean Only":
    filtered_df = filtered_df[~filtered_df["has_any_flag"]]

st.write(f"Showing **{len(filtered_df)}** of **{len(df)}** records.")

table_cols = [
    "project_id",
    "work_name",
    "district",
    "project_type",
    "expenditure",
    "status",
    "has_any_flag",
    "active_detectors",
    "review_status",
]
st.dataframe(filtered_df[table_cols], use_container_width=True, hide_index=True)

# Detailed inspection
st.markdown("---")
st.subheader("🔍 Record Deep Dive")
selected_id = st.selectbox("Select Project ID to inspect:", filtered_df["project_id"].unique() if not filtered_df.empty else [])

if selected_id:
    row = df[df["project_id"] == selected_id].iloc[0]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### {row['work_name']}")
        st.write(f"**ID:** `{row['project_id']}`")
        st.write(f"**District:** {row['district']} | **Locality:** {row.get('locality', 'N/A')}")
        st.write(f"**Sector:** {row['project_type']}")
        st.write(f"**Expenditure:** ₹{row['expenditure']:.2f} Lakhs (Sanctioned: ₹{row.get('sanctioned_amount', 'N/A')} Lakhs)")
        st.write(f"**Dates:** {row.get('start_date_raw')} → {row.get('completion_date_raw')} ({row.get('duration_days', 'N/A')} days)")
    with c2:
        st.markdown("### Anomaly Assessment")
        if row["has_any_flag"]:
            st.error(f"Flagged by: {row['active_detectors']}")
            st.write(f"**Detailed Reasons:**\n{row['unified_flag_summary']}")
        else:
            st.success("No anomalies detected across all four evaluation criteria.")
