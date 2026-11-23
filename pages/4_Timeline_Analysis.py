"""Page 4: Objective 3 - Project Timeline Analysis."""

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Timeline Analysis | MPLAD-Insight", page_icon="⏱️", layout="wide")

if "df" not in st.session_state:
    st.warning("Please load data from Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

st.title("⏱️ Objective 3: Project Timeline Anomaly Detection")
st.markdown(
    "Detects chronological anomalies (such as completion date preceding start date), "
    "unrealistically short execution times, and prolonged delays."
)

t1, t2, t3 = st.columns(3)
with t1:
    st.metric("Total Timeline Flags", int(df["is_timeline_anomaly"].sum()))
with t2:
    reversed_count = int((df["timeline_flag_type"] == "COMPLETION_BEFORE_START").sum())
    st.metric("Chronology Errors (End < Start)", reversed_count)
with t3:
    short_count = int((df["timeline_flag_type"] == "SUSPICIOUSLY_SHORT").sum())
    st.metric("Suspiciously Short (<2 Days)", short_count)

# Duration Histogram
valid_dur = df[(df["duration_days"].notna()) & (df["duration_days"] >= 0)]
if not valid_dur.empty:
    fig = px.histogram(
        valid_dur,
        x="duration_days",
        nbins=25,
        color="is_timeline_anomaly",
        color_discrete_map={True: "#DC2626", False: "#2563EB"},
        labels={"duration_days": "Duration (Days)"},
        title="Project Duration Distribution (Valid Days)",
    )
    st.plotly_chart(fig, use_container_width=True)

# Anomalies Table
st.subheader("Records Flagged for Timeline Anomalies (O3)")
timeline_anomalies = df[df["is_timeline_anomaly"]].copy()

if not timeline_anomalies.empty:
    st.dataframe(
        timeline_anomalies[[
            "project_id",
            "work_name",
            "start_date",
            "completion_date",
            "duration_days",
            "timeline_flag_type",
            "timeline_flag_reason",
        ]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("No timeline anomalies detected.")
