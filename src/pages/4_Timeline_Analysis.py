"""
Page 4: Objective 3 - Project Timeline Analysis for MPLAD-Insight.

Detects chronological anomalies (e.g. completion date preceding start date),
unrealistically short execution times, and extreme prolonged durations.
"""

from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is in sys.path
_CUR = Path(__file__).resolve()
_ROOT_DIR = next((p for p in [_CUR] + list(_CUR.parents) if (p / "src").is_dir() and (p / "src" / "app.py").exists()), _CUR.parent.parent)
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px

from src.ui_theme import (
    inject_custom_theme,
    apply_dark_plotly_theme,
    render_top_navbar,
    render_active_dataset_banner,
    render_objective_readiness_warnings,
    render_child_sidebar_session,
    render_bottom_banner,
    render_kpi_card,
    safe_display,
    safe_html,
    COLOR_CARD_BORDER,
)

st.set_page_config(page_title="Timeline Analysis | MPLAD-Insight", page_icon="⏳", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state:
    render_top_navbar("Timeline Analysis", "Detect chronological and duration anomalies")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
meta = st.session_state.get("meta", {})
qa = st.session_state.get("qa", {})
model_meta = st.session_state.get("model_meta", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "Timeline Analysis",
    f"Audit chronological consistency and execution durations across {len(df)} project records",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))
render_objective_readiness_warnings(qa, model_meta, df, target_objective="O3")

# --- Non-Wrongdoing Chronological Disclaimer ---
st.markdown(
    """
    <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 1.2rem;">⚖️</span>
        <span style="font-size: 0.83rem; color: #94A3B8; line-height: 1.45;">
            <strong style="color: #F8FAFC;">Chronological Audit Notice:</strong> Timeline flags indicate data entry chronological errors,
            rapid administrative sign-offs, or extreme duration outliers. <em>A timeline flag does not imply fraud or criminality.</em>
            Single-day durations often indicate milestone disbursement dates rather than physical civil construction periods.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Summary KPI Cards (Objective 3) ---
t_flags = int(df["is_timeline_anomaly"].sum()) if "is_timeline_anomaly" in df.columns else 0
reversed_count = int((df["timeline_flag_type"] == "COMPLETION_BEFORE_START").sum()) if "timeline_flag_type" in df.columns else 0
short_count = int((df["timeline_flag_type"] == "SUSPICIOUSLY_SHORT").sum()) if "timeline_flag_type" in df.columns else 0
extreme_count = int((df["timeline_flag_type"] == "EXTREME_DURATION").sum()) if "timeline_flag_type" in df.columns else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        render_kpi_card(
            title="Total Timeline Flags",
            value=f"{t_flags:,}",
            delta="Review Required",
            icon="⏱️",
            icon_bg="rgba(239, 68, 68, 0.15)",
            icon_color="#EF4444",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        render_kpi_card(
            title="Chronology Inversions",
            value=f"{reversed_count:,}",
            delta="End Date < Start Date",
            icon="🔄",
            icon_bg="rgba(239, 68, 68, 0.15)",
            icon_color="#EF4444",
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        render_kpi_card(
            title="Suspiciously Short",
            value=f"{short_count:,}",
            delta="≤ 1 Day (> ₹2L)",
            icon="⚡",
            icon_bg="rgba(245, 158, 11, 0.15)",
            icon_color="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        render_kpi_card(
            title="Extreme Durations",
            value=f"{extreme_count:,}",
            delta="> 5 Years / Outlier",
            icon="⏳",
            icon_bg="rgba(168, 85, 247, 0.15)",
            icon_color="#A855F7",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# --- Visual Insights: Duration Distribution + Timeline Flag Category Breakdown ---
timeline_anomalies = df[df["is_timeline_anomaly"]].copy() if "is_timeline_anomaly" in df.columns else pd.DataFrame()
col_hist, col_breakdown = st.columns([1.3, 1], gap="medium")

with col_hist:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">📈 Execution Duration Distribution</div>
            <div class="glass-panel-sub">Spread of calendar execution days across records with valid start and completion dates</div>
            """,
            unsafe_allow_html=True,
        )

        valid_dur = df[(df["duration_days"].notna()) & (df["duration_days"] >= 0)].copy() if "duration_days" in df.columns else pd.DataFrame()

        if not valid_dur.empty:
            fig_hist = px.histogram(
                valid_dur,
                x="duration_days",
                nbins=min(25, max(5, len(valid_dur))),
                color="is_timeline_anomaly" if "is_timeline_anomaly" in valid_dur.columns else None,
                color_discrete_map={True: "#EF4444", False: "#38BDF8"},
                labels={"duration_days": "Duration (Days)", "is_timeline_anomaly": "Timeline Anomaly"},
            )
            apply_dark_plotly_theme(fig_hist)
            fig_hist.update_layout(height=280, showlegend=True, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.markdown(
                """
                <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 45px 20px; text-align: center; color: #94A3B8;">
                    <div style="font-size: 2rem; margin-bottom: 6px;">📅</div>
                    <div style="font-weight: 600; color: #CBD5E1;">No Valid Execution Durations Found</div>
                    <div style="font-size: 0.82rem;">Both start and completion dates are required to calculate execution days.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with col_breakdown:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">⏱️ Anomaly Categories Breakdown</div>
            <div class="glass-panel-sub">Distribution of detected chronological inconsistency types</div>
            """,
            unsafe_allow_html=True,
        )

        if not timeline_anomalies.empty and "timeline_flag_type" in timeline_anomalies.columns:
            type_counts = (
                timeline_anomalies["timeline_flag_type"]
                .replace({
                    "INVALID_DATE_FORMAT": "Invalid Date Format",
                    "STATUS_DATE_MISMATCH": "Status vs Date Mismatch",
                    "COMPLETION_BEFORE_START": "Chronology Inversion (End < Start)",
                    "SUSPICIOUSLY_SHORT": "Suspiciously Short (≤1 Day)",
                    "EXTREME_DURATION": "Extreme Prolonged Duration",
                    "MISSING_DATE_COMPLETED": "Completed Missing Date",
                })
                .value_counts()
                .reset_index()
            )
            type_counts.columns = ["Anomaly Type", "Count"]

            fig_types = px.bar(
                type_counts,
                y="Anomaly Type",
                x="Count",
                orientation="h",
                color="Anomaly Type",
                color_discrete_sequence=["#EF4444", "#F59E0B", "#A855F7", "#38BDF8"],
            )
            apply_dark_plotly_theme(fig_types)
            fig_types.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_types, use_container_width=True)
        else:
            st.markdown(
                """
                <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 45px 20px; text-align: center; color: #94A3B8;">
                    <div style="font-size: 2rem; margin-bottom: 6px;">✅</div>
                    <div style="font-weight: 600; color: #34D399;">Zero Timeline Inconsistencies</div>
                    <div style="font-size: 0.82rem;">No chronology errors, unrealistic execution times, or extreme durations found.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# --- Flagged Records Table & Chronological Inspector ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">📋 Records Flagged for Timeline Anomalies (O3)</div>
        <div class="glass-panel-sub">Audit list of projects with dates, durations, and justification reasons</div>
        """,
        unsafe_allow_html=True,
    )

    if not timeline_anomalies.empty:
        display_timeline = timeline_anomalies.copy()

        if "duration_days" in display_timeline.columns:
            display_timeline["Duration (Days)"] = display_timeline["duration_days"].apply(
                lambda x: f"{int(x)} days" if pd.notna(x) else "Not Available"
            )
        if "timeline_peer_median_days" in display_timeline.columns:
            display_timeline["Sector Median (Days)"] = display_timeline["timeline_peer_median_days"].apply(
                lambda x: f"{int(x)} days" if pd.notna(x) else "Not Available"
            )
        for col_txt in ("project_id", "work_name", "start_date", "completion_date", "timeline_flag_type", "timeline_flag_reason"):
            if col_txt in display_timeline.columns:
                display_timeline[col_txt] = display_timeline[col_txt].apply(safe_display)

        cols_to_render = [
            "project_id",
            "work_name",
            "start_date",
            "completion_date",
            "Duration (Days)",
            "Sector Median (Days)",
            "timeline_flag_type",
            "timeline_flag_reason",
        ]
        avail_cols = [c for c in cols_to_render if c in display_timeline.columns]

        st.dataframe(
            display_timeline[avail_cols],
            use_container_width=True,
            hide_index=True,
        )

        # Module-specific Chronological Inconsistency Inspector
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.88rem; font-weight: 600; color: #38BDF8; margin-bottom: 6px;'>🔍 Chronological Inconsistency Inspector</div>", unsafe_allow_html=True)

        t_inspect_id = st.selectbox(
            "Select a timeline-flagged project to inspect chronology:",
            timeline_anomalies["project_id"].astype(str).unique(),
            key="timeline_inspect_id",
        )
        if t_inspect_id:
            t_row = timeline_anomalies[timeline_anomalies["project_id"].astype(str) == t_inspect_id].iloc[0]
            s_date_str = safe_html(t_row.get("start_date_raw") or t_row.get("start_date"))
            c_date_str = safe_html(t_row.get("completion_date_raw") or t_row.get("completion_date"))
            dur_val = t_row.get("duration_days")
            dur_display = f"{int(dur_val)} days" if pd.notna(dur_val) else "Not Available"

            st.markdown(
                f"""
                <div style="background: #0B132B; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 8px; padding: 16px 20px; font-size: 0.86rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <strong style="color: #F8FAFC; font-size: 1rem;">{safe_html(t_row.get('project_id'))} — {safe_html(t_row.get('work_name'))}</strong>
                        <span class="badge badge-flagged">{safe_html(t_row.get('timeline_flag_type'))}</span>
                    </div>
                    <div style="display: flex; align-items: center; justify-content: space-around; background: #0E172F; border-radius: 8px; padding: 14px; margin-bottom: 12px; border: 1px solid rgba(56, 189, 248, 0.1);">
                        <div style="text-align: center;">
                            <div style="font-size: 0.76rem; color: #94A3B8; text-transform: uppercase;">Start Date</div>
                            <div style="font-size: 1.05rem; font-weight: 700; color: #38BDF8;">{s_date_str}</div>
                        </div>
                        <div style="text-align: center; color: #EF4444; font-weight: 700; font-size: 1.1rem;">
                            ────── {dur_display} ──────►
                        </div>
                        <div style="text-align: center;">
                            <div style="font-size: 0.76rem; color: #94A3B8; text-transform: uppercase;">Completion Date</div>
                            <div style="font-size: 1.05rem; font-weight: 700; color: {'#EF4444' if pd.notna(dur_val) and dur_val < 0 else '#34D399'};">{c_date_str}</div>
                        </div>
                    </div>
                    <div style="background: rgba(14, 23, 47, 0.8); border-left: 3px solid #EF4444; padding: 10px 14px; border-radius: 4px; color: #CBD5E1;">
                        <strong>Detector Rationale:</strong> {safe_html(t_row.get('timeline_flag_reason'))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 35px 20px; text-align: center; color: #94A3B8;">
                <div style="font-size: 2rem; margin-bottom: 6px;">✅</div>
                <div style="font-weight: 600; color: #34D399; font-size: 1rem;">No Chronological Inconsistencies Detected</div>
                <div style="font-size: 0.82rem; margin-top: 4px;">No evaluated records triggered chronology or duration thresholds.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_bottom_banner(is_synthetic=is_synthetic)
