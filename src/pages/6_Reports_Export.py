"""
Page 6: Reports & Export for MPLAD-Insight.

Generates and exports comprehensive audit reports in Markdown and structured review datasets
in CSV format, preserving canonical source data alongside objective detector findings.
"""

from __future__ import annotations
import re
import sys
from pathlib import Path

# Ensure project root is in sys.path
_CUR = Path(__file__).resolve()
_ROOT_DIR = next((p for p in [_CUR] + list(_CUR.parents) if (p / "src").is_dir() and (p / "src" / "app.py").exists()), _CUR.parent.parent)
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import streamlit as st
import pandas as pd
from src.reporting import prepare_export_dataset, generate_audit_summary_report
from src.ui_theme import (
    inject_custom_theme,
    render_top_navbar,
    render_active_dataset_banner,
    render_child_sidebar_session,
    render_bottom_banner,
    safe_display,
    safe_html,
    COLOR_CARD_BORDER,
)

st.set_page_config(page_title="Reports & Export | MPLAD-Insight", page_icon="📄", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state:
    render_top_navbar("Reports & Export", "Download detailed reports and export data")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
metrics = st.session_state.get("metrics", {})
qa = st.session_state.get("qa", {})
model_meta = st.session_state.get("model_meta", {})
meta = st.session_state.get("meta", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "Reports & Export",
    f"Generate formal audit reports and review exports from {safe_display(meta.get('file_name'), 'current dataset')}",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))

# --- Non-Fraud & Legal Disclaimer Box ---
st.markdown(
    """
    <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 1.25rem;">⚖️</span>
        <span style="font-size: 0.83rem; color: #94A3B8; line-height: 1.45;">
            <strong style="color: #F8FAFC;">Audit & Legal Disclaimer:</strong> The exported documentation and datasets compile algorithmic screening findings
            for administrative verification and transparency. <em>An anomaly flag, score, or candidate duplicate match does not constitute proof or evidence
            of corruption, fraud, or legal non-compliance.</em> Legitimate factors such as emergency sanctions, inflation, or specialized terrain account for variance.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Export Scope Selection Toolbar ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">⚙️ Configure Export Scope</div>
        <div class="glass-panel-sub">Select the subset of project records to include in the exported review dataset and audit summary</div>
        """,
        unsafe_allow_html=True,
    )

    col_scope_sel, col_scope_info = st.columns([1.5, 2.5], gap="medium")

    with col_scope_sel:
        export_filter = st.radio(
            "Select Records to Export:",
            ["Flagged Records Only", "All Project Records"],
            index=0,
            key="export_scope_radio",
        )

    export_base = df[df["has_any_flag"]] if export_filter == "Flagged Records Only" and "has_any_flag" in df.columns else df
    clean_export_df = prepare_export_dataset(export_base)

    scope_count = len(clean_export_df)
    total_in_df = len(df)
    scope_pct = (scope_count / total_in_df * 100) if total_in_df > 0 else 0.0

    with col_scope_info:
        scope_tag = "Flagged Records Only" if export_filter == "Flagged Records Only" else "All Ingested Records"
        st.markdown(
            f"""
            <div style="background: #0E172F; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 8px; padding: 12px 16px; font-size: 0.85rem; color: #94A3B8;">
                <div>Active Scope: <strong style="color: #38BDF8;">{scope_tag}</strong></div>
                <div style="margin-top: 4px;">
                    Selected Records: <strong style="color: #F8FAFC;">{scope_count:,}</strong> of {total_in_df:,} ({scope_pct:.1f}%) •
                    Export Columns: <strong style="color: #F8FAFC;">{len(clean_export_df.columns)}</strong>
                </div>
                <div style="margin-top: 4px; font-size: 0.8rem; color: #64748B;">
                    Preserves canonical project IDs, work titles, district, spend, objective flags (O1–O4), and review statuses.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Generate export payloads using existing repository modules
csv_data = clean_export_df.to_csv(index=False).encode("utf-8")
raw_stem = Path(safe_display(meta.get("file_name"), "mplads")).stem
file_stem = re.sub(r"[^a-z0-9_-]+", "_", raw_stem.lower()).strip("_") or "mplads"
csv_filename = f"mplad_insight_{file_stem}_{export_filter.lower().replace(' ', '_')}.csv"

audit_report_text = generate_audit_summary_report(
    summary_metrics=metrics,
    qa_report=qa,
    model_metadata=model_meta,
    source_name=safe_display(meta.get("source_name"), "Unknown Source"),
    is_synthetic=is_synthetic,
)

# --- Authentic Export Download Action Cards ---
col_act1, col_act2 = st.columns(2, gap="medium")

with col_act1:
    with st.container(border=True):
        st.markdown(
            """
            <div style="width: 44px; height: 44px; border-radius: 10px; background: rgba(56, 189, 248, 0.15); display: flex; align-items: center; justify-content: center; font-size: 1.4rem; color: #38BDF8; margin-bottom: 12px;">
                📄
            </div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 4px;">
                Download Formal Audit Report (Markdown)
            </div>
            <div style="color: #94A3B8; font-size: 0.84rem; margin-bottom: 16px; line-height: 1.4;">
                Complete structured executive review report detailing portfolio totals, objective breakdowns (O1–O4),
                data ingestion quality checks, and model specifications.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="📥 Download Markdown Audit Report (.md)",
            data=audit_report_text.encode("utf-8"),
            file_name="mplad_insight_audit_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

with col_act2:
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="width: 44px; height: 44px; border-radius: 10px; background: rgba(16, 185, 129, 0.15); display: flex; align-items: center; justify-content: center; font-size: 1.4rem; color: #10B981; margin-bottom: 12px;">
                📊
            </div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 4px;">
                Export Review Dataset (CSV)
            </div>
            <div style="color: #94A3B8; font-size: 0.84rem; margin-bottom: 16px; line-height: 1.4;">
                Standardized comma-separated dataset containing all {scope_count} records in current scope
                with original source fields, anomaly flags, detector evidence, and review statuses.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label=f"📥 Download Scope Dataset (.csv) — {scope_count} Rows",
            data=csv_data,
            file_name=csv_filename,
            mime="text/csv",
            use_container_width=True,
        )

# --- Export Dataset Scope Preview ---
with st.container(border=True):
    st.markdown(
        f"""
        <div class="glass-panel-title">📋 Export Scope Dataset Preview ({scope_count} Records)</div>
        <div class="glass-panel-sub">Showing first 5 rows of the exported CSV dataset: <code>{safe_html(csv_filename, csv_filename)}</code></div>
        """,
        unsafe_allow_html=True,
    )

    if not clean_export_df.empty:
        preview_df = clean_export_df.head(5).copy().fillna("Not Available")
        st.dataframe(
            preview_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No records match the current export scope.")

# --- Audit Report Live Markdown Preview Expander ---
with st.expander("📄 Audit Report Live Markdown Preview", expanded=True):
    st.markdown(audit_report_text)

render_bottom_banner(is_synthetic=is_synthetic)
