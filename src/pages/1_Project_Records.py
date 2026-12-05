"""
Page 1: Project Records Explorer & Quick Finding Inspector for MPLAD-Insight.

Provides project search, district/state & flag status filtering,
and the unified individual project record Quick Finding Inspector.
"""

from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is in sys.path
_CUR = Path(__file__).resolve()
_ROOT_DIR = next(
    (p for p in [_CUR] + list(_CUR.parents) if (p / "src").is_dir() and (p / "src" / "app.py").exists()),
    _CUR.parent.parent,
)
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import streamlit as st
import pandas as pd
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

st.set_page_config(page_title="Project Records | MPLAD-Insight", page_icon="🗃️", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state:
    render_top_navbar("Project Records", "Browse, filter, and inspect individual MPLADS project records")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
meta = st.session_state.get("meta", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "Project Records",
    "Browse, filter, and inspect individual MPLADS project records (use Dashboard sidebar to switch CSV datasets)",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))


def format_inr(val_lakhs) -> str:
    """Formats a value in Lakhs to standard Indian Rupee notation (e.g. ₹25,00,000)."""
    if val_lakhs is None or pd.isna(val_lakhs):
        return "Not Available"
    try:
        rupees = int(round(float(val_lakhs) * 100000))
        sign = "-" if rupees < 0 else ""
        s = str(abs(rupees))
        if len(s) <= 3:
            return f"{sign}₹{s}"
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        return f"{sign}₹{','.join(parts)},{last3}"
    except Exception:
        return safe_display(val_lakhs)


# --- Filter Toolbar ---
col_search, col_filter1, col_filter2 = st.columns([2.5, 1.2, 1.1], gap="small")

with col_search:
    search_query = st.text_input(
        "Search:",
        placeholder="🔍 Search by ID, project name, or district...",
        label_visibility="collapsed",
        key="input_search_query",
    )

has_state_col = "state" in df.columns and df["state"].dropna().count() > 0
selected_state = "All States"
selected_district = "All Districts"
with col_filter1:
    if has_state_col:
        states = sorted(df["state"].dropna().unique().tolist())
        selected_state = st.selectbox(
            "State:",
            ["All States"] + states,
            label_visibility="collapsed",
            key="select_state_filter",
        )
    else:
        districts = sorted(df["district"].dropna().unique().tolist()) if "district" in df.columns else []
        selected_district = st.selectbox(
            "District:",
            ["All Districts"] + districts,
            label_visibility="collapsed",
            key="select_district_filter",
        )

with col_filter2:
    selected_status = st.selectbox(
        "Status:",
        ["All Records", "Unflagged", "Flagged"],
        label_visibility="collapsed",
        key="select_status_filter",
    )

# --- Filter Data ---
filtered_df = df.copy()

if search_query:
    q = search_query.strip().lower()
    work_mask = filtered_df["work_name"].astype(str).str.lower().str.contains(q, na=False) if "work_name" in filtered_df.columns else False
    id_mask = filtered_df["project_id"].astype(str).str.lower().str.contains(q, na=False) if "project_id" in filtered_df.columns else False
    dist_mask = filtered_df["district"].astype(str).str.lower().str.contains(q, na=False) if "district" in filtered_df.columns else False
    filtered_df = filtered_df[work_mask | id_mask | dist_mask]

if has_state_col and selected_state != "All States":
    filtered_df = filtered_df[filtered_df["state"] == selected_state]
elif not has_state_col and selected_district != "All Districts" and "district" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["district"] == selected_district]

if selected_status == "Unflagged" and "has_any_flag" in filtered_df.columns:
    filtered_df = filtered_df[~filtered_df["has_any_flag"]]
elif selected_status == "Flagged" and "has_any_flag" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["has_any_flag"]]

# --- Pagination Settings ---
PAGE_SIZE = 5
total_items = len(filtered_df)
total_pages = max(1, (total_items + PAGE_SIZE - 1) // PAGE_SIZE)

if "records_current_page" not in st.session_state:
    st.session_state["records_current_page"] = 1
current_page = min(st.session_state["records_current_page"], total_pages)
st.session_state["records_current_page"] = current_page

start_idx = (current_page - 1) * PAGE_SIZE
end_idx = min(start_idx + PAGE_SIZE, total_items)
page_df = filtered_df.iloc[start_idx:end_idx] if total_items > 0 else pd.DataFrame()

# --- Responsive Project Records Table ---
with st.container(border=True):
    if not page_df.empty:
        h1, h2, h3, h4, h5, h6 = st.columns([1.1, 2.6, 1.4, 1.4, 1.1, 0.9])
        h1.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>ID</span>", unsafe_allow_html=True)
        h2.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>Project Name</span>", unsafe_allow_html=True)
        h3.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>District</span>", unsafe_allow_html=True)
        h4.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>Cost (₹)</span>", unsafe_allow_html=True)
        h5.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>Flag Status</span>", unsafe_allow_html=True)
        h6.markdown("<span style='color: #94A3B8; font-size: 0.82rem; font-weight: 700;'>Action</span>", unsafe_allow_html=True)

        st.markdown("<div style='border-bottom: 1px solid rgba(56, 189, 248, 0.15); margin: 6px 0 10px 0;'></div>", unsafe_allow_html=True)

        for idx, row in page_df.iterrows():
            r1, r2, r3, r4, r5, r6 = st.columns([1.1, 2.6, 1.4, 1.4, 1.1, 0.9])
            pid = safe_display(row.get("project_id"))
            pid_html = safe_html(row.get("project_id"))
            pname_html = safe_html(row.get("work_name"), "Untitled Work")
            pdist_html = safe_html(row.get("district"))
            pcost_html = safe_html(format_inr(row.get("expenditure")))

            is_flg = bool(row.get("has_any_flag", False))
            badge_html = (
                '<span style="background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.4); padding: 3px 12px; border-radius: 9999px; font-size: 0.76rem; font-weight: 600;">Flagged</span>'
                if is_flg
                else '<span style="background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); padding: 3px 12px; border-radius: 9999px; font-size: 0.76rem; font-weight: 600;">Unflagged</span>'
            )

            r1.markdown(f"<div style='padding-top: 5px; font-weight: 600; color: #F8FAFC;'>{pid_html}</div>", unsafe_allow_html=True)
            r2.markdown(f"<div style='padding-top: 5px; color: #E2E8F0;'>{pname_html}</div>", unsafe_allow_html=True)
            r3.markdown(f"<div style='padding-top: 5px; color: #94A3B8;'>{pdist_html}</div>", unsafe_allow_html=True)
            r4.markdown(f"<div style='padding-top: 5px; font-weight: 600; color: #F8FAFC;'>{pcost_html}</div>", unsafe_allow_html=True)
            r5.markdown(f"<div style='padding-top: 5px;'>{badge_html}</div>", unsafe_allow_html=True)

            if r6.button("View", key=f"btn_v_{pid}_{idx}", use_container_width=True):
                st.session_state["selected_record_idx"] = idx
                st.session_state["selected_record_id"] = pid
                st.session_state["inspector_record_select"] = pid
                st.rerun()

            st.markdown("<div style='border-bottom: 1px solid rgba(56, 189, 248, 0.08); margin: 4px 0 6px 0;'></div>", unsafe_allow_html=True)
    else:
        st.info("No projects match the current search or filter criteria.")

    # Pagination Controls
    col_pg_info, col_pg_btns = st.columns([2.5, 1])
    with col_pg_info:
        st.markdown(
            f"<div style='color: #94A3B8; font-size: 0.85rem; padding-top: 6px;'>Showing <strong style='color: #F8FAFC;'>{start_idx + 1 if total_items > 0 else 0}-{end_idx}</strong> of <strong style='color: #F8FAFC;'>{total_items}</strong> records</div>",
            unsafe_allow_html=True,
        )

    with col_pg_btns:
        if total_pages > 1:
            p_count = min(total_pages, 3)
            cols_btn = st.columns(p_count + 1)
            for p_i in range(1, p_count + 1):
                btn_t = "primary" if p_i == current_page else "secondary"
                if cols_btn[p_i - 1].button(str(p_i), key=f"pg_btn_{p_i}", type=btn_t, use_container_width=True):
                    st.session_state["records_current_page"] = p_i
                    st.rerun()
            if total_pages > 3:
                if cols_btn[-1].button(">", key="pg_btn_next", use_container_width=True):
                    if current_page < total_pages:
                        st.session_state["records_current_page"] = current_page + 1
                        st.rerun()

# --- Unified Quick Finding Inspector ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">🔍 Quick Finding Inspector</div>
        <div class="glass-panel-sub">Inspect full financial attributes, timelines, comparison baselines, and objective findings for any project record</div>
        """,
        unsafe_allow_html=True,
    )

    if not df.empty:
        all_ids = df["project_id"].astype(str).unique().tolist() if "project_id" in df.columns else []
        default_id = st.session_state.get("selected_record_id")
        if default_id not in all_ids:
            default_id = str(page_df.iloc[0].get("project_id")) if not page_df.empty else (all_ids[0] if all_ids else None)
        if default_id in all_ids and st.session_state.get("inspector_record_select") not in all_ids:
            st.session_state["inspector_record_select"] = default_id

        sb_kwargs = {}
        if "inspector_record_select" not in st.session_state and default_id in all_ids:
            sb_kwargs["index"] = all_ids.index(default_id)

        selected_id = st.selectbox(
            "Select record to inspect (or click 'View' on any row above):",
            all_ids,
            key="inspector_record_select",
            **sb_kwargs,
        )
        st.session_state["selected_record_id"] = selected_id

        rec_matches = df[df["project_id"].astype(str) == selected_id]
        rec = rec_matches.iloc[0]
        is_rec_flg = bool(rec.get("has_any_flag", False))
        audit_badge = (
            '<span class="badge badge-flagged">FLAGGED FOR REVIEW</span>'
            if is_rec_flg
            else '<span class="badge badge-clean">UNFLAGGED</span>'
        )

        qty_val = rec.get("quantity")
        qty_unit = safe_html(rec.get("quantity_unit"), "")
        qty_display = f"{safe_html(qty_val)} {qty_unit}".strip() if pd.notna(qty_val) else "Not Available"

        dur_val = rec.get("duration_days")
        dur_display = f"{int(dur_val)} days" if pd.notna(dur_val) else "Not Available"

        ratio_val = rec.get("cost_ratio")
        ratio_display = f"{ratio_val:.2f}x" if pd.notna(ratio_val) else "Not Available"

        peer_med_val = rec.get("cost_peer_median")
        peer_med_display = f"₹{peer_med_val:,.2f} L" if pd.notna(peer_med_val) else "Not Available"

        dur_med_val = rec.get("timeline_peer_median_days")
        dur_med_display = f"{int(dur_med_val)} days" if pd.notna(dur_med_val) else "Not Available"

        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; margin: 10px 0 14px 0; flex-wrap: wrap; gap: 10px;">
                <div>
                    <div style="font-size: 1.2rem; font-weight: 700; color: #FFFFFF;">
                        {safe_html(rec.get('project_id'))} — <span style="color: #38BDF8;">{safe_html(rec.get('work_name'), 'Untitled Work')}</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #94A3B8; margin-top: 2px;">
                        Category: <strong style="color: #F8FAFC;">{safe_html(rec.get('project_type'))}</strong> •
                        District: <strong style="color: #F8FAFC;">{safe_html(rec.get('district'))}</strong> •
                        Locality: <strong style="color: #F8FAFC;">{safe_html(rec.get('locality'))}</strong> •
                        Status: <strong style="color: #F8FAFC;">{safe_html(rec.get('status'))}</strong>
                    </div>
                </div>
                {audit_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

        insp_c1, insp_c2 = st.columns([1.15, 1.15], gap="medium")
        with insp_c1:
            st.markdown(
                f"""
                <div style="background: rgba(14, 23, 47, 0.75); border: 1px solid {COLOR_CARD_BORDER}; border-radius: 10px; padding: 16px;">
                    <div style="font-weight: 700; color: #38BDF8; font-size: 0.9rem; margin-bottom: 10px;">Financial, Timeline & Comparison Details</div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 0.84rem; color: #94A3B8;">
                        <div>Sanctioned Amount: <strong style="color: #F8FAFC;">{safe_html(format_inr(rec.get('sanctioned_amount')))}</strong></div>
                        <div>Expenditure: <strong style="color: #38BDF8;">{safe_html(format_inr(rec.get('expenditure')))}</strong></div>
                        <div>Exp / Sanction Ratio: <strong style="color: #F8FAFC;">{ratio_display}</strong></div>
                        <div>Peer Cost Median: <strong style="color: #F8FAFC;">{peer_med_display}</strong></div>
                        <div>Start Date: <strong style="color: #F8FAFC;">{safe_html(rec.get('start_date_raw') or rec.get('start_date'))}</strong></div>
                        <div>Completion Date: <strong style="color: #F8FAFC;">{safe_html(rec.get('completion_date_raw') or rec.get('completion_date'))}</strong></div>
                        <div>Execution Duration: <strong style="color: #F8FAFC;">{dur_display}</strong></div>
                        <div>Sector Median Duration: <strong style="color: #F8FAFC;">{dur_med_display}</strong></div>
                        <div>Quantity: <strong style="color: #F8FAFC;">{qty_display}</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with insp_c2:
            o1_stat = "Flagged" if bool(rec.get("is_cost_anomaly", False)) else "Unflagged"
            o2_stat = "Flagged" if bool(rec.get("is_duplicate_flag", False)) else "Unflagged"
            o3_stat = "Flagged" if bool(rec.get("is_timeline_anomaly", False)) else "Unflagged"
            o4_stat = "Flagged" if bool(rec.get("is_ai_anomaly", False)) else "Unflagged by Model"

            ai_score_val = rec.get("ai_anomaly_score")
            ai_score_disp = f"{float(ai_score_val):.4f}" if pd.notna(ai_score_val) else "Not Available"
            ai_rank_val = rec.get("ai_anomaly_rank")
            ai_rank_disp = f"#{int(ai_rank_val)}" if pd.notna(ai_rank_val) and int(ai_rank_val) > 0 else "Not Available"

            st.markdown(
                f"""
                <div style="background: rgba(14, 23, 47, 0.75); border: 1px solid {COLOR_CARD_BORDER}; border-radius: 10px; padding: 16px;">
                    <div style="font-weight: 700; color: #38BDF8; font-size: 0.9rem; margin-bottom: 10px;">Detector Findings Breakdown</div>
                    <div style="font-size: 0.82rem; color: #CBD5E1; line-height: 1.5;">
                        <div style="margin-bottom: 8px; padding: 8px; background: #0B132B; border-radius: 6px; border-left: 3px solid #38BDF8;">
                            <strong style="color: #38BDF8;">1. Statistical Finding (O1 Cost — {o1_stat}):</strong><br>
                            {safe_html(rec.get('cost_flag_reason'))}
                        </div>
                        <div style="margin-bottom: 8px; padding: 8px; background: #0B132B; border-radius: 6px; border-left: 3px solid #F59E0B;">
                            <strong style="color: #F59E0B;">2. Rule-Based Findings (O2 Duplicate: {o2_stat} | O3 Timeline: {o3_stat}):</strong><br>
                            <strong>Duplicate:</strong> {safe_html(rec.get('duplicate_reason'), 'No duplicate match triggered.')}<br>
                            <strong>Timeline:</strong> {safe_html(rec.get('timeline_flag_reason'), 'No timeline issue triggered.')}
                        </div>
                        <div style="padding: 8px; background: #0B132B; border-radius: 6px; border-left: 3px solid #A855F7;">
                            <strong style="color: #A855F7;">3. Machine Learning Score (O4 Isolation Forest — {o4_stat}):</strong><br>
                            Score: <strong>{ai_score_disp}</strong> (Priority Rank: <strong>{ai_rank_disp}</strong>; screening score, not a fraud probability).<br>
                            {safe_html(rec.get('ai_flag_reason'))}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        review_statuses = ["New", "Reviewing", "Confirmed data issue", "Not an issue", "Follow-up required"]
        curr_status = safe_display(rec.get("review_status"), "New")
        curr_idx = review_statuses.index(curr_status) if curr_status in review_statuses else 0

        col_status_sel, col_disc = st.columns([1, 2], gap="medium")
        with col_status_sel:
            updated_status = st.selectbox(
                "Update Review Workflow Status:",
                review_statuses,
                index=curr_idx,
                key=f"records_status_update_{selected_id}",
            )
            if updated_status != curr_status:
                match_idxs = df[df["project_id"].astype(str) == selected_id].index
                if len(match_idxs) > 0:
                    st.session_state["df"].at[match_idxs[0], "review_status"] = updated_status
                    st.success(f"Updated status of {selected_id} to '{updated_status}'")
                    st.rerun()
        with col_disc:
            st.info(
                "⚖️ **Verification Notice:** Detected anomalies indicate statistical outliers, chronological discrepancies, or candidate duplicates requiring further human verification and do not establish fraud."
            )
    else:
        st.info("No records loaded in the current session.")

render_bottom_banner(is_synthetic=is_synthetic)
