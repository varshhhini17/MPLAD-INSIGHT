"""
Page 3: Objective 2 - Duplicate Project Detection for MPLAD-Insight.

Detects exact duplicate records (matching IDs or identical descriptions & spend)
and candidate/potential duplicates using fuzzy string similarity and location alignment.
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
from src.ui_theme import (
    inject_custom_theme,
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

st.set_page_config(page_title="Duplicate Detection | MPLAD-Insight", page_icon="📑", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state or "candidate_pairs" not in st.session_state:
    render_top_navbar("Duplicate Detection", "Find similar or repeated projects")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
candidate_pairs = st.session_state["candidate_pairs"]
meta = st.session_state.get("meta", {})
qa = st.session_state.get("qa", {})
model_meta = st.session_state.get("model_meta", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "Duplicate Detection",
    f"Audit exact and potential duplicate works across {len(df)} project records",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))
render_objective_readiness_warnings(qa, model_meta, df, target_objective="O2")

# --- Non-Wrongdoing Administrative Disclaimer ---
st.markdown(
    """
    <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 1.2rem;">⚖️</span>
        <span style="font-size: 0.83rem; color: #94A3B8; line-height: 1.45;">
            <strong style="color: #F8FAFC;">Administrative Verification Notice:</strong> Candidate duplicate flags indicate textual or location similarities
            requiring verification. <em>A match flag does not prove wrongdoing, intentional duplication, or fraud.</em>
            Legitimate multi-phase sanctions, annual maintenance tenders, or standard title templates frequently produce similar descriptions.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Summary KPI Cards (Objective 2) ---
exact_id_count = int((df["duplicate_type"] == "EXACT_ID").sum()) if "duplicate_type" in df.columns else 0
exact_rec_count = int((df["duplicate_type"] == "EXACT_RECORD").sum()) if "duplicate_type" in df.columns else 0
total_pairs = len(candidate_pairs)
total_flagged_rows = int(df["is_duplicate_flag"].sum()) if "is_duplicate_flag" in df.columns else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        render_kpi_card(
            title="Candidate Match Pairs",
            value=f"{total_pairs:,}",
            delta="Pairwise Matches",
            icon="👥",
            icon_bg="rgba(56, 189, 248, 0.15)",
            icon_color="#38BDF8",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        render_kpi_card(
            title="Exact ID Collisions",
            value=f"{exact_id_count:,}",
            delta="Duplicate IDs",
            icon="🆔",
            icon_bg="rgba(239, 68, 68, 0.15)",
            icon_color="#EF4444",
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        render_kpi_card(
            title="Exact Record Duplicates",
            value=f"{exact_rec_count:,}",
            delta="Title + Dist + Cost",
            icon="📋",
            icon_bg="rgba(245, 158, 11, 0.15)",
            icon_color="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        render_kpi_card(
            title="Flagged Records",
            value=f"{total_flagged_rows:,}",
            delta="Involved in Matches",
            icon="⚠️",
            icon_bg="rgba(168, 85, 247, 0.15)",
            icon_color="#A855F7",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# --- Top Visual Layout: Candidate Pairs Summary + Stat Card ---
col_table, col_card = st.columns([1.8, 1], gap="medium")

with col_table:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">👥 Candidate Duplicate Pairs Index</div>
            <div class="glass-panel-sub">Pairs detected using SequenceMatcher text similarity, location alignment, and expenditure proximity (heuristic match scores, not calibrated probabilities)</div>
            """,
            unsafe_allow_html=True,
        )

        if candidate_pairs:
            table_rows = []
            for pair in candidate_pairs:
                score_val = float(pair.get("similarity_score", 0.0))
                table_rows.append({
                    "Project 1": safe_display(pair.get("id_a")),
                    "Project 2": safe_display(pair.get("id_b")),
                    "Heuristic Match Score": f"{score_val:.2f} / 1.00",
                    "Match Type": safe_display(pair.get("match_type"), "POTENTIAL_MATCH"),
                })
            pairs_df = pd.DataFrame(table_rows)
            st.dataframe(pairs_df, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                """
                <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 35px 20px; text-align: center; color: #94A3B8;">
                    <div style="font-size: 2rem; margin-bottom: 6px;">✅</div>
                    <div style="font-weight: 600; color: #34D399; font-size: 1rem;">No Duplicate Works Discovered</div>
                    <div style="font-size: 0.82rem; margin-top: 4px;">No exact duplicates or candidate matches exceeded detection thresholds.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with col_card:
    if candidate_pairs:
        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, #2D1525 0%, #1F1329 100%);
                        border: 1px solid rgba(239, 68, 68, 0.35);
                        border-radius: 12px;
                        padding: 30px 22px;
                        text-align: center;
                        box-shadow: 0 6px 20px rgba(239, 68, 68, 0.15);
                        display: flex;
                        flex-direction: column;
                        align-items: center;
                        justify-content: center;
                        height: 100%;">
                <div style="font-size: 2.2rem; margin-bottom: 6px;">📋</div>
                <div style="font-size: 1.55rem; font-weight: 700; color: #FFFFFF; line-height: 1.2;">
                    {total_pairs} Candidate Pair(s) Found
                </div>
                <div style="color: #FDA4AF; font-size: 0.84rem; margin: 8px 0 0 0;">
                    Requires side-by-side verification of scope, location, and execution dates.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="background: linear-gradient(145deg, #06281E 0%, #0B1E2B 100%);
                        border: 1px solid rgba(16, 185, 129, 0.35);
                        border-radius: 12px;
                        padding: 30px 22px;
                        text-align: center;
                        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.15);
                        display: flex;
                        flex-direction: column;
                        align-items: center;
                        justify-content: center;
                        height: 100%;">
                <div style="font-size: 2.2rem; margin-bottom: 6px;">🛡️</div>
                <div style="font-size: 1.4rem; font-weight: 700; color: #FFFFFF; line-height: 1.2;">
                    Zero Duplicate Collisions
                </div>
                <div style="color: #6EE7B7; font-size: 0.84rem; margin: 8px 0 0 0;">
                    No duplicate identifiers or similar record pairs exceeded threshold.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# --- Detailed Side-by-Side Match Evidence & Audit Comparison ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">🔎 Side-by-Side Match Evidence & Audit Comparison</div>
        <div class="glass-panel-sub">Inspect individual paired records with comparative specifications and detector rationale</div>
        """,
        unsafe_allow_html=True,
    )

    if candidate_pairs:
        id_map = {}
        if "project_id" in df.columns:
            for _, r in df.iterrows():
                id_map[str(r.get("project_id"))] = r

        for idx, pair in enumerate(candidate_pairs):
            score_val = float(pair.get("similarity_score", 0.0))
            match_type = safe_display(pair.get("match_type"), "POTENTIAL_MATCH")
            match_type_html = safe_html(match_type, "POTENTIAL_MATCH")
            is_exact = match_type in ("EXACT_ID", "EXACT_RECORD")
            badge_class = "badge-flagged" if is_exact else "badge-info"

            row_a = id_map.get(str(pair.get("id_a")))
            row_b = id_map.get(str(pair.get("id_b")))

            st.markdown(
                f"""
                <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid {COLOR_CARD_BORDER}; border-radius: 10px; padding: 16px; margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <div style="font-weight: 700; color: #F8FAFC; font-size: 1.02rem;">
                            Candidate Pair #{idx+1} — <span style="color: {'#EF4444' if is_exact else '#38BDF8'};">{match_type_html}</span>
                        </div>
                        <span class="badge {badge_class}">HEURISTIC MATCH SCORE: {score_val:.2f} / 1.00</span>
                    </div>
                    <div style="background: #0B132B; border-radius: 6px; padding: 10px 14px; font-size: 0.84rem; color: #38BDF8; border-left: 3px solid {'#EF4444' if is_exact else '#38BDF8'};">
                        <strong>Detector Evidence:</strong> {safe_html(pair.get('evidence'))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_a, col_b = st.columns(2, gap="medium")

            for target_col, tag_label, p_id, p_name, row_obj in [
                (col_a, "PRIMARY CANDIDATE", safe_html(pair.get("id_a")), safe_html(pair.get("name_a")), row_a),
                (col_b, "MATCHED TARGET", safe_html(pair.get("id_b")), safe_html(pair.get("name_b")), row_b),
            ]:
                with target_col:
                    dist_s = safe_html(row_obj.get("district")) if row_obj is not None else "Not Available"
                    sec_s = safe_html(row_obj.get("project_type")) if row_obj is not None else "Not Available"
                    loc_s = safe_html(row_obj.get("locality")) if row_obj is not None else "Not Available"
                    exp_raw = row_obj.get("expenditure") if row_obj is not None else None
                    cost_s = f"₹{float(exp_raw):,.2f} L" if pd.notna(exp_raw) else "Not Available"
                    date_s = safe_html(row_obj.get("start_date_raw") or row_obj.get("start_date")) if row_obj is not None else "Not Available"

                    st.markdown(
                        f"""
                        <div style="background: #0E172F; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 8px; padding: 14px; font-size: 0.85rem;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                                <strong style="color: #38BDF8; font-size: 0.95rem;">Record: <code>{p_id}</code></strong>
                                <span style="color: #94A3B8; font-size: 0.78rem;">{tag_label}</span>
                            </div>
                            <div style="color: #F8FAFC; font-weight: 600; margin-bottom: 10px; min-height: 38px;">
                                {p_name}
                            </div>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; color: #94A3B8; font-size: 0.82rem; border-top: 1px solid rgba(56, 189, 248, 0.1); padding-top: 8px;">
                                <div>District: <strong style="color: #CBD5E1;">{dist_s}</strong></div>
                                <div>Locality: <strong style="color: #CBD5E1;">{loc_s}</strong></div>
                                <div>Sector: <strong style="color: #CBD5E1;">{sec_s}</strong></div>
                                <div>Cost: <strong style="color: #38BDF8;">{cost_s}</strong></div>
                                <div>Start Date: <strong style="color: #CBD5E1;">{date_s}</strong></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 35px 20px; text-align: center; color: #94A3B8;">
                <div style="font-size: 2rem; margin-bottom: 6px;">🔍</div>
                <div style="font-weight: 600; color: #CBD5E1;">No Candidate Pairs to Review</div>
                <div style="font-size: 0.82rem;">The current dataset contains no records exceeding the duplicate matching threshold.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_bottom_banner(is_synthetic=is_synthetic)
