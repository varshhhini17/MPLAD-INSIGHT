"""Page 3: Objective 2 - Duplicate Project Detection."""

import streamlit as st
import pandas as pd

st.set_page_config(page_title="Duplicate Detection | MPLAD-Insight", page_icon="👥", layout="wide")

if "df" not in st.session_state or "candidate_pairs" not in st.session_state:
    st.warning("Please load data from Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
candidate_pairs = st.session_state["candidate_pairs"]

st.title("👥 Objective 2: Duplicate Project Detection")
st.markdown(
    "Detects exact duplicate records (matching IDs or identical description, district, and expenditure) "
    "and surfaces potential/fuzzy duplicate works using string similarity and location alignment."
)

c1, c2, c3 = st.columns(3)
exact_id_count = int((df["duplicate_type"] == "EXACT_ID").sum())
exact_rec_count = int((df["duplicate_type"] == "EXACT_RECORD").sum())
potential_count = len(candidate_pairs)

with c1:
    st.metric("Exact ID Collisions", exact_id_count)
with c2:
    st.metric("Exact Record Duplicates", exact_rec_count)
with c3:
    st.metric("Candidate Match Pairs", potential_count)

st.markdown("---")
st.subheader("Candidate Duplicate Pairs & Matching Evidence")

if candidate_pairs:
    for idx, pair in enumerate(candidate_pairs):
        with st.container():
            st.markdown(f"#### Match #{idx+1} — {pair['match_type']} (Confidence: {pair['similarity_score']:.0%})")
            st.info(f"**Evidence:** {pair['evidence']}")
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Record A (`{pair['id_a']}`):**")
                st.write(f"*{pair['name_a']}*")
            with col_b:
                st.write(f"**Record B (`{pair['id_b']}`):**")
                st.write(f"*{pair['name_b']}*")
            st.markdown("---")
else:
    st.success("No duplicate or candidate matching works discovered.")
