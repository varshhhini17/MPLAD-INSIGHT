# MPLAD-Insight: AI Anomaly Detection in MPLADS Project Records

A transparent, explainable machine learning and rule-based audit platform designed to analyze Member of Parliament Local Area Development Scheme (MPLADS) civil project records for unusual patterns, chronological inconsistencies, and potential duplicate works.

---

## 🎯 Four Core Objectives

1. **Unusual Project Cost / Expenditure Detection (O1)**
   - Robust statistical peer comparison using Interquartile Range (IQR) and Median Absolute Deviation (MAD) within district and sector clusters.
   - Automatically checks peer group sample size; suppresses false alarms if fewer than 4 peer records exist.
   - Detects negative, zero, and extreme expenditure outliers.

2. **Exact and Potential Duplicate Project Detection (O2)**
   - Detects exact `project_id` collisions and exact record matches (identical description, district, and expenditure).
   - Identifies candidate/potential duplicates using normalized string similarity (`SequenceMatcher`) combined with location and cost proximity.
   - Outputs side-by-side matching evidence and similarity confidence metrics.

3. **Project Timeline Anomaly Detection (O3)**
   - Identifies chronological inconsistencies (e.g., recorded completion date preceding start date).
   - Detects suspiciously short execution durations (≤ 1 day for non-trivial capital infrastructure works).
   - Identifies extreme durations (> 5 years) and delays relative to peer averages.

4. **AI-Based Anomaly Detection using Isolation Forest (O4)**
   - Unsupervised ensemble model (`scikit-learn` Isolation Forest) detecting multi-attribute anomalous combinations (log-expenditure, duration, cost variance, sector encoding).
   - Generates normalized anomaly scores (0.0 to 1.0) and priority rankings.
   - Gracefully disables scoring with a clear diagnostic notice if sample size or feature variance is inadequate.

---

## 📂 Project Architecture

```
mplad-insight/
├── data/
│   ├── raw/                       # Raw downloaded/provided snapshots
│   ├── processed/                 # Cached cleaned tables
│   └── synthetic_demo.csv         # Labelled synthetic dataset with benchmark anomalies
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # CSV ingestion, provenance, canonical mapping
│   ├── data_cleaning.py           # Schema validation, type coercion, QA report
│   ├── features.py                # Duration, log expenditure, peer grouping
│   ├── cost_checks.py             # Objective 1: Robust peer cost checks
│   ├── duplicate_checks.py        # Objective 2: Exact & fuzzy duplicate matcher
│   ├── timeline_checks.py         # Objective 3: Chronology & duration checks
│   ├── anomaly_model.py           # Objective 4: Isolation Forest AI baseline
│   ├── flag_aggregator.py         # Multi-objective flag unification & review workflow
│   ├── reporting.py               # Audit report & export formatting
│   └── app.py                     # Main Streamlit dashboard
├── pages/
│   ├── 1_Project_Records.py       # Record search, filtering, and deep dive
│   ├── 2_Cost_Analysis.py         # Objective 1 peer distribution and box plots
│   ├── 3_Duplicate_Detection.py   # Objective 2 duplicate pairs & match evidence
│   ├── 4_Timeline_Analysis.py     # Objective 3 chronological validation & histograms
│   ├── 5_AI_Anomaly_Explorer.py   # Objective 4 Isolation Forest score explorer
│   └── 6_Reports_Export.py        # Filtered CSV and markdown report exports
├── tests/
│   ├── conftest.py
│   ├── test_data_cleaning.py
│   ├── test_cost_checks.py
│   ├── test_duplicate_checks.py
│   ├── test_timeline_checks.py
│   ├── test_anomaly_model.py
│   └── test_pipeline.py
├── data_dictionary.md             # Detailed canonical schema and field requirements
├── pytest.ini                     # Pytest configuration
├── requirements.txt               # Dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Activate Environment & Install Dependencies
```bash
# Python 3.11+ is recommended
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
.\.venv\Scripts\pytest -v
```

### 3. Launch Interactive Streamlit Dashboard
```bash
.\.venv\Scripts\streamlit run src/app.py
```

---

## ⚖️ Ethical & Non-Fraud Disclaimer
Flagged records indicate statistical anomalies, data entry inconsistencies, or candidate duplicate entries requiring **administrative review**.
An anomaly flag **does not constitute evidence or proof of corruption, fraud, or wrongdoing**. Legitimate factors such as rough terrain, emergency tenders, price escalation, or revisions naturally cause cost and timeline variance.
