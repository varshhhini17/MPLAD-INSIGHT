# MPLAD-Insight: Anomaly Detection in MPLADS Project Records

An academic third-year, fifth-semester CSE mini project built with Python, Streamlit, and scikit-learn to screen Member of Parliament Local Area Development Scheme (MPLADS) project CSV records across four anomaly-detection objectives.

> **Scope Note**: MPLAD-Insight is an educational screening and administrative review tool, **not** an enterprise government platform or proof-of-fraud system.

---

## Core Objectives

1. **O1 — Unusual Cost / Expenditure Detection (`src/cost_checks.py`)**
   - Compares expenditures within `district :: project_type` peer groups using median and Interquartile Range (IQR) bounds, falling back to category-level (`project_type`) comparison when district cluster sample size `< 4`.
   - Respects ongoing/non-completed statuses (`In Progress`, `Ongoing`, `Sanctioned`, etc.) so partial or zero spend on active works is not automatically flagged as a low-spend anomaly.
   - Retains `sanctioned_amount` vs `expenditure` comparison as a supplementary indicator (`cost_sanction_status`) rather than the primary outlier trigger.

2. **O2 — Exact & Potential Duplicate Detection (`src/duplicate_checks.py`)**
   - Flags repeated dataset records (`EXACT_ID` collisions and `EXACT_RECORD` matches) and candidate duplicate works (`POTENTIAL_MATCH`) using `SequenceMatcher` text similarity with district blocking and corroborating location/cost alignment.
   - Suppresses false positives across distinct localities, wards, or districts; reports **heuristic match scores (0.00–1.00)** rather than calibrated probabilities.

3. **O3 — Timeline Anomaly Detection (`src/timeline_checks.py`)**
   - Detects invalid/unparseable date formats (`INVALID_DATE_FORMAT`), status-date mismatches (`MISSING_DATE_COMPLETED`, `STATUS_DATE_MISMATCH`), chronological inversions (`COMPLETION_BEFORE_START`), short durations (`SUSPICIOUSLY_SHORT`, `<= 1` day with `> 2.0L` spend), and extreme/category-outlier durations (`EXTREME_DURATION`).
   - Does not flag ongoing works for missing completion dates and does not claim missed contractual deadlines without a deadline column.

4. **O4 — Isolation Forest Anomaly Explorer (`src/anomaly_model.py`)**
   - Unsupervised `scikit-learn` `IsolationForest` (`random_state=42`, configurable `contamination`) trained on `log_expenditure`, `log_sanctioned_amount`, `cost_ratio`, `duration_days_clean`, and bounded sector indicators while strictly excluding `project_id`, `work_name`, and rule labels.
   - Outputs normalized screening priority scores (`0.0–1.0`), rankings, cutoff metadata, and standardized feature deviation notes (`|z| >= 1.5`). Scores are screening priorities, **not** probabilities of fraud.

---

## Project Architecture

```text
mplad-insight/
├── .streamlit/config.toml            # Dark navy Streamlit theme configuration
├── data/
│   ├── raw/                          # Raw CSV snapshots
│   ├── processed/                    # Processed outputs
│   ├── synthetic_demo.csv            # 30-row synthetic benchmark dataset
│   ├── synthetic_ground_truth.csv    # Separate evaluation ground-truth labels (30-row)
│   ├── synthetic_extended_1000.csv   # 1,000-row extended synthetic benchmark dataset
│   └── synthetic_extended_ground_truth.csv # Independent ground-truth scenario labels (1,000-row)
├── reports/
│   ├── extended_evaluation_results.csv  # Tabular multi-seed evaluation metrics
│   └── extended_evaluation_report.md    # Extended comparative analysis & dataset methodology
├── src/
│   ├── __init__.py
│   ├── app.py                        # Main entrypoint: Secrets auth, sidebar upload/template, Portfolio Overview
│   ├── auth.py                       # Streamlit Secrets credential & PBKDF2-HMAC-SHA256 verification
│   ├── ui_theme.py                   # Shared dark navy CSS, st.logo, dataset banner, readiness warnings
│   ├── assets/                       # logo.svg, parliament.jpg, emblem_of_india.svg
│   ├── data_loader.py                # CSV ingestion, leading-zero preservation, header mapping
│   ├── data_cleaning.py              # Validation, mixed date parsing, QA diagnostic report
│   ├── features.py                   # Derived analytical features
│   ├── cost_checks.py                # O1 cost anomaly detector
│   ├── duplicate_checks.py           # O2 duplicate & heuristic fuzzy detector
│   ├── timeline_checks.py            # O3 chronology & duration detector
│   ├── anomaly_model.py              # O4 Isolation Forest detector
│   ├── flag_aggregator.py            # Multi-objective flag aggregation & summary metrics
│   ├── reporting.py                  # Export DataFrame & Markdown audit report generator
│   ├── generate_extended_dataset.py  # Reproducible 1,000-row synthetic benchmark generator
│   ├── evaluate.py                   # Benchmark & multi-seed evaluation CLI (O1–O4 + combined)
│   └── pages/                        # Canonical Streamlit multipage directory
│       ├── 1_Project_Records.py      # Record search, filters & unified Quick Finding Inspector
│       ├── 2_Cost_Analysis.py        # O1 cost distribution & top anomalies table
│       ├── 3_Duplicate_Detection.py  # O2 candidate pairs & side-by-side comparison
│       ├── 4_Timeline_Analysis.py    # O3 timeline KPIs, histograms & chronology inspector
│       ├── 5_AI_Anomaly_Explorer.py  # O4 Isolation Forest score distribution & ranked table
│       └── 6_Reports_Export.py       # Scoped CSV & Markdown audit report downloads
├── tests/                            # Pytest suite (unit, integration, evaluation & AppTest smoke tests)
├── data_dictionary.md                # Canonical schema & graceful-degradation specification
├── pytest.ini                        # Pytest config
├── requirements.txt                  # Core Python dependencies
└── README.md
```

---

## Getting Started

### 1. Environment & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Full Test Suite (Unit, Pipeline, Evaluation & AppTest)
```powershell
.\.venv\Scripts\pytest -v
```

### 3. Run Standalone & Extended Benchmark Evaluations
```powershell
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m src.evaluate --extended --save-reports
```

### 4. Configure Streamlit Secrets (Required Before Login)
Authentication is enforced via hashed passwords in Streamlit Secrets (`[auth.users]`). Generate a salted PBKDF2-HMAC-SHA256 hash using Python:
```powershell
.\.venv\Scripts\python.exe -c "from src.auth import hash_password; print(hash_password('YOUR_CHOSEN_PASSWORD'))"
```
Create `.streamlit/secrets.toml` locally (already excluded by `.gitignore`) or paste into **App Settings → Secrets** on Streamlit Community Cloud:
```toml
[auth.users]
auditor = "pbkdf2_sha256$260000$<salt_hex>$<digest_hex>"
```
> **Fail-Closed Security**: If `[auth.users]` is missing or empty, sign-in remains locked and cannot be bypassed.

### 5. Launch Local Streamlit Application
```powershell
.\.venv\Scripts\streamlit run src/app.py
```
- Sign in with your configured `[auth.users]` credentials.
- Switch between `Synthetic Demo Benchmark` (`data/synthetic_demo.csv`) and `Upload Custom CSV` (including a downloadable `mplad_insight_template.csv` schema template) in the Dashboard sidebar.

---

## Verified Benchmark Evaluation (`data/synthetic_demo.csv`, n=30)

Evaluated strictly against separate ground-truth labels in `data/synthetic_ground_truth.csv` (`contamination=0.10`, `random_state=42`):

| Module | TP | FP | FN | TN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **O1: Cost Anomalies** | 2 | 0 | 0 | 28 | 1.0000 | 1.0000 | 1.0000 |
| **O2: Duplicate (Record-Level)** | 5 | 0 | 0 | 25 | 1.0000 | 1.0000 | 1.0000 |
| **O3: Timeline Anomalies** | 3 | 0 | 0 | 27 | 1.0000 | 1.0000 | 1.0000 |
| **O4: Isolation Forest** | 3 | 0 | 1 | 26 | 1.0000 | 0.7500 | 0.8571 |
| **Combined System** | 10 | 0 | 0 | 20 | 1.0000 | 1.0000 | 1.0000 |

- **Phase 2 vs Phase 3 Improvement**: Eliminated **21 duplicate detection false positives** across distinct wards/localities (reducing O2 flagged records from `26/30` with `39` pairs down to `5/30` with `4` pairs, and total unique flagged records from `29/30` down to `10/30`).
- **O4 Contamination Note**: Because `contamination=0.10` selects the top 10% (`3` of `30`) scores, 1 of the 4 extreme multivariate benchmark records is outside the 3-record cutoff (`Recall = 0.75`).

### Extended 1,000-Record & Unseen Holdout Multi-Seed Benchmark

Generated reproducibly via `src/generate_extended_dataset.py` (`166` scenario-assigned anomalies / `834` normal & hard-negative records across 8 states, 24 districts, and 6 work categories) and evaluated at `contamination=0.10`:

| Module | Dev n=1,000 (Acc / Prec / Rec / F1) | Unseen Holdout Seeds 777, 888, 999 (F1 Mean ± Std) |
| :--- | :---: | :---: |
| **O1: Cost Anomalies** | `0.9850 / 0.9057 / 0.8276 / 0.8649` | `0.8792 ± 0.0086` |
| **O2: Duplicate (Record-Level)** | `0.9960 / 0.9091 / 1.0000 / 0.9524` | `0.9841 ± 0.0224` |
| **O3: Timeline Anomalies** | `0.9980 / 1.0000 / 0.9655 / 0.9825` | `0.9825 ± 0.0000` |
| **O4: Isolation Forest** | `0.9500 / 0.6500 / 0.8125 / 0.7222` | `0.7629 ± 0.0262` |
| **Combined System** | `0.9710 / 0.8827 / 0.9518 / 0.9159` | `0.9426 ± 0.0107` |

- **Fixed Contamination Note**: `IsolationForest` flags the top `contamination` proportion (`10%` default) of records regardless of true anomaly prevalence; users can adjust the sidebar slider during exploratory review, and ground-truth prevalence is never hardcoded as a production threshold.
- Detailed tables, confusion matrices, execution timings, FP/FN root-cause analysis, and public MPLADS portal investigation (`mplads.gov.in`, `data.gov.in`, `cag.gov.in`, `dataful.in`, `Vonter/india-mplads-works`) are saved in [reports/extended_evaluation_report.md](reports/extended_evaluation_report.md) and [reports/extended_evaluation_results.csv](reports/extended_evaluation_results.csv).

---

## Known Limitations & Disclaimers

- **Academic Scope & Access Control**: Authentication uses administrator-configured Streamlit Secrets hashes (`[auth.users]`) suitable for a controlled academic evaluation deployment; multi-user database persistence and role-based access control (RBAC) are out of scope. MPLAD-Insight is a student academic mini project and is **not** an official government portal.
- **Unlabeled Real Datasets**: Uploaded real MPLADS CSV files lack verified ground-truth labels; the app reports algorithmic screening findings rather than validated accuracy metrics.
- **Optional Field Availability**: Public MPLADS exports frequently omit physical quantities, expected deadlines, or completion dates for ongoing works; missing-field readiness warnings are surfaced per objective without fabricating missing data.
- **Non-Fraud Notice**: An anomaly flag, heuristic match score, or Isolation Forest priority rank does **not** prove corruption, fraud, or legal non-compliance; all flagged records require human administrative verification.
