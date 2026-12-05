# MPLAD-Insight: Canonical Data Schema & Data Dictionary

This document defines the canonical schema, field roles, requirement levels, and fallback handling for the **MPLAD-Insight** anomaly detection platform.

---

## 1. Field Specifications by Objective

| Canonical Field Name | Type | Requirement Level | Relevant Objectives | Description & Preservation Policy |
| :--- | :--- | :--- | :--- | :--- |
| `project_id` | String | **Preferred** (Identifier) | O2 (Duplicates), Tracking | Unique work identifier. **Leading zeros must be preserved** (e.g., `'00124'` must not become `124`). If absent, an indexed identifier is assigned for tracking. |
| `work_name` | String | **Required for O2 & UI** | O2 (Duplicates), UI | Description/title of the sanctioned work. Normalized text used for fuzzy matching while original description is preserved. |
| `project_type` | String / Category | **Preferred** | O1 (Peer group), O4 (Features) | Sector or category (e.g., `"Roads & Bridges"`, `"Drinking Water"`). Defaults to `'Unspecified Sector'` if absent. |
| `district` | String | **Preferred** | O1 (Peer group), O2, O4 | District location. Essential for geographical peer baselines in O1. Defaults to `'Unspecified District'` if absent. |
| `locality` | String | **Optional** | O2 (Fuzzy match) | Block, Taluk, Gram Panchayat, or Ward. Refines candidate matching when present. |
| `sanctioned_amount` | Numeric (Float) | **Optional** | O4, Audit | Administratively sanctioned cost limit. **Must never be confused with or copied to actual expenditure.** |
| `expenditure` | Numeric (Float) | **Required for O1 & O4** | O1 (Cost Outliers), O4 (AI Anomaly) | Actual disbursed or spent amount. Unparseable, negative, or zero values are isolated and reported in the QA report. |
| `quantity` | Numeric (Float) | **Optional (Never Assumed)** | O1 (Unit-rate) | Physical measurement (e.g., length, count, area). **Never assumed to exist.** |
| `quantity_unit` | String | **Optional (Never Assumed)** | O1 (Unit-rate) | Unit of measurement (e.g., `'km'`, `'meters'`, `'units'`). Only used if consistent across a peer group. |
| `start_date` | Date (YYYY-MM-DD) | **Required for O3** | O3 (Timelines), O4 | Administrative approval, sanction, or commencement date. Unparseable dates are logged as QA issues. |
| `completion_date` | Date (YYYY-MM-DD) | **Required for O3 duration** | O3 (Timelines), O4 | Recorded date of physical completion. Can be blank for ongoing or stalled projects. |
| `status` | Category | **Preferred** | O3 (Filter), O4 | Current execution status (`Completed`, `In Progress`, `Sanctioned`). Used to check for missing completion dates. |
| `source_name` | String | **Required in metadata** | Provenance | Name of dataset snapshot, public portal, or uploaded file. |
| `retrieved_at` | Datetime / ISO | **Required in metadata** | Provenance | Timestamp indicating when the data snapshot was ingested. |
| `is_synthetic` | Boolean | **Required** | Transparency & Ethics | Explicitly set to `True` for synthetic benchmarks and `False` for official records. |

> **Fields Never Assumed to Exist:**
> Under standard public MPLADS reporting, fields such as `quantity`, `quantity_unit`, `contractor_name`, `tender_id`, and `revised_sanction_amount` are frequently absent. The ingestion layer **never assumes their presence** and disables unit-cost checks when they are omitted.

---

## 2. Objective-to-Field Mapping Matrix

| Objective | Mandatory Fields | Optional / Enhancing Fields | Graceful Degradation Strategy if Missing |
| :--- | :--- | :--- | :--- |
| **O1: Unusual Cost / Expenditure** | `expenditure` | `district`, `project_type`, `sanctioned_amount`, `status`, `quantity` | Falls back from `district :: project_type` to `project_type` baseline if cluster size $< 4$; suppresses flags if category size $< 4$ or for ongoing low/zero spend. |
| **O2: Duplicate Project Detection** | `work_name` | `project_id`, `district`, `locality`, `expenditure` | Flags exact IDs/records and candidate duplicates using corroborated district/locality/spend signals; avoids flagging distinct localities solely on text similarity. |
| **O3: Timeline Anomaly Detection** | `start_date` | `completion_date`, `status`, `project_type` | Flags unparseable date formats, chronology inversions, short/extreme durations, and status mismatches without flagging ongoing works for blank completion dates. |
| **O4: AI Isolation Forest Detection** | `expenditure` | `sanctioned_amount`, `duration_days`, `cost_ratio`, `project_type` | Requires $\ge 10$ records with non-constant valid features; disables gracefully with diagnostic notice when insufficient. |

---

## 3. Data Ingestion & Validation Rules

1. **Raw Preservation**: Original columns, header names, and raw string values are preserved in an unmodified DataFrame (`raw_df`).
2. **Leading Zeros**: `project_id` is parsed strictly as a string (`dtype=object`/`string`) to avoid truncating leading zeros (e.g., `'00742'`).
3. **No Silent Coercion**:
   - Dates that cannot be parsed are recorded in the QA diagnostic report along with their raw input values.
   - Non-numeric or missing amounts are flagged as data quality issues and are never silently converted into `0.0`.
4. **Encoding & Currency Formatting**:
   - CSV ingestion handles UTF-8 BOM (`utf-8-sig`) and falls back to `latin-1`.
   - Currency markers (`₹`, `Rs.`) and thousands commas are stripped prior to numeric parsing while leaving raw strings untouched in `*_raw`.
5. **Validation & Benchmark Separation**:
   - Empty files (0 bytes) or header-only CSVs trigger clear, user-facing validation errors (`DataIngestionError`).
   - Missing mandatory fields for a specific objective trigger informative warnings rather than unhandled application crashes.
   - Evaluation labels live separately in `data/synthetic_ground_truth.csv` and are never passed to detector modules.
