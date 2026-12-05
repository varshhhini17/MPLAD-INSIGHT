# MPLAD-Insight Phase 8 Extended Benchmark Evaluation Report

## 1. Original 30-Record Benchmark (`data/synthetic_demo.csv`)

- **Records**: 30 | **Candidate Pairs**: 4 | **Execution Time**: 0.2679s

| Module | TP | FP | FN | TN | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN,FP],[FN,TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| O1_Cost | 2 | 0 | 0 | 28 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[28, 0], [0, 2]]` |
| O2_Duplicate (Record-Level) | 5 | 0 | 0 | 25 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[25, 0], [0, 5]]` |
| O3_Timeline | 3 | 0 | 0 | 27 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[27, 0], [0, 3]]` |
| O4_IsolationForest | 3 | 0 | 1 | 26 | 0.9667 | 1.0000 | 0.7500 | 0.8571 | `[[26, 0], [1, 3]]` |
| Combined_System | 10 | 0 | 0 | 20 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[[20, 0], [0, 10]]` |

## 2. Extended 1,000-Record Benchmark (`data/synthetic_extended_1000.csv`, seed=42)

- **Records**: 1000 | **Candidate Pairs**: 22 | **Execution Time**: 1.3950s

| Module | TP | FP | FN | TN | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN,FP],[FN,TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| O1_Cost | 48 | 5 | 10 | 937 | 0.9850 | 0.9057 | 0.8276 | 0.8649 | `[[937, 5], [10, 48]]` |
| O2_Duplicate (Record-Level) | 40 | 4 | 0 | 956 | 0.9960 | 0.9091 | 1.0000 | 0.9524 | `[[956, 4], [0, 40]]` |
| O3_Timeline | 56 | 0 | 2 | 942 | 0.9980 | 1.0000 | 0.9655 | 0.9825 | `[[942, 0], [2, 56]]` |
| O4_IsolationForest | 65 | 35 | 15 | 885 | 0.9500 | 0.6500 | 0.8125 | 0.7222 | `[[885, 35], [15, 65]]` |
| Combined_System | 158 | 21 | 8 | 813 | 0.9710 | 0.8827 | 0.9518 | 0.9159 | `[[813, 21], [8, 158]]` |

## 3. Multi-Seed Stability on Fixed 1,000-Record Benchmark (Model Seeds: 42, 101, 2026)

- **Mean Execution Time**: 1.3482s ± 0.0331s

| Module | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| O1_Cost | 0.9850 ± 0.0000 | 0.9057 ± 0.0000 | 0.8276 ± 0.0000 | 0.8649 ± 0.0000 |
| O2_Duplicate (Record-Level) | 0.9960 ± 0.0000 | 0.9091 ± 0.0000 | 1.0000 ± 0.0000 | 0.9524 ± 0.0000 |
| O3_Timeline | 0.9980 ± 0.0000 | 1.0000 ± 0.0000 | 0.9655 ± 0.0000 | 0.9825 ± 0.0000 |
| O4_IsolationForest | 0.9580 ± 0.0057 | 0.6900 ± 0.0283 | 0.8625 ± 0.0354 | 0.7667 ± 0.0314 |
| Combined_System | 0.9783 ± 0.0052 | 0.9017 ± 0.0140 | 0.9759 ± 0.0171 | 0.9373 ± 0.0153 |

## 4. Multi-Seed Synthetic Realization Variation (Dataset + Model Seeds: 42, 101, 2026)

- **Mean Execution Time**: 1.3812s ± 0.1034s

| Module | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| O1_Cost | 0.9830 ± 0.0016 | 0.9133 ± 0.0165 | 0.7816 ± 0.0325 | 0.8418 ± 0.0175 |
| O2_Duplicate (Record-Level) | 0.9973 ± 0.0019 | 0.9394 ± 0.0429 | 1.0000 ± 0.0000 | 0.9683 ± 0.0224 |
| O3_Timeline | 0.9980 ± 0.0000 | 1.0000 ± 0.0000 | 0.9655 ± 0.0000 | 0.9825 ± 0.0000 |
| O4_IsolationForest | 0.9613 ± 0.0009 | 0.7067 ± 0.0047 | 0.8833 ± 0.0059 | 0.7852 ± 0.0052 |
| Combined_System | 0.9797 ± 0.0034 | 0.9057 ± 0.0165 | 0.9799 ± 0.0057 | 0.9412 ± 0.0093 |

## 5. Extended Dataset Generation Methodology (`src/generate_extended_dataset.py`)

- **Scale & Stratification**: 1,000 synthetic project records across 8 states, 24 districts, 26 localities (plus 35 intentionally blank locality entries), and 6 MPLADS work categories, generated with reproducible NumPy `default_rng(seed)` (`seed=2026` saved to `data/synthetic_extended_1000.csv`).
- **Independent Ground Truth**: `data/synthetic_extended_ground_truth.csv` records the anomaly scenario assigned at generation time (`166` anomalous / `834` normal rows) without inspecting detector outputs or passing labels into any model.
- **Hard Negatives & Messy Data**: Includes template-similar projects across distinct wards/phases/districts, legitimate low/zero-spend ongoing projects, borderline normal spend (`1.45x–1.85x`), mixed date formats (`%Y-%m-%d`, `%d-%b-%Y`, `%Y/%m/%d`), and missing optional sanctions/localities.
- **Overlapping & Varying-Severity Anomalies**: Injects severe/moderate cost outliers, negative/zero-on-completed/corrupt costs, exact ID/record duplicates, fuzzy abbreviations and heavily reworded duplicates, invalid dates, status-date mismatches, inverted/short/prolonged timelines, joint multivariate combinations, and multi-objective overlaps.

## 6. Refined Pipeline Analysis & Unseen Holdout Comparison (Phase 9)

- **O2 Duplicate Refinement**: Filtering generic MPLADS boilerplate (`construction`, `renovation`, `installation`, etc.), expanding civic abbreviations (`const`, `nr`, `rd`, `marg`, `blk`), enforcing distinct numeric site-tag separation (`#0279` vs `#0119`), matching categories, and requiring landmark-plus-cost/overlap corroboration improved unseen holdout seeds `(777, 888, 999)` from `F1=0.2728` (`Prec=0.1623, Rec=0.8583`) to `F1=0.9841 ± 0.0224` (`Prec=0.9697, Rec=1.0000`).
- **O4 Isolation Forest Refinement**: Replacing multi-column raw expenditure weighting with status-aware `sector_cost_deviation` and baseline-normalized ongoing partial spend (`cost_ratio=1.0` when `is_ongoing` and `<= sanction`) reduced false positives on zero-spend ongoing works and improved unseen holdout seeds from `F1=0.5630` (`Prec=0.5067, Rec=0.6333`) to `F1=0.7629 ± 0.0262` (`Prec=0.6867, Rec=0.8583`). Fixed `contamination=0.10` remains an unsupervised cutoff trade-off when real anomaly prevalence differs from 10%.
- **Explicit Date Parsing**: Replaced `pd.to_datetime(..., format='mixed')` month-first ambiguity with deterministic ISO + Indian day-first parsing (`DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY`, `DD-Mon-YYYY`), eliminating spurious inverted durations on valid Indian dates.

## 7. Real-World Public MPLADS Dataset Investigation

- **Official Portals**: `mplads.gov.in` / `mplads.mospi.gov.in` (eSAKSHI) provide interactive dashboards rather than a single flat bulk CSV download; `data.gov.in` primarily exposes aggregate/summary snapshots; `cag.gov.in` hosts **Report No. 31 of 2010–2011** (narrative/aggregate audit findings rather than raw labelled work tables).
- **Derived Open Mirrors**: `dataful.in` and `github.com/Vonter/india-mplads-works` compile work-level MPLADS CSVs (`work_description`, `sanctioned_amount`, `district`, `status`, etc.) compatible with `src/data_loader.py` header mappings, **but lack verified fraud/anomaly ground-truth labels**, so real-world Precision/Recall cannot be measured without labeled audits.
