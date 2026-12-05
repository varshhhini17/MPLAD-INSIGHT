"""
Reusable Synthetic Extended Dataset Generator for MPLAD-Insight (Phase 8).

Generates a realistic, reproducible 1,000-record synthetic MPLADS dataset
(`data/synthetic_extended_1000.csv`) alongside an independent ground-truth
label file (`data/synthetic_extended_ground_truth.csv`).

Ground-truth labels record the anomaly scenario assigned at generation time and
are never fed into detector features or tuned against detector thresholds.
"""

from __future__ import annotations
import argparse
import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STATES_AND_DISTRICTS: Dict[str, List[str]] = {
    "Uttar Pradesh": ["Varanasi", "Lucknow", "Gorakhpur"],
    "Maharashtra": ["Pune", "Nagpur", "Nashik"],
    "Bihar": ["Patna", "Gaya", "Muzaffarpur"],
    "Tamil Nadu": ["Madurai", "Coimbatore", "Tiruchirappalli"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Udaipur"],
    "Karnataka": ["Mysuru", "Belagavi", "Hubballi"],
    "Odisha": ["Cuttack", "Puri", "Sambalpur"],
    "West Bengal": ["Howrah", "Siliguri", "Durgapur"],
}

LOCALITIES: List[str] = [
    "Rampur",
    "Shivpur",
    "Kalyanpur",
    "Chaubepur",
    "Sahjanwa",
    "Bithoor",
    "Ward 3",
    "Ward 7",
    "Ward 12",
    "Ward 14",
]

SITE_QUALIFIERS: List[str] = [
    "Ambedkar Nagar",
    "Gandhi Chowk",
    "Subhash Marg",
    "Station Road",
    "Panchayat Campus",
    "Market Junction",
    "Hospital Lane",
    "Nehru Colony",
    "Temple Street",
    "Canal Bridge",
    "Bus Stand",
    "Primary School Sector",
]

SECTOR_SPECS: Dict[str, Dict[str, Any]] = {
    "Community Halls": {
        "cost_median": 26.0,
        "cost_sigma": 0.16,
        "dur_median": 210,
        "dur_std": 42,
        "templates": [
            "Construction of Community Hall at {loc}",
            "Renovation of Panchayat Community Centre in {loc}",
            "Extension of Multipurpose Community Hall at {loc}",
        ],
    },
    "Roads & Bridges": {
        "cost_median": 18.0,
        "cost_sigma": 0.22,
        "dur_median": 120,
        "dur_std": 30,
        "templates": [
            "Construction of CC Road from Main Gate to School in {loc}",
            "Laying of Interlocking Paver Blocks in {loc}",
            "Widening and Repair of Village Link Road at {loc}",
        ],
    },
    "Drinking Water": {
        "cost_median": 6.0,
        "cost_sigma": 0.18,
        "dur_median": 45,
        "dur_std": 14,
        "templates": [
            "Deep Tube Well and Handpump Boring at {loc}",
            "Installation of Submersible Water Pump at {loc}",
            "Overhead Drinking Water Tank Pipeline Extension in {loc}",
        ],
    },
    "Education": {
        "cost_median": 16.0,
        "cost_sigma": 0.20,
        "dur_median": 105,
        "dur_std": 28,
        "templates": [
            "Construction of Additional Classroom at Govt School in {loc}",
            "Boundary Wall Construction for Inter College at {loc}",
            "Digital Smart Classroom Setup at High School {loc}",
        ],
    },
    "Health & Sanitation": {
        "cost_median": 22.0,
        "cost_sigma": 0.20,
        "dur_median": 145,
        "dur_std": 35,
        "templates": [
            "Renovation of Primary Health Centre in {loc}",
            "Construction of Covered Roadside Drain and Culvert at {loc}",
            "Community Sanitation Complex Construction in {loc}",
        ],
    },
    "Energy & Lighting": {
        "cost_median": 9.5,
        "cost_sigma": 0.17,
        "dur_median": 50,
        "dur_std": 15,
        "templates": [
            "Installation of Solar Street Lights in {loc}",
            "High Mast LED Lighting Setup at Market Junction {loc}",
            "Solar Micro-Grid Backup Installation for Anganwadi {loc}",
        ],
    },
}


def _format_date(dt: datetime.date, rng: np.random.Generator, allow_mixed: bool = True) -> str:
    if not allow_mixed:
        return dt.strftime("%Y-%m-%d")
    p = float(rng.random())
    if p < 0.80:
        return dt.strftime("%Y-%m-%d")
    if p < 0.90:
        return dt.strftime("%d-%b-%Y")
    return dt.strftime("%Y/%m/%d")


def _make_base_record(
    idx: int,
    rng: np.random.Generator,
    force_status: str | None = None,
    force_sector: str | None = None,
    force_state: str | None = None,
    force_district: str | None = None,
    force_locality: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    state = force_state or list(STATES_AND_DISTRICTS.keys())[int(rng.integers(0, len(STATES_AND_DISTRICTS)))]
    district = force_district or STATES_AND_DISTRICTS[state][int(rng.integers(0, len(STATES_AND_DISTRICTS[state])))]
    locality = force_locality if force_locality is not None else LOCALITIES[int(rng.integers(0, len(LOCALITIES)))]
    sector = force_sector or list(SECTOR_SPECS.keys())[int(rng.integers(0, len(SECTOR_SPECS)))]
    spec = SECTOR_SPECS[sector]

    tpl = spec["templates"][int(rng.integers(0, len(spec["templates"])))]
    qualifier = SITE_QUALIFIERS[idx % len(SITE_QUALIFIERS)]
    work_name = f"{tpl.format(loc=locality or district)} ({qualifier} #{idx + 1:04d})"

    # Realistic peer-consistent sanctioned & expenditure amounts (in Lakhs)
    sanc = float(spec["cost_median"]) * float(np.exp(rng.normal(0.0, spec["cost_sigma"])))
    sanc = round(max(1.5, sanc), 2)

    if force_status is not None:
        status = force_status
    else:
        r_stat = float(rng.random())
        if r_stat < 0.76:
            status = "Completed"
        elif r_stat < 0.90:
            status = "In Progress"
        elif r_stat < 0.96:
            status = "Ongoing"
        else:
            status = "Sanctioned"

    start_offset = int(rng.integers(0, 900))
    start_dt = datetime.date(2022, 1, 1) + datetime.timedelta(days=start_offset)

    if status == "Completed":
        exp = round(sanc * float(rng.uniform(0.86, 1.03)), 2)
        dur = max(14, int(round(rng.normal(spec["dur_median"], spec["dur_std"]))))
        comp_dt = start_dt + datetime.timedelta(days=dur)
        comp_str = _format_date(comp_dt, rng, allow_mixed=True)
    elif status == "Sanctioned":
        exp = 0.0 if rng.random() < 0.55 else round(sanc * float(rng.uniform(0.05, 0.25)), 2)
        comp_str = ""
    else:
        exp = round(sanc * float(rng.uniform(0.18, 0.75)), 2)
        comp_str = ""

    # Occasional realistic data imperfections on normal rows (missing optional sanction or locality)
    loc_val = "" if (force_locality is None and rng.random() < 0.04) else locality
    sanc_val: Any = "" if rng.random() < 0.03 else f"{sanc:.2f}"

    pid = f"MPLAD-EXT-{idx + 1:04d}"
    row = {
        "project_id": pid,
        "work_name": work_name,
        "project_type": sector,
        "state": state,
        "district": district,
        "locality": loc_val,
        "sanctioned_amount": sanc_val,
        "expenditure": f"{exp:.2f}",
        "start_date": _format_date(start_dt, rng, allow_mixed=True),
        "completion_date": comp_str,
        "status": status,
        "source_name": "SYNTHETIC_EXTENDED_BENCHMARK",
        "is_synthetic": "True",
    }
    gt = {
        "project_id": pid,
        "gt_o1_cost": False,
        "gt_o2_duplicate": False,
        "gt_o3_timeline": False,
        "gt_o4_multivariate": False,
        "gt_any_anomaly": False,
        "scenario": "NORMAL",
        "severity": "NONE",
    }
    return row, gt


def generate_extended_synthetic_dataset(
    n_records: int = 1000,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates `n_records` synthetic MPLADS rows and independent ground-truth labels.
    """
    if n_records < 250:
        raise ValueError("Extended dataset generator requires n_records >= 250.")

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    gts: List[Dict[str, Any]] = []

    for i in range(n_records):
        r, g = _make_base_record(i, rng)
        rows.append(r)
        gts.append(g)

    # Track assigned scenario indices so scenarios cleanly mix controlled overlap + isolation
    cursor = 0

    def _take(count: int) -> List[int]:
        nonlocal cursor
        chosen = list(range(cursor, cursor + count))
        cursor += count
        return chosen

    # ------------------------------------------------------------------
    # 1. CHALLENGING NORMAL RECORDS (Hard Negatives, GT = False)
    # ------------------------------------------------------------------
    # 1a. Similar template titles across distinct wards / localities in the SAME district (30 rows = 15 pairs)
    ward_pairs = _take(30)
    for k in range(0, len(ward_pairs), 2):
        i_a, i_b = ward_pairs[k], ward_pairs[k + 1]
        base_r, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Energy & Lighting")
        w_num_a = 2 * ((k // 2) % 10) + 1
        w_num_b = w_num_a + 1
        base_r["locality"] = f"Ward {w_num_a}"
        base_r["work_name"] = f"Installation of Solar Street Lights Ward {w_num_a}"
        rows[i_a] = base_r
        gts[i_a]["scenario"] = "HARD_NEGATIVE_DISTINCT_WARD"

        r_b = dict(base_r)
        r_b["project_id"] = rows[i_b]["project_id"]
        r_b["locality"] = f"Ward {w_num_b}"
        r_b["work_name"] = f"Installation of Solar Street Lights Ward {w_num_b}"
        r_b["expenditure"] = f"{float(base_r['expenditure']) + 0.15:.2f}"
        rows[i_b] = r_b
        gts[i_b]["scenario"] = "HARD_NEGATIVE_DISTINCT_WARD"

    # 1b. Multi-phase works in same locality (16 rows = 8 pairs)
    phase_pairs = _take(16)
    for k in range(0, len(phase_pairs), 2):
        i_a, i_b = phase_pairs[k], phase_pairs[k + 1]
        r_a, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Roads & Bridges", force_locality="Kalyanpur")
        r_a["work_name"] = f"Laying of Interlocking Paver Blocks Kalyanpur Phase 1 Block {k}"
        rows[i_a] = r_a
        gts[i_a]["scenario"] = "HARD_NEGATIVE_MULTI_PHASE"

        r_b = dict(r_a)
        r_b["project_id"] = rows[i_b]["project_id"]
        r_b["work_name"] = f"Laying of Interlocking Paver Blocks Kalyanpur Phase 2 Block {k}"
        rows[i_b] = r_b
        gts[i_b]["scenario"] = "HARD_NEGATIVE_MULTI_PHASE"

    # 1c. Identical titles in DIFFERENT districts (16 rows = 8 pairs)
    cross_dist_pairs = _take(16)
    all_districts = [d for ds in STATES_AND_DISTRICTS.values() for d in ds]
    for k in range(0, len(cross_dist_pairs), 2):
        i_a, i_b = cross_dist_pairs[k], cross_dist_pairs[k + 1]
        d_a = all_districts[(k) % len(all_districts)]
        d_b = all_districts[(k + 5) % len(all_districts)]
        r_a, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Drinking Water", force_district=d_a, force_locality="Rampur")
        r_a["work_name"] = f"Deep Tube Well Boring Near Primary School Compound {k // 2 + 1}"
        rows[i_a] = r_a
        gts[i_a]["scenario"] = "HARD_NEGATIVE_CROSS_DISTRICT"

        r_b = dict(r_a)
        r_b["project_id"] = rows[i_b]["project_id"]
        r_b["district"] = d_b
        rows[i_b] = r_b
        gts[i_b]["scenario"] = "HARD_NEGATIVE_CROSS_DISTRICT"

    # 1d. Ongoing works with zero / partial spend and blank completion date (20 rows)
    for i in _take(20):
        r, _ = _make_base_record(i, rng, force_status="In Progress", force_sector="Education")
        r["expenditure"] = "0.00" if i % 2 == 0 else "1.10"
        r["completion_date"] = ""
        rows[i] = r
        gts[i]["scenario"] = "HARD_NEGATIVE_ONGOING_LOW_SPEND"

    # 1e. Borderline elevated normal spend within 1.4x-1.85x sector median (18 rows)
    for i in _take(18):
        r, _ = _make_base_record(i, rng, force_status="Completed", force_sector="Community Halls")
        sanc = round(26.0 * float(rng.uniform(1.45, 1.85)), 2)
        exp = round(sanc * float(rng.uniform(0.95, 1.02)), 2)
        r["sanctioned_amount"] = f"{sanc:.2f}"
        r["expenditure"] = f"{exp:.2f}"
        rows[i] = r
        gts[i]["scenario"] = "HARD_NEGATIVE_MODERATE_HIGH_COST"

    # ------------------------------------------------------------------
    # 2. COST ANOMALIES (gt_o1_cost = True)
    # ------------------------------------------------------------------
    # 2a. Severe high-cost outliers (20 rows; also extreme multivariate -> gt_o4=True)
    for i in _take(20):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        spec = SECTOR_SPECS[r["project_type"]]
        base_sanc = float(spec["cost_median"])
        inflated_exp = round(base_sanc * float(rng.uniform(3.6, 8.2)), 2)
        r["sanctioned_amount"] = f"{base_sanc:.2f}"
        r["expenditure"] = f"{inflated_exp:.2f}"
        rows[i] = r
        gts[i].update({
            "gt_o1_cost": True,
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_COST_HIGH_SEVERE",
            "severity": "HIGH",
        })

    # 2b. Moderate/borderline high-cost outliers (10 rows, 2.0x-2.6x peer median)
    for i in _take(10):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        spec = SECTOR_SPECS[r["project_type"]]
        base_sanc = float(spec["cost_median"])
        mod_exp = round(base_sanc * float(rng.uniform(2.05, 2.65)), 2)
        r["sanctioned_amount"] = f"{base_sanc:.2f}"
        r["expenditure"] = f"{mod_exp:.2f}"
        rows[i] = r
        gts[i].update({
            "gt_o1_cost": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_COST_HIGH_MODERATE",
            "severity": "MEDIUM",
        })

    # 2c. Severe low-cost outliers on Completed works (10 rows)
    for i in _take(10):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        spec = SECTOR_SPECS[r["project_type"]]
        base_sanc = float(spec["cost_median"])
        tiny_exp = round(base_sanc * float(rng.uniform(0.03, 0.11)), 2)
        r["sanctioned_amount"] = f"{base_sanc:.2f}"
        r["expenditure"] = f"{tiny_exp:.2f}"
        rows[i] = r
        gts[i].update({
            "gt_o1_cost": True,
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_COST_LOW_COMPLETED",
            "severity": "HIGH",
        })

    # 2d. Negative, zero-on-completed, or missing/corrupt expenditure (8 rows)
    bad_cost_idxs = _take(8)
    for pos_k, i in enumerate(bad_cost_idxs):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        if pos_k < 3:
            r["expenditure"] = f"-{float(rng.uniform(1.5, 9.0)):.2f}"
        elif pos_k < 6:
            r["expenditure"] = "0.00"
        else:
            r["expenditure"] = "NA_CORRUPT"
        rows[i] = r
        gts[i].update({
            "gt_o1_cost": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_COST_INVALID_OR_ZERO",
            "severity": "HIGH",
        })

    # ------------------------------------------------------------------
    # 3. DUPLICATE PROJECT ANOMALIES (gt_o2_duplicate = True)
    # ------------------------------------------------------------------
    # 3a. Exact ID collisions (6 rows = 3 pairs)
    exact_id_idxs = _take(6)
    for k in range(0, len(exact_id_idxs), 2):
        i_a, i_b = exact_id_idxs[k], exact_id_idxs[k + 1]
        r_a, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Roads & Bridges")
        rows[i_a] = r_a
        gts[i_a].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_EXACT_ID",
            "severity": "HIGH",
        })
        r_b = dict(r_a)
        rows[i_b] = r_b
        gts[i_b]["project_id"] = r_b["project_id"]
        gts[i_b].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_EXACT_ID",
            "severity": "HIGH",
        })

    # 3b. Exact record duplicates with distinct project_id (14 rows = 7 pairs)
    exact_rec_idxs = _take(14)
    for k in range(0, len(exact_rec_idxs), 2):
        i_a, i_b = exact_rec_idxs[k], exact_rec_idxs[k + 1]
        r_a, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Health & Sanitation")
        r_a["work_name"] = f"Construction of Covered Drain Network Zone Alpha {k}"
        r_a["locality"] = "Shivpur"
        rows[i_a] = r_a
        gts[i_a].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_EXACT_RECORD",
            "severity": "HIGH",
        })
        r_b = dict(r_a)
        r_b["project_id"] = rows[i_b]["project_id"]
        rows[i_b] = r_b
        gts[i_b].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_EXACT_RECORD",
            "severity": "HIGH",
        })

    # 3c. Fuzzy / paraphrased potential duplicates in same district + locality (20 rows = 10 pairs)
    fuzzy_idxs = _take(20)
    for k in range(0, len(fuzzy_idxs), 2):
        i_a, i_b = fuzzy_idxs[k], fuzzy_idxs[k + 1]
        r_a, _ = _make_base_record(i_a, rng, force_status="Completed", force_sector="Community Halls")
        r_a["locality"] = "Rampur"
        r_a["work_name"] = f"Construction of Community Hall near Temple Road Block {k}"
        rows[i_a] = r_a
        gts[i_a].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_FUZZY",
            "severity": "MEDIUM",
        })
        r_b = dict(r_a)
        r_b["project_id"] = rows[i_b]["project_id"]
        if k < 14:
            # High-similarity abbreviation/paraphrase
            r_b["work_name"] = f"Const of Community hall nr Temple Rd Block {k}"
            r_b["expenditure"] = f"{float(r_a['expenditure']) * 1.02:.2f}"
        else:
            # Harder heavily reworded duplicate (~65% word overlap) with omitted locality & 7% spend shift
            r_b["work_name"] = f"Community Bhawan Construction Temple Marg Blk {k}"
            r_b["locality"] = ""
            r_b["expenditure"] = f"{float(r_a['expenditure']) * 1.07:.2f}"
        rows[i_b] = r_b
        gts[i_b].update({
            "gt_o2_duplicate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_DUP_FUZZY",
            "severity": "MEDIUM",
        })

    # ------------------------------------------------------------------
    # 4. TIMELINE ANOMALIES (gt_o3_timeline = True)
    # ------------------------------------------------------------------
    # 4a. Invalid / malformed dates (8 rows)
    for idx_pos, i in enumerate(_take(8)):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        if idx_pos % 2 == 0:
            r["start_date"] = "2023-13-45"
        else:
            r["completion_date"] = "31/02/2023"
        rows[i] = r
        gts[i].update({
            "gt_o3_timeline": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_TIMELINE_INVALID_DATE",
            "severity": "HIGH",
        })

    # 4b. Status vs Date mismatches (10 rows)
    for idx_pos, i in enumerate(_take(10)):
        if idx_pos < 5:
            r, _ = _make_base_record(i, rng, force_status="Completed")
            r["completion_date"] = ""
        else:
            r, _ = _make_base_record(i, rng, force_status="In Progress")
            r["completion_date"] = "2024-03-15"
        rows[i] = r
        gts[i].update({
            "gt_o3_timeline": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_TIMELINE_STATUS_MISMATCH",
            "severity": "MEDIUM",
        })

    # 4c. Completion date before start date (10 rows; also multivariate -> gt_o4=True)
    for i in _take(10):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        start_dt = datetime.date(2023, 6, 15) + datetime.timedelta(days=int(rng.integers(0, 120)))
        comp_dt = start_dt - datetime.timedelta(days=int(rng.integers(15, 160)))
        r["start_date"] = start_dt.strftime("%Y-%m-%d")
        r["completion_date"] = comp_dt.strftime("%Y-%m-%d")
        rows[i] = r
        gts[i].update({
            "gt_o3_timeline": True,
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_TIMELINE_INVERSION",
            "severity": "HIGH",
        })

    # 4d. Suspiciously short execution (<= 1 day with large spend) + 2 borderline 2-day rush cases (10 rows)
    for idx_pos, i in enumerate(_take(10)):
        r, _ = _make_base_record(i, rng, force_status="Completed", force_sector="Education")
        start_dt = datetime.date(2023, 4, 1) + datetime.timedelta(days=int(rng.integers(0, 200)))
        lag = 2 if idx_pos >= 8 else int(rng.integers(0, 2))
        comp_dt = start_dt + datetime.timedelta(days=lag)
        r["start_date"] = start_dt.strftime("%Y-%m-%d")
        r["completion_date"] = comp_dt.strftime("%Y-%m-%d")
        r["expenditure"] = f"{float(rng.uniform(12.0, 22.0)):.2f}"
        rows[i] = r
        gts[i].update({
            "gt_o3_timeline": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_TIMELINE_SHORT",
            "severity": "MEDIUM",
        })

    # 4e. Extreme prolonged durations (10 rows; also multivariate -> gt_o4=True)
    for i in _take(10):
        r, _ = _make_base_record(i, rng, force_status="Completed")
        start_dt = datetime.date(2016, 2, 1) + datetime.timedelta(days=int(rng.integers(0, 250)))
        comp_dt = start_dt + datetime.timedelta(days=int(rng.integers(1950, 2750)))
        r["start_date"] = start_dt.strftime("%Y-%m-%d")
        r["completion_date"] = comp_dt.strftime("%Y-%m-%d")
        rows[i] = r
        gts[i].update({
            "gt_o3_timeline": True,
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_TIMELINE_PROLONGED",
            "severity": "HIGH",
        })

    # ------------------------------------------------------------------
    # 5. MULTIVARIATE & OVERLAPPING ANOMALIES
    # ------------------------------------------------------------------
    # 5a. Pure multivariate combinations without triggering O1/O3 univariate limits (20 rows)
    for i in _take(20):
        r, _ = _make_base_record(i, rng, force_status="Completed", force_sector="Drinking Water")
        # Drinking water normal median ~6L, 45d; create joint unusual ratio + very fast high spend
        sanc = 6.0
        exp = round(sanc * float(rng.uniform(2.15, 2.38)), 2)  # below 2.5x O1 threshold if IQR allows, >2x ratio
        start_dt = datetime.date(2023, 5, 1) + datetime.timedelta(days=int(rng.integers(0, 150)))
        comp_dt = start_dt + datetime.timedelta(days=int(rng.integers(2, 5)))
        r["sanctioned_amount"] = f"{sanc:.2f}"
        r["expenditure"] = f"{exp:.2f}"
        r["start_date"] = start_dt.strftime("%Y-%m-%d")
        r["completion_date"] = comp_dt.strftime("%Y-%m-%d")
        rows[i] = r
        gts[i].update({
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_MULTIVARIATE_JOINT",
            "severity": "MEDIUM",
        })

    # 5b. Overlapping O1 + O3 + O4 anomalies (10 rows)
    for i in _take(10):
        r, _ = _make_base_record(i, rng, force_status="Completed", force_sector="Roads & Bridges")
        r["sanctioned_amount"] = "18.00"
        r["expenditure"] = f"{float(rng.uniform(65.0, 110.0)):.2f}"
        start_dt = datetime.date(2023, 8, 10)
        comp_dt = datetime.date(2023, 3, 1)  # inverted -162 days
        r["start_date"] = start_dt.strftime("%Y-%m-%d")
        r["completion_date"] = comp_dt.strftime("%Y-%m-%d")
        rows[i] = r
        gts[i].update({
            "gt_o1_cost": True,
            "gt_o3_timeline": True,
            "gt_o4_multivariate": True,
            "gt_any_anomaly": True,
            "scenario": "ANOM_OVERLAP_COST_TIMELINE_AI",
            "severity": "HIGH",
        })

    # Shuffle deterministically while maintaining paired index integrity
    perm = rng.permutation(n_records)
    shuffled_rows = [rows[idx] for idx in perm]
    shuffled_gts = [gts[idx] for idx in perm]

    dataset_df = pd.DataFrame(shuffled_rows)
    gt_df = pd.DataFrame(shuffled_gts)
    return dataset_df, gt_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate extended 1,000-row synthetic MPLADS benchmark.")
    parser.add_argument("--rows", type=int, default=1000, help="Total synthetic records (default: 1000)")
    parser.add_argument("--seed", type=int, default=2026, help="Reproducible RNG seed (default: 2026)")
    args = parser.parse_args()

    out_data = PROJECT_ROOT / "data" / "synthetic_extended_1000.csv"
    out_gt = PROJECT_ROOT / "data" / "synthetic_extended_ground_truth.csv"

    df, gt = generate_extended_synthetic_dataset(n_records=args.rows, seed=args.seed)
    df.to_csv(out_data, index=False)
    gt.to_csv(out_gt, index=False)

    print(f"Generated {len(df)} records -> {out_data}")
    print(f"Generated {len(gt)} ground-truth rows -> {out_gt}")
    print(
        f"Ground-truth counts: Any={int(gt['gt_any_anomaly'].sum())}, "
        f"O1={int(gt['gt_o1_cost'].sum())}, O2={int(gt['gt_o2_duplicate'].sum())}, "
        f"O3={int(gt['gt_o3_timeline'].sum())}, O4={int(gt['gt_o4_multivariate'].sum())}"
    )


if __name__ == "__main__":
    main()
