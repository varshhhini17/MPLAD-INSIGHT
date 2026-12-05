"""
Objective 2: Exact and Potential Duplicate Project Detection.

Identifies:
1. Repeated dataset records: exact project_id collisions or identical normalized descriptions,
   location, and expenditure.
2. Potentially duplicate development works: high text similarity supported by location and
   expenditure alignment, while avoiding false positives across distinct localities/wards
   or based solely on similar work descriptions.
"""

from __future__ import annotations
from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Tuple
import pandas as pd

_SITE_TOKEN_RE = re.compile(r"\b(?:ward|phase|stage|booth|part|zone)\s*[-#:]?\s*([a-z0-9]+)\b", re.IGNORECASE)

_BOILERPLATE_TOKENS = {
    "of", "in", "at", "to", "from", "for", "and", "the", "with", "under", "on", "by",
    "near", "nr", "construction", "const", "renovation", "installation", "laying",
    "widening", "repair", "extension", "setup", "procurement", "development",
    "work", "works", "scheme", "project", "mplads",
}

_ABBREV_MAP = {
    "const": "construction",
    "nr": "near",
    "rd": "road",
    "marg": "road",
    "blk": "block",
    "bhavan": "bhawan",
    "bhawan": "bhawan",
    "govt": "government",
    "sch": "school",
    "hosp": "hospital",
    "ctr": "centre",
    "center": "centre",
}


def _extract_specific_profile(name_clean: str) -> Tuple[set[str], set[str], str]:
    """
    Extracts non-boilerplate content tokens, numeric site tags, and normalized
    specific text after expanding common civic abbreviations.
    """
    raw_tokens = [_ABBREV_MAP.get(tok, tok) for tok in name_clean.split() if tok]
    specific_list = [tok for tok in raw_tokens if tok not in _BOILERPLATE_TOKENS]
    if not specific_list:
        specific_list = raw_tokens
    num_tokens = {tok.lstrip("0") or "0" for tok in specific_list if tok.isdigit()}
    return set(specific_list), num_tokens, " ".join(specific_list)


def string_similarity(a: str, b: str) -> float:
    """Computes normalized string similarity ratio between 0.0 and 1.0."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _norm_location(val: Any) -> str:
    """Normalizes locality/district strings for comparison."""
    if val is None or pd.isna(val):
        return ""
    s = re.sub(r"[^a-z0-9\s]", " ", str(val).lower())
    s = re.sub(r"\s+", " ", s).strip()
    if s in ("", "unspecified district", "unspecified sector", "nan", "none"):
        return ""
    return s


def _has_conflicting_site_tokens(name_a: str, name_b: str) -> bool:
    """
    Returns True if both project titles explicitly specify site identifiers
    such as Ward/Phase numbers that differ (e.g. 'ward 12' vs 'ward 14').
    """
    tokens_a = set(_SITE_TOKEN_RE.findall(name_a))
    tokens_b = set(_SITE_TOKEN_RE.findall(name_b))
    return bool(tokens_a and tokens_b and tokens_a != tokens_b)


def _append_flag(
    res: pd.DataFrame,
    idx: int,
    match_type: str,
    reason: str,
    matched_id: str,
) -> None:
    """Safely updates duplicate flags preserving higher-priority exact matches and multi-pair evidence."""
    priority = {"EXACT_ID": 3, "EXACT_RECORD": 2, "POTENTIAL_MATCH": 1, "NONE": 0}
    res.at[idx, "is_duplicate_flag"] = True

    curr_type = str(res.at[idx, "duplicate_type"])
    if priority.get(match_type, 0) >= priority.get(curr_type, 0):
        res.at[idx, "duplicate_type"] = match_type

    existing_reason = str(res.at[idx, "duplicate_reason"]).strip()
    if reason not in existing_reason:
        res.at[idx, "duplicate_reason"] = f"{existing_reason} | {reason}".strip(" |")

    existing_matches = str(res.at[idx, "duplicate_match_ids"]).strip()
    match_tokens = [m.strip() for m in existing_matches.split(",") if m.strip()]
    if matched_id and matched_id not in match_tokens:
        match_tokens.append(matched_id)
    res.at[idx, "duplicate_match_ids"] = ", ".join(match_tokens)


def detect_duplicate_projects(
    df: pd.DataFrame,
    fuzzy_threshold: float = 0.75,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Detects exact duplicate dataset records and potential duplicate development works.

    Returns:
    - enriched_df: DataFrame with duplicate flags:
        - is_duplicate_flag: bool
        - duplicate_type: 'EXACT_ID' | 'EXACT_RECORD' | 'POTENTIAL_MATCH' | 'NONE'
        - duplicate_reason: str
        - duplicate_match_ids: str (comma separated IDs of matched records)
    - candidate_pairs: List of dicts representing detailed pairwise match evidence for review.
    """
    res = df.copy()
    res["is_duplicate_flag"] = False
    res["duplicate_type"] = "NONE"
    res["duplicate_reason"] = ""
    res["duplicate_match_ids"] = ""

    candidate_pairs: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[int, int]] = set()
    records = res.to_dict(orient="records")
    row_indices = list(res.index)

    # 1. Exact Duplicate IDs Check (Repeated dataset ID collisions)
    if "project_id" in res.columns:
        id_counts = res["project_id"].astype(str).value_counts()
        dup_ids = id_counts[id_counts > 1].index.tolist()
        for dup_id in dup_ids:
            matching_pos = [pos for pos, r in enumerate(records) if str(r.get("project_id")) == str(dup_id)]
            for a_idx in range(len(matching_pos)):
                for b_idx in range(a_idx + 1, len(matching_pos)):
                    pos_i = matching_pos[a_idx]
                    pos_j = matching_pos[b_idx]
                    idx_i = row_indices[pos_i]
                    idx_j = row_indices[pos_j]
                    seen_pairs.add((pos_i, pos_j))

                    row_a = records[pos_i]
                    row_b = records[pos_j]
                    evidence = (
                        f"Repeated dataset record: duplicate project_id '{dup_id}' appears "
                        f"{id_counts[dup_id]} times in the dataset."
                    )
                    candidate_pairs.append({
                        "id_a": str(dup_id),
                        "id_b": str(dup_id),
                        "name_a": row_a.get("work_name", ""),
                        "name_b": row_b.get("work_name", ""),
                        "match_type": "EXACT_ID",
                        "similarity_score": 1.0,
                        "evidence": evidence,
                    })
                    _append_flag(res, idx_i, "EXACT_ID", evidence, str(dup_id))
                    _append_flag(res, idx_j, "EXACT_ID", evidence, str(dup_id))

    # 2. Blocked Pairwise Analysis by District (avoids O(N^2) comparisons across unrelated districts)
    district_buckets: Dict[str, List[int]] = {}
    for pos, row in enumerate(records):
        dist_norm = _norm_location(row.get("district"))
        bucket_key = dist_norm if dist_norm else "__UNSPECIFIED__"
        district_buckets.setdefault(bucket_key, []).append(pos)

    for bucket_key, positions in district_buckets.items():
        m = len(positions)
        if m < 2:
            continue

        for p_a in range(m):
            pos_i = positions[p_a]
            row_a = records[pos_i]
            name_a = str(row_a.get("work_name_clean", "")).strip()
            if not name_a:
                continue

            idx_i = row_indices[pos_i]
            id_a = str(row_a.get("project_id", f"ROW_{pos_i}"))
            dist_a = _norm_location(row_a.get("district"))
            loc_a = _norm_location(row_a.get("locality"))
            exp_a = row_a.get("expenditure")

            for p_b in range(p_a + 1, m):
                pos_j = positions[p_b]
                if (pos_i, pos_j) in seen_pairs:
                    continue

                row_b = records[pos_j]
                name_b = str(row_b.get("work_name_clean", "")).strip()
                if not name_b:
                    continue

                # Cheap length ratio pre-filter before SequenceMatcher
                len_ratio = min(len(name_a), len(name_b)) / max(len(name_a), len(name_b))
                if len_ratio < 0.55:
                    continue

                idx_j = row_indices[pos_j]
                id_b = str(row_b.get("project_id", f"ROW_{pos_j}"))
                dist_b = _norm_location(row_b.get("district"))
                loc_b = _norm_location(row_b.get("locality"))
                exp_b = row_b.get("expenditure")
                cat_a = _norm_location(row_a.get("project_type"))
                cat_b = _norm_location(row_b.get("project_type"))

                # Different known localities represent distinct physical project sites (e.g. Ward 12 vs Ward 14)
                if loc_a and loc_b and loc_a != loc_b:
                    continue
                if _has_conflicting_site_tokens(name_a, name_b):
                    continue
                # Different project categories in the same district are unlikely duplicates
                if cat_a and cat_b and cat_a != cat_b:
                    continue

                spec_a, nums_a, spec_str_a = _extract_specific_profile(name_a)
                spec_b, nums_b, spec_str_b = _extract_specific_profile(name_b)
                if nums_a and nums_b and nums_a != nums_b:
                    continue

                raw_text_sim = string_similarity(name_a, name_b)
                spec_text_sim = string_similarity(spec_str_a, spec_str_b)
                union_sz = len(spec_a | spec_b)
                spec_jaccard = (len(spec_a & spec_b) / union_sz) if union_sz > 0 else raw_text_sim
                text_sim = round((0.55 * spec_text_sim) + (0.45 * spec_jaccard), 4)

                # Expenditure alignment (<= 10% tolerance for noisy entry)
                exp_exact_match = False
                exp_close_match = False
                if pd.notna(exp_a) and pd.notna(exp_b):
                    ea, eb = float(exp_a), float(exp_b)
                    if abs(ea - eb) < 0.01:
                        exp_exact_match = True
                        exp_close_match = True
                    elif max(ea, eb) > 0 and (abs(ea - eb) / max(ea, eb)) <= 0.10:
                        exp_close_match = True

                # Check Exact Record Duplicate (Repeated dataset entry)
                is_exact_record = (
                    name_a == name_b
                    and dist_a == dist_b
                    and (not loc_a or not loc_b or loc_a == loc_b)
                    and exp_exact_match
                )

                if is_exact_record:
                    evidence = (
                        f"Repeated dataset record: identical normalized description, district '{row_a.get('district')}', "
                        f"locality '{row_a.get('locality') or 'Not Specified'}', and expenditure ({float(exp_a):.2f})."
                    )
                    candidate_pairs.append({
                        "id_a": id_a,
                        "id_b": id_b,
                        "name_a": row_a.get("work_name", ""),
                        "name_b": row_b.get("work_name", ""),
                        "match_type": "EXACT_RECORD",
                        "similarity_score": 1.0,
                        "evidence": evidence,
                    })
                    _append_flag(res, idx_i, "EXACT_RECORD", evidence, id_b)
                    _append_flag(res, idx_j, "EXACT_RECORD", evidence, id_a)
                    continue

                # Potential Duplicate Work: require specific landmark/token overlap plus location & cost alignment
                dist_match = bool(dist_a and dist_a == dist_b)
                loc_match = bool(loc_a and loc_a == loc_b)

                has_corroboration = False
                if dist_match and loc_match:
                    has_corroboration = (exp_close_match and spec_jaccard >= 0.50) or (
                        spec_jaccard >= 0.65 and spec_text_sim >= 0.78
                    )
                elif dist_match and (not loc_a or not loc_b):
                    has_corroboration = exp_close_match and spec_jaccard >= 0.50

                if not has_corroboration:
                    continue

                composite_score = (
                    (0.70 * max(text_sim, raw_text_sim * 0.90))
                    + (0.15 if dist_match else 0.0)
                    + (0.10 if loc_match else 0.0)
                    + (0.05 if exp_close_match else 0.0)
                )
                composite_score = min(1.0, round(composite_score, 4))

                if composite_score >= fuzzy_threshold and text_sim >= 0.60:
                    evidence = (
                        f"Potentially duplicate work (heuristic match score: {composite_score:.2f} / 1.00): "
                        f"specific-token overlap {spec_jaccard:.0%} (sequence {spec_text_sim:.0%}), "
                        f"{'same district' if dist_match else 'unspecified district'}, "
                        f"{'same locality' if loc_match else 'unspecified locality'}, "
                        f"{'matching expenditure (≤10% diff)' if exp_close_match else 'differing expenditure'}."
                    )
                    candidate_pairs.append({
                        "id_a": id_a,
                        "id_b": id_b,
                        "name_a": row_a.get("work_name", ""),
                        "name_b": row_b.get("work_name", ""),
                        "match_type": "POTENTIAL_MATCH",
                        "similarity_score": composite_score,
                        "evidence": evidence,
                    })
                    _append_flag(res, idx_i, "POTENTIAL_MATCH", evidence, id_b)
                    _append_flag(res, idx_j, "POTENTIAL_MATCH", evidence, id_a)

    return res, candidate_pairs
