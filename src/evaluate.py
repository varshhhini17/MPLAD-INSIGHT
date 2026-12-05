r"""
Benchmark Evaluation Script for MPLAD-Insight (Phase 4).

Evaluates all four detection objectives (O1–O4) and the combined system against
separate ground-truth labels (`data/synthetic_ground_truth.csv`) without leaking
ground-truth labels into detector inputs or tuning thresholds on test labels.

Run locally:
    .\.venv\Scripts\python.exe -m src.evaluate
"""

from __future__ import annotations
import argparse
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

from src.data_loader import load_csv_data
from src.data_cleaning import clean_and_validate_data
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies
from src.duplicate_checks import detect_duplicate_projects
from src.timeline_checks import detect_timeline_anomalies
from src.anomaly_model import run_isolation_forest_detection
from src.flag_aggregator import aggregate_flags

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _to_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def compute_binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, Any]:
    """Computes confusion matrix [[TN, FP], [FN, TP]], accuracy, precision, recall, and F1-score."""
    yt = y_true.astype(bool).to_numpy()
    yp = y_pred.astype(bool).to_numpy()

    cm = confusion_matrix(yt, yp, labels=[False, True])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(yt, yp))
    prec = float(precision_score(yt, yp, zero_division=0.0))
    rec = float(recall_score(yt, yp, zero_division=0.0))
    f1 = float(f1_score(yt, yp, zero_division=0.0))

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "support_positive": int(yt.sum()),
        "support_negative": int((~yt).sum()),
    }


def _evaluate_loaded_frames(
    dataset_label: str,
    mapped_df: pd.DataFrame,
    gt_df_raw: pd.DataFrame,
    contamination: float = 0.10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Runs the pipeline on an already-loaded mapped dataframe and merges ground truth post-hoc."""
    t_start = time.perf_counter()
    cleaned_df, _ = clean_and_validate_data(mapped_df)
    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, candidate_pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(
        o3_df, contamination=contamination, random_state=random_state
    )
    final_df = aggregate_flags(o4_df)
    elapsed_sec = round(time.perf_counter() - t_start, 4)

    gt_df = gt_df_raw.copy()
    for col in ("gt_o1_cost", "gt_o2_duplicate", "gt_o3_timeline", "gt_o4_multivariate", "gt_any_anomaly"):
        gt_df[col] = _to_bool_series(gt_df[col])

    # Merge on project_id when unique; align identically ordered rows when exact-ID collisions exist
    if gt_df["project_id"].astype(str).is_unique and final_df["project_id"].astype(str).is_unique:
        merged = final_df.merge(gt_df, on="project_id", how="inner")
        if len(merged) != len(final_df):
            raise ValueError(
                f"Ground-truth alignment mismatch: {len(merged)} matched rows vs {len(final_df)} dataset rows."
            )
    elif len(gt_df) == len(final_df) and (
        gt_df["project_id"].astype(str).tolist() == final_df["project_id"].astype(str).tolist()
    ):
        merged = pd.concat(
            [
                final_df.reset_index(drop=True),
                gt_df.drop(columns=["project_id"]).reset_index(drop=True),
            ],
            axis=1,
        )
    else:
        raise ValueError("Ground-truth alignment failed for dataset with non-unique project_id values.")

    objectives = [
        ("O1_Cost", "gt_o1_cost", "is_cost_anomaly"),
        ("O2_Duplicate (Record-Level)", "gt_o2_duplicate", "is_duplicate_flag"),
        ("O3_Timeline", "gt_o3_timeline", "is_timeline_anomaly"),
        ("O4_IsolationForest", "gt_o4_multivariate", "is_ai_anomaly"),
        ("Combined_System", "gt_any_anomaly", "has_any_flag"),
    ]

    module_results: Dict[str, Dict[str, Any]] = {}
    for label, gt_col, pred_col in objectives:
        module_results[label] = compute_binary_metrics(merged[gt_col], merged[pred_col])

    return {
        "dataset": dataset_label,
        "total_records": len(merged),
        "candidate_duplicate_pairs": len(candidate_pairs),
        "model_status": model_meta.get("status", "UNKNOWN"),
        "contamination": contamination,
        "random_state": random_state,
        "execution_time_seconds": elapsed_sec,
        "modules": module_results,
    }


def evaluate_benchmark(
    dataset_path: str | Path = PROJECT_ROOT / "data" / "synthetic_demo.csv",
    ground_truth_path: str | Path = PROJECT_ROOT / "data" / "synthetic_ground_truth.csv",
    contamination: float = 0.10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the full detection pipeline on `dataset_path` and evaluates record-level
    predictions against `ground_truth_path` merged strictly after detection completes.
    """
    _, mapped_df, meta = load_csv_data(dataset_path, is_synthetic=True)
    gt_df = pd.read_csv(ground_truth_path, dtype=str)
    return _evaluate_loaded_frames(
        dataset_label=meta.get("file_name", str(dataset_path)),
        mapped_df=mapped_df,
        gt_df_raw=gt_df,
        contamination=contamination,
        random_state=random_state,
    )


def evaluate_across_seeds(
    dataset_path: str | Path = PROJECT_ROOT / "data" / "synthetic_extended_1000.csv",
    ground_truth_path: str | Path = PROJECT_ROOT / "data" / "synthetic_extended_ground_truth.csv",
    seeds: Sequence[int] = (42, 101, 2026),
    contamination: float = 0.10,
    regenerate_per_seed: bool = False,
    n_records: int = 1000,
) -> Dict[str, Any]:
    """
    Evaluates the pipeline across multiple reproducible random seeds and summarizes
    mean and standard deviation for accuracy, precision, recall, F1, and execution time.
    """
    per_seed: List[Dict[str, Any]] = []
    if regenerate_per_seed:
        from src.generate_extended_dataset import generate_extended_synthetic_dataset
        from io import StringIO

        for s in seeds:
            syn_df, gt_df = generate_extended_synthetic_dataset(n_records=n_records, seed=int(s))
            buf = StringIO()
            syn_df.to_csv(buf, index=False)
            buf.seek(0)
            _, mapped_df, _ = load_csv_data(buf, default_source_name=f"SYNTHETIC_EXTENDED_SEED_{s}", is_synthetic=True)
            res = _evaluate_loaded_frames(
                dataset_label=f"generated_n{n_records}_seed{s}",
                mapped_df=mapped_df,
                gt_df_raw=gt_df.astype(str),
                contamination=contamination,
                random_state=int(s),
            )
            res["seed"] = int(s)
            per_seed.append(res)
    else:
        for s in seeds:
            res = evaluate_benchmark(
                dataset_path=dataset_path,
                ground_truth_path=ground_truth_path,
                contamination=contamination,
                random_state=int(s),
            )
            res["seed"] = int(s)
            per_seed.append(res)

    module_names = list(per_seed[0]["modules"].keys()) if per_seed else []
    summary: Dict[str, Dict[str, float]] = {}
    for mod in module_names:
        accs = [r["modules"][mod]["accuracy"] for r in per_seed]
        precs = [r["modules"][mod]["precision"] for r in per_seed]
        recs = [r["modules"][mod]["recall"] for r in per_seed]
        f1s = [r["modules"][mod]["f1_score"] for r in per_seed]
        summary[mod] = {
            "accuracy_mean": round(statistics.mean(accs), 4),
            "accuracy_std": round(statistics.pstdev(accs), 4),
            "precision_mean": round(statistics.mean(precs), 4),
            "precision_std": round(statistics.pstdev(precs), 4),
            "recall_mean": round(statistics.mean(recs), 4),
            "recall_std": round(statistics.pstdev(recs), 4),
            "f1_mean": round(statistics.mean(f1s), 4),
            "f1_std": round(statistics.pstdev(f1s), 4),
        }

    times = [r["execution_time_seconds"] for r in per_seed]
    return {
        "mode": "regenerated_datasets" if regenerate_per_seed else "fixed_dataset_model_seeds",
        "seeds": [int(s) for s in seeds],
        "per_seed": per_seed,
        "summary": summary,
        "execution_time_mean_seconds": round(statistics.mean(times), 4) if times else 0.0,
        "execution_time_std_seconds": round(statistics.pstdev(times), 4) if times else 0.0,
    }


def export_evaluation_artifacts(
    orig_results: Dict[str, Any],
    ext_model_seed_results: Dict[str, Any],
    ext_data_seed_results: Dict[str, Any],
    csv_path: str | Path = PROJECT_ROOT / "reports" / "extended_evaluation_results.csv",
    md_path: str | Path = PROJECT_ROOT / "reports" / "extended_evaluation_report.md",
) -> None:
    """Writes structured CSV and Markdown evaluation summaries comparing benchmarks and seeds."""
    csv_out = Path(csv_path)
    md_out = Path(md_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    def _append_result(suite_name: str, res: Dict[str, Any]) -> None:
        for mod_name, m in res["modules"].items():
            rows.append(
                {
                    "benchmark_suite": suite_name,
                    "dataset": res["dataset"],
                    "n_records": res["total_records"],
                    "seed": res.get("seed", res.get("random_state", 42)),
                    "execution_time_sec": res["execution_time_seconds"],
                    "module": mod_name,
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1_score": m["f1_score"],
                    "confusion_matrix": str(m["confusion_matrix"]),
                }
            )

    _append_result("original_30", orig_results)
    for r in ext_model_seed_results["per_seed"]:
        _append_result("extended_1000_model_seeds", r)
    for r in ext_data_seed_results["per_seed"]:
        _append_result("extended_1000_dataset_seeds", r)

    pd.DataFrame(rows).to_csv(csv_out, index=False)

    # Markdown report
    lines: List[str] = [
        "# MPLAD-Insight Phase 8 Extended Benchmark Evaluation Report",
        "",
        "## 1. Original 30-Record Benchmark (`data/synthetic_demo.csv`)",
        "",
        f"- **Records**: {orig_results['total_records']} | **Candidate Pairs**: {orig_results['candidate_duplicate_pairs']} | **Execution Time**: {orig_results['execution_time_seconds']:.4f}s",
        "",
        "| Module | TP | FP | FN | TN | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN,FP],[FN,TP]]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for mod, m in orig_results["modules"].items():
        lines.append(
            f"| {mod} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
            f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | `{m['confusion_matrix']}` |"
        )

    ext_primary = ext_model_seed_results["per_seed"][0]
    lines.extend([
        "",
        "## 2. Extended 1,000-Record Benchmark (`data/synthetic_extended_1000.csv`, seed=42)",
        "",
        f"- **Records**: {ext_primary['total_records']} | **Candidate Pairs**: {ext_primary['candidate_duplicate_pairs']} | **Execution Time**: {ext_primary['execution_time_seconds']:.4f}s",
        "",
        "| Module | TP | FP | FN | TN | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN,FP],[FN,TP]]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for mod, m in ext_primary["modules"].items():
        lines.append(
            f"| {mod} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
            f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | `{m['confusion_matrix']}` |"
        )

    lines.extend([
        "",
        "## 3. Multi-Seed Stability on Fixed 1,000-Record Benchmark (Model Seeds: "
        + ", ".join(str(s) for s in ext_model_seed_results["seeds"])
        + ")",
        "",
        f"- **Mean Execution Time**: {ext_model_seed_results['execution_time_mean_seconds']:.4f}s ± {ext_model_seed_results['execution_time_std_seconds']:.4f}s",
        "",
        "| Module | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mod, s in ext_model_seed_results["summary"].items():
        lines.append(
            f"| {mod} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} | "
            f"{s['precision_mean']:.4f} ± {s['precision_std']:.4f} | "
            f"{s['recall_mean']:.4f} ± {s['recall_std']:.4f} | "
            f"{s['f1_mean']:.4f} ± {s['f1_std']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Multi-Seed Synthetic Realization Variation (Dataset + Model Seeds: "
        + ", ".join(str(s) for s in ext_data_seed_results["seeds"])
        + ")",
        "",
        f"- **Mean Execution Time**: {ext_data_seed_results['execution_time_mean_seconds']:.4f}s ± {ext_data_seed_results['execution_time_std_seconds']:.4f}s",
        "",
        "| Module | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mod, s in ext_data_seed_results["summary"].items():
        lines.append(
            f"| {mod} | {s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} | "
            f"{s['precision_mean']:.4f} ± {s['precision_std']:.4f} | "
            f"{s['recall_mean']:.4f} ± {s['recall_std']:.4f} | "
            f"{s['f1_mean']:.4f} ± {s['f1_std']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Extended Dataset Generation Methodology (`src/generate_extended_dataset.py`)",
        "",
        "- **Scale & Stratification**: 1,000 synthetic project records across 8 states, 24 districts, 26 localities (plus 35 intentionally blank locality entries), and 6 MPLADS work categories, generated with reproducible NumPy `default_rng(seed)` (`seed=2026` saved to `data/synthetic_extended_1000.csv`).",
        "- **Independent Ground Truth**: `data/synthetic_extended_ground_truth.csv` records the anomaly scenario assigned at generation time (`166` anomalous / `834` normal rows) without inspecting detector outputs or passing labels into any model.",
        "- **Hard Negatives & Messy Data**: Includes template-similar projects across distinct wards/phases/districts, legitimate low/zero-spend ongoing projects, borderline normal spend (`1.45x–1.85x`), mixed date formats (`%Y-%m-%d`, `%d-%b-%Y`, `%Y/%m/%d`), and missing optional sanctions/localities.",
        "- **Overlapping & Varying-Severity Anomalies**: Injects severe/moderate cost outliers, negative/zero-on-completed/corrupt costs, exact ID/record duplicates, fuzzy abbreviations and heavily reworded duplicates, invalid dates, status-date mismatches, inverted/short/prolonged timelines, joint multivariate combinations, and multi-objective overlaps.",
        "",
        "## 6. Refined Pipeline Analysis & Unseen Holdout Comparison (Phase 9)",
        "",
        "- **O2 Duplicate Refinement**: Filtering generic MPLADS boilerplate (`construction`, `renovation`, `installation`, etc.), expanding civic abbreviations (`const`, `nr`, `rd`, `marg`, `blk`), enforcing distinct numeric site-tag separation (`#0279` vs `#0119`), matching categories, and requiring landmark-plus-cost/overlap corroboration improved unseen holdout seeds `(777, 888, 999)` from `F1=0.2728` (`Prec=0.1623, Rec=0.8583`) to `F1=0.9841 ± 0.0224` (`Prec=0.9697, Rec=1.0000`).",
        "- **O4 Isolation Forest Refinement**: Replacing multi-column raw expenditure weighting with status-aware `sector_cost_deviation` and baseline-normalized ongoing partial spend (`cost_ratio=1.0` when `is_ongoing` and `<= sanction`) reduced false positives on zero-spend ongoing works and improved unseen holdout seeds from `F1=0.5630` (`Prec=0.5067, Rec=0.6333`) to `F1=0.7629 ± 0.0262` (`Prec=0.6867, Rec=0.8583`). Fixed `contamination=0.10` remains an unsupervised cutoff trade-off when real anomaly prevalence differs from 10%.",
        "- **Explicit Date Parsing**: Replaced `pd.to_datetime(..., format='mixed')` month-first ambiguity with deterministic ISO + Indian day-first parsing (`DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY`, `DD-Mon-YYYY`), eliminating spurious inverted durations on valid Indian dates.",
        "",
        "## 7. Real-World Public MPLADS Dataset Investigation",
        "",
        "- **Official Portals**: `mplads.gov.in` / `mplads.mospi.gov.in` (eSAKSHI) provide interactive dashboards rather than a single flat bulk CSV download; `data.gov.in` primarily exposes aggregate/summary snapshots; `cag.gov.in` hosts **Report No. 31 of 2010–2011** (narrative/aggregate audit findings rather than raw labelled work tables).",
        "- **Derived Open Mirrors**: `dataful.in` and `github.com/Vonter/india-mplads-works` compile work-level MPLADS CSVs (`work_description`, `sanctioned_amount`, `district`, `status`, etc.) compatible with `src/data_loader.py` header mappings, **but lack verified fraud/anomaly ground-truth labels**, so real-world Precision/Recall cannot be measured without labeled audits.",
    ])

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_evaluation_report(results: Dict[str, Any]) -> str:
    """Formats evaluation metrics and confusion matrices for console reporting."""
    lines: List[str] = [
        f"MPLAD-Insight Benchmark Evaluation ({results['dataset']}, n={results['total_records']})",
        f"Duplicate candidate pairs: {results['candidate_duplicate_pairs']} | "
        f"O4 Status: {results['model_status']} (contamination={results['contamination']:.2f}) | "
        f"Time: {results.get('execution_time_seconds', 0.0):.4f}s",
        "-" * 86,
        f"{'Module':<30} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}  {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}",
        "-" * 86,
    ]
    for name, m in results["modules"].items():
        lines.append(
            f"{name:<30} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['tn']:>4}  "
            f"{m['accuracy']:>6.4f} {m['precision']:>6.4f} {m['recall']:>6.4f} {m['f1_score']:>6.4f}"
        )
    lines.append("-" * 86)
    lines.append("Confusion Matrix format: [[TN, FP], [FN, TP]]")
    for name, m in results["modules"].items():
        lines.append(f"  {name}: {m['confusion_matrix']}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MPLAD-Insight anomaly detection benchmarks.")
    parser.add_argument("--extended", action="store_true", help="Evaluate 1,000-record extended benchmark across seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026], help="Seeds for multi-seed evaluation.")
    parser.add_argument("--save-reports", action="store_true", help="Save CSV and Markdown reports under reports/.")
    args = parser.parse_args()

    orig_results = evaluate_benchmark()
    print(format_evaluation_report(orig_results))

    if args.extended or args.save_reports:
        ext_model_seeds = evaluate_across_seeds(seeds=args.seeds, regenerate_per_seed=False)
        ext_data_seeds = evaluate_across_seeds(seeds=args.seeds, regenerate_per_seed=True)
        print("\n" + format_evaluation_report(ext_model_seeds["per_seed"][0]))
        print("\nFixed Extended Dataset Multi-Seed F1 (Mean +/- Std):")
        for mod_name, stats in ext_model_seeds["summary"].items():
            print(f"  {mod_name:<30} F1={stats['f1_mean']:.4f} +/- {stats['f1_std']:.4f}")
        print("\nGenerated Dataset Seeds Multi-Seed F1 (Mean +/- Std):")
        for mod_name, stats in ext_data_seeds["summary"].items():
            print(f"  {mod_name:<30} F1={stats['f1_mean']:.4f} +/- {stats['f1_std']:.4f}")
        if args.save_reports:
            export_evaluation_artifacts(orig_results, ext_model_seeds, ext_data_seeds)
            print("\nSaved reports/extended_evaluation_results.csv and reports/extended_evaluation_report.md")
