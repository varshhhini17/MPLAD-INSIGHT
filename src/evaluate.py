r"""
Benchmark Evaluation Script for MPLAD-Insight (Phase 4).

Evaluates all four detection objectives (O1–O4) and the combined system against
separate ground-truth labels (`data/synthetic_ground_truth.csv`) without leaking
ground-truth labels into detector inputs or tuning thresholds on test labels.

Run locally:
    .\.venv\Scripts\python.exe -m src.evaluate
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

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
    """Computes confusion matrix [[TN, FP], [FN, TP]], precision, recall, and F1-score."""
    yt = y_true.astype(bool).to_numpy()
    yp = y_pred.astype(bool).to_numpy()

    cm = confusion_matrix(yt, yp, labels=[False, True])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    prec = float(precision_score(yt, yp, zero_division=0.0))
    rec = float(recall_score(yt, yp, zero_division=0.0))
    f1 = float(f1_score(yt, yp, zero_division=0.0))

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "support_positive": int(yt.sum()),
        "support_negative": int((~yt).sum()),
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
    cleaned_df, qa = clean_and_validate_data(mapped_df)
    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, candidate_pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(
        o3_df, contamination=contamination, random_state=random_state
    )
    final_df = aggregate_flags(o4_df)

    # Load ground-truth labels strictly after pipeline execution
    gt_df = pd.read_csv(ground_truth_path, dtype=str)
    for col in ("gt_o1_cost", "gt_o2_duplicate", "gt_o3_timeline", "gt_o4_multivariate", "gt_any_anomaly"):
        gt_df[col] = _to_bool_series(gt_df[col])

    merged = final_df.merge(gt_df, on="project_id", how="inner")
    if len(merged) != len(final_df):
        raise ValueError(
            f"Ground-truth alignment mismatch: {len(merged)} matched rows vs {len(final_df)} dataset rows."
        )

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
        "dataset": meta.get("file_name", str(dataset_path)),
        "total_records": len(merged),
        "candidate_duplicate_pairs": len(candidate_pairs),
        "model_status": model_meta.get("status", "UNKNOWN"),
        "contamination": contamination,
        "modules": module_results,
    }


def format_evaluation_report(results: Dict[str, Any]) -> str:
    """Formats evaluation metrics and confusion matrices for console reporting."""
    lines: List[str] = [
        f"MPLAD-Insight Benchmark Evaluation ({results['dataset']}, n={results['total_records']})",
        f"Duplicate candidate pairs: {results['candidate_duplicate_pairs']} | "
        f"O4 Status: {results['model_status']} (contamination={results['contamination']:.2f})",
        "-" * 78,
        f"{'Module':<30} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}  {'Prec':>6} {'Rec':>6} {'F1':>6}",
        "-" * 78,
    ]
    for name, m in results["modules"].items():
        lines.append(
            f"{name:<30} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['tn']:>4}  "
            f"{m['precision']:>6.4f} {m['recall']:>6.4f} {m['f1_score']:>6.4f}"
        )
    lines.append("-" * 78)
    lines.append("Confusion Matrix format: [[TN, FP], [FN, TP]]")
    for name, m in results["modules"].items():
        lines.append(f"  {name}: {m['confusion_matrix']}")
    return "\n".join(lines)


if __name__ == "__main__":
    eval_results = evaluate_benchmark()
    print(format_evaluation_report(eval_results))
