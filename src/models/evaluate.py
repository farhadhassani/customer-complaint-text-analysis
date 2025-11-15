"""Evaluation utilities for classification models.

Author: Farhad Hassani
"""


from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)


def predict_labels(model, X) -> np.ndarray:
    """Generate predictions using a fitted model."""
    predictions = model.predict(X)
    logger.debug("Generated %d predictions", len(predictions))
    return predictions


def compute_metrics(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Compute comprehensive accuracy, precision, recall, and F1 metrics.

    Includes macro, micro, weighted averages, balanced accuracy, and per-class metrics.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    accuracy = float(accuracy_score(y_true_list, y_pred_list))
    balanced_acc = float(balanced_accuracy_score(y_true_list, y_pred_list))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=labels,
        average=None,
        zero_division=0,
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        average="macro",
        zero_division=0,
    )

    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        average="micro",
        zero_division=0,
    )

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        average="weighted",
        zero_division=0,
    )

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": [],
    }

    class_labels = list(labels) if labels is not None else sorted(set(y_true_list) | set(y_pred_list))
    for idx, label in enumerate(class_labels):
        metrics["per_class"].append(
            {
                "label": label,
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
        )

    return metrics


def generate_classification_report(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: Optional[Iterable[str]] = None,
) -> str:
    """Generate a classification report string."""
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    logger.debug("Classification report generated")
    return report


def compute_confusion_matrix(
    y_true: Iterable[str], y_pred: Iterable[str], labels: Optional[Iterable[str]] = None
) -> np.ndarray:
    """Compute a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    logger.debug("Confusion matrix shape: %s", cm.shape)
    return cm


def compute_confusion_matrix_per_class(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    target_class: str,
    labels: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """Compute confusion matrix metrics for a specific class.

    Returns TP, TN, FP, FN counts for the target class.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        target_class: Class to compute confusion matrix for.
        labels: Optional list of all class labels.

    Returns:
        Dictionary with TP, TN, FP, FN counts.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    tp = sum(1 for t, p in zip(y_true_list, y_pred_list) if t == target_class and p == target_class)
    tn = sum(1 for t, p in zip(y_true_list, y_pred_list) if t != target_class and p != target_class)
    fp = sum(1 for t, p in zip(y_true_list, y_pred_list) if t != target_class and p == target_class)
    fn = sum(1 for t, p in zip(y_true_list, y_pred_list) if t == target_class and p != target_class)

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def extract_error_samples(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    texts: Iterable[str],
    model,
    X: np.ndarray,
    labels: Optional[Iterable[str]] = None,
    max_samples_per_class: int = 20,
) -> pd.DataFrame:
    """Extract samples of false positives and false negatives for error analysis.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        texts: Original text narratives.
        model: Trained model (for probability extraction).
        X: Feature matrix used for predictions.
        labels: Optional list of all class labels.
        max_samples_per_class: Maximum number of error samples per class.

    Returns:
        DataFrame with error samples including probabilities.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    texts_list = list(texts)

    if labels is None:
        labels = sorted(set(y_true_list) | set(y_pred_list))

    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X)
        except Exception:
            logger.warning("Could not extract probabilities from model")

    error_samples = []

    for label in labels:
        fp_indices = [
            i for i, (t, p) in enumerate(zip(y_true_list, y_pred_list))
            if t != label and p == label
        ]

        fn_indices = [
            i for i, (t, p) in enumerate(zip(y_true_list, y_pred_list))
            if t == label and p != label
        ]

        fp_sample = fp_indices[:max_samples_per_class]
        for idx in fp_sample:
            prob_true = None
            prob_predicted = None

            if y_proba is not None and hasattr(model, "classes_"):
                label_idx = list(model.classes_).index(label) if label in model.classes_ else None
                pred_idx = list(model.classes_).index(y_pred_list[idx]) if y_pred_list[idx] in model.classes_ else None

                if label_idx is not None:
                    prob_true = float(y_proba[idx, label_idx])
                if pred_idx is not None:
                    prob_predicted = float(y_proba[idx, pred_idx])

            error_samples.append({
                "error_type": "false_positive",
                "narrative": texts_list[idx],
                "true_label": y_true_list[idx],
                "predicted_label": label,
                "prob_true": prob_true,
                "prob_predicted": prob_predicted,
                "target_class": label,
            })

        fn_sample = fn_indices[:max_samples_per_class]
        for idx in fn_sample:
            prob_true = None
            prob_predicted = None

            if y_proba is not None and hasattr(model, "classes_"):
                label_idx = list(model.classes_).index(label) if label in model.classes_ else None
                pred_idx = list(model.classes_).index(y_pred_list[idx]) if y_pred_list[idx] in model.classes_ else None

                if label_idx is not None:
                    prob_true = float(y_proba[idx, label_idx])
                if pred_idx is not None:
                    prob_predicted = float(y_proba[idx, pred_idx])

            error_samples.append({
                "error_type": "false_negative",
                "narrative": texts_list[idx],
                "true_label": label,
                "predicted_label": y_pred_list[idx],
                "prob_true": prob_true,
                "prob_predicted": prob_predicted,
                "target_class": label,
            })

    df = pd.DataFrame(error_samples)
    return df


def save_error_analysis(
    error_df: pd.DataFrame,
    model_name: str,
    results_dir: Path,
) -> Path:
    """Save error analysis DataFrame to CSV.

    Args:
        error_df: DataFrame from extract_error_samples.
        model_name: Name of the model (for filename).
        results_dir: Directory to save the file.

    Returns:
        Path to saved file.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / f"error_analysis_{model_name}.csv"
    error_df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Saved error analysis to %s (%d samples)", output_path, len(error_df))
    return output_path


def save_metrics(metrics: Dict[str, object], path: Path) -> Path:
    """Persist metrics dictionary as JSON.

    Args:
        metrics: Metrics dictionary from compute_metrics.
        path: Path to save JSON file.

    Returns:
        Path where file was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Saved metrics to %s", path)
    return path


def evaluate_single_task(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Unified evaluation function for single-task classification.

    This is the main entry point for evaluation - all model types should use this.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Optional predicted probabilities (n_samples, n_classes).
        labels: Optional list of all class labels.

    Returns:
        Dictionary with comprehensive metrics.
    """
    metrics = compute_metrics(y_true, y_pred, labels=labels)

    if y_proba is not None:
        calibration_metrics = compute_calibration_metrics(
            y_true, y_proba, labels=labels
        )
        metrics["calibration"] = calibration_metrics

    return metrics


def evaluate_multitask(
    y_true_dict: Dict[str, List[str]],
    y_pred_dict: Dict[str, np.ndarray],
    y_proba_dict: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """Unified evaluation function for multi-task classification.

    Args:
        y_true_dict: Dictionary mapping task names to true labels.
        y_pred_dict: Dictionary mapping task names to predicted labels.
        y_proba_dict: Optional dictionary mapping task names to probabilities.

    Returns:
        Dictionary with per-task and joint metrics.
    """
    from src.models.evaluate_multitask import compute_multitask_metrics

    y_pred_dict_list = {
        task: list(preds) if isinstance(preds, np.ndarray) else preds
        for task, preds in y_pred_dict.items()
    }

    metrics = compute_multitask_metrics(y_true_dict, y_pred_dict_list)

    if y_proba_dict:
        for task in y_proba_dict:
            if task in y_true_dict:
                from src.models.calibration import compute_calibration_metrics
                labels = sorted(set(y_true_dict[task]))
                calibration_metrics = compute_calibration_metrics(
                    y_true_dict[task],
                    y_proba_dict[task],
                    labels=labels,
                )
                if "per_task" not in metrics:
                    metrics["per_task"] = {}
                if task not in metrics["per_task"]:
                    metrics["per_task"][task] = {}
                metrics["per_task"][task]["calibration"] = calibration_metrics

    return metrics


