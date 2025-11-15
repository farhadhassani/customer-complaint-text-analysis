"""Enhanced evaluation utilities with statistical rigor.
Author: Farhad Hassani

This module provides:
- Cross-validation framework
- Confidence intervals
- Additional metrics (ROC-AUC, Cohen's kappa, MCC)
- Statistical significance testing
- Error analysis utilities
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)

logger = logging.getLogger(__name__)


def compute_roc_auc_multi_class(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
    average: str = "macro",
) -> float:
    """Compute ROC-AUC for multi-class classification.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities (n_samples, n_classes).
        labels: List of all class labels.
        average: Averaging strategy ('macro', 'weighted', 'ovr', 'ovo').

    Returns:
        ROC-AUC score.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if labels is None:
        labels = sorted(set(y_true_list) | set(y_pred_list))

    if y_proba is None:
        logger.warning("ROC-AUC requires probability predictions. Returning NaN.")
        return float('nan')

    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_true_idx = np.array([label_to_idx[label] for label in y_true_list])

    try:
        if average == "ovr":
            auc = roc_auc_score(
                y_true_idx,
                y_proba,
                multi_class="ovr",
                labels=list(range(len(labels))),
                average="macro",
            )
        elif average == "ovo":
            auc = roc_auc_score(
                y_true_idx,
                y_proba,
                multi_class="ovo",
                labels=list(range(len(labels))),
                average="macro",
            )
        else:
            auc = roc_auc_score(
                y_true_idx,
                y_proba,
                multi_class="ovr",
                labels=list(range(len(labels))),
                average=average,
            )
        return float(auc)
    except Exception as e:
        logger.warning("Error computing ROC-AUC: %s", str(e))
        return float('nan')


def compute_cohen_kappa(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    """Compute Cohen's kappa coefficient.

    Measures inter-rater agreement accounting for chance.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Cohen's kappa score.
    """
    return float(cohen_kappa_score(y_true, y_pred))


def compute_matthews_corrcoef(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    """Compute Matthews correlation coefficient.

    Balanced measure even with imbalanced classes.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        MCC score.
    """
    return float(matthews_corrcoef(y_true, y_pred))


def compute_metrics_enhanced(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Compute comprehensive evaluation metrics.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Optional probability predictions.
        labels: List of all class labels.

    Returns:
        Dictionary with all computed metrics.
    """
    from src.models.evaluate import compute_metrics

    base_metrics = compute_metrics(y_true, y_pred, labels=labels)

    base_metrics["cohen_kappa"] = compute_cohen_kappa(y_true, y_pred)
    base_metrics["matthews_corrcoef"] = compute_matthews_corrcoef(y_true, y_pred)

    if y_proba is not None:
        base_metrics["roc_auc_macro"] = compute_roc_auc_multi_class(
            y_true, y_pred, y_proba, labels=labels, average="macro"
        )
        base_metrics["roc_auc_weighted"] = compute_roc_auc_multi_class(
            y_true, y_pred, y_proba, labels=labels, average="weighted"
        )

    return base_metrics


def compute_confidence_interval(
    scores: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute confidence interval for a set of scores.

    Args:
        scores: Array of scores.
        confidence: Confidence level (default 0.95).

    Returns:
        Tuple of (mean, lower_bound, upper_bound).
    """
    mean_score = np.mean(scores)
    std_score = np.std(scores, ddof=1)
    n = len(scores)

    if n < 2:
        return (float(mean_score), float(mean_score), float(mean_score))

    alpha = 1 - confidence
    t_critical = stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_critical * std_score / np.sqrt(n)

    lower = mean_score - margin
    upper = mean_score + margin

    return (float(mean_score), float(lower), float(upper))


def cross_validate_model(
    model,
    X,
    y,
    cv: int = 5,
    scoring: Optional[List[str]] = None,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Perform stratified k-fold cross-validation.

    Args:
        model: Scikit-learn estimator.
        X: Feature matrix.
        y: Labels.
        cv: Number of folds.
        scoring: List of scoring metrics.
        random_state: Random seed.

    Returns:
        Dictionary with CV results including confidence intervals.
    """
    if scoring is None:
        scoring = ["accuracy", "f1_macro", "f1_weighted"]

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv_splitter,
        scoring=scoring,
        return_train_score=False,
    )

    results: Dict[str, Dict[str, float]] = {}

    for metric in scoring:
        test_scores = cv_results[f"test_{metric}"]
        mean, lower, upper = compute_confidence_interval(test_scores)

        results[metric] = {
            "mean": mean,
            "std": float(np.std(test_scores)),
            "ci_lower": lower,
            "ci_upper": upper,
            "scores": test_scores.tolist(),
        }

    logger.info("Cross-validation completed (%d folds)", cv)
    for metric, stats_dict in results.items():
        logger.info(
            "  %s: %.4f (95%% CI: [%.4f, %.4f])",
            metric,
            stats_dict["mean"],
            stats_dict["ci_lower"],
            stats_dict["ci_upper"],
        )

    return results


def perform_error_analysis(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    texts: Optional[Iterable[str]] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Perform detailed error analysis.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        texts: Optional original texts for analysis.
        labels: List of all class labels.

    Returns:
        Dictionary with error analysis results.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if labels is None:
        labels = sorted(set(y_true_list) | set(y_pred_list))

    cm = confusion_matrix(y_true_list, y_pred_list, labels=labels)

    per_class_errors = {}
    for i, label in enumerate(labels):
        true_mask = np.array(y_true_list) == label
        pred_mask = np.array(y_pred_list) == label

        total = true_mask.sum()
        correct = (true_mask & pred_mask).sum()
        error_rate = 1.0 - (correct / total) if total > 0 else 0.0

        per_class_errors[label] = {
            "total": int(total),
            "correct": int(correct),
            "error_rate": float(error_rate),
        }

    confusion_pairs = defaultdict(int)
    for true_label, pred_label in zip(y_true_list, y_pred_list):
        if true_label != pred_label:
            confusion_pairs[(true_label, pred_label)] += 1

    top_confusions = sorted(
        confusion_pairs.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    confusion_pairs_dict = {
        f"{true} -> {pred}": count
        for (true, pred), count in top_confusions
    }

    result = {
        "per_class_errors": per_class_errors,
        "confusion_pairs": confusion_pairs_dict,
        "total_errors": sum(1 for t, p in zip(y_true_list, y_pred_list) if t != p),
        "error_rate": sum(1 for t, p in zip(y_true_list, y_pred_list) if t != p) / len(y_true_list),
    }

    if texts is not None:
        texts_list = list(texts)
        error_texts = [
            text for text, true, pred in zip(texts_list, y_true_list, y_pred_list)
            if true != pred
        ]
        result["n_error_texts"] = len(error_texts)
        result["error_text_length_mean"] = float(np.mean([len(t) for t in error_texts])) if error_texts else 0.0

    return result


def save_error_analysis(
    error_analysis: Dict[str, object],
    path: Path,
) -> Path:
    """Save error analysis to JSON file.

    Args:
        error_analysis: Error analysis dictionary.
        path: Output file path.

    Returns:
        Path to saved file.
    """
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)

    logger.info("Saved error analysis to %s", path)
    return path

