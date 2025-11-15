"""Calibration metrics and utilities for probability calibration evaluation.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)


def compute_brier_score(
    y_true: Iterable[str],
    y_proba: np.ndarray,
    labels: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Compute Brier score for multi-class classification.

    Brier score measures the mean squared difference between predicted probabilities
    and actual outcomes. Lower is better (0 = perfect calibration).

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities (n_samples, n_classes).
        labels: List of all class labels (must match order in y_proba).

    Returns:
        Dictionary with overall Brier score and per-class Brier scores.
    """
    y_true_list = list(y_true)

    if labels is None:
        labels = sorted(set(y_true_list))

    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    n_samples = len(y_true_list)
    n_classes_proba = y_proba.shape[1]
    n_classes_labels = len(labels)

    if n_classes_proba != n_classes_labels:
        logger.warning(
            f"Mismatch: y_proba has {n_classes_proba} classes, labels has {n_classes_labels}. "
            f"Using {n_classes_proba} classes from y_proba."
        )
        n_classes = n_classes_proba
        if n_classes_proba < n_classes_labels:
            labels = labels[:n_classes_proba]
            label_to_idx = {label: idx for idx, label in enumerate(labels)}
        else:
            labels = labels + [f"class_{i}" for i in range(n_classes_labels, n_classes_proba)]
            label_to_idx = {label: idx for idx, label in enumerate(labels)}
    else:
        n_classes = n_classes_labels

    y_true_onehot = np.zeros((n_samples, n_classes))

    for i, label in enumerate(y_true_list):
        if label in label_to_idx:
            idx = label_to_idx[label]
            if idx < n_classes:
                y_true_onehot[i, idx] = 1.0

    if y_proba.shape != (n_samples, n_classes):
        logger.warning(
            f"Shape mismatch: y_proba {y_proba.shape} vs expected {(n_samples, n_classes)}. "
            f"Truncating/padding to match."
        )
        if y_proba.shape[0] != n_samples:
            min_samples = min(y_proba.shape[0], n_samples)
            y_proba = y_proba[:min_samples]
            y_true_onehot = y_true_onehot[:min_samples]
            n_samples = min_samples
        if y_proba.shape[1] != n_classes:
            min_classes = min(y_proba.shape[1], n_classes)
            y_proba = y_proba[:, :min_classes]
            y_true_onehot = y_true_onehot[:, :min_classes]
            n_classes = min_classes

    overall_brier = float(brier_score_loss(y_true_onehot.ravel(), y_proba.ravel()))

    per_class_brier = {}
    for idx, label in enumerate(labels):
        class_brier = float(brier_score_loss(y_true_onehot[:, idx], y_proba[:, idx]))
        per_class_brier[label] = class_brier

    return {
        "overall_brier": overall_brier,
        "per_class_brier": per_class_brier,
    }


def compute_calibration_curve_data(
    y_true: Iterable[str],
    y_proba: np.ndarray,
    label: str,
    labels: Optional[Iterable[str]] = None,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute calibration curve data for a specific class.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities (n_samples, n_classes).
        label: Class label to compute calibration curve for.
        labels: List of all class labels (must match order in y_proba).
        n_bins: Number of bins for calibration curve.

    Returns:
        Tuple of (fraction_of_positives, mean_predicted_value) arrays.
    """
    y_true_list = list(y_true)

    if labels is None:
        labels = sorted(set(y_true_list))

    if label not in labels:
        raise ValueError(f"Label {label} not found in labels list")

    label_idx = labels.index(label)

    y_binary = np.array([1 if y == label else 0 for y in y_true_list])

    y_proba_class = y_proba[:, label_idx]

    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_binary,
        y_proba_class,
        n_bins=n_bins,
        strategy="uniform",
    )

    return fraction_of_positives, mean_predicted_value


def compute_calibration_metrics(
    y_true: Iterable[str],
    y_proba: np.ndarray,
    labels: Optional[Iterable[str]] = None,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute comprehensive calibration metrics.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities (n_samples, n_classes).
        labels: List of all class labels.
        n_bins: Number of bins for calibration curves.

    Returns:
        Dictionary with calibration metrics including Brier scores and calibration curves.
    """
    y_true_list = list(y_true)

    if labels is None:
        labels = sorted(set(y_true_list))

    brier_scores = compute_brier_score(y_true_list, y_proba, labels=labels)

    calibration_curves = {}
    for label in labels:
        try:
            fraction_pos, mean_pred = compute_calibration_curve_data(
                y_true_list, y_proba, label, labels=labels, n_bins=n_bins
            )
            calibration_curves[label] = {
                "fraction_of_positives": fraction_pos.tolist(),
                "mean_predicted_value": mean_pred.tolist(),
            }
        except Exception as e:
            logger.warning("Could not compute calibration curve for %s: %s", label, str(e))

    return {
        "brier_score": brier_scores["overall_brier"],
        "per_class_brier": brier_scores["per_class_brier"],
        "calibration_curves": calibration_curves,
    }

