"""Evaluation utilities for multi-task classification.

Author: Farhad Hassani
"""


from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.evaluate import compute_metrics

logger = logging.getLogger(__name__)


def compute_multitask_metrics(
    y_true_dict: Dict[str, List[str]],
    y_pred_dict: Dict[str, np.ndarray],
) -> Dict:
    """Compute metrics for each task in a multi-task setting.

    Args:
        y_true_dict: Dictionary mapping task names to true labels.
        y_pred_dict: Dictionary mapping task names to predicted labels.

    Returns:
        Dictionary with metrics per task and joint statistics.
    """
    metrics = {
        "per_task": {},
        "joint": {},
    }

    for task in y_true_dict.keys():
        if task not in y_pred_dict:
            logger.warning("Task '%s' not found in predictions, skipping", task)
            continue

        y_true = y_true_dict[task]
        y_pred = y_pred_dict[task]

        task_metrics = compute_metrics(y_true, y_pred)
        metrics["per_task"][task] = task_metrics

    if len(y_true_dict) >= 2:
        tasks = list(y_true_dict.keys())
        primary_task = tasks[0]

        if primary_task in y_pred_dict:
            primary_correct = np.array(y_true_dict[primary_task]) == np.array(y_pred_dict[primary_task])

            joint_stats = {
                "total_samples": len(primary_correct),
                "primary_correct": int(primary_correct.sum()),
            }

            for task in tasks[1:]:
                if task in y_pred_dict:
                    task_correct = np.array(y_true_dict[task]) == np.array(y_pred_dict[task])

                    both_correct = primary_correct & task_correct
                    primary_only = primary_correct & ~task_correct
                    task_only = ~primary_correct & task_correct
                    both_wrong = ~primary_correct & ~task_correct

                    joint_stats[f"{primary_task}_and_{task}_both_correct"] = int(both_correct.sum())
                    joint_stats[f"{primary_task}_correct_{task}_wrong"] = int(primary_only.sum())
                    joint_stats[f"{primary_task}_wrong_{task}_correct"] = int(task_only.sum())
                    joint_stats[f"{primary_task}_and_{task}_both_wrong"] = int(both_wrong.sum())

            metrics["joint"] = joint_stats

    return metrics


def evaluate_hierarchical_consistency(
    y_pred_dict: Dict[str, np.ndarray],
    cooccurrence_matrix: pd.DataFrame,
    primary_task: str = "product",
    auxiliary_task: str = "issue",
) -> Dict:
    """Evaluate hierarchical consistency of predictions.

    Checks if predicted product-issue pairs are consistent with observed
    co-occurrences in training data.

    Args:
        y_pred_dict: Dictionary mapping task names to predicted labels.
        cooccurrence_matrix: DataFrame with product-issue co-occurrence counts.
        primary_task: Name of primary task (usually "product").
        auxiliary_task: Name of auxiliary task (usually "issue").

    Returns:
        Dictionary with consistency metrics.
    """
    if primary_task not in y_pred_dict or auxiliary_task not in y_pred_dict:
        logger.warning("Required tasks not found in predictions")
        return {}

    product_pred = y_pred_dict[primary_task]
    issue_pred = y_pred_dict[auxiliary_task]

    total = len(product_pred)
    consistent = 0
    inconsistent = 0

    valid_pairs = set()
    if primary_task in cooccurrence_matrix.index.names:
        for product, issue in cooccurrence_matrix.index:
            if cooccurrence_matrix.loc[(product, issue)] > 0:
                valid_pairs.add((str(product), str(issue)))
    else:
        for product in cooccurrence_matrix.index:
            for issue in cooccurrence_matrix.columns:
                if cooccurrence_matrix.loc[product, issue] > 0:
                    valid_pairs.add((str(product), str(issue)))

    for prod, iss in zip(product_pred, issue_pred):
        if (str(prod), str(iss)) in valid_pairs:
            consistent += 1
        else:
            inconsistent += 1

    consistency_rate = consistent / total if total > 0 else 0.0

    return {
        "total_predictions": total,
        "consistent": consistent,
        "inconsistent": inconsistent,
        "consistency_rate": consistency_rate,
    }


def compute_cooccurrence_matrix(
    y_dict: Dict[str, List[str]],
    primary_task: str = "product",
    auxiliary_task: str = "issue",
) -> pd.DataFrame:
    """Compute co-occurrence matrix between two tasks.

    Args:
        y_dict: Dictionary mapping task names to label lists.
        primary_task: Name of primary task.
        auxiliary_task: Name of auxiliary task.

    Returns:
        DataFrame with co-occurrence counts (product x issue).
    """
    if primary_task not in y_dict or auxiliary_task not in y_dict:
        raise ValueError(f"Tasks {primary_task} and {auxiliary_task} must be in y_dict")

    df = pd.DataFrame({
        primary_task: y_dict[primary_task],
        auxiliary_task: y_dict[auxiliary_task],
    })

    cooccurrence = pd.crosstab(
        df[primary_task],
        df[auxiliary_task],
        margins=False,
    )

    return cooccurrence


def save_multitask_metrics(
    metrics: Dict,
    save_path: Path,
) -> Path:
    """Save multi-task metrics to JSON.

    Args:
        metrics: Metrics dictionary from compute_multitask_metrics.
        save_path: Path to save JSON file.

    Returns:
        Path where file was saved.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved multi-task metrics to %s", save_path)
    return save_path

