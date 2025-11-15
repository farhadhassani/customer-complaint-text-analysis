"""Model comparison and evaluation utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import chi2
from sklearn.base import BaseEstimator

from src.models.evaluate import compute_metrics, predict_labels

logger = logging.getLogger(__name__)


def compare_models(
    models: Dict[str, BaseEstimator],
    X_test: csr_matrix,
    y_test: Iterable[str],
    labels: List[str] | None = None,
    include_minority_metrics: bool = True,
) -> pd.DataFrame:
    """Compare multiple models on the same test set.

    Args:
        models: Dictionary mapping model names to fitted estimators.
        X_test: Test feature matrix.
        y_test: True test labels.
        labels: Optional list of all class labels.
        include_minority_metrics: Whether to compute minority/majority class metrics.

    Returns:
        DataFrame with comparison metrics for each model.
    """
    import numpy as np

    results = []

    majority_classes = None
    minority_classes = None
    if include_minority_metrics:
        y_test_series = pd.Series(y_test) if not isinstance(y_test, pd.Series) else y_test
        label_counts = y_test_series.value_counts()
        majority_classes = label_counts.head(3).index.tolist()
        minority_classes = label_counts.tail(3).index.tolist()

    for model_name, model in models.items():
        logger.info("Evaluating model: %s", model_name)
        y_pred = predict_labels(model, X_test)
        metrics = compute_metrics(y_test, y_pred, labels=labels)

        result = {
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_precision": metrics["weighted_precision"],
            "weighted_recall": metrics["weighted_recall"],
            "weighted_f1": metrics["weighted_f1"],
        }

        if include_minority_metrics and majority_classes and minority_classes:
            per_class_f1 = {item["label"]: item["f1"] for item in metrics["per_class"]}
            majority_f1 = np.mean([per_class_f1.get(c, 0) for c in majority_classes if c in per_class_f1])
            minority_f1 = np.mean([per_class_f1.get(c, 0) for c in minority_classes if c in per_class_f1])
            result["majority_f1"] = float(majority_f1)
            result["minority_f1"] = float(minority_f1)

        results.append(result)

    df = pd.DataFrame(results)
    df = df.sort_values("accuracy", ascending=False)
    logger.info("Model comparison completed. Best model: %s", df.iloc[0]["model"])
    return df


def mcnemar_test(
    y_true: Iterable[str],
    y_pred1: Iterable[str],
    y_pred2: Iterable[str],
) -> Dict[str, float]:
    """Perform McNemar's test for paired comparison of two classifiers.

    McNemar's test determines if two classifiers have significantly different
    error rates on the same test set. Tests the null hypothesis that both
    classifiers have the same error rate.

    Args:
        y_true: True labels.
        y_pred1: Predictions from first model.
        y_pred2: Predictions from second model.

    Returns:
        Dictionary with test statistic, p-value, and interpretation.
    """
    y_true_list = list(y_true)
    y_pred1_list = list(y_pred1)
    y_pred2_list = list(y_pred2)

    b = sum(1 for t, p1, p2 in zip(y_true_list, y_pred1_list, y_pred2_list)
             if t == p1 and t != p2)
    c = sum(1 for t, p1, p2 in zip(y_true_list, y_pred1_list, y_pred2_list)
             if t != p1 and t == p2)

    if b + c == 0:
        chi2_stat = 0.0
        p_value = 1.0
    else:
        chi2_stat = ((abs(b - c) - 1) ** 2) / (b + c)
        p_value = 1 - chi2.cdf(chi2_stat, df=1)

    if p_value < 0.001:
        interpretation = "highly significant difference"
    elif p_value < 0.01:
        interpretation = "significant difference"
    elif p_value < 0.05:
        interpretation = "marginally significant difference"
    else:
        interpretation = "no significant difference"

    return {
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_value),
        "b": int(b),
        "c": int(c),
        "interpretation": interpretation,
    }


def compare_models_with_significance(
    models: Dict[str, BaseEstimator],
    X_test: csr_matrix,
    y_test: Iterable[str],
    labels: List[str] | None = None,
    include_minority_metrics: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Compare multiple models with statistical significance testing.

    Args:
        models: Dictionary mapping model names to fitted estimators.
        X_test: Test feature matrix.
        y_test: True test labels.
        labels: Optional list of all class labels.
        include_minority_metrics: Whether to compute minority/majority class metrics.

    Returns:
        Tuple of (comparison DataFrame, significance test results dictionary).
    """
    comparison_df = compare_models(
        models, X_test, y_test, labels=labels, include_minority_metrics=include_minority_metrics
    )

    predictions = {}
    for model_name, model in models.items():
        predictions[model_name] = predict_labels(model, X_test)

    model_names = list(models.keys())
    significance_results = {}

    for i, model1_name in enumerate(model_names):
        for model2_name in model_names[i+1:]:
            pair_key = f"{model1_name}_vs_{model2_name}"
            mcnemar_result = mcnemar_test(
                y_test,
                predictions[model1_name],
                predictions[model2_name],
            )
            significance_results[pair_key] = mcnemar_result

            logger.info(
                "McNemar test %s vs %s: p=%.4f (%s)",
                model1_name,
                model2_name,
                mcnemar_result["p_value"],
                mcnemar_result["interpretation"],
            )

    return comparison_df, significance_results


def save_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Save model comparison results to CSV.

    Args:
        comparison_df: DataFrame from compare_models.
        save_path: Path to save CSV file.

    Returns:
        Path where file was saved.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(save_path, index=False)
    logger.info("Saved model comparison to %s", save_path)
    return save_path


def compute_statistical_significance(
    y_true: np.ndarray,
    model_a_preds: np.ndarray,
    model_b_preds: np.ndarray,
) -> Dict[str, float]:
    """Compute statistical significance test between two models.

    Uses McNemar's test for paired predictions on the same test set.

    Args:
        y_true: True labels.
        model_a_preds: Predictions from model A.
        model_b_preds: Predictions from model B.

    Returns:
        Dictionary with chi² statistic, p-value, and interpretation.
    """
    return mcnemar_test(y_true, model_a_preds, model_b_preds)


def save_significance_results(
    significance_results: Dict[str, Dict[str, float]],
    save_path: Path,
) -> Path:
    """Save statistical significance test results to JSON.

    Args:
        significance_results: Dictionary from compare_models_with_significance.
        save_path: Path to save JSON file.

    Returns:
        Path where file was saved.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(significance_results, f, indent=2)
    logger.info("Saved significance test results to %s", save_path)
    return save_path


def compare_transformer_vs_tfidf(
    transformer_metrics_path: Path,
    tfidf_metrics_path: Path,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Compare transformer model metrics vs TF-IDF baseline metrics.

    Loads metrics from JSON files and creates a comparison DataFrame.

    Args:
        transformer_metrics_path: Path to transformer metrics JSON.
        tfidf_metrics_path: Path to TF-IDF baseline metrics JSON.
        output_path: Optional path to save comparison CSV.

    Returns:
        DataFrame with comparison metrics.
    """
    import json

    with open(transformer_metrics_path) as f:
        transformer_metrics = json.load(f)

    with open(tfidf_metrics_path) as f:
        tfidf_metrics = json.load(f)

    comparison_data = []

    for metric_name in ["accuracy", "macro_f1", "weighted_f1", "micro_f1", "balanced_accuracy"]:
        if metric_name in transformer_metrics and metric_name in tfidf_metrics:
            comparison_data.append({
                "metric": metric_name,
                "transformer": transformer_metrics[metric_name],
                "tfidf_baseline": tfidf_metrics[metric_name],
                "improvement": transformer_metrics[metric_name] - tfidf_metrics[metric_name],
                "improvement_pct": (
                    (transformer_metrics[metric_name] - tfidf_metrics[metric_name])
                    / tfidf_metrics[metric_name] * 100
                    if tfidf_metrics[metric_name] > 0 else 0.0
                ),
            })

    comparison_df = pd.DataFrame(comparison_data)

    if "per_class" in transformer_metrics and "per_class" in tfidf_metrics:
        per_class_comparison = []

        transformer_classes = {item["label"]: item["f1"] for item in transformer_metrics["per_class"]}
        tfidf_classes = {item["label"]: item["f1"] for item in tfidf_metrics["per_class"]}
        all_classes = sorted(set(transformer_classes.keys()) | set(tfidf_classes.keys()))

        for class_label in all_classes:
            transformer_f1 = transformer_classes.get(class_label, 0.0)
            tfidf_f1 = tfidf_classes.get(class_label, 0.0)

            per_class_comparison.append({
                "class": class_label,
                "transformer_f1": transformer_f1,
                "tfidf_f1": tfidf_f1,
                "improvement": transformer_f1 - tfidf_f1,
                "improvement_pct": (
                    (transformer_f1 - tfidf_f1) / tfidf_f1 * 100
                    if tfidf_f1 > 0 else 0.0
                ),
            })

        per_class_df = pd.DataFrame(per_class_comparison)
        per_class_df = per_class_df.sort_values("improvement", ascending=False)

        if output_path:
            per_class_path = output_path.parent / f"{output_path.stem}_per_class.csv"
            per_class_df.to_csv(per_class_path, index=False)
            logger.info("Saved per-class comparison to %s", per_class_path)

    if output_path:
        comparison_df.to_csv(output_path, index=False)
        logger.info("Saved transformer vs TF-IDF comparison to %s", output_path)

    return comparison_df

