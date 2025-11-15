"""Visualization utilities for complaint analysis.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="husl", font_scale=1.1)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["font.size"] = 10


def _finalize_plot(title: str, xlabel: Optional[str] = None, ylabel: Optional[str] = None) -> None:
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()


def _save_or_show(path: Path | None) -> None:
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", path)
        plt.close()
    else:
        plt.show()


def plot_class_distribution(
    labels: Iterable[str],
    title: str = "Class Distribution",
    save_path: Path | None = None,
) -> None:
    """Plot a bar chart of class counts."""
    counts = Counter(labels)
    items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    classes, values = zip(*items) if items else ([], [])

    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(values), y=list(classes), orient="h", palette="viridis")
    _finalize_plot(title, xlabel="Count", ylabel="Class")
    _save_or_show(save_path)


def plot_confusion_matrix(
    matrix,
    labels: List[str],
    normalize: bool = False,
    title: str = "Confusion Matrix",
    save_path: Path | None = None,
) -> None:
    """Plot a confusion matrix heatmap."""
    if normalize:
        matrix = matrix.astype("float")
        matrix = matrix / matrix.sum(axis=1, keepdims=True)

    plt.figure(figsize=(max(8, len(labels) * 0.8), max(6, len(labels) * 0.8)))
    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    _finalize_plot(title, xlabel="Predicted", ylabel="True")
    _save_or_show(save_path)


def plot_predicted_distribution(
    predictions: Iterable[str],
    title: str = "Predicted Class Distribution",
    save_path: Path | None = None,
) -> None:
    """Plot the distribution of predicted classes."""
    plot_class_distribution(predictions, title=title, save_path=save_path)


def plot_wordcloud(
    texts: Iterable[str],
    title: str = "Word Cloud",
    save_path: Path | None = None,
    max_words: int = 200,
) -> None:
    """Generate and plot a word cloud from text documents.

    Args:
        texts: Iterable of text strings.
        title: Plot title.
        save_path: Optional path to save the plot.
        max_words: Maximum number of words to include in the word cloud.
    """
    texts_list = list(texts)
    if not texts_list:
        logger.warning("Empty text list provided for word cloud")
        return

    concatenated = " ".join(str(t) for t in texts_list if t and str(t).strip())
    if not concatenated:
        logger.warning("No valid text content for word cloud")
        return

    try:
        wordcloud = WordCloud(
            width=1600,
            height=800,
            background_color="white",
            max_words=max_words,
            collocations=False,
            relative_scaling=0.5,
            colormap="viridis",
        ).generate(concatenated)

        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title(title, fontsize=16, pad=20)
        _save_or_show(save_path)
    except Exception as e:
        logger.error("Error generating word cloud: %s", str(e))
        raise


def plot_metrics_comparison(
    metrics_dict: dict[str, dict[str, float]],
    save_path: Path | None = None,
    title: str = "Model Metrics Comparison",
) -> None:
    """Plot comparison of metrics across multiple models.

    Args:
        metrics_dict: Dictionary mapping model names to metrics dictionaries.
        save_path: Optional path to save the plot.
        title: Plot title.
    """
    if not metrics_dict:
        logger.warning("Empty metrics dictionary provided")
        return

    models = list(metrics_dict.keys())
    metric_names = ["accuracy", "macro_f1", "weighted_f1"]

    data = []
    for model in models:
        metrics = metrics_dict[model]
        for metric in metric_names:
            if metric in metrics:
                data.append({"model": model, "metric": metric, "value": metrics[metric]})

    if not data:
        logger.warning("No valid metrics found for plotting")
        return

    df = pd.DataFrame(data)

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df, x="model", y="value", hue="metric", palette="muted")
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.legend(title="Metric", loc="best")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, 1)
    _finalize_plot(title)
    _save_or_show(save_path)


def plot_per_class_metrics(
    metrics: dict[str, object],
    save_path: Path | None = None,
    title: str = "Per-Class Metrics",
) -> None:
    """Plot per-class precision, recall, and F1 scores.

    Args:
        metrics: Metrics dictionary from compute_metrics.
        save_path: Optional path to save the plot.
        title: Plot title.
    """
    if "per_class" not in metrics or not metrics["per_class"]:
        logger.warning("No per-class metrics found")
        return

    per_class = metrics["per_class"]
    labels = [item["label"] for item in per_class]
    precision = [item["precision"] for item in per_class]
    recall = [item["recall"] for item in per_class]
    f1 = [item["f1"] for item in per_class]

    x = range(len(labels))
    width = 0.25

    plt.figure(figsize=(12, 6))
    plt.bar([i - width for i in x], precision, width, label="Precision", alpha=0.8)
    plt.bar(x, recall, width, label="Recall", alpha=0.8)
    plt.bar([i + width for i in x], f1, width, label="F1", alpha=0.8)

    plt.xlabel("Class", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.title(title, fontsize=14, pad=15)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.legend(loc="best")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    _finalize_plot(title)
    _save_or_show(save_path)


def plot_cooccurrence_heatmap(
    cooccurrence_matrix: pd.DataFrame,
    title: str = "Product-Issue Co-occurrence",
    save_path: Path | None = None,
    normalize: bool = False,
) -> None:
    """Plot heatmap of co-occurrence between two hierarchical labels.

    Args:
        cooccurrence_matrix: DataFrame with co-occurrence counts.
        title: Plot title.
        save_path: Optional path to save plot.
        normalize: Whether to normalize by row (product).
    """
    if normalize:
        matrix = cooccurrence_matrix.div(cooccurrence_matrix.sum(axis=1), axis=0)
        fmt = ".2f"
    else:
        matrix = cooccurrence_matrix
        fmt = "d"

    plt.figure(figsize=(max(12, len(matrix.columns) * 0.8), max(8, len(matrix.index) * 0.5)))
    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="YlOrRd",
        cbar_kws={"label": "Count" if not normalize else "Proportion"},
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(matrix.columns.name or "Issue", fontsize=12)
    ax.set_ylabel(matrix.index.name or "Product", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    _finalize_plot(title)
    _save_or_show(save_path)


def plot_hierarchical_consistency(
    consistency_rate: float,
    total_predictions: int,
    consistent: int,
    inconsistent: int,
    title: str = "Hierarchical Consistency",
    save_path: Path | None = None,
) -> None:
    """Plot hierarchical consistency metrics.

    Args:
        consistency_rate: Fraction of consistent predictions.
        total_predictions: Total number of predictions.
        consistent: Number of consistent predictions.
        inconsistent: Number of inconsistent predictions.
        title: Plot title.
        save_path: Optional path to save plot.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    categories = ["Consistent", "Inconsistent"]
    counts = [consistent, inconsistent]
    colors = ["#2ecc71", "#e74c3c"]

    ax1.bar(categories, counts, color=colors, alpha=0.8, edgecolor="black")
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Prediction Consistency", fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.3, axis="y")

    for i, (cat, count) in enumerate(zip(categories, counts)):
        ax1.text(i, count + total_predictions * 0.01, str(count),
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax2.pie(
        [consistent, inconsistent],
        labels=["Consistent", "Inconsistent"],
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 11},
    )
    ax2.set_title(f"Consistency Rate: {consistency_rate:.1%}", fontsize=12, fontweight="bold")

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_or_show(save_path)


def plot_reliability_diagram(
    y_true: Iterable[str],
    y_proba: np.ndarray,
    label: str,
    labels: Optional[List[str]] = None,
    n_bins: int = 10,
    save_path: Path | None = None,
    title: str | None = None,
) -> None:
    """Plot a reliability diagram (calibration curve) for a specific class.

    A reliability diagram shows predicted probability vs actual frequency.
    Perfect calibration follows the diagonal line.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities (n_samples, n_classes).
        label: Class label to plot calibration curve for.
        labels: List of all class labels (must match order in y_proba).
        n_bins: Number of bins for calibration curve.
        save_path: Optional path to save the plot.
        title: Optional plot title.
    """
    from src.models.calibration import compute_calibration_curve_data

    try:
        fraction_of_positives, mean_predicted_value = compute_calibration_curve_data(
            y_true, y_proba, label, labels=labels, n_bins=n_bins
        )
    except Exception as e:
        logger.error("Error computing calibration curve: %s", str(e))
        return

    plt.figure(figsize=(8, 6))

    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{label} (calibrated)", linewidth=2, markersize=8)

    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1.5)

    plt.xlabel("Mean Predicted Probability", fontsize=12)
    plt.ylabel("Fraction of Positives", fontsize=12)
    plt.title(title or f"Reliability Diagram: {label}", fontsize=14, fontweight="bold")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    _finalize_plot(title or f"Reliability Diagram: {label}")
    _save_or_show(save_path)


def plot_calibration_comparison(
    calibration_metrics_dict: Dict[str, Dict[str, object]],
    save_path: Path | None = None,
    title: str = "Model Calibration Comparison",
) -> None:
    """Plot comparison of calibration metrics across multiple models.

    Args:
        calibration_metrics_dict: Dictionary mapping model names to calibration metrics.
        save_path: Optional path to save the plot.
        title: Plot title.
    """
    if not calibration_metrics_dict:
        logger.warning("Empty calibration metrics dictionary provided")
        return

    models = list(calibration_metrics_dict.keys())
    brier_scores = []
    for model in models:
        cal_metrics = calibration_metrics_dict[model]
        if "calibration" in cal_metrics:
            cal_metrics = cal_metrics["calibration"]
        brier_score = cal_metrics.get("brier_score", float("nan"))
        try:
            brier_score = float(brier_score)
        except (ValueError, TypeError):
            brier_score = float("nan")
        brier_scores.append(brier_score)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, brier_scores, color="steelblue", alpha=0.7)
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Brier Score (lower is better)", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)

    for bar, score in zip(bars, brier_scores):
        if not np.isnan(score):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{score:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    _finalize_plot(title)
    _save_or_show(save_path)



