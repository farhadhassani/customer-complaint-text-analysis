"""Data quality analysis utilities for CFPB complaint data.
Author: Farhad Hassani

This module provides comprehensive analysis of dataset characteristics including:
- Class distribution and imbalance metrics
- Text length statistics
- Label quality checks
- Missing data patterns
- Statistical summaries for research-grade reporting
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class ClassImbalanceMetrics:
    """Metrics quantifying class imbalance in a dataset."""

    n_classes: int
    class_counts: Dict[str, int]
    class_proportions: Dict[str, float]
    imbalance_ratio: float
    gini_coefficient: float
    shannon_entropy: float

    def to_dict(self) -> Dict[str, object]:
        """Convert to dictionary for JSON serialization."""
        return {
            "n_classes": self.n_classes,
            "class_counts": self.class_counts,
            "class_proportions": {k: round(v, 4) for k, v in self.class_proportions.items()},
            "imbalance_ratio": round(self.imbalance_ratio, 2),
            "gini_coefficient": round(self.gini_coefficient, 4),
            "shannon_entropy": round(self.shannon_entropy, 4),
        }


@dataclass
class TextLengthStats:
    """Statistics about text length distribution."""

    mean_length: float
    median_length: float
    std_length: float
    min_length: int
    max_length: int
    q25_length: float
    q75_length: float
    q95_length: float
    empty_count: int
    empty_proportion: float

    def to_dict(self) -> Dict[str, object]:
        """Convert to dictionary for JSON serialization."""
        return {
            "mean_length": round(self.mean_length, 2),
            "median_length": round(self.median_length, 2),
            "std_length": round(self.std_length, 2),
            "min_length": self.min_length,
            "max_length": self.max_length,
            "q25_length": round(self.q25_length, 2),
            "q75_length": round(self.q75_length, 2),
            "q95_length": round(self.q95_length, 2),
            "empty_count": self.empty_count,
            "empty_proportion": round(self.empty_proportion, 4),
        }


@dataclass
class DataQualityReport:
    """Comprehensive data quality report."""

    n_samples: int
    n_features: int
    class_imbalance: ClassImbalanceMetrics
    text_length_stats: TextLengthStats
    missing_data: Dict[str, int]
    rare_classes: List[str]

    def to_dict(self) -> Dict[str, object]:
        """Convert to dictionary for JSON serialization."""
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "class_imbalance": self.class_imbalance.to_dict(),
            "text_length_stats": self.text_length_stats.to_dict(),
            "missing_data": self.missing_data,
            "rare_classes": self.rare_classes,
        }


def compute_gini_coefficient(counts: List[int]) -> float:
    """Compute Gini coefficient for class distribution.

    Gini coefficient measures inequality:
    - 0 = perfect equality (all classes have same count)
    - 1 = maximum inequality (one class has all samples)

    Args:
        counts: List of class counts.

    Returns:
        Gini coefficient between 0 and 1.
    """
    if not counts or sum(counts) == 0:
        return 0.0

    counts = sorted(counts)
    n = len(counts)
    cumsum = np.cumsum(counts)
    total = cumsum[-1]

    if total == 0:
        return 0.0

    gini = 1.0 - (2.0 * np.sum(cumsum / total)) / (n + 1)
    return float(gini)


def compute_shannon_entropy(counts: List[int]) -> float:
    """Compute Shannon entropy for class distribution.

    Higher entropy indicates more balanced distribution.

    Args:
        counts: List of class counts.

    Returns:
        Shannon entropy in bits.
    """
    counts = np.array(counts, dtype=float)
    total = counts.sum()

    if total == 0:
        return 0.0

    proportions = counts / total
    proportions = proportions[proportions > 0]

    if len(proportions) == 0:
        return 0.0

    entropy = -np.sum(proportions * np.log2(proportions))
    return float(entropy)


def analyze_class_imbalance(labels: pd.Series) -> ClassImbalanceMetrics:
    """Analyze class distribution and compute imbalance metrics.

    Args:
        labels: Series of class labels.

    Returns:
        ClassImbalanceMetrics object with computed statistics.
    """
    value_counts = labels.value_counts()
    n_classes = len(value_counts)
    class_counts = value_counts.to_dict()
    total = len(labels)

    class_proportions = {k: v / total for k, v in class_counts.items()}

    counts_list = list(class_counts.values())
    imbalance_ratio = max(counts_list) / min(counts_list) if min(counts_list) > 0 else float('inf')
    gini_coeff = compute_gini_coefficient(counts_list)
    entropy = compute_shannon_entropy(counts_list)

    return ClassImbalanceMetrics(
        n_classes=n_classes,
        class_counts=class_counts,
        class_proportions=class_proportions,
        imbalance_ratio=imbalance_ratio,
        gini_coefficient=gini_coeff,
        shannon_entropy=entropy,
    )


def analyze_text_lengths(texts: pd.Series) -> TextLengthStats:
    """Analyze text length distribution.

    Args:
        texts: Series of text strings.

    Returns:
        TextLengthStats object with computed statistics.
    """
    lengths = texts.str.len()
    empty_mask = texts.str.strip().eq("")
    empty_count = empty_mask.sum()
    empty_proportion = empty_count / len(texts) if len(texts) > 0 else 0.0

    non_empty_lengths = lengths[~empty_mask]

    if len(non_empty_lengths) == 0:
        return TextLengthStats(
            mean_length=0.0,
            median_length=0.0,
            std_length=0.0,
            min_length=0,
            max_length=0,
            q25_length=0.0,
            q75_length=0.0,
            q95_length=0.0,
            empty_count=empty_count,
            empty_proportion=empty_proportion,
        )

    return TextLengthStats(
        mean_length=float(non_empty_lengths.mean()),
        median_length=float(non_empty_lengths.median()),
        std_length=float(non_empty_lengths.std()),
        min_length=int(non_empty_lengths.min()),
        max_length=int(non_empty_lengths.max()),
        q25_length=float(non_empty_lengths.quantile(0.25)),
        q75_length=float(non_empty_lengths.quantile(0.75)),
        q95_length=float(non_empty_lengths.quantile(0.95)),
        empty_count=empty_count,
        empty_proportion=empty_proportion,
    )


def identify_rare_classes(labels: pd.Series, min_samples: int = 5) -> List[str]:
    """Identify classes with fewer than min_samples examples.

    Args:
        labels: Series of class labels.
        min_samples: Minimum number of samples required for a class.

    Returns:
        List of rare class names.
    """
    value_counts = labels.value_counts()
    rare_classes = value_counts[value_counts < min_samples].index.tolist()
    return rare_classes


def generate_data_quality_report(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    min_samples_per_class: int = 5,
) -> DataQualityReport:
    """Generate comprehensive data quality report.

    Args:
        df: DataFrame with text and label columns.
        text_column: Name of text column.
        label_column: Name of label column.
        min_samples_per_class: Minimum samples to consider a class non-rare.

    Returns:
        DataQualityReport object with all computed metrics.

    Raises:
        ValueError: If required columns are missing.
    """
    if text_column not in df.columns:
        raise ValueError(f"Text column '{text_column}' not found in DataFrame")
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found in DataFrame")

    n_samples = len(df)
    n_features = len(df.columns)

    class_imbalance = analyze_class_imbalance(df[label_column])

    text_length_stats = analyze_text_lengths(df[text_column])

    missing_data = {
        text_column: int(df[text_column].isna().sum()),
        label_column: int(df[label_column].isna().sum()),
    }

    rare_classes = identify_rare_classes(df[label_column], min_samples=min_samples_per_class)

    report = DataQualityReport(
        n_samples=n_samples,
        n_features=n_features,
        class_imbalance=class_imbalance,
        text_length_stats=text_length_stats,
        missing_data=missing_data,
        rare_classes=rare_classes,
    )

    logger.info("Generated data quality report:")
    logger.info("  Samples: %d", n_samples)
    logger.info("  Classes: %d", class_imbalance.n_classes)
    logger.info("  Imbalance ratio: %.2f", class_imbalance.imbalance_ratio)
    logger.info("  Gini coefficient: %.4f", class_imbalance.gini_coefficient)
    logger.info("  Rare classes (<%d samples): %d", min_samples_per_class, len(rare_classes))

    return report


def save_quality_report(report: DataQualityReport, path: Path) -> Path:
    """Save data quality report to JSON file.

    Args:
        report: DataQualityReport to save.
        path: Output file path.

    Returns:
        Path to saved file.
    """
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

    logger.info("Saved data quality report to %s", path)
    return path

