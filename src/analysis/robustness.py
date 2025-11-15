"""Robustness and fairness analysis utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


def add_typos(text: str, typo_rate: float = 0.02) -> str:
    """Add random typos to text by randomly swapping adjacent characters.

    Args:
        text: Input text.
        typo_rate: Probability of adding a typo per character position.

    Returns:
        Text with typos added.
    """
    if not text or len(text) < 2:
        return text

    chars = list(text)
    n_typos = max(1, int(len(chars) * typo_rate))

    for _ in range(n_typos):
        if len(chars) < 2:
            break
        idx = random.randint(0, len(chars) - 2)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]

    return "".join(chars)


def remove_random_stopwords(text: str, stopwords: Optional[List[str]] = None, removal_rate: float = 0.1) -> str:
    """Remove random stopwords from text.

    Args:
        text: Input text.
        stopwords: List of stopwords to consider. If None, uses common English stopwords.
        removal_rate: Fraction of stopwords to remove.

    Returns:
        Text with some stopwords removed.
    """
    if stopwords is None:
        stopwords = [
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
            "been", "have", "has", "had", "do", "does", "did", "will", "would",
            "should", "could", "may", "might", "must", "can", "this", "that",
            "these", "those", "i", "you", "he", "she", "it", "we", "they",
        ]

    words = text.split()
    stopword_indices = [i for i, word in enumerate(words) if word.lower() in stopwords]

    if not stopword_indices:
        return text

    n_to_remove = max(1, int(len(stopword_indices) * removal_rate))
    indices_to_remove = set(random.sample(stopword_indices, min(n_to_remove, len(stopword_indices))))

    filtered_words = [word for i, word in enumerate(words) if i not in indices_to_remove]
    return " ".join(filtered_words)


def swap_clause_order(text: str, swap_probability: float = 0.1) -> str:
    """Randomly swap order of clauses separated by punctuation.

    Args:
        text: Input text.
        swap_probability: Probability of swapping adjacent clauses.

    Returns:
        Text with some clauses swapped.
    """
    sentences = re.split(r"([.!?]\s+)", text)

    if len(sentences) < 3:
        return text

    sentence_pairs = []
    for i in range(0, len(sentences) - 1, 2):
        if i + 1 < len(sentences):
            sentence_pairs.append((sentences[i], sentences[i + 1]))
        else:
            sentence_pairs.append((sentences[i], ""))

    if len(sentence_pairs) < 2:
        return text

    for i in range(len(sentence_pairs) - 1):
        if random.random() < swap_probability:
            sentence_pairs[i], sentence_pairs[i + 1] = sentence_pairs[i + 1], sentence_pairs[i]

    result = "".join([sent + punct for sent, punct in sentence_pairs])
    return result


def perturb_text(text: str, perturbation_type: str = "typos", **kwargs) -> str:
    """Apply a specific type of perturbation to text.

    Args:
        text: Input text.
        perturbation_type: Type of perturbation ("typos", "remove_stopwords", "swap_clauses", "all").
        **kwargs: Additional arguments for perturbation functions.

    Returns:
        Perturbed text.
    """
    if perturbation_type == "typos":
        return add_typos(text, **kwargs)
    elif perturbation_type == "remove_stopwords":
        return remove_random_stopwords(text, **kwargs)
    elif perturbation_type == "swap_clauses":
        return swap_clause_order(text, **kwargs)
    elif perturbation_type == "all":
        result = text
        result = add_typos(result, **kwargs.get("typo_rate", 0.02))
        result = remove_random_stopwords(result, **kwargs.get("removal_rate", 0.1))
        result = swap_clause_order(result, **kwargs.get("swap_probability", 0.1))
        return result
    else:
        raise ValueError(f"Unknown perturbation type: {perturbation_type}")


def test_prediction_robustness(
    model,
    vectorizer,
    texts: Iterable[str],
    n_samples: int = 100,
    perturbation_types: Optional[List[str]] = None,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Test prediction robustness to text perturbations.

    Args:
        model: Trained classification model.
        vectorizer: Fitted TF-IDF vectorizer.
        texts: Sample texts to test.
        n_samples: Number of samples to test.
        perturbation_types: List of perturbation types to test. If None, tests all types.
        random_seed: Random seed for reproducibility.

    Returns:
        Dictionary with robustness metrics:
        - stability_rate: Fraction of predictions that remain unchanged
        - mean_confidence_change: Average change in prediction confidence
        - per_perturbation_stability: Stability rate per perturbation type
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    if perturbation_types is None:
        perturbation_types = ["typos", "remove_stopwords", "swap_clauses"]

    texts_list = list(texts)
    if len(texts_list) > n_samples:
        texts_list = random.sample(texts_list, n_samples)

    original_features = vectorizer.transform(texts_list)
    original_predictions = model.predict(original_features)

    if hasattr(model, "predict_proba"):
        original_probas = model.predict_proba(original_features)
        original_confidences = np.max(original_probas, axis=1)
    else:
        original_confidences = None

    per_perturbation_stability = {}
    all_stable = 0
    total_tests = 0
    confidence_changes = []

    for pert_type in perturbation_types:
        stable_count = 0
        pert_total = 0

        for text in texts_list:
            perturbed = perturb_text(text, perturbation_type=pert_type)

            if not perturbed.strip():
                continue

            pert_features = vectorizer.transform([perturbed])
            pert_prediction = model.predict(pert_features)[0]

            orig_idx = texts_list.index(text)
            orig_prediction = original_predictions[orig_idx]

            if pert_prediction == orig_prediction:
                stable_count += 1
                all_stable += 1

            pert_total += 1
            total_tests += 1

            if original_confidences is not None and hasattr(model, "predict_proba"):
                pert_proba = model.predict_proba(pert_features)[0]
                pert_confidence = np.max(pert_proba)
                confidence_change = abs(pert_confidence - original_confidences[orig_idx])
                confidence_changes.append(confidence_change)

        if pert_total > 0:
            per_perturbation_stability[pert_type] = stable_count / pert_total

    results = {
        "stability_rate": all_stable / total_tests if total_tests > 0 else 0.0,
        "mean_confidence_change": float(np.mean(confidence_changes)) if confidence_changes else 0.0,
        "per_perturbation_stability": per_perturbation_stability,
    }

    return results


def aggregate_performance_by_group(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    groups: Iterable[str],
    labels: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Aggregate model performance metrics by group (e.g., state, company).

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        groups: Group identifiers (e.g., state codes, company names).
        labels: Optional list of all class labels.

    Returns:
        DataFrame with performance metrics per group.
    """
    from src.models.evaluate import compute_metrics

    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    groups_list = list(groups)

    if len(y_true_list) != len(groups_list):
        raise ValueError("y_true and groups must have the same length")

    group_metrics = []

    for group in set(groups_list):
        group_indices = [i for i, g in enumerate(groups_list) if g == group]

        if len(group_indices) < 10:
            continue

        group_y_true = [y_true_list[i] for i in group_indices]
        group_y_pred = [y_pred_list[i] for i in group_indices]

        metrics = compute_metrics(group_y_true, group_y_pred, labels=labels)

        group_metrics.append({
            "group": group,
            "n_samples": len(group_indices),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "balanced_accuracy": metrics.get("balanced_accuracy", 0.0),
        })

    df = pd.DataFrame(group_metrics)
    df = df.sort_values("accuracy", ascending=False)

    return df


def save_performance_by_group(
    performance_df: pd.DataFrame,
    group_name: str,
    results_dir: Path,
) -> Path:
    """Save performance metrics by group to CSV.

    Args:
        performance_df: DataFrame from aggregate_performance_by_group.
        group_name: Name of the grouping variable (e.g., "state", "company").
        results_dir: Directory to save the file.

    Returns:
        Path to saved file.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / f"performance_by_{group_name}.csv"
    performance_df.to_csv(output_path, index=False)
    logger.info("Saved performance by %s to %s (%d groups)", group_name, output_path, len(performance_df))
    return output_path

