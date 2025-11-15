"""Tests for robustness and fairness analysis.

Author: Farhad Hassani
"""


from __future__ import annotations

import random

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.analysis.robustness import (
    add_typos,
    aggregate_performance_by_group,
    perturb_text,
    remove_random_stopwords,
    swap_clause_order,
    test_prediction_robustness,
)


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return [
        "I have been trying to resolve this issue with my credit card account for months.",
        "The bank charged me fees that I did not authorize.",
        "My mortgage payment was incorrectly processed and I need help.",
        "I am disputing charges on my account that appear to be fraudulent.",
        "The customer service representative was unable to help me with my complaint.",
    ]


@pytest.fixture
def simple_model_and_vectorizer(sample_texts):
    """Create a simple model and vectorizer for testing."""
    labels = ["credit_card"] * 2 + ["mortgage"] * 2 + ["credit_card"]

    vectorizer = TfidfVectorizer(max_features=100, min_df=1)
    X = vectorizer.fit_transform(sample_texts)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X, labels)

    return model, vectorizer


def test_add_typos():
    """Test that typos are added to text."""
    text = "This is a test sentence."
    perturbed = add_typos(text, typo_rate=0.1)

    assert isinstance(perturbed, str)
    assert len(perturbed) == len(text)
    perturbed_high = add_typos(text, typo_rate=0.5)
    assert perturbed_high != text or len(text) < 3


def test_remove_random_stopwords():
    """Test that stopwords are removed."""
    text = "The quick brown fox jumps over the lazy dog."
    perturbed = remove_random_stopwords(text, removal_rate=0.5)

    assert isinstance(perturbed, str)
    assert len(perturbed.split()) <= len(text.split())


def test_swap_clause_order():
    """Test that clause order is swapped."""
    text = "First sentence. Second sentence. Third sentence."
    perturbed = swap_clause_order(text, swap_probability=1.0)

    assert isinstance(perturbed, str)
    assert perturbed != text or len(text.split(".")) < 3


def test_perturb_text():
    """Test perturbation function with different types."""
    text = "This is a test sentence with multiple words."

    for pert_type in ["typos", "remove_stopwords", "swap_clauses"]:
        perturbed = perturb_text(text, perturbation_type=pert_type)
        assert isinstance(perturbed, str)
        assert len(perturbed) > 0

    perturbed_all = perturb_text(text, perturbation_type="all")
    assert isinstance(perturbed_all, str)
    assert len(perturbed_all) > 0


def test_test_prediction_robustness(simple_model_and_vectorizer, sample_texts):
    """Test prediction robustness analysis."""
    model, vectorizer = simple_model_and_vectorizer

    results = test_prediction_robustness(
        model,
        vectorizer,
        sample_texts,
        n_samples=5,
        perturbation_types=["typos"],
        random_seed=42,
    )

    assert "stability_rate" in results
    assert "mean_confidence_change" in results
    assert "per_perturbation_stability" in results

    assert 0.0 <= results["stability_rate"] <= 1.0
    assert results["mean_confidence_change"] >= 0.0


def test_robustness_stability_threshold(simple_model_and_vectorizer, sample_texts):
    """Test that robustness meets minimum stability threshold."""
    model, vectorizer = simple_model_and_vectorizer

    results = test_prediction_robustness(
        model,
        vectorizer,
        sample_texts,
        n_samples=len(sample_texts),
        perturbation_types=["typos", "remove_stopwords"],
        random_seed=42,
    )

    assert results["stability_rate"] >= 0.3, (
        f"Stability rate {results['stability_rate']:.2f} is too low. "
        "Model predictions should be more stable to small perturbations."
    )


def test_aggregate_performance_by_group():
    """Test performance aggregation by group."""
    y_true = ["A", "A", "B", "B", "A", "B"]
    y_pred = ["A", "A", "B", "A", "A", "B"]
    groups = ["group1", "group1", "group1", "group2", "group2", "group2"]

    df = aggregate_performance_by_group(y_true, y_pred, groups)

    assert len(df) == 2
    assert "group" in df.columns
    assert "accuracy" in df.columns
    assert "macro_f1" in df.columns
    assert "n_samples" in df.columns

    assert all(df["accuracy"] >= 0.0)
    assert all(df["accuracy"] <= 1.0)


def test_aggregate_performance_small_groups():
    """Test that small groups are filtered out."""
    y_true = ["A"] * 5 + ["B"] * 5
    y_pred = ["A"] * 5 + ["B"] * 5
    groups = ["group1"] * 5 + ["group2"] * 3 + ["group3"] * 2

    df = aggregate_performance_by_group(y_true, y_pred, groups)

    assert len(df) == 2
    assert "group3" not in df["group"].values


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

