"""Unit tests for model interpretability and feature importance utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

import pytest
from scipy.sparse import csr_matrix

from src.features.vectorize import fit_vectorizer
from src.models.hyperparameter_tuning import extract_feature_importance, save_feature_importance
from src.models.train_baseline import train_logistic_regression


def test_extract_feature_importance_logistic_regression(sample_dataframe, tmp_path):
    """Test feature importance extraction from Logistic Regression."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    importance_list = extract_feature_importance(model, vectorizer, top_n=10)

    assert importance_list is not None
    assert isinstance(importance_list, list)
    assert len(importance_list) > 0
    assert "feature" in importance_list[0]
    assert "importance" in importance_list[0]
    assert len(importance_list) <= 20


def test_extract_feature_importance_per_class(sample_dataframe):
    """Test per-class feature importance extraction."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    if hasattr(model, "classes_") and len(model.classes_) > 0:
        class_label = model.classes_[0]
        importance_list = extract_feature_importance(
            model, vectorizer, top_n=5, class_label=class_label
        )

        assert importance_list is not None
        assert isinstance(importance_list, list)
        assert len(importance_list) > 0
        assert "feature" in importance_list[0]
        assert "importance" in importance_list[0]


def test_extract_feature_importance_top_n(sample_dataframe):
    """Test that top_n parameter limits results."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    importance_list_5 = extract_feature_importance(model, vectorizer, top_n=5)
    importance_list_20 = extract_feature_importance(model, vectorizer, top_n=20)

    assert len(importance_list_5) <= 10
    assert len(importance_list_20) <= 40
    assert len(importance_list_20) >= len(importance_list_5)


def test_save_feature_importance(tmp_path, sample_dataframe):
    """Test saving feature importance to JSON."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    importance_list = extract_feature_importance(model, vectorizer, top_n=10)
    save_path = tmp_path / "feature_importance.json"

    saved_path = save_feature_importance(importance_list, save_path)
    assert saved_path == save_path
    assert save_path.exists()

    import json
    with open(save_path) as f:
        loaded_data = json.load(f)
    assert isinstance(loaded_data, list)
    assert len(loaded_data) == len(importance_list)
    assert "feature" in loaded_data[0] if loaded_data else True


def test_extract_feature_importance_linear_svm(sample_dataframe):
    """Test feature importance extraction from Linear SVM."""
    from src.models.train_baseline import train_linear_svm

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_linear_svm(features, labels)

    importance_list = extract_feature_importance(model, vectorizer, top_n=10)

    assert importance_list is not None
    assert isinstance(importance_list, list)
    assert len(importance_list) > 0
    assert "feature" in importance_list[0]
    assert "importance" in importance_list[0]


def test_extract_feature_importance_unsupported_model(sample_dataframe):
    """Test that unsupported models handle gracefully."""
    from src.models.train_baseline import train_multinomial_nb

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_multinomial_nb(features, labels)

    importance_df = extract_feature_importance(model, vectorizer, top_n=10)

    assert isinstance(importance_df, list)
    assert len(importance_df) == 0


def test_extract_feature_importance_per_class_specific(sample_dataframe):
    """Test feature importance for a specific class."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    vectorizer, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    if hasattr(model, "classes_") and len(model.classes_) > 0:
        class_label = model.classes_[0]
        importance_list = extract_feature_importance(
            model, vectorizer, top_n=5, class_label=class_label
        )

        assert isinstance(importance_list, list)
        assert len(importance_list) > 0
        assert "feature" in importance_list[0]
        assert "importance" in importance_list[0]

