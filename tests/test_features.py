"""Unit tests for feature engineering utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

from pathlib import Path

import pytest
from scipy.sparse import csr_matrix

from cfpb_nlp.config import TFIDF_CONFIG
from src.features.vectorize import (
    build_tfidf_vectorizer,
    fit_vectorizer,
    load_vectorizer,
    save_vectorizer,
    transform_with_vectorizer,
)


def test_build_tfidf_vectorizer():
    """Test TF-IDF vectorizer creation."""
    vectorizer = build_tfidf_vectorizer()
    assert vectorizer is not None
    assert hasattr(vectorizer, "fit")
    assert hasattr(vectorizer, "transform")


def test_build_tfidf_vectorizer_with_config():
    """Test TF-IDF vectorizer creation with custom config."""
    vectorizer = build_tfidf_vectorizer(config=TFIDF_CONFIG)
    assert vectorizer is not None


def test_fit_vectorizer(sample_dataframe):
    """Test vectorizer fitting."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    vectorizer, features = fit_vectorizer(texts)
    assert vectorizer is not None
    assert isinstance(features, csr_matrix)
    assert features.shape[0] == len(texts)
    assert features.shape[1] > 0


def test_fit_vectorizer_with_existing():
    """Test fitting with existing vectorizer."""
    texts = ["test document one", "test document two"]
    vectorizer1, _ = fit_vectorizer(texts)
    vectorizer2, features2 = fit_vectorizer(texts, vectorizer=vectorizer1)
    assert vectorizer2 is vectorizer1
    assert features2.shape[0] == len(texts)


def test_transform_with_vectorizer(sample_dataframe):
    """Test transforming texts with fitted vectorizer."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    vectorizer, _ = fit_vectorizer(texts)
    new_texts = ["new complaint text", "another complaint"]
    transformed = transform_with_vectorizer(new_texts, vectorizer)
    assert isinstance(transformed, csr_matrix)
    assert transformed.shape[0] == len(new_texts)
    assert transformed.shape[1] == vectorizer.vocabulary_.__len__()


def test_save_and_load_vectorizer(tmp_path, sample_dataframe):
    """Test saving and loading vectorizer."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    vectorizer, _ = fit_vectorizer(texts)

    save_path = tmp_path / "test_vectorizer.joblib"
    saved_path = save_vectorizer(vectorizer, save_path)
    assert saved_path == save_path
    assert save_path.exists()

    loaded_vectorizer = load_vectorizer(save_path)
    assert loaded_vectorizer is not None
    assert hasattr(loaded_vectorizer, "vocabulary_")

    test_texts = ["test document"]
    original_features = vectorizer.transform(test_texts)
    loaded_features = loaded_vectorizer.transform(test_texts)
    assert original_features.shape == loaded_features.shape


def test_load_vectorizer_nonexistent(tmp_path):
    """Test loading non-existent vectorizer."""
    fake_path = tmp_path / "nonexistent.joblib"
    with pytest.raises(FileNotFoundError):
        load_vectorizer(fake_path)


def test_vectorizer_empty_texts():
    """Test vectorizer with empty texts."""
    texts = []
    vectorizer, features = fit_vectorizer(texts)
    assert features.shape[0] == 0


def test_vectorizer_single_text():
    """Test vectorizer with single text."""
    texts = ["single test document"]
    vectorizer, features = fit_vectorizer(texts)
    assert features.shape[0] == 1
    assert features.shape[1] > 0

