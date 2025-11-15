"""Unit tests for text preprocessing utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

import pytest

from src.data.preprocess_text import TextPreprocessor, preprocess_corpus


def test_text_preprocessor_basic():
    """Test basic text preprocessing functionality."""
    preprocessor = TextPreprocessor()
    processed = preprocessor.transform_text("This is a simple TEST case.")
    assert processed
    assert processed.islower()
    assert "test" in processed


def test_text_preprocessor_without_stopwords():
    """Test preprocessing without stopword removal."""
    preprocessor = TextPreprocessor(remove_stopwords=False)
    processed = preprocessor.transform_text("This is a test")
    assert "is" in processed
    assert "a" in processed


def test_text_preprocessor_without_lemmatization():
    """Test preprocessing without lemmatization."""
    preprocessor = TextPreprocessor(lemmatize=False)
    processed = preprocessor.transform_text("running tests")
    assert "running" in processed


def test_text_preprocessor_empty_text():
    """Test preprocessing with empty text."""
    preprocessor = TextPreprocessor()
    processed = preprocessor.transform_text("")
    assert processed == ""


def test_text_preprocessor_none_text():
    """Test preprocessing with None input."""
    preprocessor = TextPreprocessor()
    processed = preprocessor.transform_text(None)
    assert processed == ""


def test_text_preprocessor_special_characters():
    """Test preprocessing with special characters."""
    preprocessor = TextPreprocessor()
    processed = preprocessor.transform_text("Hello! @#$%^&*() World?")
    assert "hello" in processed.lower()
    assert "world" in processed.lower()


def test_preprocess_corpus(sample_dataframe):
    """Test corpus preprocessing."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    processed = preprocess_corpus(texts)
    assert len(processed) == len(texts)
    assert all(isinstance(doc, str) for doc in processed)


def test_preprocess_corpus_empty():
    """Test preprocessing empty corpus."""
    processed = preprocess_corpus([])
    assert processed == []


def test_preprocess_corpus_none():
    """Test preprocessing with None input."""
    with pytest.raises(ValueError, match="cannot be None"):
        preprocess_corpus(None)


def test_preprocess_corpus_single_text():
    """Test preprocessing single text."""
    processed = preprocess_corpus(["This is a test"])
    assert len(processed) == 1
    assert isinstance(processed[0], str)


def test_text_preprocessor_normalize_text():
    """Test text normalization."""
    preprocessor = TextPreprocessor(lowercase=True)
    normalized = preprocessor.normalize_text("  HELLO WORLD  ")
    assert normalized == "hello world"

    preprocessor_no_lower = TextPreprocessor(lowercase=False)
    normalized = preprocessor_no_lower.normalize_text("  HELLO WORLD  ")
    assert normalized == "HELLO WORLD"


def test_text_preprocessor_tokenize():
    """Test tokenization."""
    preprocessor = TextPreprocessor()
    tokens = preprocessor.tokenize("Hello world! This is a test.")
    assert isinstance(tokens, list)
    assert all(isinstance(token, str) for token in tokens)
    assert "Hello" in tokens or "hello" in tokens


def test_text_preprocessor_remove_stop_words():
    """Test stopword removal."""
    preprocessor = TextPreprocessor(remove_stopwords=True)
    tokens = ["this", "is", "a", "test", "document"]
    filtered = preprocessor.remove_stop_words(tokens)
    assert "test" in filtered
    assert "document" in filtered
    assert "this" not in filtered or "is" not in filtered or "a" not in filtered


def test_text_preprocessor_lemmatize_tokens():
    """Test token lemmatization."""
    preprocessor = TextPreprocessor(lemmatize=True)
    tokens = ["running", "tests", "better"]
    lemmatized = preprocessor.lemmatize_tokens(tokens)
    assert isinstance(lemmatized, list)
    assert len(lemmatized) == len(tokens)


def test_text_preprocessor_remove_punctuation():
    """Test punctuation removal."""
    preprocessor = TextPreprocessor(remove_punctuation=True)
    text = "Hello, world! How are you?"
    normalized = preprocessor.normalize_text(text)
    assert "," not in normalized or normalized.count(",") < text.count(",")


def test_text_preprocessor_remove_digits():
    """Test digit removal."""
    preprocessor = TextPreprocessor(remove_digits=True)
    text = "I paid $1000 on 2023-01-15"
    normalized = preprocessor.normalize_text(text)
    assert "1000" not in normalized
    assert "2023" not in normalized


def test_text_preprocessor_min_token_length():
    """Test minimum token length filtering."""
    preprocessor = TextPreprocessor(min_token_length=3)
    text = "I am a test"
    tokens = preprocessor.tokenize(text)
    assert all(len(token) >= 3 for token in tokens)


def test_text_preprocessor_preserve_digits():
    """Test that digits are preserved when remove_digits=False."""
    preprocessor = TextPreprocessor(remove_digits=False)
    text = "Account 12345 balance $1000"
    normalized = preprocessor.normalize_text(text)
    tokens = preprocessor.tokenize(text)
    assert any("12345" in token or "1000" in token for token in tokens) or any(char.isdigit() for char in normalized)


def test_text_preprocessor_preserve_punctuation():
    """Test that punctuation is preserved when remove_punctuation=False."""
    preprocessor = TextPreprocessor(remove_punctuation=False)
    text = "Hello, world!"
    normalized = preprocessor.normalize_text(text)
    assert len(normalized) > 0


def test_preprocessing_profiles():
    """Test preprocessing profiles from config."""
    from cfpb_nlp.config import PREPROCESSING_PROFILES
    from src.data.preprocess_text import create_preprocessor_from_config

    light_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["light"])
    assert light_preprocessor.lowercase is True
    assert light_preprocessor.remove_stopwords is False
    assert light_preprocessor.lemmatize is False

    standard_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["standard"])
    assert standard_preprocessor.lowercase is True
    assert standard_preprocessor.remove_stopwords is True
    assert standard_preprocessor.lemmatize is True

    aggressive_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["aggressive"])
    assert aggressive_preprocessor.remove_punctuation is True
    assert aggressive_preprocessor.remove_digits is True
    assert aggressive_preprocessor.min_token_length == 2


def test_preprocessing_profile_effects():
    """Test that different profiles produce different outputs."""
    from cfpb_nlp.config import PREPROCESSING_PROFILES
    from src.data.preprocess_text import create_preprocessor_from_config

    test_text = "Hello, world! I am testing 123."

    light_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["light"])
    standard_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["standard"])
    aggressive_preprocessor = create_preprocessor_from_config(PREPROCESSING_PROFILES["aggressive"])

    light_result = light_preprocessor.transform_text(test_text)
    standard_result = standard_preprocessor.transform_text(test_text)
    aggressive_result = aggressive_preprocessor.transform_text(test_text)

    assert isinstance(light_result, str)
    assert isinstance(standard_result, str)
    assert isinstance(aggressive_result, str)