"""Text preprocessing utilities using NLTK.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[A-Za-z]+")


def _ensure_nltk_resource(resource: str) -> None:
    """Download an NLTK resource if it is missing."""
    try:
        nltk.data.find(resource)
    except LookupError:
        logger.info("Downloading NLTK resource: %s", resource)
        nltk.download(resource.split("/")[-1])


for resource in ("tokenizers/punkt", "corpora/stopwords", "corpora/wordnet", "corpora/omw-1.4"):
    _ensure_nltk_resource(resource)


@dataclass
class TextPreprocessor:
    """Reusable text preprocessing pipeline with configurable options."""

    lowercase: bool = True
    remove_stopwords: bool = True
    lemmatize: bool = True
    remove_punctuation: bool = False
    remove_digits: bool = False
    min_token_length: int = 1
    language: str = "english"

    def __post_init__(self) -> None:
        self._stop_words = set(stopwords.words(self.language)) if self.remove_stopwords else set()
        self._lemmatizer = WordNetLemmatizer() if self.lemmatize else None
        self._punctuation_pattern = re.compile(r"[^\w\s]") if self.remove_punctuation else None
        self._digit_pattern = re.compile(r"\d+") if self.remove_digits else None

    def normalize_text(self, text: str) -> str:
        """Basic normalization: lowercase, punctuation, digits, and strip."""
        if not isinstance(text, str):
            text = ""
        text = text.strip()

        if self.remove_punctuation and self._punctuation_pattern:
            text = self._punctuation_pattern.sub(" ", text)

        if self.remove_digits and self._digit_pattern:
            text = self._digit_pattern.sub("", text)

        if self.lowercase:
            text = text.lower()

        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into tokens, filtering by minimum length."""
        tokens = word_tokenize(text)
        if self.remove_digits and self.remove_punctuation:
            filtered_tokens = [token for token in tokens if TOKEN_PATTERN.fullmatch(token)]
        else:
            filtered_tokens = [token for token in tokens if re.match(r"[\w]+", token)]

        filtered_tokens = [token for token in filtered_tokens if len(token) >= self.min_token_length]
        return filtered_tokens

    def remove_stop_words(self, tokens: Iterable[str]) -> List[str]:
        """Remove stopwords from token list."""
        if not self.remove_stopwords:
            return list(tokens)
        return [token for token in tokens if token not in self._stop_words]

    def lemmatize_tokens(self, tokens: Iterable[str]) -> List[str]:
        """Lemmatize tokens using WordNet."""
        if not self.lemmatize or self._lemmatizer is None:
            return list(tokens)
        return [self._lemmatizer.lemmatize(token) for token in tokens]

    def transform_text(self, text: str) -> str:
        """Complete preprocessing pipeline for a single text string.

        Args:
            text: Input text string to preprocess.

        Returns:
            Preprocessed text as a space-separated string of tokens.
        """
        try:
            normalized = self.normalize_text(text)
            tokens = self.tokenize(normalized)
            tokens = self.remove_stop_words(tokens)
            tokens = self.lemmatize_tokens(tokens)
            result = " ".join(tokens)
            return result if result.strip() else ""
        except Exception as e:
            logger.warning("Error preprocessing text: %s. Returning empty string.", str(e))
            return ""

    def transform_corpus(self, texts: Iterable[str]) -> List[str]:
        """Apply preprocessing to an iterable of texts."""
        return [self.transform_text(text) for text in texts]


def create_preprocessor_from_config(config) -> TextPreprocessor:
    """Create a TextPreprocessor from a PreprocessingConfig dataclass.

    Args:
        config: PreprocessingConfig instance (from cfpb_nlp.config.py).

    Returns:
        TextPreprocessor instance configured according to config.
    """
    return TextPreprocessor(
        lowercase=config.lowercase,
        remove_stopwords=config.remove_stopwords,
        lemmatize=config.lemmatize,
        remove_punctuation=config.remove_punctuation,
        remove_digits=config.remove_digits,
        min_token_length=config.min_token_length,
        language=config.language,
    )


def preprocess_corpus(
    texts: Iterable[str],
    preprocessor: TextPreprocessor | None = None,
) -> List[str]:
    """Convenience function to preprocess a corpus using the provided preprocessor.

    Args:
        texts: Iterable of text strings to preprocess.
        preprocessor: Optional TextPreprocessor instance. If None, uses default settings.

    Returns:
        List of preprocessed text strings.

    Raises:
        ValueError: If texts is empty or None.
    """
    if texts is None:
        msg = "Texts iterable cannot be None"
        logger.error(msg)
        raise ValueError(msg)

    preprocessor = preprocessor or TextPreprocessor()
    texts_list = list(texts)

    if len(texts_list) == 0:
        logger.warning("Empty corpus provided for preprocessing")
        return []

    logger.info("Preprocessing %d texts", len(texts_list))
    processed = preprocessor.transform_corpus(texts_list)

    empty_count = sum(1 for p in processed if not p.strip())
    if empty_count > 0:
        logger.warning(
            "%d texts resulted in empty strings after preprocessing (%.1f%%)",
            empty_count,
            (empty_count / len(processed)) * 100,
        )

    return processed


