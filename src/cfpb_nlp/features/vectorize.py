"""Feature engineering utilities for complaint narratives.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Tuple

import joblib
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from cfpb_nlp.config import MODEL_CONFIG, TFIDF_CONFIG, TfidfConfig

logger = logging.getLogger(__name__)


def build_tfidf_vectorizer(config: TfidfConfig | None = None) -> TfidfVectorizer:
    """Instantiate a TF-IDF vectorizer based on configuration.

    Args:
        config: Optional TfidfConfig instance. If None, uses default TFIDF_CONFIG.

    Returns:
        Configured TfidfVectorizer instance.
    """
    if config is None:
        config = TFIDF_CONFIG
    tfidf_kwargs = asdict(config)
    tfidf_kwargs = {k: v for k, v in tfidf_kwargs.items() if v is not None}
    vectorizer = TfidfVectorizer(**tfidf_kwargs)
    logger.info("Created TF-IDF vectorizer with params: %s", tfidf_kwargs)
    return vectorizer


def fit_vectorizer(
    texts: Iterable[str],
    vectorizer: TfidfVectorizer | None = None,
) -> Tuple[TfidfVectorizer, csr_matrix]:
    """Fit the TF-IDF vectorizer and return transformed features."""
    vectorizer = vectorizer or build_tfidf_vectorizer()
    features = vectorizer.fit_transform(texts)
    logger.info(
        "Vectorizer fitted: %d documents, %d features",
        features.shape[0],
        features.shape[1],
    )
    return vectorizer, features


def transform_with_vectorizer(
    texts: Iterable[str],
    vectorizer: TfidfVectorizer,
) -> csr_matrix:
    """Transform text data using a fitted vectorizer."""
    features = vectorizer.transform(texts)
    logger.info("Transformed %d documents", features.shape[0])
    return features


def save_vectorizer(vectorizer: TfidfVectorizer, path: Path) -> Path:
    """Persist a fitted vectorizer using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, path)
    logger.info("Saved vectorizer to %s", path)
    return path


def load_vectorizer(path: Path) -> TfidfVectorizer:
    """Load a persisted vectorizer."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Vectorizer file not found at {path}")
    vectorizer = joblib.load(path)
    logger.info("Loaded vectorizer from %s", path)
    return vectorizer


