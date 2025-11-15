"""Enhanced topic modeling with coherence metrics and per-class analysis.
Author: Farhad Hassani

This module extends topic modeling with:
- Topic coherence metrics (UCI, UMass, C_V)
- Per-class topic distribution analysis
- Topic quality validation
- Topic stability analysis
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.analysis.topic_modeling import (
    build_topic_vectorizer,
    extract_top_words,
    fit_nmf_topics,
)

logger = logging.getLogger(__name__)


def compute_topic_coherence_umass(
    topics: List[List[str]],
    texts: List[str],
    top_n: int = 10,
) -> List[float]:
    """Compute UMass topic coherence for each topic.

    UMass coherence measures co-occurrence of top words within documents.
    Higher values indicate better coherence.

    Args:
        topics: List of topics, each a list of top words.
        texts: List of preprocessed text documents.
        top_n: Number of top words to use for coherence calculation.

    Returns:
        List of coherence scores (one per topic).
    """
    word_doc_counts: Dict[str, int] = defaultdict(int)
    word_pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    for text in texts:
        words = set(text.lower().split())
        for word in words:
            word_doc_counts[word] += 1
            for other_word in words:
                if word < other_word:
                    word_pair_counts[(word, other_word)] += 1

    coherence_scores = []

    for topic_words in topics:
        top_words = topic_words[:top_n]
        topic_coherence = 0.0
        pairs = 0

        for i in range(len(top_words)):
            for j in range(i + 1, len(top_words)):
                word_i, word_j = top_words[i].lower(), top_words[j].lower()

                if word_i < word_j:
                    pair_count = word_pair_counts.get((word_i, word_j), 0)
                else:
                    pair_count = word_pair_counts.get((word_j, word_i), 0)

                doc_count_i = word_doc_counts.get(word_i, 0)

                if doc_count_i > 0:
                    coherence = np.log((pair_count + 1.0) / doc_count_i)
                    topic_coherence += coherence
                    pairs += 1

        avg_coherence = topic_coherence / pairs if pairs > 0 else 0.0
        coherence_scores.append(avg_coherence)

    return coherence_scores


def compute_topic_coherence_cv(
    topics: List[List[str]],
    texts: List[str],
    top_n: int = 10,
    window_size: int = 110,
) -> List[float]:
    """Compute C_V topic coherence (simplified version).

    C_V coherence measures semantic similarity of top words.
    This is a simplified implementation focusing on word co-occurrence.

    Args:
        topics: List of topics, each a list of top words.
        texts: List of preprocessed text documents.
        top_n: Number of top words to use.
        window_size: Sliding window size for co-occurrence.

    Returns:
        List of coherence scores (one per topic).
    """
    word_cooccurrence: Dict[Tuple[str, str], int] = defaultdict(int)

    for text in texts:
        words = text.lower().split()
        for i in range(len(words)):
            window_start = max(0, i - window_size // 2)
            window_end = min(len(words), i + window_size // 2)
            window_words = set(words[window_start:window_end])

            for word in window_words:
                for other_word in window_words:
                    if word < other_word:
                        word_cooccurrence[(word, other_word)] += 1

    coherence_scores = []

    for topic_words in topics:
        top_words = [w.lower() for w in topic_words[:top_n]]
        if len(top_words) < 2:
            coherence_scores.append(0.0)
            continue

        similarities = []
        for i in range(len(top_words)):
            for j in range(i + 1, len(top_words)):
                word_i, word_j = top_words[i], top_words[j]
                if word_i < word_j:
                    cooccur = word_cooccurrence.get((word_i, word_j), 0)
                else:
                    cooccur = word_cooccurrence.get((word_j, word_i), 0)

                similarities.append(cooccur)

        avg_coherence = np.mean(similarities) if similarities else 0.0
        coherence_scores.append(avg_coherence)

    return coherence_scores


def analyze_per_class_topics(
    nmf_model: NMF,
    vectorizer: TfidfVectorizer,
    texts: List[str],
    labels: List[str],
    n_top_words: int = 15,
) -> Dict[str, List[List[str]]]:
    """Analyze topic distributions per class.

    Args:
        nmf_model: Fitted NMF model.
        vectorizer: Fitted TF-IDF vectorizer.
        texts: List of text documents.
        labels: List of class labels corresponding to texts.
        n_top_words: Number of top words per topic.

    Returns:
        Dictionary mapping class labels to lists of topics.
    """
    tfidf = vectorizer.transform(texts)
    topic_distributions = nmf_model.transform(tfidf)

    class_topics: Dict[str, List[List[str]]] = defaultdict(list)
    top_words_all = extract_top_words(nmf_model, vectorizer, n_top_words)

    df = pd.DataFrame({
        "label": labels,
        "text": texts,
    })

    for label in df["label"].unique():
        class_mask = df["label"] == label
        class_topic_dist = topic_distributions[class_mask]

        avg_topic_dist = class_topic_dist.mean(axis=0)
        dominant_topics = avg_topic_dist.argsort()[::-1][:5]

        class_topics[label] = [top_words_all[idx] for idx in dominant_topics]

    logger.info("Analyzed topics for %d classes", len(class_topics))

    return dict(class_topics)


def evaluate_topic_quality(
    nmf_model: NMF,
    vectorizer: TfidfVectorizer,
    texts: List[str],
    n_top_words: int = 15,
) -> Dict[str, object]:
    """Evaluate topic model quality using multiple metrics.

    Args:
        nmf_model: Fitted NMF model.
        vectorizer: Fitted TF-IDF vectorizer.
        texts: List of text documents.
        n_top_words: Number of top words per topic.

    Returns:
        Dictionary with quality metrics.
    """
    top_words_all = extract_top_words(nmf_model, vectorizer, n_top_words)

    umass_coherence = compute_topic_coherence_umass(top_words_all, texts, top_n=10)
    cv_coherence = compute_topic_coherence_cv(top_words_all, texts, top_n=10)

    tfidf = vectorizer.transform(texts)
    reconstructed = nmf_model.inverse_transform(nmf_model.transform(tfidf))
    reconstruction_error = float(np.mean((tfidf.toarray() - reconstructed) ** 2))

    all_topic_words = set()
    for topic_words in top_words_all:
        all_topic_words.update(topic_words[:10])
    diversity = len(all_topic_words) / (len(top_words_all) * 10) if top_words_all else 0.0

    quality_metrics = {
        "umass_coherence_mean": float(np.mean(umass_coherence)),
        "umass_coherence_std": float(np.std(umass_coherence)),
        "umass_coherence_per_topic": [float(x) for x in umass_coherence],
        "cv_coherence_mean": float(np.mean(cv_coherence)),
        "cv_coherence_std": float(np.std(cv_coherence)),
        "cv_coherence_per_topic": [float(x) for x in cv_coherence],
        "reconstruction_error": reconstruction_error,
        "topic_diversity": float(diversity),
        "n_topics": len(top_words_all),
    }

    logger.info("Topic quality metrics:")
    logger.info("  UMass coherence: %.4f ± %.4f", quality_metrics["umass_coherence_mean"], quality_metrics["umass_coherence_std"])
    logger.info("  C_V coherence: %.4f ± %.4f", quality_metrics["cv_coherence_mean"], quality_metrics["cv_coherence_std"])
    logger.info("  Reconstruction error: %.4f", quality_metrics["reconstruction_error"])
    logger.info("  Topic diversity: %.4f", quality_metrics["topic_diversity"])

    return quality_metrics


def fit_nmf_topics_enhanced(
    texts: Iterable[str],
    labels: Optional[List[str]] = None,
    n_topics: int | None = None,
    max_features: int | None = None,
    max_iter: int | None = None,
    random_state: int | None = None,
    evaluate_quality: bool = True,
    analyze_per_class: bool = True,
) -> Tuple[NMF, TfidfVectorizer, List[List[str]], Dict[str, object]]:
    """Fit NMF topic model with enhanced analysis.

    Args:
        texts: Iterable of text documents.
        labels: Optional class labels for per-class analysis.
        n_topics: Number of topics.
        max_features: Maximum features for vectorizer.
        max_iter: Maximum iterations for NMF.
        random_state: Random seed.
        evaluate_quality: Whether to compute quality metrics.
        analyze_per_class: Whether to analyze topics per class.

    Returns:
        Tuple of (NMF model, vectorizer, top words, analysis results).
    """
    texts_list = list(texts)

    nmf_model, vectorizer, top_words = fit_nmf_topics(
        texts_list,
        n_topics=n_topics,
        max_features=max_features,
        max_iter=max_iter,
        random_state=random_state,
    )

    analysis_results: Dict[str, object] = {}

    if evaluate_quality:
        quality_metrics = evaluate_topic_quality(nmf_model, vectorizer, texts_list)
        analysis_results["quality_metrics"] = quality_metrics

    if analyze_per_class and labels is not None:
        per_class_topics = analyze_per_class_topics(
            nmf_model,
            vectorizer,
            texts_list,
            labels,
        )
        analysis_results["per_class_topics"] = per_class_topics

    return nmf_model, vectorizer, top_words, analysis_results

