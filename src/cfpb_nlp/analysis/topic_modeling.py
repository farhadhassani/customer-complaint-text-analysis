"""Topic modeling utilities for complaint narratives.

Author: Farhad Hassani
"""


from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from cfpb_nlp.config import TOPIC_MODEL_CONFIG

logger = logging.getLogger(__name__)


def build_topic_vectorizer(max_features: int) -> TfidfVectorizer:
    """Construct a TF-IDF vectorizer tailored for topic modeling."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 1),
        lowercase=True,
        token_pattern=r"[a-zA-Z]{2,}",
        sublinear_tf=True,
    )
    logger.info("Created topic model vectorizer with max_features=%d", max_features)
    return vectorizer


def fit_nmf_topics(
    texts: Iterable[str],
    n_topics: int | None = None,
    max_features: int | None = None,
    max_iter: int | None = None,
    random_state: int | None = None,
) -> Tuple[NMF, TfidfVectorizer, List[List[str]]]:
    """Fit an NMF topic model and return top words per topic."""
    config = TOPIC_MODEL_CONFIG
    n_topics = n_topics or config.n_topics
    max_features = max_features or config.max_features
    max_iter = max_iter or config.max_iter
    random_state = random_state or config.random_state

    vectorizer = build_topic_vectorizer(max_features=max_features)
    tfidf = vectorizer.fit_transform(texts)
    logger.info(
        "Topic vectorizer fitted: %d documents, %d features",
        tfidf.shape[0],
        tfidf.shape[1],
    )

    import numpy as np

    nmf_model = NMF(
        n_components=n_topics,
        init="nndsvdar",
        max_iter=max(max_iter, 500),
        random_state=random_state,
        alpha_W=0.0001,
        alpha_H=0.0001,
        l1_ratio=0.0,
        solver="mu",
        beta_loss="frobenius",
        tol=1e-4,
    )

    if tfidf.nnz == 0:
        raise ValueError("TF-IDF matrix is empty (all zeros). Check input texts.")

    sparsity = 1.0 - (tfidf.nnz / (tfidf.shape[0] * tfidf.shape[1]))
    if sparsity > 0.99:
        logger.warning("TF-IDF matrix is very sparse (%.2f%%). This may cause topic convergence issues.",
                      sparsity * 100)
        nmf_model.alpha_W = 0.001
        nmf_model.alpha_H = 0.001

    try:
        topic_matrix = nmf_model.fit_transform(tfidf)
    except Exception as e:
        logger.error("NMF fitting failed: %s", str(e))
        logger.info("Retrying with 'random' initialization...")
        nmf_model.init = "random"
        nmf_model.random_state = random_state
        topic_matrix = nmf_model.fit_transform(tfidf)

    components = nmf_model.components_
    topic_diversity = []
    for i in range(n_topics):
        for j in range(i + 1, n_topics):
            dot_product = np.dot(components[i], components[j])
            norm_i = np.linalg.norm(components[i])
            norm_j = np.linalg.norm(components[j])
            if norm_i > 0 and norm_j > 0:
                similarity = dot_product / (norm_i * norm_j)
                topic_diversity.append(similarity)

    if topic_diversity:
        max_similarity = max(topic_diversity)
        if max_similarity > 0.99:
            logger.warning("Some topics are very similar (max similarity: %.3f). "
                          "Consider adjusting n_topics or preprocessing.", max_similarity)
    logger.info("Fitted NMF topic model with %d topics", n_topics)

    top_words = extract_top_words(nmf_model, vectorizer, TOPIC_MODEL_CONFIG.n_top_words)
    return nmf_model, vectorizer, top_words


def extract_top_words(
    model: NMF,
    vectorizer: TfidfVectorizer,
    n_top_words: int,
) -> List[List[str]]:
    """Extract top words for each topic from an NMF model."""
    feature_names = vectorizer.get_feature_names_out()
    topics: List[List[str]] = []
    for idx, topic_weights in enumerate(model.components_):
        top_indices = topic_weights.argsort()[::-1][:n_top_words]
        top_terms = [feature_names[i] for i in top_indices]
        topics.append(top_terms)
        logger.debug("Topic %d top words: %s", idx, top_terms)
    return topics


def compute_topic_sparsity(model: NMF, threshold: float = 1e-6) -> Dict[str, float]:
    """Compute topic sparsity metrics for an NMF model.

    Sparsity measures how concentrated topic weights are. Higher sparsity means
    topics are more interpretable (fewer words with significant weight).

    Args:
        model: Fitted NMF model.
        threshold: Minimum weight to consider non-zero.

    Returns:
        Dictionary with sparsity metrics:
        - mean_sparsity: Average fraction of zero weights per topic
        - min_sparsity: Minimum sparsity across topics
        - max_sparsity: Maximum sparsity across topics
        - std_sparsity: Standard deviation of sparsity
    """
    components = model.components_
    n_topics, n_features = components.shape

    sparsities = []
    for topic_idx in range(n_topics):
        topic_weights = components[topic_idx, :]
        n_zeros = np.sum(np.abs(topic_weights) < threshold)
        sparsity = n_zeros / n_features
        sparsities.append(sparsity)

    sparsities = np.array(sparsities)

    return {
        "mean_sparsity": float(np.mean(sparsities)),
        "min_sparsity": float(np.min(sparsities)),
        "max_sparsity": float(np.max(sparsities)),
        "std_sparsity": float(np.std(sparsities)),
    }


def compute_topic_metrics(
    model: NMF,
    vectorizer: TfidfVectorizer,
    n_top_words: int = 10,
) -> Dict[str, object]:
    """Compute comprehensive topic quality metrics.

    Args:
        model: Fitted NMF model.
        vectorizer: Fitted TF-IDF vectorizer.
        n_top_words: Number of top words to extract per topic.

    Returns:
        Dictionary with topic metrics including:
        - top_words: List of top words per topic
        - sparsity: Topic sparsity metrics
        - n_topics: Number of topics
        - n_features: Number of features
    """
    top_words = extract_top_words(model, vectorizer, n_top_words)
    sparsity = compute_topic_sparsity(model)

    return {
        "n_topics": model.n_components,
        "n_features": model.components_.shape[1],
        "top_words": top_words,
        "sparsity": sparsity,
    }


def compute_topic_label_distribution(
    model: NMF,
    topic_matrix: np.ndarray,
    labels: Iterable[str],
) -> Dict[int, Dict[str, float]]:
    """Compute distribution of product labels for each topic.

    For each topic, computes the proportion of documents where that topic
    has the highest weight, grouped by product label.

    Args:
        model: Fitted NMF model.
        topic_matrix: Document-topic matrix (n_docs, n_topics).
        labels: Product labels for each document.

    Returns:
        Dictionary mapping topic_id to label distribution dictionary.
    """
    labels_list = list(labels)
    n_topics = model.n_components

    dominant_topics = np.argmax(topic_matrix, axis=1)

    topic_label_dist = {}

    for topic_id in range(n_topics):
        topic_mask = dominant_topics == topic_id
        topic_labels = [labels_list[i] for i in range(len(labels_list)) if topic_mask[i]]

        if len(topic_labels) == 0:
            topic_label_dist[topic_id] = {}
            continue

        label_counts = pd.Series(topic_labels).value_counts()
        label_proportions = (label_counts / len(topic_labels)).to_dict()

        topic_label_dist[topic_id] = {
            label: float(proportion) for label, proportion in label_proportions.items()
        }

    return topic_label_dist


def evaluate_topic_stability(
    texts: Iterable[str],
    n_topics: int,
    n_runs: int = 5,
    n_top_words: int = 10,
    max_features: int | None = None,
    random_seeds: List[int] | None = None,
) -> Dict[str, object]:
    """Evaluate topic stability across different random initializations.

    Fits NMF models with different random seeds and computes overlap of top terms
    to assess stability.

    Args:
        texts: Input texts.
        n_topics: Number of topics.
        n_runs: Number of runs with different seeds.
        n_top_words: Number of top words to compare.
        max_features: Max features for vectorizer.
        random_seeds: List of random seeds. If None, generates random seeds.

    Returns:
        Dictionary with stability metrics:
        - mean_overlap: Mean Jaccard similarity of top words across runs
        - min_overlap: Minimum overlap
        - max_overlap: Maximum overlap
        - per_topic_overlap: Overlap metrics per topic
    """
    if random_seeds is None:
        random_seeds = list(range(42, 42 + n_runs))

    if max_features is None:
        max_features = TOPIC_MODEL_CONFIG.max_features

    texts_list = list(texts)
    all_topics = []

    for seed in random_seeds:
        _, vectorizer, top_words = fit_nmf_topics(
            texts_list,
            n_topics=n_topics,
            max_features=max_features,
            random_state=seed,
        )
        all_topics.append(top_words)

    n_runs_actual = len(all_topics)
    topic_overlaps = []

    for topic_idx in range(n_topics):
        topic_sets = [set(run[topic_idx][:n_top_words]) for run in all_topics]

        overlaps = []
        for i in range(n_runs_actual):
            for j in range(i + 1, n_runs_actual):
                set_i = topic_sets[i]
                set_j = topic_sets[j]
                if len(set_i | set_j) > 0:
                    jaccard = len(set_i & set_j) / len(set_i | set_j)
                    overlaps.append(jaccard)

        if overlaps:
            topic_overlaps.append({
                "topic_id": topic_idx,
                "mean_overlap": float(np.mean(overlaps)),
                "min_overlap": float(np.min(overlaps)),
                "max_overlap": float(np.max(overlaps)),
                "std_overlap": float(np.std(overlaps)),
            })

    if topic_overlaps:
        mean_overlaps = [t["mean_overlap"] for t in topic_overlaps]
        return {
            "mean_overlap": float(np.mean(mean_overlaps)),
            "min_overlap": float(np.min(mean_overlaps)),
            "max_overlap": float(np.max(mean_overlaps)),
            "std_overlap": float(np.std(mean_overlaps)),
            "per_topic_overlap": topic_overlaps,
        }
    else:
        return {
            "mean_overlap": 0.0,
            "min_overlap": 0.0,
            "max_overlap": 0.0,
            "std_overlap": 0.0,
            "per_topic_overlap": [],
        }


def save_topics(topics: List[List[str]], path: Path) -> Path:
    """Persist topics as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, List[str]] = {
        f"topic_{idx}": words for idx, words in enumerate(topics)
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved topics to %s", path)
    return path


def save_topic_label_stats(
    topic_metrics: Dict[str, object],
    topic_label_dist: Dict[int, Dict[str, float]],
    path: Path,
) -> Path:
    """Save topic metrics with label distribution statistics.

    Args:
        topic_metrics: Dictionary from compute_topic_metrics.
        topic_label_dist: Dictionary from compute_topic_label_distribution.
        path: Path to save JSON file.

    Returns:
        Path where file was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "n_topics": topic_metrics["n_topics"],
        "n_features": topic_metrics["n_features"],
        "sparsity": topic_metrics["sparsity"],
        "topics": [],
    }

    for topic_id in range(topic_metrics["n_topics"]):
        topic_data = {
            "topic_id": topic_id,
            "top_words": topic_metrics["top_words"][topic_id],
            "label_distribution": topic_label_dist.get(topic_id, {}),
        }
        payload["topics"].append(topic_data)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved topic label statistics to %s", path)
    return path


