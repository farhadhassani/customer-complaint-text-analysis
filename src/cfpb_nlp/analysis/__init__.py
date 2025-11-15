"""Topic modeling utilities.

Author: Farhad Hassani
"""


from .topic_modeling import (
    build_topic_vectorizer,
    compute_topic_label_distribution,
    compute_topic_metrics,
    compute_topic_sparsity,
    evaluate_topic_stability,
    extract_top_words,
    fit_nmf_topics,
    save_topic_label_stats,
    save_topics,
)
from .robustness import (
    aggregate_performance_by_group,
    save_performance_by_group,
    test_prediction_robustness,
)
from .topic_modeling_enhanced import (
    analyze_per_class_topics,
    compute_topic_coherence_cv,
    compute_topic_coherence_umass,
    evaluate_topic_quality,
    fit_nmf_topics_enhanced,
)

__all__ = [
    "build_topic_vectorizer",
    "fit_nmf_topics",
    "extract_top_words",
    "save_topics",
    "compute_topic_sparsity",
    "compute_topic_metrics",
    "compute_topic_label_distribution",
    "evaluate_topic_stability",
    "save_topic_label_stats",
    "fit_nmf_topics_enhanced",
    "compute_topic_coherence_umass",
    "compute_topic_coherence_cv",
    "evaluate_topic_quality",
    "analyze_per_class_topics",
    "test_prediction_robustness",
    "aggregate_performance_by_group",
    "save_performance_by_group",
]

