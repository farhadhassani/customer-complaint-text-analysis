"""Integration tests for the full pipeline.

Author: Farhad Hassani
"""


from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cfpb_nlp.analysis import fit_nmf_topics, save_topics
from cfpb_nlp.data import load_complaints_data, preprocess_corpus, train_test_split_data
from cfpb_nlp.features import build_tfidf_vectorizer, fit_vectorizer, transform_with_vectorizer
from cfpb_nlp.models import (
    compute_confusion_matrix,
    compute_metrics,
    generate_classification_report,
    predict_labels,
    save_metrics,
    train_logistic_regression,
)
from cfpb_nlp.viz import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_predicted_distribution,
    plot_wordcloud,
)


@pytest.mark.integration
def test_full_pipeline_integration(sample_csv, tmp_path):
    """Test the complete pipeline from data loading to evaluation."""
    df = load_complaints_data(
        csv_path=sample_csv,
        text_column="consumer_complaint_narrative",
        target_column="product",
        subset_size=None,
    )
    assert not df.empty

    processed_text = preprocess_corpus(df["text"])
    df_processed = pd.DataFrame({"text": processed_text, "label": df["label"]})
    assert len(df_processed) == len(df)

    X_train, X_test, y_train, y_test = train_test_split_data(
        df_processed, test_size=0.3, random_state=42
    )
    assert len(X_train) > 0
    assert len(X_test) > 0

    vectorizer = build_tfidf_vectorizer()
    vectorizer, X_train_tfidf = fit_vectorizer(X_train, vectorizer)
    X_test_tfidf = transform_with_vectorizer(X_test, vectorizer)
    assert X_train_tfidf.shape[0] == len(X_train)
    assert X_test_tfidf.shape[0] == len(X_test)

    model = train_logistic_regression(X_train_tfidf, y_train)
    assert model is not None

    y_pred = predict_labels(model, X_test_tfidf)
    assert len(y_pred) == len(y_test)

    metrics = compute_metrics(y_test, y_pred)
    assert "accuracy" in metrics

    report = generate_classification_report(y_test, y_pred)
    assert isinstance(report, str)

    confusion = compute_confusion_matrix(y_test, y_pred)
    assert confusion.shape[0] == confusion.shape[1]

    metrics_path = tmp_path / "metrics.json"
    save_metrics(metrics, metrics_path)
    assert metrics_path.exists()

    results_dir = tmp_path / "results"
    results_dir.mkdir()

    plot_confusion_matrix(
        confusion,
        labels=sorted(y_test.unique()),
        save_path=results_dir / "confusion_matrix.png",
    )
    assert (results_dir / "confusion_matrix.png").exists()

    plot_class_distribution(
        y_train, save_path=results_dir / "class_distribution.png"
    )
    assert (results_dir / "class_distribution.png").exists()

    plot_predicted_distribution(
        y_pred, save_path=results_dir / "predicted_distribution.png"
    )
    assert (results_dir / "predicted_distribution.png").exists()

    plot_wordcloud(
        X_train[:10], save_path=results_dir / "wordcloud.png"
    )
    assert (results_dir / "wordcloud.png").exists()


@pytest.mark.integration
@pytest.mark.slow
def test_topic_modeling_integration(sample_dataframe, tmp_path):
    """Test topic modeling integration."""
    texts = sample_dataframe["consumer_complaint_narrative"]

    nmf_model, topic_vectorizer, topics = fit_nmf_topics(texts, n_topics=3)
    assert nmf_model is not None
    assert topic_vectorizer is not None
    assert len(topics) == 3
    assert all(isinstance(topic, list) for topic in topics)

    topics_path = tmp_path / "topics.json"
    save_topics(topics, topics_path)
    assert topics_path.exists()

