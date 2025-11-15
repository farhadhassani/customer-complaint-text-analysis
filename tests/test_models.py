"""Unit tests for model training and evaluation utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.features.vectorize import fit_vectorizer
from src.models.evaluate import (
    compute_confusion_matrix,
    compute_metrics,
    generate_classification_report,
    predict_labels,
    save_metrics,
)
from src.models.train_baseline import (
    calibrate_model,
    load_model,
    save_model,
    train_baseline_models,
    train_linear_svm,
    train_logistic_regression,
    train_multinomial_nb,
)


def test_train_logistic_regression(sample_dataframe):
    """Test logistic regression training."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_train_linear_svm(sample_dataframe):
    """Test linear SVM training."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_linear_svm(features, labels)
    assert model is not None
    assert hasattr(model, "predict")


def test_train_logistic_regression_empty_data():
    """Test logistic regression with empty data."""
    empty_features = csr_matrix((0, 10))
    empty_labels = []
    with pytest.raises(ValueError, match="empty"):
        train_logistic_regression(empty_features, empty_labels)


def test_train_logistic_regression_mismatched_shapes():
    """Test logistic regression with mismatched data shapes."""
    features = csr_matrix((4, 10))
    labels = ["a", "b"]
    with pytest.raises(ValueError, match="doesn't match"):
        train_logistic_regression(features, labels)


def test_train_logistic_regression_single_class():
    """Test logistic regression with single class."""
    features = csr_matrix((4, 10))
    labels = ["a", "a", "a", "a"]
    with pytest.raises(ValueError, match="at least 2 unique classes"):
        train_logistic_regression(features, labels)


def test_train_baseline_models(sample_dataframe):
    """Test training multiple baseline models."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    models = train_baseline_models(features, labels, models_to_train=("logistic_regression",))
    assert "logistic_regression" in models
    model = models["logistic_regression"]
    assert hasattr(model, "predict")


def test_train_baseline_models_multiple(sample_dataframe):
    """Test training multiple model types."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    models = train_baseline_models(
        features, labels, models_to_train=("logistic_regression", "linear_svm")
    )
    assert "logistic_regression" in models
    assert "linear_svm" in models


def test_predict_labels(sample_dataframe):
    """Test label prediction."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    predictions = predict_labels(model, features)
    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == features.shape[0]
    assert all(pred in labels.values for pred in predictions)


def test_compute_metrics(sample_dataframe):
    """Test metrics computation."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    metrics = compute_metrics(labels, predictions)
    assert "accuracy" in metrics
    assert "macro_precision" in metrics
    assert "macro_recall" in metrics
    assert "macro_f1" in metrics
    assert "weighted_precision" in metrics
    assert "weighted_recall" in metrics
    assert "weighted_f1" in metrics
    assert "per_class" in metrics
    assert isinstance(metrics["accuracy"], float)
    assert 0 <= metrics["accuracy"] <= 1


def test_compute_metrics_with_labels(sample_dataframe):
    """Test metrics computation with explicit labels."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    unique_labels = sorted(labels.unique())
    metrics = compute_metrics(labels, predictions, labels=unique_labels)
    assert len(metrics["per_class"]) == len(unique_labels)


def test_generate_classification_report(sample_dataframe):
    """Test classification report generation."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    report = generate_classification_report(labels, predictions)
    assert isinstance(report, str)
    assert "precision" in report.lower() or "recall" in report.lower()


def test_compute_confusion_matrix(sample_dataframe):
    """Test confusion matrix computation."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    cm = compute_confusion_matrix(labels, predictions)
    assert isinstance(cm, np.ndarray)
    assert cm.shape[0] == cm.shape[1]
    assert cm.shape[0] == len(np.unique(labels))


def test_save_and_load_model(tmp_path, sample_dataframe):
    """Test saving and loading model."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    save_path = tmp_path / "test_model.joblib"
    saved_path = save_model(model, save_path)
    assert saved_path == save_path
    assert save_path.exists()

    loaded_model = load_model(save_path)
    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")

    original_predictions = model.predict(features[:2])
    loaded_predictions = loaded_model.predict(features[:2])
    np.testing.assert_array_equal(original_predictions, loaded_predictions)


def test_load_model_nonexistent(tmp_path):
    """Test loading non-existent model."""
    fake_path = tmp_path / "nonexistent.joblib"
    with pytest.raises(FileNotFoundError):
        load_model(fake_path)


def test_save_metrics(tmp_path, sample_dataframe):
    """Test saving metrics."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    metrics = compute_metrics(labels, predictions)
    save_path = tmp_path / "metrics.json"
    saved_path = save_metrics(metrics, save_path)
    assert saved_path == save_path
    assert save_path.exists()

    import json
    with open(save_path) as f:
        loaded_metrics = json.load(f)
    assert loaded_metrics["accuracy"] == metrics["accuracy"]


def test_compute_metrics_balanced_accuracy(sample_dataframe):
    """Test that balanced accuracy is computed."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    metrics = compute_metrics(labels, predictions)
    assert "balanced_accuracy" in metrics
    assert isinstance(metrics["balanced_accuracy"], float)
    assert 0 <= metrics["balanced_accuracy"] <= 1


def test_compute_metrics_micro_f1(sample_dataframe):
    """Test that micro F1 is computed."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    metrics = compute_metrics(labels, predictions)
    assert "micro_precision" in metrics
    assert "micro_recall" in metrics
    assert "micro_f1" in metrics
    assert isinstance(metrics["micro_f1"], float)
    assert 0 <= metrics["micro_f1"] <= 1


def test_compute_confusion_matrix_per_class(sample_dataframe):
    """Test per-class confusion matrix computation."""
    from src.models.evaluate import compute_confusion_matrix_per_class

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    unique_labels = sorted(labels.unique())
    if len(unique_labels) > 0:
        target_class = unique_labels[0]
        cm_per_class = compute_confusion_matrix_per_class(
            labels, predictions, target_class, labels=unique_labels
        )

        assert "true_positive" in cm_per_class
        assert "true_negative" in cm_per_class
        assert "false_positive" in cm_per_class
        assert "false_negative" in cm_per_class

        assert all(isinstance(v, int) for v in cm_per_class.values())
        assert all(v >= 0 for v in cm_per_class.values())


def test_calibrate_model(sample_dataframe):
    """Test model calibration."""
    from src.models.train_baseline import calibrate_model

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    calibrated = calibrate_model(model, features, labels, method="sigmoid", cv=3)

    assert calibrated is not None
    assert hasattr(calibrated, "predict")
    assert hasattr(calibrated, "predict_proba")

    probas = calibrated.predict_proba(features[:5])
    assert probas.shape[0] == 5
    assert probas.shape[1] == len(model.classes_)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-6)


def test_compute_brier_score(sample_dataframe):
    """Test Brier score computation."""
    from src.models.calibration import compute_brier_score

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    y_proba = model.predict_proba(features[:100])
    y_true_sample = labels[:100]

    brier_scores = compute_brier_score(
        y_true_sample, y_proba, labels=sorted(model.classes_)
    )

    assert "overall_brier" in brier_scores
    assert "per_class_brier" in brier_scores
    assert isinstance(brier_scores["overall_brier"], float)
    assert brier_scores["overall_brier"] >= 0.0
    assert len(brier_scores["per_class_brier"]) == len(model.classes_)


def test_compute_calibration_metrics(sample_dataframe):
    """Test comprehensive calibration metrics."""
    from src.models.calibration import compute_calibration_metrics

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)

    y_proba = model.predict_proba(features[:100])
    y_true_sample = labels[:100]

    cal_metrics = compute_calibration_metrics(
        y_true_sample, y_proba, labels=sorted(model.classes_), n_bins=5
    )

    assert "brier_score" in cal_metrics
    assert "per_class_brier" in cal_metrics
    assert "calibration_curves" in cal_metrics
    assert isinstance(cal_metrics["brier_score"], float)


def test_train_multinomial_nb(sample_dataframe):
    """Test Multinomial Naive Bayes training."""
    from src.models.train_baseline import train_multinomial_nb

    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_multinomial_nb(features, labels)

    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")

    predictions = model.predict(features[:5])
    assert len(predictions) == 5


def test_train_baseline_models_with_calibration(sample_dataframe):
    """Test training models with calibration."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)

    models = train_baseline_models(
        features, labels, models_to_train=("logistic_regression",), calibrate=True
    )

    assert "logistic_regression" in models
    calibrated_model = models["logistic_regression"]
    assert hasattr(calibrated_model, "predict_proba")


def test_extract_error_samples(sample_dataframe, tmp_path):
    """Test error sample extraction."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    error_df = extract_error_samples(
        labels,
        predictions,
        texts,
        model,
        features,
        labels=sorted(labels.unique()),
        max_samples_per_class=5,
    )

    assert error_df is not None
    assert len(error_df) > 0
    assert "narrative" in error_df.columns
    assert "true_label" in error_df.columns
    assert "predicted_label" in error_df.columns
    assert "error_type" in error_df.columns
    assert "target_class" in error_df.columns


def test_save_error_analysis(tmp_path, sample_dataframe):
    """Test saving error analysis."""
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    model = train_logistic_regression(features, labels)
    predictions = predict_labels(model, features)

    error_df = extract_error_samples(
        labels,
        predictions,
        texts,
        model,
        features,
        labels=sorted(labels.unique()),
        max_samples_per_class=5,
    )

    save_path = tmp_path / "error_analysis_test.csv"
    saved_path = save_error_analysis(error_df, "test_model", tmp_path)

    assert saved_path.exists()

    import pandas as pd
    loaded_df = pd.read_csv(saved_path)
    assert len(loaded_df) == len(error_df)
    assert "narrative" in loaded_df.columns
