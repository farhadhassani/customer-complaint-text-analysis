"""Classical model training and evaluation.

Author: Farhad Hassani
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import joblib
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from cfpb_nlp.config import (
    CALIBRATION_CONFIG,
    CLASSICAL_MODEL_CONFIG,
    TfidfConfig,
    TFIDF_CONFIG,
)
from cfpb_nlp.features import build_tfidf_vectorizer, fit_vectorizer, transform_with_vectorizer
from cfpb_nlp.models.evaluate import compute_metrics, predict_labels

logger = logging.getLogger(__name__)

ModelType = Literal["logistic_regression", "linear_svm", "multinomial_nb"]


@dataclass
class ClassicalModelConfig:
    """Configuration for classical model training."""

    model_type: ModelType = "logistic_regression"
    calibrate: bool = True
    tfidf_config: Optional[TfidfConfig] = None
    model_params: Optional[Dict] = None


def train_classical_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    config: Optional[ClassicalModelConfig] = None,
) -> Tuple[object, object, Dict]:
    """Train a classical model (TF-IDF + Linear Model).

    Args:
        train_df: Training DataFrame with text and labels.
        valid_df: Validation DataFrame with text and labels.
        text_col: Name of text column.
        label_col: Name of label column.
        config: Optional configuration. If None, uses defaults.

    Returns:
        Tuple of (model, vectorizer, metrics_dict).
    """
    if config is None:
        config = ClassicalModelConfig()

    logger.info("Training classical model: %s", config.model_type)

    tfidf_config = config.tfidf_config or TFIDF_CONFIG
    vectorizer = build_tfidf_vectorizer(tfidf_config)

    X_train = vectorizer.fit_transform(train_df[text_col])
    X_valid = vectorizer.transform(valid_df[text_col])
    y_train = train_df[label_col]
    y_valid = valid_df[label_col]

    logger.info("Features: %d samples, %d features", X_train.shape[0], X_train.shape[1])

    model = _create_model(config.model_type, config.model_params)
    if config.calibrate and CALIBRATION_CONFIG.enable_calibration:
        model = CalibratedClassifierCV(model, method=CALIBRATION_CONFIG.method, cv=CALIBRATION_CONFIG.cv_folds)
        model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train)

    y_pred = predict_labels(model, X_valid)
    metrics = compute_metrics(y_valid, y_pred)

    logger.info("Validation accuracy: %.4f", metrics["accuracy"])
    logger.info("Validation macro F1: %.4f", metrics["macro_f1"])

    return model, vectorizer, metrics


def evaluate_classical_model(
    model: object,
    vectorizer: object,
    test_df: pd.DataFrame,
    text_col: str,
    label_col: str,
) -> Dict:
    """Evaluate a classical model on test data.

    Args:
        model: Trained model.
        vectorizer: Fitted TF-IDF vectorizer.
        test_df: Test DataFrame.
        text_col: Name of text column.
        label_col: Name of label column.

    Returns:
        Dictionary of metrics.
    """
    X_test = transform_with_vectorizer(test_df[text_col], vectorizer)
    y_test = test_df[label_col]

    y_pred = predict_labels(model, X_test)
    metrics = compute_metrics(y_test, y_pred)

    return metrics


def _create_model(model_type: ModelType, override_params: Optional[Dict] = None) -> object:
    """Create a model instance based on type."""
    base_params = CLASSICAL_MODEL_CONFIG.logistic_regression if model_type == "logistic_regression" else \
                  CLASSICAL_MODEL_CONFIG.linear_svm if model_type == "linear_svm" else \
                  CLASSICAL_MODEL_CONFIG.multinomial_nb

    params = {**base_params}
    if override_params:
        params.update(override_params)

    if model_type == "logistic_regression":
        return LogisticRegression(**params)
    elif model_type == "linear_svm":
        return LinearSVC(**params)
    elif model_type == "multinomial_nb":
        return MultinomialNB(**params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def save_classical_model(
    model: object,
    vectorizer: object,
    model_path: Path,
    vectorizer_path: Path,
) -> None:
    """Save a classical model and vectorizer."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    logger.info("Saved model to %s", model_path)
    logger.info("Saved vectorizer to %s", vectorizer_path)


def load_classical_model(
    model_path: Path,
    vectorizer_path: Path,
) -> Tuple[object, object]:
    """Load a classical model and vectorizer."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    logger.info("Loaded model from %s", model_path)
    logger.info("Loaded vectorizer from %s", vectorizer_path)

    return model, vectorizer

