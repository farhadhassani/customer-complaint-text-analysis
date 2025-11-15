"""Training utilities for baseline classification models.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from cfpb_nlp.config import CALIBRATION_CONFIG, MODEL_CONFIG

logger = logging.getLogger(__name__)


def train_logistic_regression(
    X_train: csr_matrix,
    y_train: Iterable[str],
    **override_params,
) -> LogisticRegression:
    """Train a logistic regression classifier.

    Args:
        X_train: Training feature matrix (sparse or dense).
        y_train: Training labels.
        **override_params: Additional parameters to override config defaults.

    Returns:
        Fitted LogisticRegression model.

    Raises:
        ValueError: If training data is invalid or empty.
    """
    if X_train.shape[0] == 0:
        msg = "Training data is empty"
        logger.error(msg)
        raise ValueError(msg)

    y_train_list = list(y_train)
    if len(y_train_list) != X_train.shape[0]:
        msg = f"Feature matrix shape {X_train.shape[0]} doesn't match labels length {len(y_train_list)}"
        logger.error(msg)
        raise ValueError(msg)

    if len(set(y_train_list)) < 2:
        msg = f"Training data must contain at least 2 unique classes, found {len(set(y_train_list))}"
        logger.error(msg)
        raise ValueError(msg)

    params = {**MODEL_CONFIG.logistic_regression, **override_params}
    model = LogisticRegression(**params)
    logger.info("Training Logistic Regression with params: %s", params)
    logger.info("Training on %d samples with %d features", X_train.shape[0], X_train.shape[1])

    try:
        model.fit(X_train, y_train_list)
        logger.info("Logistic Regression training completed successfully")
    except Exception as e:
        logger.error("Error during Logistic Regression training: %s", str(e))
        raise

    return model


def train_linear_svm(
    X_train: csr_matrix,
    y_train: Iterable[str],
    **override_params,
) -> LinearSVC:
    """Train a linear SVM classifier.

    Args:
        X_train: Training feature matrix (sparse or dense).
        y_train: Training labels.
        **override_params: Additional parameters to override config defaults.

    Returns:
        Fitted LinearSVC model.

    Raises:
        ValueError: If training data is invalid or empty.
    """
    if X_train.shape[0] == 0:
        msg = "Training data is empty"
        logger.error(msg)
        raise ValueError(msg)

    y_train_list = list(y_train)
    if len(y_train_list) != X_train.shape[0]:
        msg = f"Feature matrix shape {X_train.shape[0]} doesn't match labels length {len(y_train_list)}"
        logger.error(msg)
        raise ValueError(msg)

    if len(set(y_train_list)) < 2:
        msg = f"Training data must contain at least 2 unique classes, found {len(set(y_train_list))}"
        logger.error(msg)
        raise ValueError(msg)

    params = {**MODEL_CONFIG.linear_svm, **override_params}
    model = LinearSVC(**params)
    logger.info("Training Linear SVM with params: %s", params)
    logger.info("Training on %d samples with %d features", X_train.shape[0], X_train.shape[1])

    try:
        model.fit(X_train, y_train_list)
        logger.info("Linear SVM training completed successfully")
    except Exception as e:
        logger.error("Error during Linear SVM training: %s", str(e))
        raise

    return model


def train_multinomial_nb(
    X_train: csr_matrix,
    y_train: Iterable[str],
    **override_params,
) -> MultinomialNB:
    """Train a Multinomial Naive Bayes classifier.

    Args:
        X_train: Training feature matrix (sparse or dense).
        y_train: Training labels.
        **override_params: Additional parameters to override config defaults.

    Returns:
        Fitted MultinomialNB model.

    Raises:
        ValueError: If training data is invalid or empty.
    """
    if X_train.shape[0] == 0:
        msg = "Training data is empty"
        logger.error(msg)
        raise ValueError(msg)

    y_train_list = list(y_train)
    if len(y_train_list) != X_train.shape[0]:
        msg = f"Feature matrix shape {X_train.shape[0]} doesn't match labels length {len(y_train_list)}"
        logger.error(msg)
        raise ValueError(msg)

    if len(set(y_train_list)) < 2:
        msg = f"Training data must contain at least 2 unique classes, found {len(set(y_train_list))}"
        logger.error(msg)
        raise ValueError(msg)

    params = {**MODEL_CONFIG.multinomial_nb, **override_params}
    model = MultinomialNB(**params)
    logger.info("Training Multinomial Naive Bayes with params: %s", params)
    logger.info("Training on %d samples with %d features", X_train.shape[0], X_train.shape[1])

    try:
        model.fit(X_train, y_train_list)
        logger.info("Multinomial Naive Bayes training completed successfully")
    except Exception as e:
        logger.error("Error during Multinomial Naive Bayes training: %s", str(e))
        raise

    return model


def calibrate_model(
    model,
    X_train: csr_matrix,
    y_train: Iterable[str],
    method: str | None = None,
    cv: int | None = None,
) -> CalibratedClassifierCV:
    """Calibrate a classifier to output well-calibrated probabilities.

    Args:
        model: Base classifier (must support predict_proba or decision_function).
        X_train: Training feature matrix.
        y_train: Training labels.
        method: Calibration method ('isotonic' or 'sigmoid'). If None, uses CALIBRATION_CONFIG.
        cv: Number of cross-validation folds. If None, uses CALIBRATION_CONFIG.

    Returns:
        Calibrated classifier.
    """
    if method is None:
        method = CALIBRATION_CONFIG.method
    if cv is None:
        cv = CALIBRATION_CONFIG.cv_folds

    from collections import Counter
    from sklearn.model_selection import StratifiedKFold

    y_train_list = list(y_train)
    class_counts = Counter(y_train_list)
    min_class_count = min(class_counts.values())

    adaptive_cv = min(cv, min_class_count)
    if adaptive_cv < cv:
        logger.warning(
            "Reducing calibration CV folds from %d to %d due to small class sizes (min class count: %d)",
            cv, adaptive_cv, min_class_count
        )
    cv = adaptive_cv

    if cv < 2:
        logger.warning(
            "Cannot calibrate model: insufficient examples per class (min: %d). Returning uncalibrated model.",
            min_class_count
        )
        return model

    try:
        skf = StratifiedKFold(n_splits=cv, shuffle=False)
        list(skf.split(X_train, y_train_list))
    except ValueError as e:
        logger.warning(
            "Cannot perform stratified %d-fold CV: %s. Returning uncalibrated model.",
            cv, str(e)
        )
        return model

    logger.info("Calibrating model using %s method with %d CV folds", method, cv)

    calibrated = CalibratedClassifierCV(
        model,
        method=method,
        cv=cv,
    )

    try:
        calibrated.fit(X_train, y_train)
        logger.info("Model calibration completed")
        return calibrated
    except ValueError as e:
        if "less than" in str(e) and "examples" in str(e):
            logger.warning(
                "Calibration failed due to insufficient examples per class: %s. Returning uncalibrated model.",
                str(e)
            )
            return model
        else:
            raise


def train_baseline_models(
    X_train: csr_matrix,
    y_train: Iterable[str],
    models_to_train: Iterable[str] = ("logistic_regression", "linear_svm"),
    calibrate: bool = False,
    **kwargs,
) -> Dict[str, object]:
    """Train requested baseline models and return a dictionary of fitted estimators.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        models_to_train: Iterable of model names to train.
        calibrate: Whether to calibrate models for probability output.
        **kwargs: Additional parameters to pass to model training functions.

    Returns:
        Dictionary mapping model names to fitted estimators.
    """
    trained_models: Dict[str, object] = {}
    for model_name in models_to_train:
        if model_name == "logistic_regression":
            model = train_logistic_regression(X_train, y_train, **kwargs)
        elif model_name == "linear_svm":
            model = train_linear_svm(X_train, y_train, **kwargs)
        elif model_name == "multinomial_nb":
            model = train_multinomial_nb(X_train, y_train, **kwargs)
        else:
            logger.warning("Unknown model requested: %s", model_name)
            continue

        if calibrate and CALIBRATION_CONFIG.enable_calibration:
            try:
                model = calibrate_model(model, X_train, y_train)
                logger.info("Calibrated model: %s", model_name)
            except Exception as e:
                logger.warning("Could not calibrate %s: %s. Using uncalibrated model.", model_name, str(e))

        trained_models[model_name] = model

    logger.info("Trained models: %s", list(trained_models.keys()))
    return trained_models


def save_model(model: object, path: Path) -> Path:
    """Persist a fitted model using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)
    return path


def load_model(path: Path) -> object:
    """Load a persisted model."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}")
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model


