"""Hyperparameter tuning utilities for classification models.
Author: Farhad Hassani

This module provides:
- GridSearchCV wrapper for systematic hyperparameter search
- RandomizedSearchCV for efficient exploration
- Model calibration utilities
- Feature importance analysis
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)


def tune_logistic_regression(
    X_train: csr_matrix,
    y_train: Iterable[str],
    param_grid: Optional[Dict[str, List[object]]] = None,
    cv: int = 5,
    scoring: str = "f1_weighted",
    n_jobs: int = -1,
    random_state: int = 42,
    use_randomized: bool = False,
    n_iter: int = 50,
) -> LogisticRegression:
    """Tune hyperparameters for Logistic Regression using grid search.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        param_grid: Parameter grid to search. If None, uses default grid.
        cv: Number of cross-validation folds.
        scoring: Scoring metric.
        n_jobs: Number of parallel jobs.
        random_state: Random seed.
        use_randomized: Whether to use RandomizedSearchCV instead of GridSearchCV.
        n_iter: Number of iterations for RandomizedSearchCV.

    Returns:
        Best LogisticRegression model.
    """
    if param_grid is None:
        param_grid = {
            "C": [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs", "liblinear"],
            "class_weight": ["balanced", None],
        }

    base_model = LogisticRegression(max_iter=1000, random_state=random_state)

    if use_randomized:
        search = RandomizedSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
            n_iter=n_iter,
            verbose=1,
        )
    else:
        search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
        )

    logger.info("Starting hyperparameter tuning for Logistic Regression")
    logger.info("Parameter grid: %s", param_grid)

    search.fit(X_train, y_train)

    logger.info("Best parameters: %s", search.best_params_)
    logger.info("Best CV score: %.4f", search.best_score_)

    return search.best_estimator_


def tune_linear_svm(
    X_train: csr_matrix,
    y_train: Iterable[str],
    param_grid: Optional[Dict[str, List[object]]] = None,
    cv: int = 5,
    scoring: str = "f1_weighted",
    n_jobs: int = -1,
    random_state: int = 42,
    use_randomized: bool = False,
    n_iter: int = 50,
) -> LinearSVC:
    """Tune hyperparameters for Linear SVM using grid search.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        param_grid: Parameter grid to search. If None, uses default grid.
        cv: Number of cross-validation folds.
        scoring: Scoring metric.
        n_jobs: Number of parallel jobs.
        random_state: Random seed.
        use_randomized: Whether to use RandomizedSearchCV instead of GridSearchCV.
        n_iter: Number of iterations for RandomizedSearchCV.

    Returns:
        Best LinearSVC model.
    """
    if param_grid is None:
        param_grid = {
            "C": [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0],
            "loss": ["hinge", "squared_hinge"],
            "class_weight": ["balanced", None],
        }

    base_model = LinearSVC(max_iter=2000, random_state=random_state)

    if use_randomized:
        search = RandomizedSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
            n_iter=n_iter,
            verbose=1,
        )
    else:
        search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
        )

    logger.info("Starting hyperparameter tuning for Linear SVM")
    logger.info("Parameter grid: %s", param_grid)

    search.fit(X_train, y_train)

    logger.info("Best parameters: %s", search.best_params_)
    logger.info("Best CV score: %.4f", search.best_score_)

    return search.best_estimator_


def calibrate_model(
    model,
    X_train: csr_matrix,
    y_train: Iterable[str],
    method: str = "isotonic",
    cv: int = 5,
) -> CalibratedClassifierCV:
    """Calibrate a classifier to output well-calibrated probabilities.

    Args:
        model: Base classifier (must support predict_proba or decision_function).
        X_train: Training feature matrix.
        y_train: Training labels.
        method: Calibration method ('isotonic' or 'sigmoid').
        cv: Number of cross-validation folds for calibration.

    Returns:
        Calibrated classifier.
    """
    logger.info("Calibrating model using %s method", method)

    calibrated = CalibratedClassifierCV(
        model,
        method=method,
        cv=cv,
    )

    calibrated.fit(X_train, y_train)

    logger.info("Model calibration completed")

    return calibrated


def extract_feature_importance(
    model,
    vectorizer,
    top_n: int = 20,
    class_label: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Extract top important features from a trained model.

    Args:
        model: Trained classifier (LogisticRegression or LinearSVC).
        vectorizer: Fitted TF-IDF vectorizer.
        top_n: Number of top features to return.
        class_label: If multi-class, specify class to analyze. If None, uses average.

    Returns:
        List of dictionaries with feature names and importance scores.
    """
    feature_names = vectorizer.get_feature_names_out()

    if hasattr(model, "coef_"):
        coef = model.coef_

        if len(coef.shape) == 1:
            importances = coef
        else:
            if class_label is not None:
                if hasattr(model, "classes_"):
                    try:
                        class_idx = list(model.classes_).index(class_label)
                        importances = coef[class_idx]
                    except ValueError:
                        logger.warning("Class %s not found, using average", class_label)
                        importances = coef.mean(axis=0)
                else:
                    importances = coef.mean(axis=0)
            else:
                importances = coef.mean(axis=0)

        if isinstance(importances, np.ndarray):
            importances = importances.flatten()

        top_positive_indices = importances.argsort()[-top_n:][::-1]
        top_positive = [
            {
                "feature": feature_names[idx],
                "importance": float(importances[idx]),
                "type": "positive",
            }
            for idx in top_positive_indices
        ]

        top_negative_indices = importances.argsort()[:top_n]
        top_negative = [
            {
                "feature": feature_names[idx],
                "importance": float(importances[idx]),
                "type": "negative",
            }
            for idx in top_negative_indices
        ]

        return top_positive + top_negative
    else:
        logger.warning("Model does not have coef_ attribute")
        return []


def save_feature_importance(
    importance_list: List[Dict[str, object]],
    path: Path,
) -> Path:
    """Save feature importance to JSON file.

    Args:
        importance_list: List of feature importance dictionaries.
        path: Output file path.

    Returns:
        Path to saved file.
    """
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(importance_list, f, indent=2)

    logger.info("Saved feature importance to %s", path)
    return path

