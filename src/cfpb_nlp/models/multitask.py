"""Multi-task model training and evaluation.

Author: Farhad Hassani
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from cfpb_nlp.config import MULTITASK_CONFIG

logger = logging.getLogger(__name__)


class MultiTaskClassifier(BaseEstimator, ClassifierMixin):
    """Multi-task classifier with shared representation and task-specific heads.

    Architecture:
    - Shared representation layer (optional dimensionality reduction)
    - Multiple independent linear classifiers (one per task)
    - Weighted loss combination during training
    """

    def __init__(
        self,
        tasks: List[str],
        loss_weights: Optional[Dict[str, float]] = None,
        shared_dim: Optional[int] = None,
        task_classifiers: Optional[Dict[str, BaseEstimator]] = None,
        **classifier_kwargs,
    ):
        """Initialize multi-task classifier.

        Args:
            tasks: List of task names (e.g., ["product", "issue"]).
            loss_weights: Dictionary mapping task names to loss weights.
            shared_dim: Optional dimensionality for shared representation.
            task_classifiers: Optional pre-initialized classifiers per task.
            **classifier_kwargs: Additional kwargs passed to each classifier.
        """
        self.tasks = tasks
        self.loss_weights = loss_weights or {task: 1.0 / len(tasks) for task in tasks}
        self.shared_dim = shared_dim
        self.task_classifiers = task_classifiers or {}
        self.classifier_kwargs = classifier_kwargs

        self.shared_reducer = None
        self.label_encoders = {}
        self.n_classes_per_task = {}

    def _create_shared_representation(self, X: csr_matrix) -> np.ndarray:
        """Create shared representation from input features.

        Args:
            X: Input feature matrix (TF-IDF).

        Returns:
            Shared representation matrix.
        """
        if self.shared_dim is None:
            return X.toarray() if hasattr(X, "toarray") else X

        if self.shared_reducer is None:
            self.shared_reducer = TruncatedSVD(
                n_components=self.shared_dim,
                random_state=42,
            )
            X_reduced = self.shared_reducer.fit_transform(X)
        else:
            X_reduced = self.shared_reducer.transform(X)

        return X_reduced

    def fit(
        self,
        X: csr_matrix,
        y_dict: Dict[str, List[str]],
        sample_weight: Optional[Dict[str, np.ndarray]] = None,
    ) -> MultiTaskClassifier:
        """Fit multi-task classifier.

        Args:
            X: Input feature matrix (TF-IDF).
            y_dict: Dictionary mapping task names to label lists.
            sample_weight: Optional dictionary mapping task names to sample weights.

        Returns:
            Self.
        """
        for task in self.tasks:
            if task not in y_dict:
                raise ValueError(f"Task '{task}' not found in y_dict")

        X_shared = self._create_shared_representation(X)

        for task in self.tasks:
            y_task = y_dict[task]

            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y_task)
            self.label_encoders[task] = label_encoder
            self.n_classes_per_task[task] = len(label_encoder.classes_)

            if task not in self.task_classifiers:
                self.task_classifiers[task] = LogisticRegression(
                    class_weight="balanced",
                    random_state=42,
                    max_iter=1000,
                    **self.classifier_kwargs,
                )

            task_sample_weight = sample_weight.get(task) if sample_weight else None
            self.task_classifiers[task].fit(X_shared, y_encoded, sample_weight=task_sample_weight)

            logger.info(
                "Fitted classifier for task '%s' (%d classes)",
                task,
                self.n_classes_per_task[task],
            )

        return self

    def predict(self, X: csr_matrix) -> Dict[str, np.ndarray]:
        """Predict labels for all tasks.

        Args:
            X: Input feature matrix.

        Returns:
            Dictionary mapping task names to predicted labels.
        """
        X_shared = self._create_shared_representation(X)

        predictions = {}
        for task in self.tasks:
            y_pred_encoded = self.task_classifiers[task].predict(X_shared)

            label_encoder = self.label_encoders[task]
            y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

            predictions[task] = y_pred_labels

        return predictions

    def predict_proba(self, X: csr_matrix) -> Dict[str, np.ndarray]:
        """Predict probabilities for all tasks.

        Args:
            X: Input feature matrix.

        Returns:
            Dictionary mapping task names to probability arrays (n_samples, n_classes).
        """
        X_shared = self._create_shared_representation(X)

        probabilities = {}
        for task in self.tasks:
            proba = self.task_classifiers[task].predict_proba(X_shared)
            probabilities[task] = proba

        return probabilities


@dataclass
class MultiTaskModelConfig:
    """Configuration for multi-task model training."""

    tasks: List[str] = None
    loss_weights: Optional[Dict[str, float]] = None
    shared_dim: Optional[int] = None
    random_seed: int = 42

    def __post_init__(self):
        if self.tasks is None:
            self.tasks = MULTITASK_CONFIG.MULTITASK_LABELS
        if self.loss_weights is None:
            self.loss_weights = MULTITASK_CONFIG.MULTITASK_LOSS_WEIGHTS


def train_multitask_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    X_train: csr_matrix,
    X_valid: csr_matrix,
    config: Optional[MultiTaskModelConfig] = None,
) -> Tuple[MultiTaskClassifier, Dict]:
    """Train a multi-task model.

    Args:
        train_df: Training DataFrame with task label columns.
        valid_df: Validation DataFrame with task label columns.
        X_train: Training feature matrix (TF-IDF).
        X_valid: Validation feature matrix (TF-IDF).
        config: Optional configuration. If None, uses defaults.

    Returns:
        Tuple of (model, metrics_dict).
    """
    if config is None:
        config = MultiTaskModelConfig()

    logger.info("Training multi-task model for tasks: %s", config.tasks)

    for task in config.tasks:
        if task not in train_df.columns:
            raise ValueError(f"Task '{task}' not found in training DataFrame")

    y_dict = {task: train_df[task].tolist() for task in config.tasks}

    model = MultiTaskClassifier(
        tasks=config.tasks,
        loss_weights=config.loss_weights,
        shared_dim=config.shared_dim or MULTITASK_CONFIG.MULTITASK_SHARED_DIM,
    )

    model.fit(X_train, y_dict)

    y_valid_dict = {task: valid_df[task].tolist() for task in config.tasks}
    metrics = evaluate_multitask_model(model, X_valid, y_valid_dict)

    logger.info("Multi-task training complete")
    for task in config.tasks:
        logger.info("  %s: Accuracy=%.4f, F1=%.4f", task, metrics[task]["accuracy"], metrics[task]["f1"])

    return model, metrics


def evaluate_multitask_model(
    model: MultiTaskClassifier,
    X_test: csr_matrix,
    y_test_dict: Dict[str, List[str]],
) -> Dict[str, Dict]:
    """Evaluate a multi-task model.

    Args:
        model: Trained multi-task model.
        X_test: Test feature matrix.
        y_test_dict: Dictionary mapping task names to test labels.

    Returns:
        Dictionary mapping task names to metrics dictionaries.
    """
    from cfpb_nlp.models.evaluate import compute_metrics

    predictions = model.predict(X_test)

    metrics = {}
    for task in model.tasks:
        y_true = y_test_dict[task]
        y_pred = predictions[task]
        task_metrics = compute_metrics(y_true, y_pred)
        metrics[task] = task_metrics

    return metrics


def save_multitask_model(
    model: MultiTaskClassifier,
    model_path: Path,
) -> None:
    """Save a multi-task model."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    logger.info("Saved multi-task model to %s", model_path)


def load_multitask_model(model_path: Path) -> MultiTaskClassifier:
    """Load a multi-task model."""
    model = joblib.load(model_path)
    logger.info("Loaded multi-task model from %s", model_path)
    return model
