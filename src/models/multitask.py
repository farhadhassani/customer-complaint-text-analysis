"""Multi-task classification models with shared representation.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix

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

    def predict_single_task(self, X: csr_matrix, task: str) -> np.ndarray:
        """Predict labels for a single task.

        Args:
            X: Input feature matrix.
            task: Task name.

        Returns:
            Predicted labels for the specified task.
        """
        if task not in self.tasks:
            raise ValueError(f"Task '{task}' not in tasks: {self.tasks}")

        predictions = self.predict(X)
        return predictions[task]

    def get_task_importance(self) -> Dict[str, float]:
        """Get relative importance of each task based on loss weights.

        Returns:
            Dictionary mapping task names to importance scores.
        """
        total_weight = sum(self.loss_weights.values())
        return {task: weight / total_weight for task, weight in self.loss_weights.items()}


def train_multitask_classifier(
    X_train: csr_matrix,
    y_dict_train: Dict[str, List[str]],
    tasks: List[str],
    loss_weights: Optional[Dict[str, float]] = None,
    shared_dim: Optional[int] = None,
    **classifier_kwargs,
) -> MultiTaskClassifier:
    """Train a multi-task classifier.

    Args:
        X_train: Training feature matrix (TF-IDF).
        y_dict_train: Dictionary mapping task names to label lists.
        tasks: List of task names.
        loss_weights: Optional loss weights per task.
        shared_dim: Optional dimensionality for shared representation.
        **classifier_kwargs: Additional kwargs for classifiers.

    Returns:
        Trained multi-task classifier.
    """
    logger.info("Training multi-task classifier with tasks: %s", tasks)

    classifier = MultiTaskClassifier(
        tasks=tasks,
        loss_weights=loss_weights,
        shared_dim=shared_dim,
        **classifier_kwargs,
    )

    classifier.fit(X_train, y_dict_train)

    return classifier


def save_multitask_model(
    model: MultiTaskClassifier,
    model_path: Path,
    label_encoders_dir: Optional[Path] = None,
) -> None:
    """Save multi-task model and label encoders.

    Args:
        model: Trained multi-task classifier.
        model_path: Path to save model.
        label_encoders_dir: Optional directory to save label encoders separately.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    logger.info("Saved multi-task model to %s", model_path)

    if label_encoders_dir:
        label_encoders_dir = Path(label_encoders_dir)
        label_encoders_dir.mkdir(parents=True, exist_ok=True)

        for task, encoder in model.label_encoders.items():
            encoder_path = label_encoders_dir / f"{task}_label_encoder.joblib"
            joblib.dump(encoder, encoder_path)
            logger.info("Saved label encoder for task '%s' to %s", task, encoder_path)


def load_multitask_model(
    model_path: Path,
    label_encoders_dir: Optional[Path] = None,
) -> MultiTaskClassifier:
    """Load multi-task model and label encoders.

    Args:
        model_path: Path to saved model.
        label_encoders_dir: Optional directory with label encoders.

    Returns:
        Loaded multi-task classifier.
    """
    model_path = Path(model_path)
    model = joblib.load(model_path)

    if label_encoders_dir:
        label_encoders_dir = Path(label_encoders_dir)
        for task in model.tasks:
            encoder_path = label_encoders_dir / f"{task}_label_encoder.joblib"
            if encoder_path.exists():
                model.label_encoders[task] = joblib.load(encoder_path)

    logger.info("Loaded multi-task model from %s", model_path)
    return model

