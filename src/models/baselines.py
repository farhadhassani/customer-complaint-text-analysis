"""Baseline model implementations for comparison.
Author: Farhad Hassani

This module provides:
- Majority class classifier
- Random classifier
- Stratified random classifier
- Dummy classifiers for establishing baseline performance
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Iterable, List

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)


class MajorityClassClassifier:
    """Simple majority class baseline classifier."""

    def __init__(self):
        self.majority_class: str | None = None

    def fit(self, X, y: Iterable[str]) -> MajorityClassClassifier:
        """Fit the majority class classifier.

        Args:
            X: Feature matrix (ignored).
            y: Training labels.

        Returns:
            Self.
        """
        counter = Counter(y)
        self.majority_class = counter.most_common(1)[0][0]
        logger.info("Majority class: %s (%.1f%%)", self.majority_class, counter[self.majority_class] / len(y) * 100)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict majority class for all samples.

        Args:
            X: Feature matrix (ignored).

        Returns:
            Array of predictions (all same class).
        """
        if self.majority_class is None:
            raise ValueError("Model must be fitted before prediction")

        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        return np.array([self.majority_class] * n_samples)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities (1.0 for majority class, 0.0 for others).

        Args:
            X: Feature matrix.

        Returns:
            Probability matrix.
        """
        if self.majority_class is None:
            raise ValueError("Model must be fitted before prediction")

        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        return np.ones((n_samples, 1))


class RandomClassifier:
    """Random classifier that predicts classes uniformly at random."""

    def __init__(self, random_state: int = 42):
        self.classes_: List[str] = []
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def fit(self, X, y: Iterable[str]) -> RandomClassifier:
        """Fit the random classifier.

        Args:
            X: Feature matrix (ignored).
            y: Training labels.

        Returns:
            Self.
        """
        self.classes_ = sorted(set(y))
        logger.info("Random classifier fitted with %d classes", len(self.classes_))
        return self

    def predict(self, X) -> np.ndarray:
        """Predict random classes.

        Args:
            X: Feature matrix.

        Returns:
            Array of random predictions.
        """
        if not self.classes_:
            raise ValueError("Model must be fitted before prediction")

        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        indices = self.rng.randint(0, len(self.classes_), size=n_samples)
        return np.array([self.classes_[idx] for idx in indices])


class StratifiedRandomClassifier:
    """Stratified random classifier that predicts according to training distribution."""

    def __init__(self, random_state: int = 42):
        self.class_probs: dict[str, float] = {}
        self.classes_: List[str] = []
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def fit(self, X, y: Iterable[str]) -> StratifiedRandomClassifier:
        """Fit the stratified random classifier.

        Args:
            X: Feature matrix (ignored).
            y: Training labels.

        Returns:
            Self.
        """
        counter = Counter(y)
        total = sum(counter.values())
        self.class_probs = {label: count / total for label, count in counter.items()}
        self.classes_ = sorted(self.class_probs.keys())
        logger.info("Stratified random classifier fitted with class distribution")
        return self

    def predict(self, X) -> np.ndarray:
        """Predict classes according to training distribution.

        Args:
            X: Feature matrix.

        Returns:
            Array of predictions.
        """
        if not self.classes_:
            raise ValueError("Model must be fitted before prediction")

        n_samples = X.shape[0] if hasattr(X, 'shape') else len(X)
        probs = [self.class_probs[label] for label in self.classes_]
        indices = self.rng.choice(len(self.classes_), size=n_samples, p=probs)
        return np.array([self.classes_[idx] for idx in indices])


def evaluate_baselines(
    X_train,
    y_train,
    X_test,
    y_test,
    baselines: List[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate multiple baseline classifiers.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        X_test: Test feature matrix.
        y_test: Test labels.
        baselines: List of baseline names to evaluate. If None, evaluates all.

    Returns:
        Dictionary mapping baseline names to metrics.
    """
    if baselines is None:
        baselines = ["majority", "random", "stratified_random", "dummy_stratified"]

    results: dict[str, dict[str, float]] = {}

    if "majority" in baselines:
        logger.info("Evaluating majority class baseline")
        majority_model = MajorityClassClassifier()
        majority_model.fit(X_train, y_train)
        y_pred = majority_model.predict(X_test)
        results["majority"] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        }

    if "random" in baselines:
        logger.info("Evaluating random baseline")
        random_model = RandomClassifier()
        random_model.fit(X_train, y_train)
        y_pred = random_model.predict(X_test)
        results["random"] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        }

    if "stratified_random" in baselines:
        logger.info("Evaluating stratified random baseline")
        stratified_model = StratifiedRandomClassifier()
        stratified_model.fit(X_train, y_train)
        y_pred = stratified_model.predict(X_test)
        results["stratified_random"] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        }

    if "dummy_stratified" in baselines:
        logger.info("Evaluating sklearn DummyClassifier (stratified)")
        dummy_model = DummyClassifier(strategy="stratified", random_state=42)
        dummy_model.fit(X_train, y_train)
        y_pred = dummy_model.predict(X_test)
        results["dummy_stratified"] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        }

    logger.info("Baseline evaluation completed")
    for baseline_name, metrics in results.items():
        logger.info(
            "  %s: Accuracy=%.4f, F1-macro=%.4f, F1-weighted=%.4f",
            baseline_name,
            metrics["accuracy"],
            metrics["f1_macro"],
            metrics["f1_weighted"],
        )

    return results

