"""Author: Farhad Hassani"""

from __future__ import annotations

from src.features.vectorize import fit_vectorizer
from src.models.train_baseline import train_baseline_models


def test_train_baseline_models(sample_dataframe):
    texts = sample_dataframe["consumer_complaint_narrative"]
    labels = sample_dataframe["product"]
    _, features = fit_vectorizer(texts)
    models = train_baseline_models(features, labels, models_to_train=("logistic_regression",))
    assert "logistic_regression" in models
    model = models["logistic_regression"]
    assert hasattr(model, "predict")

