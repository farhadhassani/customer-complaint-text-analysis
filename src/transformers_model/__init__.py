"""Transformer-based models for CFPB complaint classification.
Author: Farhad Hassani

This package provides a modular transformer pipeline with:
- PyTorch datasets for complaint texts
- Model loading and classification head attachment
- Training loop with early stopping
- Evaluation utilities consistent with baseline models
"""

from .dataset import ComplaintDataset, create_data_collator
from .evaluate_transformer import (
    evaluate_transformer_model,
    plot_transformer_confusion_matrix,
    save_transformer_metrics,
)
from .modeling import (
    load_classification_model,
    load_pretrained_encoder,
    create_classification_head,
)
from .train_transformer import train_transformer_classifier

__all__ = [
    "ComplaintDataset",
    "create_data_collator",
    "load_classification_model",
    "load_pretrained_encoder",
    "create_classification_head",
    "train_transformer_classifier",
    "evaluate_transformer_model",
    "plot_transformer_confusion_matrix",
    "save_transformer_metrics",
]

