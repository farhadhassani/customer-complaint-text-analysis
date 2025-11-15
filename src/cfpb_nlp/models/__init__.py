"""Models module: classical, transformer, and multi-task models.

Author: Farhad Hassani
"""

from cfpb_nlp.models.classical import (
    ClassicalModelConfig,
    evaluate_classical_model,
    load_classical_model,
    save_classical_model,
    train_classical_model,
)
from cfpb_nlp.models.multitask import (
    MultiTaskClassifier,
    MultiTaskModelConfig,
    evaluate_multitask_model,
    load_multitask_model,
    save_multitask_model,
    train_multitask_model,
)
from cfpb_nlp.models.transformer import (
    TransformerModelConfig,
    build_hf_dataset,
    load_transformer_model,
    predict_transformer,
    train_transformer_model,
)

__all__ = [
    # Classical
    "ClassicalModelConfig",
    "train_classical_model",
    "evaluate_classical_model",
    "save_classical_model",
    "load_classical_model",
    # Transformer
    "TransformerModelConfig",
    "build_hf_dataset",
    "train_transformer_model",
    "load_transformer_model",
    "predict_transformer",
    # Multi-task
    "MultiTaskClassifier",
    "MultiTaskModelConfig",
    "train_multitask_model",
    "evaluate_multitask_model",
    "save_multitask_model",
    "load_multitask_model",
]
