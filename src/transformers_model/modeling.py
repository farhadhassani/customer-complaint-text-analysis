"""Model loading and classification head creation for transformers.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch

try:
    from transformers import (
        AutoModel,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizer,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    PreTrainedModel = None
    PreTrainedTokenizer = None
    logging.warning("transformers not available. Install with: pip install transformers torch")

logger = logging.getLogger(__name__)


def load_pretrained_encoder(
    model_name: str = "distilbert-base-uncased",
    device: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a pretrained transformer encoder.

    Args:
        model_name: HuggingFace model identifier.
        device: Device to load on ("cuda" or "cpu"). If None, auto-detects.

    Returns:
        Tuple of (model, tokenizer).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading pretrained encoder: %s on device: %s", model_name, device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return model, tokenizer


def load_classification_model(
    model_name_or_path: str,
    num_labels: int,
    device: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a model for sequence classification.

    Can load either:
    - A pretrained model from HuggingFace (e.g., "distilbert-base-uncased")
    - A fine-tuned model from local path (e.g., "models/transformer_model/")

    Args:
        model_name_or_path: Model identifier or path to saved model.
        num_labels: Number of classification labels.
        device: Device to load on. If None, auto-detects.

    Returns:
        Tuple of (model, tokenizer).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = Path(model_name_or_path)

    if model_path.exists() and model_path.is_dir():
        logger.info("Loading classification model from %s", model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
    else:
        logger.info("Loading classification model from HuggingFace: %s", model_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            num_labels=num_labels,
        )

    model.to(device)

    return model, tokenizer


def create_classification_head(
    base_model: PreTrainedModel,
    num_labels: int,
) -> PreTrainedModel:
    """Create a classification model by adding a head to a base encoder.

    Args:
        base_model: Base transformer encoder (e.g., from load_pretrained_encoder).
        num_labels: Number of classification labels.

    Returns:
        Model with classification head.
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required")

    config = base_model.config

    model_class = type(base_model).__bases__[0] if hasattr(base_model, '__bases__') else None

    model_name = config.name_or_path if hasattr(config, 'name_or_path') else None

    if model_name:
        classification_model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )
        classification_model.base_model.load_state_dict(base_model.state_dict(), strict=False)
        return classification_model
    else:
        from transformers import AutoConfig
        config.num_labels = num_labels
        classification_model = AutoModelForSequenceClassification.from_config(config)
        classification_model.base_model.load_state_dict(base_model.state_dict(), strict=False)
        return classification_model

