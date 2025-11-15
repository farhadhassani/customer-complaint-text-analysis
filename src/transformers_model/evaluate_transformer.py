"""Evaluation utilities for transformer models, consistent with baseline evaluation.

Author: Farhad Hassani
"""


from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("transformers not available. Install with: pip install transformers torch")

from src.models.evaluate import compute_confusion_matrix, compute_metrics

logger = logging.getLogger(__name__)


def evaluate_transformer_model(
    model,
    tokenizer,
    texts: List[str],
    labels: List[str],
    label_mappings: Dict[str, Dict[str, int]],
    batch_size: int = 32,
    max_length: int = 512,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate transformer model and compute metrics consistent with baseline.

    Args:
        model: Trained transformer model.
        tokenizer: Tokenizer.
        texts: Test complaint narratives.
        labels: True product labels.
        label_mappings: Label to ID mappings from training.
        batch_size: Batch size for inference.
        max_length: Maximum sequence length.
        device: Device to run on. If None, auto-detects.

    Returns:
        Dictionary with evaluation metrics (same format as compute_metrics).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)

    predictions = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )

            encodings = {k: v.to(device) for k, v in encodings.items()}

            outputs = model(**encodings)
            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            id_to_label = label_mappings["id_to_label"]
            batch_labels = [id_to_label[str(int(pred))] for pred in batch_preds]
            predictions.extend(batch_labels)

    metrics = compute_metrics(labels, predictions)

    return metrics


def save_transformer_metrics(
    metrics: Dict,
    save_path: Path,
) -> Path:
    """Save transformer evaluation metrics to JSON.

    Args:
        metrics: Metrics dictionary from evaluate_transformer_model.
        save_path: Path to save JSON file.

    Returns:
        Path where file was saved.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved transformer metrics to %s", save_path)
    return save_path


def plot_transformer_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
    save_path: Optional[Path] = None,
    title: str = "Transformer Model - Confusion Matrix",
) -> None:
    """Plot confusion matrix for transformer model.

    Uses the same plotting function as baseline models for consistency.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        labels: Optional list of all class labels.
        save_path: Optional path to save plot.
        title: Plot title.
    """
    from src.viz.plots import plot_confusion_matrix

    cm = compute_confusion_matrix(y_true, y_pred, labels=labels)

    plot_confusion_matrix(
        cm,
        labels=labels or sorted(set(y_true) | set(y_pred)),
        save_path=save_path,
        title=title,
    )

