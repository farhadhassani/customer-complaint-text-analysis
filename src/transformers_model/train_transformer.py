"""Training loop for transformer classification models.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

try:
    from transformers import (
        AutoModelForSequenceClassification,
        PreTrainedModel,
        PreTrainedTokenizer,
        Trainer,
        TrainingArguments,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    PreTrainedModel = None
    PreTrainedTokenizer = None
    logging.warning("transformers not available. Install with: pip install transformers torch")

from .dataset import ComplaintDataset, create_data_collator

logger = logging.getLogger(__name__)


def train_transformer_classifier(
    texts_train: List[str],
    labels_train: List[str],
    texts_val: Optional[List[str]] = None,
    labels_val: Optional[List[str]] = None,
    model_name_or_path: str = "distilbert-base-uncased",
    output_dir: Path,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    early_stopping_patience: int = 3,
    device: Optional[str] = None,
    random_seed: int = 42,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, Dict[str, Dict[str, int]]]:
    """Train a transformer classifier on complaint narratives.

    Args:
        texts_train: Training complaint narratives.
        labels_train: Training product labels.
        texts_val: Optional validation texts. If None, uses 20% of training data.
        labels_val: Optional validation labels.
        model_name_or_path: Model identifier or path to domain-adapted model.
        output_dir: Directory to save trained model.
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate for fine-tuning.
        max_length: Maximum sequence length.
        early_stopping_patience: Number of epochs to wait before early stopping.
        device: Device to train on. If None, auto-detects.
        random_seed: Random seed for reproducibility.

    Returns:
        Tuple of (trained model, tokenizer, label mappings).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Training transformer classifier on %d samples", len(texts_train))
    logger.info("Device: %s", device)

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    model_path = Path(model_name_or_path)
    if model_path.exists() and model_path.is_dir():
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info("Loading tokenizer from domain-adapted model: %s", model_path)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        logger.info("Loading tokenizer from HuggingFace: %s", model_name_or_path)

    train_dataset = ComplaintDataset(texts_train, labels_train, tokenizer, max_length)

    if texts_val is None or labels_val is None:
        from sklearn.model_selection import train_test_split
        texts_train_split, texts_val_split, labels_train_split, labels_val_split = train_test_split(
            texts_train, labels_train, test_size=0.2, random_state=random_seed, stratify=labels_train
        )
        train_dataset = ComplaintDataset(texts_train_split, labels_train_split, tokenizer, max_length)
        val_dataset = ComplaintDataset(texts_val_split, labels_val_split, tokenizer, max_length)
    else:
        val_dataset = ComplaintDataset(texts_val, labels_val, tokenizer, max_length)

    label_mappings = train_dataset.get_label_mappings()
    num_labels = train_dataset.num_labels

    if model_path.exists() and model_path.is_dir():
        logger.info("Loading domain-adapted model from %s", model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=num_labels,
        )
    else:
        logger.info("Loading base model: %s", model_name_or_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            num_labels=num_labels,
        )

    model.config.label2id = label_mappings["label_to_id"]
    model.config.id2label = {int(k): v for k, v in label_mappings["id_to_label"].items()}

    model.to(device)

    data_collator = create_data_collator(tokenizer, mlm=False)

    def compute_metrics(eval_pred):
        """Compute accuracy and F1 for validation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1": float(f1_score(labels, predictions, average="weighted")),
            "f1_macro": float(f1_score(labels, predictions, average="macro")),
        }

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir_path),
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        seed=random_seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    trainer.save_model()
    tokenizer.save_pretrained(output_dir_path)

    import json
    label_mappings_path = output_dir_path / "label_mappings.json"
    with open(label_mappings_path, "w") as f:
        json.dump(label_mappings, f, indent=2)

    logger.info("Training complete. Model saved to %s", output_dir_path)
    logger.info("Training metrics: %s", train_result.metrics)

    return model, tokenizer, label_mappings

