"""Transformer model training and evaluation.

Author: Farhad Hassani
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

try:
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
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
    Dataset = None
    logging.warning("transformers/datasets not available. Install with: pip install transformers torch datasets")

from cfpb_nlp.config import TRANSFORMER_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class TransformerModelConfig:
    """Configuration for transformer model training."""

    model_name: str = "distilbert-base-uncased"
    max_length: int = 512
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 3
    early_stopping_patience: int = 3
    random_seed: int = 42
    device: Optional[str] = None
    output_dir: Optional[Path] = None


def build_hf_dataset(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
) -> Tuple[Dataset, Dataset, Dict]:
    """Prepare Hugging Face datasets from pandas DataFrames.

    Args:
        train_df: Training DataFrame with text and labels.
        valid_df: Validation DataFrame with text and labels.
        text_col: Name of text column.
        label_col: Name of label column.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.

    Returns:
        Tuple of (train_dataset, valid_dataset, label_mappings).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers/datasets required. Install with: pip install transformers datasets torch")

    def tokenize(examples):
        return tokenizer(
            examples[text_col],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    train_dataset = Dataset.from_pandas(train_df[[text_col, label_col]])
    valid_dataset = Dataset.from_pandas(valid_df[[text_col, label_col]])

    unique_labels = sorted(train_df[label_col].unique())
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    def encode_labels(examples):
        return {"labels": [label_to_id[label] for label in examples[label_col]]}

    train_dataset = train_dataset.map(tokenize, batched=True)
    train_dataset = train_dataset.map(encode_labels, batched=True)

    valid_dataset = valid_dataset.map(tokenize, batched=True)
    valid_dataset = valid_dataset.map(encode_labels, batched=True)

    label_mappings = {
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
    }

    logger.info("Created datasets: %d train, %d valid, %d classes", len(train_dataset), len(valid_dataset), len(unique_labels))

    return train_dataset, valid_dataset, label_mappings


def train_transformer_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    config: Optional[TransformerModelConfig] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, Dict]:
    """Train a transformer model.

    Args:
        train_df: Training DataFrame.
        valid_df: Validation DataFrame.
        text_col: Name of text column.
        label_col: Name of label column.
        config: Optional configuration. If None, uses defaults.

    Returns:
        Tuple of (model, tokenizer, label_mappings).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers required. Install with: pip install transformers torch")

    if config is None:
        config = TransformerModelConfig()

    if config.device is None:
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Training transformer model: %s", config.model_name)
    logger.info("Device: %s", config.device)

    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    train_dataset, valid_dataset, label_mappings = build_hf_dataset(
        train_df, valid_df, text_col, label_col, tokenizer, config.max_length
    )

    num_labels = len(label_mappings["label_to_id"])

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=num_labels,
    )

    model.config.label2id = label_mappings["label_to_id"]
    model.config.id2label = {int(k): v for k, v in label_mappings["id_to_label"].items()}

    model.to(config.device)

    def compute_metrics(eval_pred):
        """Compute accuracy and F1 for validation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1": float(f1_score(labels, predictions, average="weighted")),
            "f1_macro": float(f1_score(labels, predictions, average="macro")),
        }

    output_dir = config.output_dir or Path(f"results/experiments/transformer_{config.model_name.split('/')[-1]}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        seed=config.random_seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    label_mappings_path = output_dir / "label_mappings.json"
    with open(label_mappings_path, "w") as f:
        json.dump(label_mappings, f, indent=2)

    logger.info("Training complete. Model saved to %s", output_dir)
    logger.info("Training metrics: %s", train_result.metrics)

    return model, tokenizer, label_mappings


def load_transformer_model(model_path: Path) -> Tuple[PreTrainedModel, PreTrainedTokenizer, Dict]:
    """Load a trained transformer model.

    Args:
        model_path: Path to saved model directory.

    Returns:
        Tuple of (model, tokenizer, label_mappings).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers required")

    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    label_mappings_path = model_path / "label_mappings.json"
    if label_mappings_path.exists():
        with open(label_mappings_path, "r") as f:
            label_mappings = json.load(f)
    else:
        label_mappings = {
            "label_to_id": model.config.label2id,
            "id_to_label": {int(k): v for k, v in model.config.id2label.items()},
        }

    logger.info("Loaded model from %s", model_path)

    return model, tokenizer, label_mappings


def predict_transformer(
    texts: List[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    device: Optional[str] = None,
) -> Tuple[List[str], np.ndarray]:
    """Make predictions with transformer model.

    Args:
        texts: List of input texts.
        model: Trained model.
        tokenizer: Tokenizer.
        max_length: Maximum sequence length.
        device: Device to use. If None, auto-detects.

    Returns:
        Tuple of (predicted_labels, probabilities).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers required")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)

    id_to_label = {int(k): v for k, v in model.config.id2label.items()}

    all_predictions = []
    all_probs = []

    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

            predicted_id = int(torch.argmax(logits, dim=-1).item())
            predicted_label = id_to_label[predicted_id]

            all_predictions.append(predicted_label)
            all_probs.append(probs)

    return all_predictions, np.array(all_probs)
