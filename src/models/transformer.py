"""Transformer-based models for CFPB complaint classification.
Author: Farhad Hassani

This module implements domain-adapted transformers (DistilBERT/RoBERTa) with:
- Optional domain-adaptive pretraining (continued MLM on CFPB narratives)
- Supervised fine-tuning for product classification
- Comparison utilities against TF-IDF baselines
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

try:
    from transformers import (
        AutoModel,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning(
        "transformers library not available. Install with: pip install transformers torch"
    )

logger = logging.getLogger(__name__)


class ComplaintDataset(Dataset):
    """PyTorch Dataset for complaint narratives."""

    def __init__(self, texts: List[str], labels: Optional[List[str]] = None, tokenizer=None, max_length: int = 512):
        """Initialize dataset.

        Args:
            texts: List of complaint narratives.
            labels: Optional list of product labels (for classification).
            tokenizer: HuggingFace tokenizer.
            max_length: Maximum sequence length.
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_classification = labels is not None

        if self.is_classification:
            self.label_to_id = {label: idx for idx, label in enumerate(sorted(set(labels)))}
            self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict:
        text = str(self.texts[idx])

        if self.tokenizer is None:
            raise ValueError("Tokenizer must be provided")

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        result = {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
        }

        if self.is_classification and self.labels is not None:
            result["labels"] = torch.tensor(self.label_to_id[self.labels[idx]], dtype=torch.long)

        return result


def load_pretrained_encoder(model_name: str = "distilbert-base-uncased", device: Optional[str] = None):
    """Load a pretrained transformer encoder.

    Args:
        model_name: HuggingFace model identifier (e.g., "distilbert-base-uncased", "roberta-base").
        device: Device to load model on ("cuda" or "cpu"). If None, auto-detects.

    Returns:
        Tuple of (model, tokenizer).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading pretrained model: %s on device: %s", model_name, device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)

    return model, tokenizer


def domain_adaptive_pretraining(
    texts: List[str],
    output_dir: Path,
    model_name: str = "distilbert-base-uncased",
    num_epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 512,
    learning_rate: float = 5e-5,
    device: Optional[str] = None,
) -> Tuple[AutoModelForMaskedLM, AutoTokenizer]:
    """Perform domain-adaptive pretraining via masked language modeling.

    Continues training the transformer on CFPB complaint narratives to internalize
    domain-specific vocabulary (e.g., "charge-off", "forbearance", "mortgage modification").

    Args:
        texts: List of complaint narratives for pretraining.
        model_name: Base model identifier.
        output_dir: Directory to save the domain-adapted model.
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        max_length: Maximum sequence length.
        learning_rate: Learning rate for pretraining.
        device: Device to train on.

    Returns:
        Tuple of (domain-adapted model, tokenizer).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Starting domain-adaptive pretraining on %d texts", len(texts))
    logger.info("This may take a while...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.to(device)

    dataset = ComplaintDataset(texts, labels=None, tokenizer=tokenizer, max_length=max_length)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        save_steps=1000,
        save_total_limit=2,
        learning_rate=learning_rate,
        logging_steps=100,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )

    trainer.train()

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    logger.info("Domain-adaptive pretraining complete. Model saved to %s", output_dir)

    return model, tokenizer


def fine_tune_transformer(
    texts: List[str],
    labels: List[str],
    output_dir: Path,
    model_name: str = "distilbert-base-uncased",
    domain_adapted_model_path: Optional[Path] = None,
    num_epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 512,
    learning_rate: float = 2e-5,
    train_size: float = 0.8,
    random_seed: int = 42,
    device: Optional[str] = None,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, Dict[str, List[str]]]:
    """Fine-tune transformer for product classification.

    Args:
        texts: List of complaint narratives.
        labels: List of product labels.
        model_name: Base model identifier (used if domain_adapted_model_path is None).
        domain_adapted_model_path: Optional path to domain-adapted model.
        output_dir: Directory to save fine-tuned model.
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        max_length: Maximum sequence length.
        learning_rate: Learning rate for fine-tuning.
        train_size: Fraction of data for training.
        random_seed: Random seed for train/test split.
        device: Device to train on.

    Returns:
        Tuple of (fine-tuned model, tokenizer, label mappings).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Fine-tuning transformer for classification on %d samples", len(texts))

    if domain_adapted_model_path and Path(domain_adapted_model_path).exists():
        logger.info("Loading domain-adapted model from %s", domain_adapted_model_path)
        tokenizer = AutoTokenizer.from_pretrained(domain_adapted_model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            domain_adapted_model_path,
            num_labels=len(set(labels)),
        )
    else:
        logger.info("Using base model: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(set(labels)),
        )

    model.to(device)

    label_to_id = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    from sklearn.model_selection import train_test_split

    texts_train, texts_test, labels_train, labels_test = train_test_split(
        texts, labels, test_size=1 - train_size, random_state=random_seed, stratify=labels
    )

    train_dataset = ComplaintDataset(texts_train, labels_train, tokenizer, max_length)
    eval_dataset = ComplaintDataset(texts_test, labels_test, tokenizer, max_length)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="none",
    )

    model.config.label2id = label_to_id
    model.config.id2label = id_to_label

    def compute_metrics(eval_pred):
        """Compute metrics for transformer training."""
        from sklearn.metrics import accuracy_score, f1_score

        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1": float(f1_score(labels, predictions, average="weighted")),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    import json
    label_mappings_path = output_dir / "label_mappings.json"
    with open(label_mappings_path, "w") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, f, indent=2)

    logger.info("Fine-tuning complete. Model saved to %s", output_dir)

    return model, tokenizer, {"label_to_id": label_to_id, "id_to_label": id_to_label}


class TransformerClassifier(BaseEstimator):
    """Scikit-learn compatible wrapper for fine-tuned transformer."""

    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Optional[Path] = None,
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        """Initialize transformer classifier.

        Args:
            model_path: Path to fine-tuned model.
            tokenizer_path: Optional path to tokenizer (defaults to model_path).
            max_length: Maximum sequence length.
            batch_size: Batch size for inference.
            device: Device to run on.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required")

        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path else self.model_path
        self.max_length = max_length
        self.batch_size = batch_size

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = None
        self.tokenizer = None
        self.label_mappings = None

    def _load_model(self):
        """Lazy load model and tokenizer."""
        if self.model is None:
            import json

            logger.info("Loading transformer model from %s", self.model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()

            label_mappings_path = self.model_path / "label_mappings.json"
            if label_mappings_path.exists():
                with open(label_mappings_path) as f:
                    self.label_mappings = json.load(f)
            else:
                logger.warning("Label mappings not found. Predictions will be class indices.")

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict product labels.

        Args:
            texts: List of complaint narratives.

        Returns:
            Array of predicted labels.
        """
        self._load_model()

        predictions = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

            encodings = {k: v.to(self.device) for k, v in encodings.items()}

            with torch.no_grad():
                outputs = self.model(**encodings)
                batch_predictions = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            if self.label_mappings:
                id_to_label = self.label_mappings["id_to_label"]
                batch_predictions = [id_to_label[str(int(pred))] for pred in batch_predictions]

            predictions.extend(batch_predictions)

        return np.array(predictions)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict product label probabilities.

        Args:
            texts: List of complaint narratives.

        Returns:
            Array of probability distributions (n_samples, n_classes).
        """
        self._load_model()

        all_probas = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

            encodings = {k: v.to(self.device) for k, v in encodings.items()}

            with torch.no_grad():
                outputs = self.model(**encodings)
                probas = torch.softmax(outputs.logits, dim=1).cpu().numpy()

            all_probas.append(probas)

        return np.vstack(all_probas)

    def fit(self, X, y):
        """Scikit-learn compatibility (no-op, model is already trained)."""
        return self


def compare_transformer_vs_baseline(
    texts: List[str],
    labels: List[str],
    transformer_model_path: Path,
    baseline_model,
    baseline_vectorizer,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> Dict[str, Dict]:
    """Compare transformer model vs TF-IDF baseline.

    Args:
        texts: List of complaint narratives.
        labels: List of product labels.
        transformer_model_path: Path to fine-tuned transformer model.
        baseline_model: Trained baseline model (e.g., Logistic Regression).
        baseline_vectorizer: Fitted TF-IDF vectorizer.
        test_size: Fraction for test set.
        random_seed: Random seed for splitting.

    Returns:
        Dictionary with comparison metrics for both models.
    """
    from sklearn.model_selection import train_test_split
    from src.models.evaluate import compute_metrics

    texts_train, texts_test, labels_train, labels_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_seed, stratify=labels
    )

    transformer = TransformerClassifier(transformer_model_path)

    from src.features.vectorize import transform_with_vectorizer
    X_test_baseline = transform_with_vectorizer(texts_test, baseline_vectorizer)
    baseline_pred = baseline_model.predict(X_test_baseline)
    baseline_metrics = compute_metrics(labels_test, baseline_pred)

    transformer_pred = transformer.predict(texts_test)
    transformer_metrics = compute_metrics(labels_test, transformer_pred)

    return {
        "baseline": baseline_metrics,
        "transformer": transformer_metrics,
    }

