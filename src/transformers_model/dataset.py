"""PyTorch datasets and data collators for complaint texts.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

try:
    from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    PreTrainedTokenizer = None
    logging.warning("transformers not available. Install with: pip install transformers torch")

logger = logging.getLogger(__name__)


class ComplaintDataset(Dataset):
    """PyTorch Dataset for complaint narratives with optional labels.

    Supports both:
    - Unsupervised learning (MLM): texts only, no labels
    - Supervised learning (classification): texts + product labels
    """

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[str]] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        max_length: int = 512,
    ):
        """Initialize dataset.

        Args:
            texts: List of complaint narratives.
            labels: Optional list of product labels (for classification).
            tokenizer: HuggingFace tokenizer. Required for __getitem__.
            max_length: Maximum sequence length for tokenization.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required. Install with: pip install transformers torch")

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_classification = labels is not None

        if self.is_classification:
            if len(texts) != len(labels):
                raise ValueError(f"Texts ({len(texts)}) and labels ({len(labels)}) must have same length")

            unique_labels = sorted(set(labels))
            self.label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
            self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
            self.num_labels = len(unique_labels)
            logger.info("Classification dataset: %d samples, %d classes", len(texts), self.num_labels)
        else:
            logger.info("Unsupervised dataset: %d samples", len(texts))

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with tokenized inputs and optional labels.
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer must be set before accessing dataset items")

        text = str(self.texts[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        result = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        if self.is_classification and self.labels is not None:
            label_id = self.label_to_id[self.labels[idx]]
            result["labels"] = torch.tensor(label_id, dtype=torch.long)

        return result

    def get_label_mappings(self) -> Dict[str, Dict[str, int]]:
        """Get label to ID and ID to label mappings.

        Returns:
            Dictionary with 'label_to_id' and 'id_to_label' mappings.
        """
        if not self.is_classification:
            return {}
        return {
            "label_to_id": self.label_to_id,
            "id_to_label": self.id_to_label,
        }


def create_data_collator(
    tokenizer: PreTrainedTokenizer,
    mlm: bool = False,
    mlm_probability: float = 0.15,
):
    """Create data collator for training.

    Args:
        tokenizer: HuggingFace tokenizer.
        mlm: Whether to use masked language modeling (for pretraining).
        mlm_probability: Probability of masking tokens for MLM.

    Returns:
        Data collator instance.
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library required")

    if mlm:
        return DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=mlm_probability,
        )
    else:
        from transformers import DataCollatorWithPadding
        return DataCollatorWithPadding(tokenizer=tokenizer)

