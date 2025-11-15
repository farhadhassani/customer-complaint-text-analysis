"""Script for domain-adaptive pretraining on CFPB complaint narratives.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from cfpb_nlp.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    TEXT_COLUMN,
    TRANSFORMER_CONFIG,
)
from cfpb_nlp.data import load_processed_dataframe

try:
    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.error("transformers library required. Install with: pip install transformers torch")

from src.transformers_model.dataset import ComplaintDataset, create_data_collator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Domain-adaptive pretraining on CFPB narratives."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(PROCESSED_DIR / "complaints_processed.parquet"),
        help="Path to processed parquet file.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=TRANSFORMER_CONFIG.TRANSFORMER_BASE_MODEL_NAME,
        help="Base model name (e.g., distilbert-base-uncased).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200000,
        help="Maximum number of samples for pretraining.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODELS_DIR / "distilbert_cfpb_pretrained"),
        help="Directory to save pretrained model.",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=TRANSFORMER_CONFIG.pretrain_epochs,
        help="Number of pretraining epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRANSFORMER_CONFIG.pretrain_batch_size,
        help="Training batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=TRANSFORMER_CONFIG.pretrain_learning_rate,
        help="Learning rate for pretraining.",
    )
    return parser.parse_args()


def main() -> None:
    """Main pretraining function."""
    args = parse_arguments()

    if not TRANSFORMERS_AVAILABLE:
        logger.error("transformers library required. Install with: pip install transformers torch")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)
    if device == "cpu":
        logger.warning("CPU training will be slow. Consider using GPU.")

    logger.info("Loading data from %s", args.processed_data)
    df = load_processed_dataframe(Path(args.processed_data))

    texts = df[TEXT_COLUMN].dropna().tolist()

    if len(texts) > args.max_samples:
        import random
        random.seed(RANDOM_SEED)
        texts = random.sample(texts, args.max_samples)

    logger.info("Pretraining on %d complaint narratives", len(texts))

    logger.info("Loading base model: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForMaskedLM.from_pretrained(args.model_name)
    model.to(device)

    dataset = ComplaintDataset(
        texts=texts,
        labels=None,
        tokenizer=tokenizer,
        max_length=TRANSFORMER_CONFIG.max_length,
    )

    data_collator = create_data_collator(
        tokenizer,
        mlm=True,
        mlm_probability=TRANSFORMER_CONFIG.mlm_probability,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        save_steps=5000,
        save_total_limit=2,
        learning_rate=args.learning_rate,
        logging_steps=100,
        report_to="none",
        seed=RANDOM_SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    logger.info("Starting domain-adaptive pretraining...")
    logger.info("This may take a while (hours on CPU, minutes on GPU)...")

    trainer.train()

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    logger.info("Pretraining complete!")
    logger.info("Domain-adapted model saved to %s", output_dir)
    logger.info("Use this model path in train_transformer_model.py with --domain-adapted-model")


if __name__ == "__main__":
    main()

