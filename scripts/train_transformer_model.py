"""Script to train and evaluate transformer model for CFPB complaint classification.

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
    RESULTS_DIR,
    TARGET_COLUMN,
    TEXT_COLUMN,
    TEST_SIZE,
    TRANSFORMER_CONFIG,
)
from cfpb_nlp.data import load_processed_dataframe, train_test_split_data

try:
    from cfpb_nlp.models.transformer import (
        evaluate_transformer_model,
        plot_transformer_confusion_matrix,
        save_transformer_metrics,
        train_transformer_classifier,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.error("transformers_model package not available")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train transformer model for CFPB complaint classification."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(PROCESSED_DIR / "complaints_processed.parquet"),
        help="Path to processed parquet file.",
    )
    parser.add_argument(
        "--domain-adapted-model",
        type=str,
        default=None,
        help="Path to domain-adapted model (if USE_DOMAIN_ADAPTIVE_PRETRAINING=True).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=TRANSFORMER_CONFIG.TRANSFORMER_BASE_MODEL_NAME,
        help="Base model name if not using domain-adapted model.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODELS_DIR / "transformer_model"),
        help="Directory to save trained model.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory to save results.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Fraction of data for test set.",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=TRANSFORMER_CONFIG.num_epochs,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRANSFORMER_CONFIG.batch_size,
        help="Training batch size.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to use (for faster training/testing).",
    )
    return parser.parse_args()


def main() -> None:
    """Main training and evaluation function."""
    args = parse_arguments()

    if not TRANSFORMERS_AVAILABLE:
        logger.error("Transformer models not available. Install transformers and torch.")
        return

    device = TRANSFORMER_CONFIG.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Using device: %s", device)
    if device == "cpu":
        logger.warning("CPU training will be slow. Consider using GPU.")

    logger.info("Loading data from %s", args.processed_data)
    df = load_processed_dataframe(Path(args.processed_data))

    if args.max_samples and len(df) > args.max_samples:
        logger.info("Limiting to %d samples", args.max_samples)
        df = df.sample(n=args.max_samples, random_state=RANDOM_SEED)

    X_train, X_test, y_train, y_test = train_test_split_data(
        df,
        test_size=args.test_size,
        random_state=RANDOM_SEED,
    )

    logger.info("Training set: %d samples", len(X_train))
    logger.info("Test set: %d samples", len(X_test))

    if TRANSFORMER_CONFIG.USE_DOMAIN_ADAPTIVE_PRETRAINING or args.domain_adapted_model:
        model_path = args.domain_adapted_model or str(MODELS_DIR / "distilbert_cfpb_pretrained")
        logger.info("Using domain-adapted model: %s", model_path)
        model_name_or_path = model_path
    else:
        model_name_or_path = args.model_name
        logger.info("Using base model: %s", model_name_or_path)

    logger.info("="*80)
    logger.info("TRAINING TRANSFORMER MODEL")
    logger.info("="*80)

    output_dir = Path(args.output_dir)
    model, tokenizer, label_mappings = train_transformer_classifier(
        texts_train=X_train.tolist(),
        labels_train=y_train.tolist(),
        texts_val=None,
        labels_val=None,
        model_name_or_path=model_name_or_path,
        output_dir=output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=TRANSFORMER_CONFIG.learning_rate,
        max_length=TRANSFORMER_CONFIG.max_length,
        early_stopping_patience=TRANSFORMER_CONFIG.early_stopping_patience,
        device=device,
        random_seed=RANDOM_SEED,
    )

    logger.info("\n" + "="*80)
    logger.info("EVALUATING ON TEST SET")
    logger.info("="*80)

    metrics = evaluate_transformer_model(
        model=model,
        tokenizer=tokenizer,
        texts=X_test.tolist(),
        labels=y_test.tolist(),
        label_mappings=label_mappings,
        batch_size=args.batch_size,
        max_length=TRANSFORMER_CONFIG.max_length,
        device=device,
    )

    logger.info("\nTest Set Metrics:")
    logger.info("  Accuracy: %.4f", metrics["accuracy"])
    logger.info("  Macro F1: %.4f", metrics["macro_f1"])
    logger.info("  Weighted F1: %.4f", metrics["weighted_f1"])
    logger.info("  Micro F1: %.4f", metrics.get("micro_f1", 0.0))
    logger.info("  Balanced Accuracy: %.4f", metrics.get("balanced_accuracy", 0.0))

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = save_transformer_metrics(metrics, results_dir / "transformer_metrics.json")
    logger.info("Saved metrics to %s", metrics_path)

    from src.models.evaluate import predict_labels
    from src.transformers_model.evaluate_transformer import evaluate_transformer_model

    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(0, len(X_test), args.batch_size):
            batch_texts = X_test.tolist()[i : i + args.batch_size]
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=TRANSFORMER_CONFIG.max_length,
                return_tensors="pt",
            )
            encodings = {k: v.to(device) for k, v in encodings.items()}
            outputs = model(**encodings)
            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            id_to_label = label_mappings["id_to_label"]
            batch_labels = [id_to_label[str(int(pred))] for pred in batch_preds]
            predictions.extend(batch_labels)

    plot_transformer_confusion_matrix(
        y_true=y_test.tolist(),
        y_pred=predictions,
        labels=sorted(set(y_test)),
        save_path=results_dir / "transformer_confusion_matrix.png",
        title="Transformer Model - Confusion Matrix",
    )

    logger.info("Saved confusion matrix to %s", results_dir / "transformer_confusion_matrix.png")
    logger.info("\n" + "="*80)
    logger.info("Training and evaluation complete!")
    logger.info("="*80)


if __name__ == "__main__":
    main()

