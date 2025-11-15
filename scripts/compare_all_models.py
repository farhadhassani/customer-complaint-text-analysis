"""Compare all models (classical and transformer) on the same test set.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cfpb_nlp.config import MODELS_DIR, RESULTS_DIR, TRANSFORMER_CONFIG
from cfpb_nlp.data import load_processed_dataframe, train_test_split_data
from cfpb_nlp.features import load_vectorizer, transform_with_vectorizer
from src.models.compare import compare_models, mcnemar_test
from src.models.evaluate import compute_metrics, predict_labels
from src.models.model_loader import load_model, load_classical_model
from src.models.train_baseline import load_model as load_baseline_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def predict_with_transformer(
    texts: List[str],
    model,
    tokenizer,
    label_encoder,
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 8,
) -> np.ndarray:
    """Predict using a transformer model.

    Args:
        texts: List of input texts.
        model: Trained transformer model.
        tokenizer: Tokenizer.
        label_encoder: Label encoder.
        device: Device to run on.
        max_length: Maximum sequence length.
        batch_size: Batch size for inference.

    Returns:
        Array of predictions.
    """
    import torch

    predictions = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]

        inputs = tokenizer(
            batch_texts,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            batch_predictions = torch.argmax(probabilities, dim=1).cpu().numpy()

        if label_encoder is not None:
            batch_labels = label_encoder.inverse_transform(batch_predictions)
            predictions.extend(batch_labels)
        else:
            predictions.extend(batch_predictions)

    return np.array(predictions)


def compare_all_models(
    test_texts: List[str],
    test_labels: List[str],
    classical_model_path: Optional[Path] = None,
    classical_vectorizer_path: Optional[Path] = None,
    transformer_model_path: Optional[Path] = None,
    device: str = "cpu",
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Compare all models (classical and transformer) on the same test set.

    Args:
        test_texts: Test texts.
        test_labels: True test labels.
        classical_model_path: Path to classical model.
        classical_vectorizer_path: Path to classical vectorizer.
        transformer_model_path: Path to transformer model directory.
        device: Device for transformer models.
        output_dir: Directory to save results.

    Returns:
        DataFrame with comparison metrics.
    """
    results = []
    predictions = {}

    if classical_model_path and Path(classical_model_path).exists():
        logger.info("Evaluating classical model: %s", classical_model_path)
        try:
            model, vectorizer, _ = load_classical_model(
                Path(classical_model_path),
                Path(classical_vectorizer_path) if classical_vectorizer_path else None
            )

            if vectorizer is None:
                vectorizer_path = Path(classical_model_path).parent / "tfidf_vectorizer.joblib"
                if vectorizer_path.exists():
                    vectorizer = load_vectorizer(vectorizer_path)
                else:
                    logger.warning("Vectorizer not found. Skipping classical model.")

            if vectorizer is not None:
                from src.data.preprocess_text import preprocess_corpus

                processed = preprocess_corpus(test_texts)
                X_test = transform_with_vectorizer(processed, vectorizer)

                y_pred = predict_labels(model, X_test)
                y_pred_list = list(y_pred) if not isinstance(y_pred, list) else y_pred
                predictions["classical"] = y_pred_list

                test_labels_list = list(test_labels) if not isinstance(test_labels, list) else test_labels
                metrics = compute_metrics(test_labels_list, y_pred_list)

                results.append({
                    "model": "TF-IDF + Logistic Regression",
                    "model_type": "classical",
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "balanced_accuracy": metrics.get("balanced_accuracy", 0.0),
                    "macro_precision": metrics.get("macro_precision", 0.0),
                    "macro_recall": metrics.get("macro_recall", 0.0),
                })

                logger.info("Classical model: Accuracy=%.4f, Macro F1=%.4f",
                           metrics["accuracy"], metrics["macro_f1"])
        except Exception as e:
            logger.error("Error evaluating classical model: %s", e)

    if transformer_model_path and Path(transformer_model_path).exists():
        logger.info("Evaluating transformer model: %s", transformer_model_path)
        try:
            loaded = load_model(Path(transformer_model_path), None, "transformer", device)
            if loaded[-1] == "transformer":
                model, tokenizer, label_encoder, _ = loaded

                y_pred = predict_with_transformer(
                    test_texts, model, tokenizer, label_encoder, device=device
                )
                predictions["transformer"] = y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred)

                y_pred_list = y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred)
                metrics = compute_metrics(test_labels, y_pred_list)

                results.append({
                    "model": "DistilBERT (Fine-tuned)",
                    "model_type": "transformer",
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "balanced_accuracy": metrics.get("balanced_accuracy", 0.0),
                    "macro_precision": metrics.get("macro_precision", 0.0),
                    "macro_recall": metrics.get("macro_recall", 0.0),
                })

                logger.info("Transformer model: Accuracy=%.4f, Macro F1=%.4f",
                           metrics["accuracy"], metrics["macro_f1"])
        except Exception as e:
            logger.error("Error evaluating transformer model: %s", e)

    comparison_df = pd.DataFrame(results)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values("macro_f1", ascending=False)

    significance_results = {}
    if len(predictions) >= 2:
        model_names = list(predictions.keys())
        for i, model1_name in enumerate(model_names):
            for model2_name in model_names[i+1:]:
                pair_key = f"{model1_name}_vs_{model2_name}"
                try:
                    mcnemar_result = mcnemar_test(
                        test_labels,
                        predictions[model1_name],
                        predictions[model2_name],
                    )
                    significance_results[pair_key] = mcnemar_result
                    logger.info(
                        "McNemar test %s vs %s: p=%.4f (%s)",
                        model1_name,
                        model2_name,
                        mcnemar_result["p_value"],
                        mcnemar_result["interpretation"],
                    )
                except Exception as e:
                    logger.error("Error performing McNemar test: %s", e)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        comparison_path = output_dir / "model_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        logger.info("Saved comparison to %s", comparison_path)

        if significance_results:
            significance_path = output_dir / "significance_tests.json"
            with open(significance_path, "w") as f:
                json.dump(significance_results, f, indent=2)
            logger.info("Saved significance tests to %s", significance_path)

    return comparison_df


def main() -> None:
    """Main comparison function."""
    parser = argparse.ArgumentParser(
        description="Compare all models (classical and transformer) on the same test set."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/processed/complaints_processed.parquet",
        help="Path to processed data file.",
    )
    parser.add_argument(
        "--classical-model-path",
        type=str,
        default=None,
        help="Path to classical model (default: models/logistic_regression.joblib).",
    )
    parser.add_argument(
        "--classical-vectorizer-path",
        type=str,
        default=None,
        help="Path to classical vectorizer (default: auto-detect).",
    )
    parser.add_argument(
        "--transformer-model-path",
        type=str,
        default=None,
        help="Path to transformer model directory (default: models/cfpb_distilbert_product_model).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for transformer models (default: cpu).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save comparison results (default: results/model_comparison).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )

    args = parser.parse_args()

    if args.classical_model_path is None:
        args.classical_model_path = MODELS_DIR / "logistic_regression.joblib"

    if args.transformer_model_path is None:
        args.transformer_model_path = TRANSFORMER_CONFIG.DISTILBERT_MODEL_PATH

    if args.output_dir is None:
        args.output_dir = RESULTS_DIR / "model_comparison"

    logger.info("Loading data from %s", args.data_path)
    df = load_processed_dataframe(Path(args.data_path))

    _, X_test, _, y_test = train_test_split_data(
        df,
        test_size=args.test_size,
        random_state=args.random_seed,
    )

    logger.info("Test set: %d samples", len(X_test))

    if isinstance(X_test, pd.Series):
        test_texts = X_test.tolist()
    elif isinstance(X_test, pd.DataFrame):
        text_col = "text" if "text" in X_test.columns else "consumer_complaint_narrative"
        test_texts = X_test[text_col].tolist()
    else:
        test_texts = list(X_test)

    test_labels = y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test)

    comparison_df = compare_all_models(
        test_texts=test_texts,
        test_labels=test_labels,
        classical_model_path=Path(args.classical_model_path) if args.classical_model_path else None,
        classical_vectorizer_path=Path(args.classical_vectorizer_path) if args.classical_vectorizer_path else None,
        transformer_model_path=Path(args.transformer_model_path) if args.transformer_model_path else None,
        device=args.device,
        output_dir=Path(args.output_dir),
    )

    print("\n" + "="*80)
    print("Model Comparison Results")
    print("="*80)
    print(comparison_df.to_string(index=False))
    print("="*80)


if __name__ == "__main__":
    main()

