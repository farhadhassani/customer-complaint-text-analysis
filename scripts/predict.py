"""Script for making predictions with a trained model.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cfpb_nlp.config import MODELS_DIR
from src.data.preprocess_text import preprocess_corpus
from cfpb_nlp.features import load_vectorizer, transform_with_vectorizer
from src.models.train_baseline import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Make predictions with a trained model.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(MODELS_DIR / "logistic_regression.joblib"),
        help="Path to the trained model file.",
    )
    parser.add_argument(
        "--vectorizer-path",
        type=str,
        default=str(MODELS_DIR / "tfidf_vectorizer.joblib"),
        help="Path to the fitted vectorizer file.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input text or path to CSV file with 'text' column.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save predictions (CSV). If not provided, prints to stdout.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Treat input as a CSV file path instead of single text.",
    )
    return parser.parse_args()


def predict_single_text(
    text: str,
    model,
    vectorizer,
) -> tuple[str, dict[str, float]]:
    """Predict label and probabilities for a single text.

    Args:
        text: Input text string.
        model: Trained model with predict and predict_proba methods.
        vectorizer: Fitted vectorizer.

    Returns:
        Tuple of (predicted_label, probability_dict).
    """
    processed = preprocess_corpus([text])
    if not processed or not processed[0].strip():
        logger.warning("Text resulted in empty string after preprocessing")
        processed = [""]

    features = transform_with_vectorizer(processed, vectorizer)

    label = model.predict(features)[0]

    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        classes = model.classes_
        probabilities = {str(cls): float(prob) for cls, prob in zip(classes, proba)}

    return label, probabilities


def main() -> None:
    """Main prediction function."""
    args = parse_arguments()

    logger.info("Loading model from %s", args.model_path)
    model = load_model(Path(args.model_path))

    logger.info("Loading vectorizer from %s", args.vectorizer_path)
    vectorizer = load_vectorizer(Path(args.vectorizer_path))

    if args.batch:
        logger.info("Loading input CSV from %s", args.input)
        df = pd.read_csv(args.input)

        if "text" not in df.columns:
            raise ValueError("CSV must contain a 'text' column")

        predictions = []
        probabilities_list = []

        for idx, text in enumerate(df["text"]):
            if pd.isna(text):
                predictions.append(None)
                probabilities_list.append({})
                continue

            label, probabilities = predict_single_text(str(text), model, vectorizer)
            predictions.append(label)
            probabilities_list.append(probabilities)

            if (idx + 1) % 100 == 0:
                logger.info("Processed %d texts", idx + 1)

        df["predicted_label"] = predictions
        df["probabilities"] = probabilities_list

        if args.output:
            df.to_csv(args.output, index=False)
            logger.info("Saved predictions to %s", args.output)
        else:
            print(df.to_string())
    else:
        label, probabilities = predict_single_text(args.input, model, vectorizer)

        result = {
            "predicted_label": label,
            "probabilities": probabilities,
        }

        if args.output:
            df = pd.DataFrame([result])
            df.to_csv(args.output, index=False)
            logger.info("Saved prediction to %s", args.output)
        else:
            print(f"Predicted label: {label}")
            if probabilities:
                print("Probabilities:")
                for cls, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()

