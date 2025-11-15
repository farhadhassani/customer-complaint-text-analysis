"""Unified prediction script for both classical and transformer models.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from cfpb_nlp.config import MODELS_DIR
from src.data.preprocess_text import preprocess_corpus
from cfpb_nlp.features import load_vectorizer, transform_with_vectorizer
from src.models.model_loader import load_model, get_model_metadata

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def predict_classical(
    texts: List[str],
    model,
    vectorizer,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict using a classical model.

    Args:
        texts: List of input texts.
        model: Trained classical model.
        vectorizer: Fitted vectorizer.

    Returns:
        Tuple of (predictions, probabilities).
    """
    processed = preprocess_corpus(texts)

    features = transform_with_vectorizer(processed, vectorizer)

    predictions = model.predict(features)

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)

    return predictions, probabilities


def predict_transformer(
    texts: List[str],
    model,
    tokenizer,
    label_encoder,
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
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
        Tuple of (predictions, probabilities).
    """
    import torch

    predictions = []
    all_probas = []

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

        all_probas.append(probabilities.cpu().numpy())

    predictions = np.array(predictions)
    probabilities = np.vstack(all_probas) if all_probas else None

    return predictions, probabilities


def predict_single_text(
    text: str,
    model_path: Union[str, Path],
    vectorizer_path: Optional[Union[str, Path]] = None,
    model_type: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[str, Dict[str, float]]:
    """Predict label and probabilities for a single text.

    Args:
        text: Input text string.
        model_path: Path to model file or directory.
        vectorizer_path: Optional path to vectorizer (for classical models).
        model_type: Optional model type ('classical' or 'transformer'). Auto-detects if None.
        device: Device for transformer models ('cpu' or 'cuda'). Auto-detects if None.

    Returns:
        Tuple of (predicted_label, probability_dict).
    """
    loaded = load_model(model_path, vectorizer_path, model_type, device)

    if loaded[-1] == "classical":
        model, vectorizer, _ = loaded
        predictions, probabilities = predict_classical([text], model, vectorizer)
        predicted_label = predictions[0]

        prob_dict = {}
        if probabilities is not None:
            if hasattr(model, "classes_"):
                classes = model.classes_
                prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probabilities[0])}

    else:
        model, tokenizer, label_encoder, _ = loaded
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        predictions, probabilities = predict_transformer(
            [text], model, tokenizer, label_encoder, device=device
        )
        predicted_label = predictions[0]

        prob_dict = {}
        if probabilities is not None and label_encoder is not None:
            classes = label_encoder.classes_
            prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probabilities[0])}

    return predicted_label, prob_dict


def main() -> None:
    """Main prediction function."""
    parser = argparse.ArgumentParser(
        description="Make predictions with classical or transformer models."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model file (classical) or directory (transformer).",
    )
    parser.add_argument(
        "--vectorizer-path",
        type=str,
        default=None,
        help="Path to the fitted vectorizer file (for classical models). Auto-detected if not provided.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["classical", "transformer"],
        default=None,
        help="Model type. Auto-detected if not provided.",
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
        default=None,
        help="Path to save predictions (CSV). If not provided, prints to stdout.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Treat input as a CSV file path instead of single text.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default=None,
        help="Device for transformer models. Auto-detects if not provided.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum sequence length for transformer models (default: 256).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for transformer models (default: 8).",
    )

    args = parser.parse_args()

    model_path = Path(args.model_path)
    try:
        metadata = get_model_metadata(model_path)
        logger.info("Model type: %s", metadata.get("model_type", "unknown"))
        if metadata.get("num_classes"):
            logger.info("Number of classes: %d", metadata["num_classes"])
    except Exception as e:
        logger.warning("Could not load model metadata: %s", e)

    if args.batch:
        logger.info("Loading input CSV from %s", args.input)
        df = pd.read_csv(args.input)

        if "text" not in df.columns:
            raise ValueError("CSV must contain a 'text' column")

        loaded = load_model(args.model_path, args.vectorizer_path, args.model_type, args.device)

        predictions = []
        probabilities_list = []

        if loaded[-1] == "classical":
            model, vectorizer, _ = loaded
            batch_predictions, batch_probas = predict_classical(df["text"].tolist(), model, vectorizer)
            predictions = batch_predictions.tolist() if hasattr(batch_predictions, 'tolist') else list(batch_predictions)
            if batch_probas is not None:
                if hasattr(model, "classes_"):
                    classes = model.classes_
                    for proba in batch_probas:
                        prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, proba)}
                        probabilities_list.append(prob_dict)
                else:
                    probabilities_list = [{}] * len(predictions)
            else:
                probabilities_list = [{}] * len(predictions)

        else:
            model, tokenizer, label_encoder, _ = loaded
            if args.device is None:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = args.device

            batch_predictions, batch_probas = predict_transformer(
                df["text"].tolist(),
                model,
                tokenizer,
                label_encoder,
                device=device,
                max_length=args.max_length,
                batch_size=args.batch_size,
            )
            predictions = batch_predictions.tolist() if hasattr(batch_predictions, 'tolist') else list(batch_predictions)
            if batch_probas is not None and label_encoder is not None:
                classes = label_encoder.classes_
                for proba in batch_probas:
                    prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, proba)}
                    probabilities_list.append(prob_dict)
            else:
                probabilities_list = [{}] * len(predictions)

        df["predicted_label"] = predictions
        df["probabilities"] = probabilities_list

        if args.output:
            df.to_csv(args.output, index=False)
            logger.info("Saved predictions to %s", args.output)
        else:
            print(df.to_string())

    else:
        predicted_label, probabilities = predict_single_text(
            args.input,
            args.model_path,
            args.vectorizer_path,
            args.model_type,
            args.device,
        )

        result = {
            "predicted_label": predicted_label,
            "probabilities": probabilities,
        }

        if args.output:
            df = pd.DataFrame([result])
            df.to_csv(args.output, index=False)
            logger.info("Saved prediction to %s", args.output)
        else:
            print(f"Predicted label: {predicted_label}")
            if probabilities:
                print("Probabilities:")
                for cls, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                    print(f"  {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()

