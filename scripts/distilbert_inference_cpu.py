"""
Author: Farhad Hassani
DistilBERT Inference Script (CPU-ready)
========================================

This script loads a fine-tuned DistilBERT model and runs inference on complaint texts.
It works on CPU and doesn't require GPU.

Usage:
    python distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model
    python distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --text "Your complaint text here"
    python distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --file complaints.txt

Author: NLP + ML Scientist
Date: 2025
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_model(model_path: str, device: str = "cpu"):
    """
    Load the fine-tuned DistilBERT model, tokenizer, and label encoder.

    Args:
        model_path: Path to the directory containing the saved model
        device: Device to load the model on ('cpu' or 'cuda')

    Returns:
        model: Loaded transformer model
        tokenizer: Loaded tokenizer
        label_encoder: Loaded label encoder
        metadata: Model metadata dictionary
    """
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    print(f"Loading model from: {model_path}")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    print("✓ Tokenizer loaded")

    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    print("✓ Model loaded and moved to device")

    label_encoder_path = model_path / "label_encoder.pkl"
    if not label_encoder_path.exists():
        raise FileNotFoundError(f"Label encoder not found: {label_encoder_path}")

    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    print(f"✓ Label encoder loaded ({len(label_encoder.classes_)} classes)")

    metadata_path = model_path / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        print("✓ Metadata loaded")
        print(f"  Model: {metadata.get('model_name', 'Unknown')}")
        print(f"  Accuracy: {metadata.get('eval_accuracy', 0):.4f}")
        print(f"  Macro F1: {metadata.get('eval_macro_f1', 0):.4f}")
    else:
        print("⚠ Warning: Metadata file not found")

    return model, tokenizer, label_encoder, metadata


def predict_product(
    complaint_text: str,
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    label_encoder,
    device: str = "cpu",
    max_length: int = 256,
    top_k: int = 3
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """
    Predict product category for a complaint text.

    Args:
        complaint_text: The complaint narrative text
        model: Loaded transformer model
        tokenizer: Loaded tokenizer
        label_encoder: Loaded label encoder
        device: Device to run inference on ('cpu' or 'cuda')
        max_length: Maximum sequence length
        top_k: Number of top predictions to return

    Returns:
        predicted_label: Product category string
        confidence: Prediction confidence score
        top_k_predictions: List of (label, probability) tuples for top k predictions
    """
    inputs = tokenizer(
        complaint_text,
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

    predicted_idx = torch.argmax(probabilities, dim=-1).item()
    predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
    confidence = probabilities[0][predicted_idx].item()

    top_k = min(top_k, len(label_encoder.classes_))
    top_k_probs, top_k_indices = torch.topk(probabilities[0], top_k)
    top_k_labels = label_encoder.inverse_transform(top_k_indices.cpu().numpy())
    top_k_predictions = [
        (label, prob.item())
        for label, prob in zip(top_k_labels, top_k_probs)
    ]

    return predicted_label, confidence, top_k_predictions


def predict_batch(
    complaint_texts: List[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    label_encoder,
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 8,
    top_k: int = 3
) -> List[Tuple[str, float, List[Tuple[str, float]]]]:
    """
    Predict product categories for a batch of complaint texts.

    Args:
        complaint_texts: List of complaint narrative texts
        model: Loaded transformer model
        tokenizer: Loaded tokenizer
        label_encoder: Loaded label encoder
        device: Device to run inference on ('cpu' or 'cuda')
        max_length: Maximum sequence length
        batch_size: Batch size for inference
        top_k: Number of top predictions to return

    Returns:
        List of (predicted_label, confidence, top_k_predictions) tuples
    """
    results = []

    for i in range(0, len(complaint_texts), batch_size):
        batch_texts = complaint_texts[i:i + batch_size]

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

        for prob in probabilities:
            predicted_idx = torch.argmax(prob).item()
            predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
            confidence = prob[predicted_idx].item()

            top_k_actual = min(top_k, len(label_encoder.classes_))
            top_k_probs, top_k_indices = torch.topk(prob, top_k_actual)
            top_k_labels = label_encoder.inverse_transform(top_k_indices.cpu().numpy())
            top_k_predictions = [
                (label, prob_val.item())
                for label, prob_val in zip(top_k_labels, top_k_probs)
            ]

            results.append((predicted_label, confidence, top_k_predictions))

    return results


def main():
    """Main function to run inference."""
    parser = argparse.ArgumentParser(
        description="Run DistilBERT inference on complaint texts (CPU-ready)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./models/cfpb_distilbert_product_model",
        help="Path to the directory containing the saved model (default: ./models/cfpb_distilbert_product_model)"
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single complaint text to predict"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a file containing complaint texts (one per line)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on (default: cpu)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=256,
        help="Maximum sequence length (default: 256)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="Number of top predictions to return (default: 3)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for batch inference (default: 8)"
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Run inference on example complaints"
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠ Warning: CUDA not available. Using CPU instead.")
        args.device = "cpu"

    device = torch.device(args.device)
    print(f"\n{'='*80}")
    print("DistilBERT Inference Script (CPU-ready)")
    print(f"{'='*80}\n")

    try:
        model, tokenizer, label_encoder, metadata = load_model(args.model_path, device)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)

    complaint_texts = []

    if args.text:
        complaint_texts = [args.text]
    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"❌ Error: File not found: {file_path}")
            sys.exit(1)
        with open(file_path, "r", encoding="utf-8") as f:
            complaint_texts = [line.strip() for line in f if line.strip()]
        print(f"✓ Loaded {len(complaint_texts)} complaints from file")
    elif args.examples:
        complaint_texts = [
            "I applied for a mortgage modification in March 2023 due to financial hardship. "
            "The bank repeatedly lost my documents and delayed processing for over 6 months. "
            "Eventually, they foreclosed on my property in September 2023.",

            "I have been a customer with this credit card company for 10 years with excellent "
            "payment history. Last month, they increased my APR from 12.99% to 28.99% without "
            "any notice or explanation.",

            "A debt collection agency has been calling me multiple times per day about a debt "
            "I don't owe. When I requested validation of the debt in writing, they refused to "
            "provide documentation. They've also threatened to garnish my wages.",

            "I took out a payday loan for $500 in February 2023. The lender charged me $150 "
            "in fees, which is an APR of over 400%. When I couldn't repay on time, they began "
            "harassing me with multiple calls per day.",

            "I pulled my credit report and found several errors that are severely impacting "
            "my credit score. There are accounts listed that I never opened, and multiple "
            "late payments reported that I actually paid on time."
        ]
        print(f"✓ Using {len(complaint_texts)} example complaints")
    else:
        print("❌ Error: Please provide either --text, --file, or --examples")
        parser.print_help()
        sys.exit(1)

    print(f"\n{'='*80}")
    print("Running Inference")
    print(f"{'='*80}\n")

    if len(complaint_texts) == 1:
        complaint_text = complaint_texts[0]
        predicted_label, confidence, top_k = predict_product(
            complaint_text,
            model,
            tokenizer,
            label_encoder,
            device,
            args.max_length,
            args.top_k
        )

        print(f"Complaint:")
        print(f"  {complaint_text[:200]}...")
        print(f"\nPrediction:")
        print(f"  Product: {predicted_label}")
        print(f"  Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        print(f"\nTop {args.top_k} Predictions:")
        for i, (label, prob) in enumerate(top_k, 1):
            print(f"  {i}. {label}: {prob:.4f} ({prob*100:.2f}%)")
    else:
        results = predict_batch(
            complaint_texts,
            model,
            tokenizer,
            label_encoder,
            device,
            args.max_length,
            args.batch_size,
            args.top_k
        )

        for i, (complaint_text, (predicted_label, confidence, top_k)) in enumerate(zip(complaint_texts, results), 1):
            print(f"\n{'='*80}")
            print(f"Complaint {i}/{len(complaint_texts)}")
            print(f"{'='*80}")
            print(f"Text: {complaint_text[:150]}...")
            print(f"\nPrediction:")
            print(f"  Product: {predicted_label}")
            print(f"  Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            print(f"\nTop {args.top_k} Predictions:")
            for j, (label, prob) in enumerate(top_k, 1):
                print(f"  {j}. {label}: {prob:.4f} ({prob*100:.2f}%)")

    print(f"\n{'='*80}")
    print("Inference Complete")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
