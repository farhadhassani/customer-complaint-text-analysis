"""Test Case Analysis: Use Trained Models on Test Cases.

This script tests both TF-IDF + Logistic Regression and DistilBERT models
on the provided test cases to see how they perform in practice.

Author: Farhad Hassani

Usage:
    python scripts/test_case_analysis.py
"""

import sys
import pickle
import json
from pathlib import Path
from typing import List, Tuple, Dict

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from cfpb_nlp.config import MODELS_DIR, BASE_DIR
from src.models.train_baseline import load_model
from cfpb_nlp.features import load_vectorizer, transform_with_vectorizer
from src.data.preprocess_text import preprocess_corpus, TextPreprocessor


TEST_CASES = [
    {
        "id": 1,
        "name": "Credit Reporting",
        "text": "I have been trying to dispute an error on my credit report. The credit bureau has not responded to my dispute and the error is still showing on my report.",
        "expected": "Credit reporting, credit repair services, or other personal consumer reports",
        "key_words": ["credit report", "dispute", "error", "credit bureau"],
    },
    {
        "id": 2,
        "name": "Mortgage",
        "text": "My mortgage company has been charging me late fees even though I have been making payments on time. The mortgage company refuses to fix this error.",
        "expected": "Mortgage",
        "key_words": ["mortgage", "mortgage company", "late fees", "payments"],
    },
    {
        "id": 3,
        "name": "Credit Card",
        "text": "I applied for a credit card but was denied due to my credit score. The credit card company did not explain why my application was rejected.",
        "expected": "Credit card or prepaid card",
        "key_words": ["credit card", "applied", "denied", "credit score"],
    },
    {
        "id": 4,
        "name": "Bank Account",
        "text": "I have a checking account with this bank and they charged me overdraft fees without providing overdraft protection. The bank refuses to refund these fees.",
        "expected": "Checking or savings account",
        "key_words": ["checking account", "bank", "overdraft fees", "overdraft protection"],
    },
    {
        "id": 5,
        "name": "Debt Collection",
        "text": "A debt collector has been calling me multiple times per day about a debt I don't owe. They are harassing me and threatening to garnish my wages.",
        "expected": "Debt collection",
        "key_words": ["debt collector", "debt", "harassing", "calling"],
    },
    {
        "id": 6,
        "name": "Payday Loan",
        "text": "I took out a payday loan and the interest rate is extremely high. The payday loan company charged me fees that were not disclosed when I took out the loan.",
        "expected": "Payday loan, title loan, or personal loan",
        "key_words": ["payday loan", "interest rate", "high"],
    },
]


def load_tfidf_model():
    """Load TF-IDF + Logistic Regression model."""
    print("Loading TF-IDF + Logistic Regression model...")

    model_path = MODELS_DIR / "logistic_regression.joblib"
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")

    model = load_model(model_path)
    vectorizer = load_vectorizer(vectorizer_path)

    print(f"[OK] TF-IDF model loaded")
    print(f"  Model: Logistic Regression")
    print(f"  Classes: {len(model.classes_)}")

    return model, vectorizer


def load_distilbert_model():
    """Load DistilBERT model."""
    print("Loading DistilBERT model...")

    model_path = BASE_DIR / "models" / "cfpb_distilbert_product_model"

    if not model_path.exists():
        raise FileNotFoundError(f"DistilBERT model not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    device = torch.device("cpu")
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    label_encoder_path = model_path / "label_encoder.pkl"
    if not label_encoder_path.exists():
        raise FileNotFoundError(f"Label encoder not found: {label_encoder_path}")

    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)

    metadata_path = model_path / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    print(f"[OK] DistilBERT model loaded")
    print(f"  Classes: {len(label_encoder.classes_)}")
    if metadata:
        print(f"  Accuracy: {metadata.get('eval_accuracy', 0):.4f}")
        print(f"  Macro F1: {metadata.get('eval_macro_f1', 0):.4f}")

    return model, tokenizer, label_encoder, device


def predict_tfidf(text: str, model, vectorizer, preprocessor: TextPreprocessor):
    """Predict using TF-IDF + Logistic Regression."""
    preprocessed = preprocessor.transform_text(text)

    X = transform_with_vectorizer([preprocessed], vectorizer)

    predicted = model.predict(X)[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        confidence = probabilities.max()
        top_k_idx = probabilities.argsort()[-5:][::-1]
        top_k_probs = probabilities[top_k_idx]
        top_k_labels = model.classes_[top_k_idx]
    else:
        confidence = None
        top_k_labels = None
        top_k_probs = None

    return predicted, confidence, list(zip(top_k_labels, top_k_probs)) if top_k_labels is not None else None


def predict_distilbert(text: str, model, tokenizer, label_encoder, device, top_k: int = 5):
    """Predict using DistilBERT."""
    inputs = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=256,
        return_tensors='pt'
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)

    top_k = min(top_k, len(label_encoder.classes_))
    top_k_probs, top_k_indices = torch.topk(probabilities[0], top_k)
    top_k_labels = label_encoder.inverse_transform(top_k_indices.cpu().numpy())

    predicted_label = top_k_labels[0]
    confidence = top_k_probs[0].item()
    top_k_predictions = [(label, prob.item()) for label, prob in zip(top_k_labels, top_k_probs)]

    return predicted_label, confidence, top_k_predictions


def evaluate_prediction(predicted: str, expected: str) -> Tuple[bool, str]:
    """Check if prediction matches expected (allowing for hierarchical relationships)."""
    if predicted == expected:
        return True, "[OK] Exact match"

    if "Credit card" in expected and "Credit card" in predicted:
        return True, "[OK] Semantic match (hierarchical)"

    if "Checking" in expected and "Bank account" in predicted:
        return True, "[OK] Semantic match (hierarchical)"

    if "Payday loan" in expected and "Payday loan" in predicted:
        return True, "[OK] Semantic match (hierarchical)"

    return False, "[X] Mismatch"


def main():
    """Run test case analysis."""
    print("=" * 80)
    print("TEST CASE ANALYSIS: Using Trained Models")
    print("=" * 80)
    print()

    try:
        tfidf_model, tfidf_vectorizer = load_tfidf_model()
        print()
    except Exception as e:
        print(f"[ERROR] Error loading TF-IDF model: {e}")
        tfidf_model = None
        tfidf_vectorizer = None

    try:
        distilbert_model, distilbert_tokenizer, distilbert_label_encoder, device = load_distilbert_model()
        print()
    except Exception as e:
        print(f"[ERROR] Error loading DistilBERT model: {e}")
        print("   (This is okay if transformers are not installed)")
        distilbert_model = None
        distilbert_tokenizer = None
        distilbert_label_encoder = None
        device = None

    preprocessor = TextPreprocessor()

    print("=" * 80)
    print("RUNNING TEST CASES")
    print("=" * 80)
    print()

    results = []

    for test_case in TEST_CASES:
        print(f"Test Case {test_case['id']}: {test_case['name']}")
        print("-" * 80)
        print(f"Text: {test_case['text'][:100]}...")
        print(f"Expected: {test_case['expected']}")
        print(f"Key words: {', '.join(test_case['key_words'])}")
        print()

        result = {
            "test_case": test_case,
            "tfidf": None,
            "distilbert": None,
        }

        if tfidf_model is not None:
            try:
                predicted_tfidf, confidence_tfidf, top_k_tfidf = predict_tfidf(
                    test_case['text'], tfidf_model, tfidf_vectorizer, preprocessor
                )
                match_tfidf, match_msg_tfidf = evaluate_prediction(predicted_tfidf, test_case['expected'])

                result["tfidf"] = {
                    "predicted": predicted_tfidf,
                    "confidence": confidence_tfidf,
                    "match": match_tfidf,
                    "match_msg": match_msg_tfidf,
                    "top_k": top_k_tfidf,
                }

                print(f"TF-IDF + LR:")
                print(f"  Prediction: {predicted_tfidf}")
                print(f"  Confidence: {confidence_tfidf:.4f} ({confidence_tfidf*100:.2f}%)" if confidence_tfidf else "  Confidence: N/A")
                print(f"  {match_msg_tfidf}")
                if top_k_tfidf:
                    print(f"  Top 3 predictions:")
                    for i, (label, prob) in enumerate(top_k_tfidf[:3], 1):
                        print(f"    {i}. {label}: {prob:.4f} ({prob*100:.2f}%)")
                print()
            except Exception as e:
                print(f"[ERROR] Error in TF-IDF prediction: {e}")
                print()

        if distilbert_model is not None:
            try:
                predicted_bert, confidence_bert, top_k_bert = predict_distilbert(
                    test_case['text'], distilbert_model, distilbert_tokenizer,
                    distilbert_label_encoder, device
                )
                match_bert, match_msg_bert = evaluate_prediction(predicted_bert, test_case['expected'])

                result["distilbert"] = {
                    "predicted": predicted_bert,
                    "confidence": confidence_bert,
                    "match": match_bert,
                    "match_msg": match_msg_bert,
                    "top_k": top_k_bert,
                }

                print(f"DistilBERT:")
                print(f"  Prediction: {predicted_bert}")
                print(f"  Confidence: {confidence_bert:.4f} ({confidence_bert*100:.2f}%)")
                print(f"  {match_msg_bert}")
                print(f"  Top 3 predictions:")
                for i, (label, prob) in enumerate(top_k_bert[:3], 1):
                    print(f"    {i}. {label}: {prob:.4f} ({prob*100:.2f}%)")
                print()
            except Exception as e:
                print(f"[ERROR] Error in DistilBERT prediction: {e}")
                print()

        results.append(result)
        print()

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print()

    if tfidf_model is not None:
        tfidf_correct = sum(1 for r in results if r["tfidf"] and r["tfidf"]["match"])
        tfidf_total = sum(1 for r in results if r["tfidf"] is not None)
        if tfidf_total > 0:
            print(f"TF-IDF + LR: {tfidf_correct}/{tfidf_total} correct ({tfidf_correct/tfidf_total*100:.1f}%)")
        else:
            print(f"TF-IDF + LR: No predictions available (errors occurred)")
        print()

    if distilbert_model is not None:
        bert_correct = sum(1 for r in results if r["distilbert"] and r["distilbert"]["match"])
        bert_total = sum(1 for r in results if r["distilbert"] is not None)
        if bert_total > 0:
            print(f"DistilBERT: {bert_correct}/{bert_total} correct ({bert_correct/bert_total*100:.1f}%)")
        else:
            print(f"DistilBERT: No predictions available")
        print()

    print("=" * 80)
    print("DETAILED COMPARISON")
    print("=" * 80)
    print()

    for result in results:
        test_case = result["test_case"]
        print(f"Test Case {test_case['id']}: {test_case['name']}")
        print(f"  Expected: {test_case['expected']}")

        if result["tfidf"]:
            status = "[OK]" if result["tfidf"]["match"] else "[X]"
            print(f"  TF-IDF: {status} {result['tfidf']['predicted']}")

        if result["distilbert"]:
            status = "[OK]" if result["distilbert"]["match"] else "[X]"
            print(f"  DistilBERT: {status} {result['distilbert']['predicted']}")

        print()

    print("=" * 80)
    print("Analysis Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

