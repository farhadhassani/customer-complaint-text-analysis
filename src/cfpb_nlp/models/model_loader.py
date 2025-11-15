"""Unified model loader for classical and transformer models.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import joblib
import numpy as np

from cfpb_nlp.config import MODELS_DIR
from src.features import load_vectorizer

logger = logging.getLogger(__name__)


def load_classical_model(
    model_path: Path,
    vectorizer_path: Optional[Path] = None,
) -> Tuple:
    """Load a classical model (e.g., Logistic Regression) and its vectorizer.

    Args:
        model_path: Path to the trained model (joblib file).
        vectorizer_path: Optional path to the vectorizer (defaults to same directory).

    Returns:
        Tuple of (model, vectorizer, model_type).
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    logger.info("Loading classical model from %s", model_path)
    model = joblib.load(model_path)

    if vectorizer_path is None:
        default_vectorizer_path = model_path.parent / "tfidf_vectorizer.joblib"
        if default_vectorizer_path.exists():
            vectorizer_path = default_vectorizer_path
        else:
            default_vectorizer_path = model_path.parent / "vectorizer.joblib"
            if default_vectorizer_path.exists():
                vectorizer_path = default_vectorizer_path
            else:
                vectorizer_path = None

    vectorizer = None
    if vectorizer_path:
        vectorizer_path = Path(vectorizer_path)
        if vectorizer_path.exists():
            logger.info("Loading vectorizer from %s", vectorizer_path)
            vectorizer = load_vectorizer(vectorizer_path)
        else:
            logger.warning("Vectorizer not found at %s", vectorizer_path)
    else:
        logger.warning("Vectorizer path not provided and not found in default locations")

    return model, vectorizer, "classical"


def load_transformer_model(
    model_path: Path,
    device: Optional[str] = None,
) -> Tuple:
    """Load a transformer model (e.g., DistilBERT).

    Args:
        model_path: Path to the transformer model directory.
        device: Device to load model on ('cpu' or 'cuda'). Auto-detects if None.

    Returns:
        Tuple of (model, tokenizer, label_encoder, model_type).
    """
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        raise ImportError("transformers library required. Install with: pip install transformers torch")

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading transformer model from %s on device: %s", model_path, device)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    logger.info("✓ Tokenizer loaded")

    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    logger.info("✓ Model loaded")

    label_encoder = None
    label_encoder_path = model_path / "label_encoder.pkl"
    if label_encoder_path.exists():
        with open(label_encoder_path, "rb") as f:
            label_encoder = pickle.load(f)
        logger.info("✓ Label encoder loaded (%d classes)", len(label_encoder.classes_))
    else:
        logger.warning("Label encoder not found at %s", label_encoder_path)
        if hasattr(model.config, "id2label"):
            id2label = model.config.id2label
            if id2label:
                from sklearn.preprocessing import LabelEncoder
                label_encoder = LabelEncoder()
                label_encoder.classes_ = np.array([id2label[i] for i in sorted(id2label.keys())])
                logger.info("✓ Using labels from model config (%d classes)", len(label_encoder.classes_))

    return model, tokenizer, label_encoder, "transformer"


def load_model(
    model_path: Union[str, Path],
    vectorizer_path: Optional[Union[str, Path]] = None,
    model_type: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple:
    """Load a model (classical or transformer) automatically detecting type.

    Args:
        model_path: Path to the model file (classical) or directory (transformer).
        vectorizer_path: Optional path to vectorizer (for classical models).
        model_type: Optional model type ('classical' or 'transformer'). Auto-detects if None.
        device: Device for transformer models ('cpu' or 'cuda'). Auto-detects if None.

    Returns:
        For classical: (model, vectorizer, 'classical')
        For transformer: (model, tokenizer, label_encoder, 'transformer')
    """
    model_path = Path(model_path)

    if model_type is None:
        if model_path.is_file() and model_path.suffix in ['.joblib', '.pkl', '.pickle']:
            model_type = "classical"
        elif model_path.is_dir() and (model_path / "config.json").exists():
            model_type = "transformer"
        else:
            raise ValueError(f"Cannot determine model type for {model_path}")

    if model_type == "classical":
        return load_classical_model(model_path, vectorizer_path)
    elif model_type == "transformer":
        return load_transformer_model(model_path, device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_model_metadata(model_path: Path) -> Dict:
    """Get metadata for a model.

    Args:
        model_path: Path to the model.

    Returns:
        Dictionary with model metadata.
    """
    model_path = Path(model_path)
    metadata = {
        "model_path": str(model_path),
        "model_type": None,
        "num_classes": None,
        "classes": None,
        "accuracy": None,
        "macro_f1": None,
    }

    metadata_path = model_path / "metadata.json" if model_path.is_dir() else model_path.parent / "metadata.json"
    if metadata_path.exists():
        import json
        with open(metadata_path, "r") as f:
            metadata.update(json.load(f))
        metadata["model_type"] = "transformer"
    else:
        try:
            if model_path.is_file():
                model, vectorizer, _ = load_classical_model(model_path)
                metadata["model_type"] = "classical"
                if hasattr(model, "classes_"):
                    metadata["num_classes"] = len(model.classes_)
                    metadata["classes"] = list(model.classes_)
            elif model_path.is_dir():
                model, tokenizer, label_encoder, _ = load_transformer_model(model_path)
                metadata["model_type"] = "transformer"
                if label_encoder is not None:
                    metadata["num_classes"] = len(label_encoder.classes_)
                    metadata["classes"] = list(label_encoder.classes_)
        except Exception as e:
            logger.warning("Could not load model metadata: %s", e)

    return metadata

