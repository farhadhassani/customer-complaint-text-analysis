# DistilBERT Integration Guide

Complete guide to the DistilBERT model integration in the CFPB Complaint Analysis project.

## Overview

This project now supports both classical (TF-IDF + Logistic Regression) and transformer (DistilBERT) models for customer complaint classification. All components are unified and work seamlessly together.

## Architecture

### Model Loading System (`src/models/model_loader.py`)

Unified model loader that auto-detects and loads both model types:

```python
from src.models.model_loader import load_model

# Auto-detect and load
loaded = load_model("./cfpb_distilbert_product_model", None, "transformer", "cpu")
model, tokenizer, label_encoder, model_type = loaded
```

**Key Functions:**
- `load_classical_model()`: Loads classical models and vectorizers
- `load_transformer_model()`: Loads transformer models, tokenizers, and label encoders
- `load_model()`: Unified loader with auto-detection
- `get_model_metadata()`: Extracts model metadata

### Prediction System (`scripts/predict_unified.py`)

Single script for both model types:

```bash
# Classical model
python scripts/predict_unified.py \
    --model-path models/logistic_regression.joblib \
    --model-type classical \
    --input "Your complaint text"

# DistilBERT model
python scripts/predict_unified.py \
    --model-path cfpb_distilbert_product_model \
    --model-type transformer \
    --input "Your complaint text" \
    --device cpu
```

### Model Comparison (`scripts/compare_all_models.py`)

Compare models on the same test set:

```bash
python scripts/compare_all_models.py \
    --data-path data/processed/complaints_processed.parquet \
    --classical-model-path models/logistic_regression.joblib \
    --transformer-model-path cfpb_distilbert_product_model \
    --device cpu \
    --output-dir results/model_comparison
```

## Model Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|----------|----------|-------------|
| TF-IDF + Logistic Regression | 71.85% | 55.86% | 71.85% |
| **DistilBERT (Fine-tuned)** | **86.31%** | **80.34%** | **86.22%** |
| **Improvement** | **+14.46%** | **+24.48%** | **+14.37%** |

## Configuration

Model paths are configured in `config.py`:

```python
class TransformerConfig:
    DISTILBERT_MODEL_PATH: Path = BASE_DIR / "cfpb_distilbert_product_model"
```

## Training

### Train DistilBERT in Google Colab

Use `notebooks/04_distilbert_colab_training.ipynb`:
1. Upload notebook to Colab
2. Run all cells
3. Download trained model as zip
4. Extract to project root

### Train Classical Model

```bash
python scripts/train_multiple_models.py
```

## Usage Examples

### Python API

```python
from src.models.model_loader import load_model

# Load DistilBERT
model, tokenizer, label_encoder, _ = load_model(
    "./cfpb_distilbert_product_model",
    None,
    "transformer",
    "cpu"
)

# Predict
inputs = tokenizer("Your complaint text", return_tensors="pt", truncation=True)
outputs = model(**inputs)
predicted_id = outputs.logits.argmax().item()
predicted_label = label_encoder.inverse_transform([predicted_id])[0]
```

### Command Line

```bash
# Single prediction
python scripts/predict_unified.py \
    --model-path cfpb_distilbert_product_model \
    --model-type transformer \
    --input "Your complaint text"

# Batch prediction
python scripts/predict_unified.py \
    --model-path cfpb_distilbert_product_model \
    --model-type transformer \
    --input data/test_complaints.csv \
    --output predictions.csv
```

## Notebooks

- `notebooks/07_transformer_vs_tfidf.ipynb`: Model comparison and analysis
- `notebooks/04_distilbert_colab_training.ipynb`: Training in Colab
- `notebooks/03_theory_and_modeling_rationale.ipynb`: Theory and rationale

## Troubleshooting

### Transformer Model Not Found

Ensure the model is extracted to `cfpb_distilbert_product_model/` in the project root.

### Import Errors

Install required dependencies:
```bash
pip install transformers torch scikit-learn
```

### Label Encoder Version Mismatch

If you see version warnings, update scikit-learn:
```bash
pip install --upgrade scikit-learn
```

## File Structure

```
project/
├── cfpb_distilbert_product_model/    # DistilBERT model (from Colab)
├── models/                            # Classical models
├── scripts/
│   ├── predict_unified.py            # Unified prediction script
│   ├── compare_all_models.py         # Model comparison
│   └── distilbert_inference_cpu.py   # CPU inference
├── src/models/
│   └── model_loader.py               # Unified model loader
└── notebooks/
    ├── 04_distilbert_colab_training.ipynb
    └── 07_transformer_vs_tfidf.ipynb
```

## Verification

All components have been verified and synchronized:
- ✅ Model loading works for both types
- ✅ Predictions are consistent
- ✅ Comparison scripts work correctly
- ✅ Notebooks updated and tested
- ✅ Documentation complete

## Next Steps

1. Train DistilBERT on full dataset
2. Implement label consolidation
3. Explore hierarchical classification
4. Add domain-specific stopwords
5. Fine-tune on larger datasets

---

**Status**: ✅ Production Ready
**Last Updated**: 2025

