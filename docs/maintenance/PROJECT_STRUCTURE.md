# Project Structure

## Overview

This document describes the production-ready structure of the CFPB Complaint Text Analysis project.

## Directory Structure

```
Customer Complaint Text Analysis (NLP Project)/
│
├── config.py                          # Central configuration
├── requirements.txt                   # Python dependencies
├── setup.py                          # Package setup
├── pytest.ini                        # Pytest configuration
├── README.md                         # Main documentation
├── .gitignore                        # Git ignore rules
│
├── data/                             # Data directory
│   ├── raw/                         # Raw data (not in git)
│   │   └── .gitkeep
│   └── processed/                   # Processed data (not in git)
│       └── .gitkeep
│
├── models/                           # Trained models (not in git)
│   ├── logistic_regression.joblib
│   ├── tfidf_vectorizer.joblib
│   └── ...
│
├── cfpb_distilbert_product_model/    # DistilBERT model (not in git)
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   ├── vocab.txt
│   ├── label_encoder.pkl
│   └── metadata.json
│
├── scripts/                          # Executable scripts
│   ├── predict_unified.py           # Unified prediction script
│   ├── compare_all_models.py        # Model comparison
│   ├── distilbert_inference_cpu.py  # CPU inference
│   ├── train_multiple_models.py     # Training script
│   ├── train_multitask.py           # Multi-task training
│   └── ...
│
├── src/                              # Source code
│   ├── __init__.py
│   ├── data/                        # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   ├── preprocess_text.py
│   │   └── ...
│   ├── features/                    # Feature engineering
│   │   ├── __init__.py
│   │   ├── vectorize.py
│   │   └── ...
│   ├── models/                      # Model definitions and utilities
│   │   ├── __init__.py
│   │   ├── model_loader.py          # Unified model loader
│   │   ├── train_baseline.py
│   │   ├── evaluate.py
│   │   ├── compare.py
│   │   └── ...
│   ├── analysis/                    # Analysis utilities
│   ├── utils/                       # Utility functions
│   └── viz/                         # Visualization utilities
│
├── notebooks/                        # Jupyter notebooks
│   ├── 00_problem_diagnostics.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb
│   ├── 03_theory_and_modeling_rationale.ipynb
│   ├── 04_distilbert_colab_training.ipynb
│   ├── 07_transformer_vs_tfidf.ipynb
│   └── ...
│
├── tests/                           # Unit tests
│   ├── __init__.py
│   ├── test_data_loading.py
│   ├── test_features.py
│   ├── test_models.py
│   └── ...
│
├── docs/                            # Documentation
│   ├── architecture.md
│   ├── design_review.md
│   ├── DISTILBERT_INTEGRATION.md
│   ├── INTEGRATION_GUIDE.md
│   ├── experiment_diary.md
│   └── ...
│
├── results/                         # Results and outputs (not in git)
│   ├── .gitkeep
│   ├── experiments/                 # Experiment results
│   │   ├── baseline/
│   │   ├── classical_tuned_1/
│   │   └── ...
│   ├── model_comparison/            # Model comparison results
│   └── ...
│
├── reports/                         # Generated reports (not in git)
│   └── ...
│
├── experiments/                     # Experimental scripts
│   └── ...
│
└── configs/                         # Configuration files
    └── ...
```

## Key Files

### Configuration
- `config.py`: Central configuration with all paths and settings
- `requirements.txt`: Python dependencies
- `.gitignore`: Git ignore rules

### Core Scripts
- `scripts/predict_unified.py`: Unified prediction for both model types
- `scripts/compare_all_models.py`: Model comparison and evaluation
- `scripts/distilbert_inference_cpu.py`: CPU inference for DistilBERT

### Source Code
- `src/models/model_loader.py`: Unified model loading system
- `src/data/load_data.py`: Data loading utilities
- `src/features/vectorize.py`: Feature engineering
- `src/models/evaluate.py`: Evaluation utilities

### Notebooks
- `notebooks/07_transformer_vs_tfidf.ipynb`: Model comparison analysis
- `notebooks/04_distilbert_colab_training.ipynb`: Colab training notebook
- `notebooks/03_theory_and_modeling_rationale.ipynb`: Theory and rationale

### Documentation
- `README.md`: Main project documentation
- `docs/INTEGRATION_GUIDE.md`: DistilBERT integration guide
- `docs/DISTILBERT_INTEGRATION.md`: Detailed integration documentation

## Git Ignore Rules

The following are ignored by git:
- `__pycache__/` directories
- `*.pyc` files
- `*.log` files
- `data/raw/*.csv` and `data/raw/*.parquet`
- `data/processed/*.parquet`
- `models/*.joblib` and `models/*.pkl`
- `results/*.json`, `results/*.png`, `results/*.log`
- `cfpb_distilbert_product_model/` (large model files)
- `*.zip` and `*.tar.gz` files
- Virtual environments
- IDE files

## Production Readiness

### ✅ Clean Structure
- All `__pycache__/` directories removed
- No temporary files
- No duplicate documentation
- Organized directory structure

### ✅ Configuration
- Centralized configuration in `config.py`
- Environment variables support
- Path handling consistent

### ✅ Documentation
- Complete README
- Integration guides
- Code documentation
- Usage examples

### ✅ Code Quality
- Type hints
- Error handling
- Logging
- Unit tests

### ✅ Model Support
- Classical models (TF-IDF + Logistic Regression)
- Transformer models (DistilBERT)
- Unified loading and prediction
- Model comparison utilities

## Next Steps

1. Add CI/CD pipeline
2. Add Docker support
3. Add API endpoints
4. Add monitoring and logging
5. Add model versioning

---

**Status**: ✅ Production Ready
**Last Updated**: 2025

