# CFPB Customer Complaint Text Analysis

**Product Classification, Topic Modeling, and Multi-Task Learning**

**Author:** Farhad Hassani

## Overview

**CFPB Customer Complaint Text Analysis: Product Classification, Topic Modeling, and Multi-Task Learning**

This repository implements a comprehensive NLP pipeline for analyzing Consumer Financial Protection Bureau (CFPB) customer complaint narratives. The project includes:

- **Classical TF-IDF + Logistic Regression baseline** - Fast, interpretable models for product classification
- **Experiment diary & error analysis** - Comprehensive analysis of model performance and failure modes
- **Topic modeling (NMF)** - Domain-specific topic discovery with quality metrics
- **Multi-task learning** - Joint prediction of product + issue categories
- **Transformer models (DistilBERT)** - Optional fine-tuning via Colab for GPU-enabled training

Designed for CPU-only execution on Windows 10 using Python 3.10+ with optional GPU acceleration for transformer models. Production-ready with comprehensive error handling, logging, testing, and documentation.

## Features

### Model Families

1. **Classical TF-IDF + Linear Models**
- Logistic Regression, Linear SVM, Multinomial Naive Bayes
- Class-weighted models for imbalanced data
- Probability calibration (Platt scaling, isotonic)
- Fast inference, CPU-friendly, interpretable

2. **Transformer Models (DistilBERT)**
   - Fine-tuned DistilBERT achieving 86.31% accuracy and 80.34% macro F1
   - Google Colab training notebook for GPU-enabled training
   - CPU inference ready
   - Optional domain-adaptive pretraining

3. **Multi-Task Learning**
   - Joint prediction of product + issue
- Shared representation learning
- Hierarchical consistency evaluation

### Analysis & Evaluation

- Comprehensive evaluation metrics (accuracy, macro/micro/weighted F1, balanced accuracy)
- Error analysis and experiment diary
- Topic modeling (NMF with domain-specific considerations)
- Interpretability tools (feature importance, per-class top features)
- Robustness testing and fairness analysis

## Repository Structure

```
.
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
├── pyproject.toml             # Python project configuration
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Development dependencies
├── pytest.ini                 # Pytest configuration
├── setup.py                   # Package setup (legacy)
├── config.py                  # Root config (backward compatibility)
├── .gitignore                 # Git ignore patterns
│
├── src/                       # Source code
│   └── cfpb_nlp/              # Main package
│       ├── __init__.py
│       ├── config.py          # Centralized configuration
│       ├── data/              # Data loading and preprocessing
│       ├── features/          # TF-IDF and feature engineering
│       ├── models/            # Classical, transformer, multitask models
│       ├── analysis/          # Topic modeling, error analysis
│       ├── viz/               # Plotting utilities
│       └── utils/             # Shared helpers (logging, paths)
│
├── scripts/                   # Executable scripts
│   ├── run_full_pipeline.py  # Single entry point with flags
│   ├── train_classical.py    # Classical model training
│   ├── train_transformer.py  # Transformer model training
│   ├── train_multitask.py    # Multi-task model training
│   └── predict.py            # Unified inference script
│
├── notebooks/                 # Jupyter notebooks
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_modeling.ipynb     # Modeling experiments
│   ├── 03_theory_and_modeling_rationale.ipynb
│   └── 04_distilbert_colab_training.ipynb  # Colab training notebook
│
├── data/                      # Data directory
│   ├── raw/                  # Place CFPB CSV here
│   └── processed/            # Processed data
│
├── models/                    # Saved model artifacts
│   └── cfpb_distilbert_product_model/  # DistilBERT model (if trained)
│
├── results/                   # Experiment results
│   ├── experiments/          # Experiment outputs
│   └── topics/               # Topic modeling results
│
├── reports/                   # Generated reports
│
├── docs/                      # Documentation
│   ├── maintenance/          # Project maintenance documents
│   ├── experiment_diary.md   # Detailed experiment log
│   └── architecture.md       # System architecture
│
└── tests/                     # Unit and integration tests
```

## Quickstart

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install package in editable mode
pip install -e .

# Or install dependencies directly
pip install -r requirements.txt
```

### 2. Download Data

Download the CFPB Consumer Complaint Database CSV from:
https://www.consumerfinance.gov/data-research/consumer-complaints/

Save it to `data/raw/complaints.csv`.

### 3. Run Pipeline

**Classical Model:**
```bash
python scripts/run_full_pipeline.py --model-type classical
```

**Transformer Model:**
```bash
python scripts/train_transformer.py --model-name distilbert-base-uncased
```

**Multi-Task Model:**
```bash
python scripts/train_multitask.py
```

**Prediction:**
```bash
python scripts/predict.py --input "I was charged an unexpected fee on my credit card..."
```

### Using the Package APIs

You can also use the unified APIs directly in Python:

```python
from cfpb_nlp.models.classical import train_classical_model, ClassicalModelConfig
from cfpb_nlp.models.transformer import train_transformer_model, TransformerModelConfig
from cfpb_nlp.models.multitask import train_multitask_model, MultiTaskModelConfig

# Classical model
config = ClassicalModelConfig(model_type="logistic_regression")
model, vectorizer, metrics = train_classical_model(
    train_df, valid_df, text_col="consumer_complaint_narrative", label_col="product", config=config
)

# Transformer model
config = TransformerModelConfig(model_name="distilbert-base-uncased")
model, tokenizer, label_mappings = train_transformer_model(
    train_df, valid_df, text_col="consumer_complaint_narrative", label_col="product", config=config
)
```

## Experiments & Results

### Baseline Results (TF-IDF + Logistic Regression)

- **Accuracy**: ~72%
- **Macro F1**: ~56%
- **Weighted F1**: ~72%

### DistilBERT Results

- **Accuracy**: 86.31%
- **Macro F1**: 80.34%
- **Weighted F1**: 86.22%

### Key Findings

1. **Performance ceiling**: TF-IDF + Logistic Regression reaches ~72% accuracy, limited by:
   - Label hierarchy and semantic overlap
   - Class imbalance (some classes have <50 samples)
   - Flat classification structure

2. **DistilBERT advantages**:
   - Better handling of rare classes
   - Improved semantic understanding
   - Higher confidence scores

3. **Challenges**:
   - Hierarchical label confusion (e.g., "Credit card" vs "Credit card or prepaid card")
   - Rare classes struggle with insufficient training data
   - Semantic overlap between similar categories

See `docs/experiment_diary.md` for detailed analysis.

## Notebooks

- **01_eda.ipynb**: Exploratory data analysis, class distribution, text statistics
- **02_modeling.ipynb**: Model training experiments and comparisons
- **03_theory_and_modeling_rationale.ipynb**: Deep dive into modeling decisions and rationale
- **04_distilbert_colab_training.ipynb**: Self-contained Colab notebook for GPU training

**Note**: `04_distilbert_colab_training.ipynb` is Colab-ready and self-contained. It aligns with the repo's label mapping and model configuration.

## Roadmap / Future Work

- **Hierarchical classification**: Use label hierarchy to improve classification
- **Label consolidation**: Merge semantically similar labels
- **Improved calibration**: Better probability calibration for rare classes
- **Multi-label classification**: Allow multiple product categories per complaint
- **Active learning**: Select most informative samples for labeling
- **Model ensemble**: Combine multiple models for better performance

## Development

### Running Tests

```bash
pytest -v
```

### Code Quality

```bash
# Format code
black src/ scripts/ tests/

# Lint code
ruff check src/ scripts/ tests/

# Type checking
mypy src/
```

### Installing Development Dependencies

```bash
pip install -r requirements-dev.txt
```

## How to Train on Colab (DistilBERT)

See `notebooks/04_distilbert_colab_training.ipynb` for a complete, self-contained Colab notebook that:

1. Downloads and preprocesses the CFPB dataset
2. Fine-tunes DistilBERT on GPU
3. Saves the model for local inference
4. Aligns with the repo's configuration and label mapping

The notebook can be uploaded directly to Google Colab and run end-to-end.

## License

MIT License - see LICENSE file for details.

## Documentation

- **Experiment Diary**: `docs/experiment_diary.md` - Detailed analysis of experiments and findings
- **Project Structure**: See repository structure above
- **API Documentation**: See docstrings in source code

## Citation

If you use this project in your research, please cite:

```bibtex
@software{cfpb_nlp,
  author = {Farhad Hassani},
  title = {CFPB Customer Complaint Text Analysis},
  year = {2025},
  url = {https://github.com/yourusername/cfpb-nlp}
}
```
