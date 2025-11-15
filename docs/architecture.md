# System Architecture

## Overview

The CFPB Customer Complaint Text Analysis project is a comprehensive NLP pipeline for classifying consumer financial complaints into product categories and related issues. The system supports multiple model families, evaluation strategies, and analysis tools.

## High-Level Architecture

```
Data Loading
    ↓
Preprocessing (configurable profiles)
    ↓
Feature Extraction (TF-IDF or Transformer embeddings)
    ↓
Model Training (Classical / Transformer / Multi-task)
    ↓
Evaluation & Metrics
    ↓
Interpretability & Topic Modeling (optional)
    ↓
Business Insights & Reporting
```

## Model Families

### 1. Classical TF-IDF + Linear Models

**Components:**
- `src/features/vectorize.py`: TF-IDF vectorization
- `src/models/train_baseline.py`: Logistic Regression, Linear SVM, MultinomialNB
- `src/models/calibration.py`: Probability calibration (Platt scaling, isotonic)

**Features:**
- Configurable n-gram ranges (unigram, bigram, trigram)
- Class-weighted models for imbalanced data
- Probability calibration for better uncertainty estimates
- Fast inference, CPU-friendly

**Use Cases:**
- Baseline comparisons
- Production deployments requiring fast inference
- Interpretable models (coefficient analysis)

### 2. Domain-Adapted Transformer Models

**Components:**
- `src/transformers_model/dataset.py`: PyTorch datasets
- `src/transformers_model/modeling.py`: Model loading and classification heads
- `src/transformers_model/train_transformer.py`: Training loop with early stopping
- `src/transformers_model/evaluate_transformer.py`: Evaluation utilities

**Features:**
- Optional domain-adaptive pretraining (MLM on CFPB narratives)
- Fine-tuning for classification
- Support for DistilBERT and RoBERTa
- GPU acceleration (CPU fallback)

**Use Cases:**
- Higher accuracy requirements
- Complex, nuanced narratives
- Rare product categories
- When computational resources are available

### 3. Multi-Task / Hierarchical Classification

**Components:**
- `src/models/multitask.py`: Multi-task classifier with shared representation
- `src/models/evaluate_multitask.py`: Hierarchical consistency evaluation

**Features:**
- Shared representation layer (optional dimensionality reduction)
- Multiple task-specific heads (e.g., product + issue)
- Weighted loss combination
- Hierarchical consistency checking

**Use Cases:**
- Exploiting label hierarchies (product → issue → sub-issue)
- Joint prediction of related labels
- Improving primary task performance via auxiliary tasks

## Data Flow

### Input
- Raw CSV: `data/raw/complaints.csv`
- Columns: `consumer_complaint_narrative`, `product`, `issue`, `sub_product`, `sub_issue`

### Preprocessing
- Configurable profiles: `light`, `standard`, `aggressive`
- Options: lowercase, stopword removal, lemmatization, punctuation/digit removal
- Implemented in: `src/data/preprocess_text.py`

### Feature Extraction

**TF-IDF:**
- Configurable: max_features, ngram_range, min_df, max_df
- Sublinear TF scaling, smooth IDF
- Output: Sparse matrix (scipy.sparse.csr_matrix)

**Transformer:**
- Tokenization with HuggingFace tokenizers
- Max sequence length: 512 tokens
- Output: Dense embeddings or logits

### Model Training

**Classical:**
1. Fit TF-IDF vectorizer on training data
2. Train linear classifier(s) with class weights
3. Optionally calibrate probabilities
4. Save model and vectorizer

**Transformer:**
1. (Optional) Domain-adaptive pretraining on unlabeled narratives
2. Fine-tune classification head on labeled data
3. Early stopping based on validation F1
4. Save model, tokenizer, label mappings

**Multi-Task:**
1. Create shared representation (optional TruncatedSVD)
2. Train independent classifiers per task
3. Weighted loss combination during training
4. Save model and task-specific label encoders

### Evaluation

**Metrics Computed:**
- Overall: Accuracy, Macro F1, Weighted F1, Micro F1, Balanced Accuracy
- Per-class: Precision, Recall, F1, Support
- Calibration: Brier Score, Reliability Diagrams
- Hierarchical: Consistency rate (for multi-task)

**Artifacts:**
- `metrics.json`: Overall and per-class metrics
- `confusion_matrix_<model>.png`: Confusion matrix visualization
- `calibration_reliability_<model>.png`: Calibration curves
- `error_analysis_<model>.csv`: False positive/negative samples
- `model_comparison_stats.json`: Statistical significance tests

### Optional Analysis

**Interpretability:**
- Global feature importance (coefficients)
- Per-class top features
- Local explanations (per-example word contributions)
- Saved to: `top_features_per_class.json`, `local_explanations_<model>.csv`

**Topic Modeling:**
- NMF-based topic discovery
- Topic quality metrics (sparsity, stability)
- Topic-label associations
- Saved to: `topics.json`, `topics_with_label_stats.json`

## Main Entry Points

### Scripts

**`scripts/run_full_pipeline.py`** (Primary Entry Point)
- Unified pipeline for all model types
- CLI: `--model-type classical|transformer|multitask_classical|multitask_transformer`
- Handles: Data loading → Preprocessing → Training → Evaluation → Analysis
- Outputs: Complete experiment artifacts in `results/experiments/<experiment_name>/`

**`scripts/train_multiple_models.py`**
- Compare multiple classical models
- Calibration and error analysis
- Statistical significance testing

**`scripts/train_transformer_model.py`**
- Train transformer models (with optional domain adaptation)
- Evaluation and comparison with baseline

**`scripts/train_multitask.py`**
- Train multi-task classifiers
- Hierarchical consistency evaluation

**`scripts/pretrain_on_cfpb.py`**
- Domain-adaptive pretraining (MLM)
- Produces domain-adapted encoder checkpoint

**`scripts/predict.py`**
- Inference script for single texts or batches
- Supports classical and transformer models

**`scripts/analyze_robustness_and_fairness.py`**
- Robustness testing (text perturbations)
- Performance aggregation by group (state, company)

### Notebooks

**`notebooks/00_problem_diagnostics.ipynb`**
- Label distribution analysis
- Temporal analysis (concept drift)
- Text length analysis

**`notebooks/03_preprocessing_ablation.ipynb`**
- Compare preprocessing profiles
- Evidence-based preprocessing selection

**`notebooks/04_error_analysis.ipynb`**
- Error sample analysis
- Confusion pair identification
- Linguistic analysis of misclassifications

**`notebooks/05_topic_model_diagnostics.ipynb`**
- Topic quality evaluation
- Stability analysis
- Topic-product associations

**`notebooks/06_business_insights.ipynb`**
- Misclassification impact analysis
- Emerging topic detection
- Time series analysis

**`notebooks/07_transformer_vs_tfidf.ipynb`**
- Side-by-side model comparison
- Error overlap analysis
- Case studies

**`notebooks/08_multitask_analysis.ipynb`** (To be created)
- Single-task vs multi-task comparison
- Hierarchical consistency analysis
- When multi-task helps

## Configuration System

All configuration is centralized in `config.py` with clearly grouped sections:

- **DATA_CONFIG**: Paths, columns, subset size, test split, multitask labels
- **PREPROCESSING_CONFIG**: Profile selection, options
- **TFIDF_CONFIG**: N-gram range, max_features, sublinear_tf, etc.
- **CLASSICAL_MODEL_CONFIG**: Model selection, class weights, calibration
- **TRANSFORMER_CONFIG**: Base model, max_length, batch_size, LR, epochs, domain adaptation
- **MULTITASK_CONFIG**: Task names, loss weights, shared dim
- **TOPIC_MODEL_CONFIG**: N_topics grid, max_features
- **EXPERIMENT_CONFIG**: Experiment name, random seed, results directory

## Experiment Artifacts Structure

```
results/experiments/<experiment_name>/YYYYMMDD_HHMMSS/
├── config_used.json              # Full configuration snapshot
├── metrics.json                  # Overall and per-class metrics
├── confusion_matrix_<model>.png  # Confusion matrix visualization
├── calibration_reliability_<model>.png  # Calibration curves
├── error_analysis_<model>.csv    # Error samples
├── model_comparison_stats.json   # Statistical significance tests
├── top_features_per_class.json   # Interpretability (if enabled)
├── local_explanations_<model>.csv  # Local explanations (if enabled)
├── topics.json                   # Topic modeling results (if enabled)
├── topics_with_label_stats.json # Topic-label associations (if enabled)
└── summary.txt                   # Human-readable summary
```

## Key Design Principles

1. **Modularity**: Each component (preprocessing, feature extraction, modeling, evaluation) is independent and reusable
2. **Configurability**: All hyperparameters and options controlled via `config.py`
3. **Reproducibility**: Global random seed, experiment tracking, config snapshots
4. **Extensibility**: Easy to add new models, evaluation metrics, or analysis tools
5. **Scientific Rigor**: Statistical significance testing, calibration analysis, error analysis
6. **Production-Ready**: Comprehensive error handling, logging, testing, documentation

## Dependencies

**Core:**
- pandas, numpy, scikit-learn, scipy
- matplotlib, seaborn (visualization)

**NLP:**
- nltk (preprocessing)
- transformers, torch (transformer models)

**Utilities:**
- joblib (model persistence)
- pytest (testing)

## Future Enhancements

- Active learning for sample selection
- Ensemble methods (combining classical and transformer)
- Multi-task transformer implementation
- Real-time inference API
- Model versioning and A/B testing framework

