"""Root configuration module for backward compatibility.

This module re-exports all configuration from cfpb_nlp.config to maintain
backward compatibility with scripts and notebooks that import from config.

If cfpb_nlp is not available (circular import), it defines configuration directly.

Author: Farhad Hassani
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cfpb_nlp.config import *  # noqa: F403

try:
    from cfpb_nlp.config import (
        BASE_DIR,
        CALIBRATION_CONFIG,
        CLASSICAL_MODEL_CONFIG,
        DATA_CONFIG,
        DATA_DIR,
        EVALUATION_CONFIG,
        EXPERIMENT_CONFIG,
        EXPERIMENT_NAME,
        HYPERPARAMETER_CONFIG,
        MODELS_DIR,
        MODEL_CONFIG,
        MULTITASK_CONFIG,
        N_JOBS,
        PREPROCESSING_CONFIG,
        PREPROCESSING_PROFILES,
        PROCESSED_DIR,
        RAW_DATA_PATH,
        RESULTS_DIR,
        RANDOM_SEED,
        SUBSET_SIZE,
        TARGET_COLUMN,
        TEST_SIZE,
        TEXT_COLUMN,
        TFIDF_CONFIG,
        TOPIC_MODEL_CONFIG,
        TRANSFORMER_CONFIG,
        __all__ as _all_exports,
    )
    __all__ = _all_exports
except ImportError:
    from dataclasses import dataclass, field
    from typing import Dict, Tuple

    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_PATH: Path = DATA_DIR / "raw" / "complaints.csv"
    PROCESSED_DIR: Path = DATA_DIR / "processed"
    MODELS_DIR: Path = BASE_DIR / "models"
    RESULTS_DIR: Path = BASE_DIR / "results"

    @dataclass(frozen=True)
    class DataConfig:
        TEXT_COLUMN: str = "consumer_complaint_narrative"
        TARGET_COLUMN: str = "product"
        SUBSET_SIZE: int | None = 20_000
        TEST_SIZE: float = 0.2
        RANDOM_SEED: int = 42
        N_JOBS: int = -1

    DATA_CONFIG = DataConfig()
    TEXT_COLUMN = DATA_CONFIG.TEXT_COLUMN
    TARGET_COLUMN = DATA_CONFIG.TARGET_COLUMN
    SUBSET_SIZE = DATA_CONFIG.SUBSET_SIZE
    TEST_SIZE = DATA_CONFIG.TEST_SIZE
    RANDOM_SEED = DATA_CONFIG.RANDOM_SEED
    N_JOBS = DATA_CONFIG.N_JOBS

    @dataclass(frozen=True)
    class PreprocessingConfig:
        lowercase: bool = True
        remove_stopwords: bool = True
        lemmatize: bool = True
        remove_punctuation: bool = False
        remove_digits: bool = False
        min_token_length: int = 1
        language: str = "english"

    PREPROCESSING_PROFILES: Dict[str, PreprocessingConfig] = {
        "standard": PreprocessingConfig(),
    }
    PREPROCESSING_CONFIG = PREPROCESSING_PROFILES["standard"]

    @dataclass(frozen=True)
    class TfidfConfig:
        max_features: int = 50_000
        ngram_range: Tuple[int, int] = (1, 2)
        min_df: int = 5
        max_df: float = 0.8
        lowercase: bool = False
        strip_accents: str | None = None
        sublinear_tf: bool = True
        smooth_idf: bool = True

    TFIDF_CONFIG = TfidfConfig()

    @dataclass(frozen=True)
    class ClassicalModelConfig:
        logistic_regression: Dict[str, object] = field(default_factory=lambda: {"class_weight": "balanced", "random_state": 42})
        linear_svm: Dict[str, object] = field(default_factory=lambda: {"class_weight": "balanced", "random_state": 42})
        multinomial_nb: Dict[str, object] = field(default_factory=lambda: {"alpha": 1.0})
        train_logistic_regression: bool = True
        train_linear_svm: bool = True
        train_multinomial_nb: bool = True

    CLASSICAL_MODEL_CONFIG = ClassicalModelConfig()
    MODEL_CONFIG = CLASSICAL_MODEL_CONFIG

    @dataclass(frozen=True)
    class TransformerConfig:
        TRANSFORMER_BASE_MODEL_NAME: str = "distilbert-base-uncased"
        DISTILBERT_MODEL_PATH: Path = BASE_DIR / "models" / "cfpb_distilbert_product_model"
        TRANSFORMER_MODEL_PATH: Path = MODELS_DIR / "transformer_model"
        USE_DOMAIN_ADAPTIVE_PRETRAINING: bool = False
        mlm_probability: float = 0.15
        pretrain_epochs: int = 3
        pretrain_batch_size: int = 16
        pretrain_learning_rate: float = 5e-5
        max_length: int = 512
        batch_size: int = 16
        learning_rate: float = 2e-5
        num_epochs: int = 3
        early_stopping_patience: int = 3
        device: str | None = None

    TRANSFORMER_CONFIG = TransformerConfig()

    @dataclass(frozen=True)
    class MultiTaskConfig:
        MULTITASK_ENABLED: bool = False
        MULTITASK_LABELS: list[str] = field(default_factory=lambda: ["product", "issue"])
        MULTITASK_LOSS_WEIGHTS: dict[str, float] = field(default_factory=lambda: {"product": 0.7, "issue": 0.3})
        MULTITASK_SHARED_DIM: int | None = None

    MULTITASK_CONFIG = MultiTaskConfig()

    @dataclass(frozen=True)
    class TopicModelConfig:
        n_topics: int = 10
        max_features: int = 20_000
        n_top_words: int = 15
        max_iter: int = 200
        random_state: int = 42
        evaluate_quality: bool = True
        analyze_per_class: bool = True

    TOPIC_MODEL_CONFIG = TopicModelConfig()

    @dataclass(frozen=True)
    class EvaluationConfig:
        cv_folds: int = 5
        confidence_level: float = 0.95
        compute_roc_auc: bool = True
        perform_error_analysis: bool = True
        RUN_INTERPRETABILITY: bool = True
        RUN_TOPIC_MODELING: bool = False

    EVALUATION_CONFIG = EvaluationConfig()

    @dataclass(frozen=True)
    class HyperparameterTuningConfig:
        enable_tuning: bool = False
        use_randomized_search: bool = True
        n_iter: int = 50
        cv_folds: int = 5
        scoring: str = "f1_weighted"

    HYPERPARAMETER_CONFIG = HyperparameterTuningConfig()

    @dataclass(frozen=True)
    class CalibrationConfig:
        enable_calibration: bool = True
        method: str = "isotonic"
        cv_folds: int = 5

    CALIBRATION_CONFIG = CalibrationConfig()

    @dataclass(frozen=True)
    class ExperimentConfig:
        EXPERIMENT_NAME: str = "default"
        RANDOM_SEED: int = 42
        RESULTS_DIR: Path = RESULTS_DIR

    EXPERIMENT_CONFIG = ExperimentConfig()
    EXPERIMENT_NAME = EXPERIMENT_CONFIG.EXPERIMENT_NAME

    __all__ = [
        "BASE_DIR", "DATA_DIR", "RAW_DATA_PATH", "PROCESSED_DIR", "MODELS_DIR", "RESULTS_DIR",
        "DATA_CONFIG", "TEXT_COLUMN", "TARGET_COLUMN", "SUBSET_SIZE", "TEST_SIZE", "RANDOM_SEED", "N_JOBS",
        "PREPROCESSING_CONFIG", "PREPROCESSING_PROFILES", "TFIDF_CONFIG",
        "CLASSICAL_MODEL_CONFIG", "MODEL_CONFIG",
        "TRANSFORMER_CONFIG", "MULTITASK_CONFIG", "TOPIC_MODEL_CONFIG",
        "EVALUATION_CONFIG", "HYPERPARAMETER_CONFIG", "CALIBRATION_CONFIG",
        "EXPERIMENT_CONFIG", "EXPERIMENT_NAME",
    ]
