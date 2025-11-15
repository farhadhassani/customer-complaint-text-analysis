"""Model training and evaluation package.

Author: Farhad Hassani
"""


from .baselines import (
    MajorityClassClassifier,
    RandomClassifier,
    StratifiedRandomClassifier,
    evaluate_baselines,
)
from .compare import (
    compare_models,
    compare_models_with_significance,
    compare_transformer_vs_tfidf,
    compute_statistical_significance,
    mcnemar_test,
    save_model_comparison,
    save_significance_results,
)
from .evaluate import (
    compute_confusion_matrix,
    compute_confusion_matrix_per_class,
    compute_metrics,
    evaluate_multitask,
    evaluate_single_task,
    extract_error_samples,
    generate_classification_report,
    predict_labels,
    save_error_analysis,
    save_metrics,
)
from .evaluate_enhanced import (
    compute_confidence_interval,
    compute_cohen_kappa,
    compute_matthews_corrcoef,
    compute_metrics_enhanced,
    compute_roc_auc_multi_class,
    cross_validate_model,
    perform_error_analysis,
)
from .hyperparameter_tuning import (
    calibrate_model,
    extract_feature_importance,
    save_feature_importance,
    tune_linear_svm,
    tune_logistic_regression,
)
from .calibration import (
    compute_brier_score,
    compute_calibration_curve_data,
    compute_calibration_metrics,
)
from .train_baseline import (
    calibrate_model,
    load_model,
    save_model,
    train_baseline_models,
    train_linear_svm,
    train_logistic_regression,
    train_multinomial_nb,
)
from .model_loader import (
    load_classical_model,
    load_model as load_model_unified,
    load_transformer_model,
    get_model_metadata,
)

try:
    from .transformer import (
        TransformerClassifier,
        compare_transformer_vs_baseline,
        domain_adaptive_pretraining,
        fine_tune_transformer,
        load_pretrained_encoder,
    )
    TRANSFORMER_AVAILABLE = True
except ImportError:
    TRANSFORMER_AVAILABLE = False

__all__ = [
    "predict_labels",
    "compute_metrics",
    "generate_classification_report",
    "compute_confusion_matrix",
    "save_metrics",
    "train_logistic_regression",
    "train_linear_svm",
    "train_multinomial_nb",
    "train_baseline_models",
    "calibrate_model",
    "save_model",
    "load_model",
    "load_model_unified",
    "load_classical_model",
    "load_transformer_model",
    "get_model_metadata",
    "compute_brier_score",
    "compute_calibration_curve_data",
    "compute_calibration_metrics",
    "compare_models",
    "compare_models_with_significance",
    "mcnemar_test",
    "save_model_comparison",
    "save_significance_results",
    "compute_confusion_matrix_per_class",
    "extract_error_samples",
    "save_error_analysis",
    "compute_metrics_enhanced",
    "compute_roc_auc_multi_class",
    "compute_cohen_kappa",
    "compute_matthews_corrcoef",
    "cross_validate_model",
    "compute_confidence_interval",
    "perform_error_analysis",
    "save_error_analysis",
    "tune_logistic_regression",
    "tune_linear_svm",
    "calibrate_model",
    "extract_feature_importance",
    "save_feature_importance",
    "MajorityClassClassifier",
    "RandomClassifier",
    "StratifiedRandomClassifier",
    "evaluate_baselines",
    "evaluate_single_task",
    "evaluate_multitask",
    "compute_statistical_significance",
    "compare_transformer_vs_tfidf",
]

if TRANSFORMER_AVAILABLE:
    __all__.extend([
        "TransformerClassifier",
        "compare_transformer_vs_baseline",
        "domain_adaptive_pretraining",
        "fine_tune_transformer",
        "load_pretrained_encoder",
    ])


