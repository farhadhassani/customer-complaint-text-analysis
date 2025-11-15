"""Script to train and compare multiple baseline models.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cfpb_nlp.config import (
    EXPERIMENT_NAME,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_SIZE,
)
from cfpb_nlp.data import load_processed_dataframe, train_test_split_data
from cfpb_nlp.features import build_tfidf_vectorizer, fit_vectorizer, save_vectorizer, transform_with_vectorizer
from cfpb_nlp.models import (
    calibrate_model,
    compare_models,
    compare_models_with_significance,
    compute_brier_score,
    compute_calibration_metrics,
    compute_metrics,
    extract_error_samples,
    predict_labels,
    save_error_analysis,
    save_metrics,
    save_model_comparison,
    save_significance_results,
    train_baseline_models,
    train_linear_svm,
    train_logistic_regression,
    train_multinomial_nb,
)
from cfpb_nlp.utils import ExperimentLogger
from cfpb_nlp.viz import (
    plot_calibration_comparison,
    plot_metrics_comparison,
    plot_per_class_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train and compare multiple baseline models.")
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(PROCESSED_DIR / "complaints_processed.parquet"),
        help="Path to processed parquet file.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Fraction of data for testing.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory to save results.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic_regression", "linear_svm", "multinomial_nb"],
        choices=["logistic_regression", "linear_svm", "multinomial_nb"],
        help="Models to train.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate models for probability output.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=EXPERIMENT_NAME,
        help="Experiment name for result folder organization.",
    )
    return parser.parse_args()


def main() -> None:
    """Main training and comparison function."""
    args = parse_arguments()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    experiment_logger = ExperimentLogger(
        experiment_name=args.experiment_name,
        base_results_dir=results_dir,
        create_timestamped_folder=True,
    )
    experiment_dir = experiment_logger.get_experiment_dir()
    logger.info("Experiment directory: %s", experiment_dir)

    logger.info("Loading processed data from %s", args.processed_data)
    df = load_processed_dataframe(Path(args.processed_data))

    X_train, X_test, y_train, y_test = train_test_split_data(
        df,
        test_size=args.test_size,
        random_state=args.random_seed,
    )

    logger.info("Building TF-IDF features")
    vectorizer = build_tfidf_vectorizer()
    vectorizer, X_train_tfidf = fit_vectorizer(X_train, vectorizer)
    X_test_tfidf = transform_with_vectorizer(X_test, vectorizer)

    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    save_vectorizer(vectorizer, vectorizer_path)

    logger.info("Training models: %s", args.models)
    models = train_baseline_models(
        X_train_tfidf,
        y_train,
        models_to_train=args.models,
        calibrate=args.calibrate,
    )

    label_counts = y_train.value_counts()
    majority_classes = label_counts.head(3).index.tolist()
    minority_classes = label_counts.tail(3).index.tolist()
    logger.info("Majority classes: %s", majority_classes)
    logger.info("Minority classes: %s", minority_classes)

    metrics_dict = {}
    calibration_metrics_dict = {}
    labels = sorted(y_test.unique())

    for model_name, model in models.items():
        logger.info("Evaluating %s", model_name)
        y_pred = predict_labels(model, X_test_tfidf)
        metrics = compute_metrics(y_test, y_pred, labels=labels)

        per_class_f1 = {item["label"]: item["f1"] for item in metrics["per_class"]}
        majority_f1 = np.mean([per_class_f1.get(c, 0) for c in majority_classes if c in per_class_f1])
        minority_f1 = np.mean([per_class_f1.get(c, 0) for c in minority_classes if c in per_class_f1])

        metrics["majority_f1"] = float(majority_f1)
        metrics["minority_f1"] = float(minority_f1)
        metrics_dict[model_name] = metrics

        try:
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test_tfidf)
                cal_metrics = compute_calibration_metrics(y_test, y_proba, labels=labels)
                calibration_metrics_dict[model_name] = cal_metrics
                logger.info("  Brier score: %.4f", cal_metrics["brier_score"])
            else:
                logger.info("  Model does not support probability prediction, skipping calibration")
        except Exception as e:
            logger.warning("  Could not compute calibration metrics: %s", str(e))

        metrics_path = results_dir / f"{model_name}_metrics.json"
        save_metrics(metrics, metrics_path)

        experiment_logger.save_metrics(metrics, model_name)

        model_path = MODELS_DIR / f"{model_name}.joblib"
        from src.models.train_baseline import save_model
        save_model(model, model_path)

        plot_per_class_metrics(
            metrics,
            save_path=results_dir / f"{model_name}_per_class_metrics.png",
            title=f"{model_name.replace('_', ' ').title()} - Per-Class Metrics",
        )

    logger.info("Comparing models with statistical significance testing")
    comparison_df, significance_results = compare_models_with_significance(
        models, X_test_tfidf, y_test, labels=labels
    )
    comparison_path = save_model_comparison(comparison_df, results_dir / "model_comparison.csv")
    logger.info("Model comparison saved to %s", comparison_path)

    sig_path = save_significance_results(
        significance_results, results_dir / "model_comparison_stats.json"
    )
    logger.info("Significance test results saved to %s", sig_path)

    logger.info("Extracting error samples for analysis")
    for model_name, model in models.items():
        try:
            y_pred = predict_labels(model, X_test_tfidf)
            error_df = extract_error_samples(
                y_true=y_test,
                y_pred=y_pred,
                texts=X_test.tolist() if hasattr(X_test, 'tolist') else list(X_test),
                model=model,
                X=X_test_tfidf,
                labels=labels,
                max_samples_per_class=20,
            )
            save_error_analysis(error_df, model_name, results_dir)
        except Exception as e:
            logger.warning("Could not extract error samples for %s: %s", model_name, str(e))

    plot_metrics_comparison(
        metrics_dict,
        save_path=results_dir / "model_comparison.png",
        title="Model Metrics Comparison",
    )

    if calibration_metrics_dict:
        plot_calibration_comparison(
            calibration_metrics_dict,
            save_path=results_dir / "model_calibration_comparison.png",
            title="Model Calibration Comparison (Brier Score)",
        )
        logger.info("Calibration comparison plot saved")

    logger.info("\n" + "="*80)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("="*80)
    for model_name in models.keys():
        metrics = metrics_dict[model_name]
        logger.info(f"\n{model_name}:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Macro F1: {metrics['macro_f1']:.4f}")
        logger.info(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
        logger.info(f"  Majority classes F1: {metrics.get('majority_f1', 'N/A'):.4f}")
        logger.info(f"  Minority classes F1: {metrics.get('minority_f1', 'N/A'):.4f}")
        if model_name in calibration_metrics_dict:
            logger.info(f"  Brier score: {calibration_metrics_dict[model_name]['brier_score']:.4f}")

    logger.info("\nTraining and comparison completed successfully")
    logger.info("Best model (by accuracy): %s (Accuracy: %.4f)",
                comparison_df.iloc[0]["model"],
                comparison_df.iloc[0]["accuracy"])

    import cfpb_nlp.config as config as cfg_module
    config_dict = {
        "experiment_name": args.experiment_name,
        "random_seed": RANDOM_SEED,
        "test_size": args.test_size,
        "models": args.models,
        "calibrate": args.calibrate,
        "subset_size": None,
        "tfidf_config": {
            "max_features": cfg_module.TFIDF_CONFIG.max_features,
            "ngram_range": cfg_module.TFIDF_CONFIG.ngram_range,
            "min_df": cfg_module.TFIDF_CONFIG.min_df,
            "max_df": cfg_module.TFIDF_CONFIG.max_df,
        },
        "model_configs": {
            "logistic_regression": cfg_module.MODEL_CONFIG.logistic_regression,
            "linear_svm": cfg_module.MODEL_CONFIG.linear_svm,
            "multinomial_nb": cfg_module.MODEL_CONFIG.multinomial_nb,
        },
    }

    experiment_logger.save_config(config_dict)

    summary = {
        "best_model": comparison_df.iloc[0]["model"],
        "best_accuracy": float(comparison_df.iloc[0]["accuracy"]),
        "best_macro_f1": float(comparison_df.iloc[0]["macro_f1"]),
        "best_weighted_f1": float(comparison_df.iloc[0]["weighted_f1"]),
        "models_trained": list(models.keys()),
        "significance_tests": len(significance_results),
    }

    experiment_logger.save_summary(summary)

    logger.info("\nExperiment logged to: %s", experiment_dir)


if __name__ == "__main__":
    main()

