"""Unified pipeline script supporting all model types (classical, transformer, multitask).
Author: Farhad Hassani

This is the primary entry point for running end-to-end experiments.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from cfpb_nlp.config import (
    CALIBRATION_CONFIG,
    CLASSICAL_MODEL_CONFIG,
    DATA_CONFIG,
    EVALUATION_CONFIG,
    EXPERIMENT_CONFIG,
    MODELS_DIR,
    MULTITASK_CONFIG,
    PREPROCESSING_CONFIG,
    PROCESSED_DIR,
    RAW_DATA_PATH,
    RESULTS_DIR,
    TFIDF_CONFIG,
    TOPIC_MODEL_CONFIG,
    TRANSFORMER_CONFIG,
)
from cfpb_nlp.data import (
    create_preprocessor_from_config,
    load_complaints_data,
    load_processed_dataframe,
    preprocess_corpus,
    train_test_split_data,
)
from cfpb_nlp.features import (
    build_tfidf_vectorizer,
    fit_vectorizer,
    save_vectorizer,
    transform_with_vectorizer,
)
from src.models.calibration import compute_calibration_metrics
from src.models.evaluate import (
    compute_confusion_matrix,
    compute_metrics,
    extract_error_samples,
    generate_classification_report,
    predict_labels,
    save_error_analysis,
    save_metrics,
)
from src.models.evaluate_multitask import (
    compute_cooccurrence_matrix,
    compute_multitask_metrics,
    evaluate_hierarchical_consistency,
    save_multitask_metrics,
)
from src.models.multitask import (
    load_multitask_model,
    save_multitask_model,
    train_multitask_classifier,
)
from src.models.train_baseline import (
    calibrate_model,
    save_model,
    train_baseline_models,
    train_logistic_regression,
)
from src.models.hyperparameter_tuning import (
    extract_feature_importance,
    save_feature_importance,
)
from src.utils.experiment_logger import ExperimentLogger
from src.viz.plots import (
    plot_confusion_matrix,
    plot_cooccurrence_heatmap,
    plot_hierarchical_consistency,
    plot_reliability_diagram,
)

try:
    from cfpb_nlp.models.transformer import (
        evaluate_transformer_model,
        plot_transformer_confusion_matrix,
        train_transformer_classifier,
    )
    TRANSFORMER_AVAILABLE = True
except ImportError:
    TRANSFORMER_AVAILABLE = False

try:
    from src.analysis.topic_modeling import fit_nmf_topics, save_topics
    TOPIC_MODELING_AVAILABLE = True
except ImportError:
    TOPIC_MODELING_AVAILABLE = False

logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Unified pipeline for CFPB complaint analysis with multiple model types."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["classical", "transformer", "multitask_classical", "multitask_transformer"],
        default="classical",
        help="Model type to train.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=EXPERIMENT_CONFIG.EXPERIMENT_NAME,
        help="Experiment name for result organization.",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=str(RAW_DATA_PATH),
        help="Path to CFPB complaints CSV.",
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=None,
        help="Path to preprocessed parquet (if available).",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=DATA_CONFIG.SUBSET_SIZE,
        help="Maximum number of samples to use.",
    )
    parser.add_argument(
        "--preprocessing-profile",
        type=str,
        choices=["light", "standard", "aggressive"],
        default="standard",
        help="Preprocessing profile to use.",
    )
    parser.add_argument(
        "--skip-topic-modeling",
        action="store_true",
        help="Skip topic modeling (even if enabled in config).",
    )
    parser.add_argument(
        "--skip-interpretability",
        action="store_true",
        help="Skip interpretability analysis (even if enabled in config).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DATA_CONFIG.RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def configure_logging(experiment_dir: Path) -> None:
    """Configure logging to file and console."""
    log_path = experiment_dir / "pipeline.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )
    logger.info("Logging configured. Log file: %s", log_path)


def load_and_preprocess_data(
    csv_path: Path,
    processed_path: Optional[Path],
    subset_size: Optional[int],
    preprocessing_profile: str,
    random_seed: int,
    multitask_labels: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load and preprocess data."""
    if processed_path and Path(processed_path).exists():
        logger.info("Loading preprocessed data from %s", processed_path)
        df = load_processed_dataframe(Path(processed_path))
    else:
        logger.info("Loading raw data from %s", csv_path)
        df = load_complaints_data(
            csv_path=csv_path,
            text_column=DATA_CONFIG.TEXT_COLUMN,
            target_column=DATA_CONFIG.TARGET_COLUMN,
            multitask_labels=multitask_labels,
            subset_size=subset_size,
            random_state=random_seed,
        )

        logger.info("Preprocessing text with profile: %s", preprocessing_profile)
        from cfpb_nlp.config import PREPROCESSING_PROFILES
        preprocessor = create_preprocessor_from_config(
            PREPROCESSING_PROFILES[preprocessing_profile]
        )
        text_column = "text" if "text" in df.columns else DATA_CONFIG.TEXT_COLUMN
        processed_text = preprocess_corpus(df[text_column], preprocessor)
        df[text_column] = processed_text

        processed_path = PROCESSED_DIR / "complaints_processed.parquet"
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(processed_path, index=False)
        logger.info("Saved processed data to %s", processed_path)

    return df


def train_classical_model(
    X_train,
    y_train,
    X_test,
    y_test,
    experiment_dir: Path,
    model_name: str = "logistic_regression",
) -> Dict:
    """Train and evaluate a classical TF-IDF + linear model."""
    logger.info("Training classical model: %s", model_name)

    vectorizer = build_tfidf_vectorizer()
    vectorizer, X_train_tfidf = fit_vectorizer(X_train.tolist(), vectorizer)
    X_test_tfidf = transform_with_vectorizer(X_test.tolist(), vectorizer)

    if model_name == "logistic_regression":
        model = train_logistic_regression(X_train_tfidf, y_train.tolist())
    else:
        models_dict = train_baseline_models(
            X_train_tfidf,
            y_train.tolist(),
            models=[model_name],
            calibrate=CALIBRATION_CONFIG.enable_calibration,
        )
        model = models_dict[model_name]

    if CALIBRATION_CONFIG.enable_calibration and not hasattr(model, "calibrated_classifiers_"):
        logger.info("Calibrating model probabilities...")
        model = calibrate_model(
            model,
            X_train_tfidf,
            y_train.tolist(),
            method=CALIBRATION_CONFIG.method,
            cv=CALIBRATION_CONFIG.cv_folds,
        )

    model_path = experiment_dir / f"{model_name}.joblib"
    vectorizer_path = experiment_dir / "tfidf_vectorizer.joblib"
    save_model(model, model_path)
    save_vectorizer(vectorizer, vectorizer_path)

    y_pred = predict_labels(model, X_test_tfidf)
    if hasattr(model, "classes_"):
        labels = list(model.classes_)
    else:
        labels = sorted(y_test.unique())

    metrics = compute_metrics(y_test.tolist(), y_pred, labels=labels)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test_tfidf)
        calibration_metrics = compute_calibration_metrics(
            y_test.tolist(), y_proba, labels=labels
        )
        metrics["calibration"] = calibration_metrics

    save_metrics(metrics, experiment_dir / f"{model_name}_metrics.json")

    confusion = compute_confusion_matrix(y_test.tolist(), y_pred, labels=labels)
    plot_confusion_matrix(
        confusion,
        labels=labels,
        title=f"{model_name} - Confusion Matrix",
        save_path=experiment_dir / f"confusion_matrix_{model_name}.png",
    )

    if hasattr(model, "predict_proba") and "calibration" in metrics:
        plot_reliability_diagram(
            y_test.tolist(),
            y_proba,
            label=labels[0],
            labels=labels,
            save_path=experiment_dir / f"calibration_reliability_{model_name}.png",
            title=f"{model_name} - Reliability Diagram",
        )

    if EVALUATION_CONFIG.perform_error_analysis:
        error_df = extract_error_samples(
            y_true=y_test.tolist(),
            y_pred=y_pred,
            texts=X_test.tolist(),
            model=model,
            X=X_test_tfidf,
            labels=labels,
        )
        save_error_analysis(
            error_df,
            model_name,
            experiment_dir,
        )

    return {
        "model": model,
        "vectorizer": vectorizer,
        "metrics": metrics,
        "y_pred": y_pred,
        "labels": labels,
    }


def train_transformer_model(
    texts_train: List[str],
    labels_train: List[str],
    texts_test: List[str],
    labels_test: List[str],
    experiment_dir: Path,
) -> Dict:
    """Train and evaluate a transformer model."""
    if not TRANSFORMER_AVAILABLE:
        raise ImportError("Transformer models not available. Install transformers and torch.")

    logger.info("Training transformer model...")

    model_name_or_path = TRANSFORMER_CONFIG.TRANSFORMER_BASE_MODEL_NAME
    if TRANSFORMER_CONFIG.USE_DOMAIN_ADAPTIVE_PRETRAINING:
        domain_adapted_path = MODELS_DIR / "distilbert_cfpb_pretrained"
        if domain_adapted_path.exists():
            model_name_or_path = str(domain_adapted_path)
            logger.info("Using domain-adapted model: %s", model_name_or_path)

    model, tokenizer, label_mappings = train_transformer_classifier(
        texts_train=texts_train,
        labels_train=labels_train,
        texts_val=None,
        labels_val=None,
        model_name_or_path=model_name_or_path,
        output_dir=experiment_dir / "transformer_model",
        num_epochs=TRANSFORMER_CONFIG.num_epochs,
        batch_size=TRANSFORMER_CONFIG.batch_size,
        learning_rate=TRANSFORMER_CONFIG.learning_rate,
        max_length=TRANSFORMER_CONFIG.max_length,
        early_stopping_patience=TRANSFORMER_CONFIG.early_stopping_patience,
        device=TRANSFORMER_CONFIG.device,
        random_seed=DATA_CONFIG.RANDOM_SEED,
    )

    metrics = evaluate_transformer_model(
        model=model,
        tokenizer=tokenizer,
        texts=texts_test,
        labels=labels_test,
        label_mappings=label_mappings,
        batch_size=TRANSFORMER_CONFIG.batch_size,
        max_length=TRANSFORMER_CONFIG.max_length,
        device=TRANSFORMER_CONFIG.device,
    )

    device = TRANSFORMER_CONFIG.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    import torch
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(0, len(texts_test), TRANSFORMER_CONFIG.batch_size):
            batch_texts = texts_test[i : i + TRANSFORMER_CONFIG.batch_size]
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=TRANSFORMER_CONFIG.max_length,
                return_tensors="pt",
            )
            encodings = {k: v.to(device) for k, v in encodings.items()}
            outputs = model(**encodings)
            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            id_to_label = label_mappings["id_to_label"]
            batch_labels = [id_to_label[str(int(pred))] for pred in batch_preds]
            predictions.extend(batch_labels)

    labels = sorted(set(labels_test))
    confusion = compute_confusion_matrix(labels_test, predictions, labels=labels)
    plot_transformer_confusion_matrix(
        y_true=labels_test,
        y_pred=predictions,
        labels=labels,
        save_path=experiment_dir / "confusion_matrix_transformer.png",
        title="Transformer Model - Confusion Matrix",
    )

    return {
        "model": model,
        "tokenizer": tokenizer,
        "label_mappings": label_mappings,
        "metrics": metrics,
        "y_pred": predictions,
        "labels": labels,
    }


def train_multitask_classical(
    X_train,
    y_dict_train: Dict[str, List[str]],
    X_test,
    y_dict_test: Dict[str, List[str]],
    experiment_dir: Path,
) -> Dict:
    """Train and evaluate a multi-task classical model."""
    logger.info("Training multi-task classical model...")

    vectorizer = build_tfidf_vectorizer()
    vectorizer, X_train_tfidf = fit_vectorizer(X_train.tolist(), vectorizer)
    X_test_tfidf = transform_with_vectorizer(X_test.tolist(), vectorizer)

    tasks = list(y_dict_train.keys())
    model = train_multitask_classifier(
        X_train=X_train_tfidf,
        y_dict_train=y_dict_train,
        tasks=tasks,
        loss_weights=MULTITASK_CONFIG.MULTITASK_LOSS_WEIGHTS,
        shared_dim=MULTITASK_CONFIG.MULTITASK_SHARED_DIM,
    )

    model_path = experiment_dir / "multitask_tfidf.joblib"
    label_encoders_dir = experiment_dir / "label_encoders"
    save_multitask_model(model, model_path, label_encoders_dir)

    y_pred_dict = model.predict(X_test_tfidf)
    y_pred_dict_list = {task: list(preds) for task, preds in y_pred_dict.items()}

    metrics = compute_multitask_metrics(y_dict_test, y_pred_dict_list)

    primary_task = tasks[0]
    auxiliary_task = tasks[1] if len(tasks) > 1 else None
    if auxiliary_task:
        cooccurrence = compute_cooccurrence_matrix(y_dict_train, primary_task, auxiliary_task)
        consistency = evaluate_hierarchical_consistency(
            y_pred_dict_list,
            cooccurrence,
            primary_task,
            auxiliary_task,
        )
        metrics["hierarchical_consistency"] = consistency

        plot_cooccurrence_heatmap(
            cooccurrence,
            title="Product-Issue Co-occurrence",
            save_path=experiment_dir / "cooccurrence_heatmap.png",
        )
        plot_hierarchical_consistency(
            consistency_rate=consistency["consistency_rate"],
            total_predictions=consistency["total_predictions"],
            consistent=consistency["consistent"],
            inconsistent=consistency["inconsistent"],
            save_path=experiment_dir / "hierarchical_consistency.png",
        )

    save_multitask_metrics(metrics, experiment_dir / "multitask_metrics.json")

    return {
        "model": model,
        "vectorizer": vectorizer,
        "metrics": metrics,
        "y_pred_dict": y_pred_dict_list,
        "tasks": tasks,
    }


def run_interpretability_analysis(
    model,
    vectorizer,
    X_test,
    y_test,
    labels: List[str],
    experiment_dir: Path,
    model_name: str,
) -> None:
    """Run interpretability analysis for classical models."""
    if not EVALUATION_CONFIG.RUN_INTERPRETABILITY:
        return

    logger.info("Running interpretability analysis...")

    try:
        feature_importance = extract_feature_importance(
            model=model,
            vectorizer=vectorizer,
            top_n=50,
        )

        save_feature_importance(
            feature_importance,
            experiment_dir / f"top_features_{model_name}.json",
        )

        logger.info("Saved feature importance to %s", experiment_dir / f"top_features_{model_name}.json")
    except Exception as e:
        logger.warning("Could not extract feature importance: %s", e)


def run_topic_modeling(
    texts: List[str],
    labels: Optional[List[str]],
    experiment_dir: Path,
) -> None:
    """Run topic modeling analysis."""
    if not TOPIC_MODELING_AVAILABLE:
        logger.warning("Topic modeling not available")
        return

    logger.info("Running topic modeling...")

    try:
        nmf_model, topic_vectorizer, topics = fit_nmf_topics(
            texts,
            n_topics=TOPIC_MODEL_CONFIG.n_topics,
            max_features=TOPIC_MODEL_CONFIG.max_features,
        )

        save_topics(topics, experiment_dir / "topics.json")

        if labels:
            from src.analysis.topic_modeling import (
                compute_topic_label_distribution,
                compute_topic_metrics,
                save_topic_label_stats,
            )
            import numpy as np

            topic_matrix = nmf_model.transform(topic_vectorizer.transform(texts))

            topic_metrics = compute_topic_metrics(
                nmf_model,
                topic_vectorizer,
                n_top_words=TOPIC_MODEL_CONFIG.n_top_words,
            )

            topic_label_dist = compute_topic_label_distribution(
                nmf_model,
                topic_matrix,
                labels,
            )

            save_topic_label_stats(
                topic_metrics,
                topic_label_dist,
                experiment_dir / "topics_with_label_stats.json",
            )

        logger.info("Saved topics to %s", experiment_dir / "topics.json")
    except Exception as e:
        logger.warning("Topic modeling failed: %s", e)


def save_experiment_config(experiment_dir: Path, args: argparse.Namespace) -> None:
    """Save full experiment configuration."""
    config_dict = {
        "model_type": args.model_type,
        "experiment_name": args.experiment_name,
        "preprocessing_profile": args.preprocessing_profile,
        "subset_size": args.subset_size,
        "random_seed": args.random_seed,
        "data_config": {
            "TEXT_COLUMN": DATA_CONFIG.TEXT_COLUMN,
            "TARGET_COLUMN": DATA_CONFIG.TARGET_COLUMN,
            "TEST_SIZE": DATA_CONFIG.TEST_SIZE,
        },
        "tfidf_config": {
            "max_features": TFIDF_CONFIG.max_features,
            "ngram_range": TFIDF_CONFIG.ngram_range,
        },
        "transformer_config": {
            "base_model": TRANSFORMER_CONFIG.TRANSFORMER_BASE_MODEL_NAME,
            "use_domain_adaptation": TRANSFORMER_CONFIG.USE_DOMAIN_ADAPTIVE_PRETRAINING,
        } if TRANSFORMER_AVAILABLE else None,
        "multitask_config": {
            "enabled": MULTITASK_CONFIG.MULTITASK_ENABLED,
            "labels": MULTITASK_CONFIG.MULTITASK_LABELS,
            "loss_weights": MULTITASK_CONFIG.MULTITASK_LOSS_WEIGHTS,
        },
    }

    config_path = experiment_dir / "config_used.json"
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    logger.info("Saved experiment config to %s", config_path)


def main() -> None:
    """Main pipeline function."""
    args = parse_arguments()

    experiment_logger = ExperimentLogger(
        experiment_name=args.experiment_name,
        base_results_dir=RESULTS_DIR,
        create_timestamped_folder=True,
    )
    experiment_dir = experiment_logger.get_experiment_dir()

    configure_logging(experiment_dir)

    logger.info("="*80)
    logger.info("STARTING UNIFIED PIPELINE")
    logger.info("="*80)
    logger.info("Model type: %s", args.model_type)
    logger.info("Experiment name: %s", args.experiment_name)
    logger.info("Experiment directory: %s", experiment_dir)

    multitask_labels = None
    if "multitask" in args.model_type:
        multitask_labels = MULTITASK_CONFIG.MULTITASK_LABELS

    df = load_and_preprocess_data(
        csv_path=Path(args.csv_path),
        processed_path=Path(args.processed_data) if args.processed_data else None,
        subset_size=args.subset_size,
        preprocessing_profile=args.preprocessing_profile,
        random_seed=args.random_seed,
        multitask_labels=multitask_labels,
    )

    if "multitask" in args.model_type:
        X_train, X_test, y_train, y_test = train_test_split_data(
            df,
            test_size=DATA_CONFIG.TEST_SIZE,
            random_state=args.random_seed,
        )

        primary_target = DATA_CONFIG.TARGET_COLUMN
        y_dict_train = {}
        y_dict_test = {}
        for task in MULTITASK_CONFIG.MULTITASK_LABELS:
            if task == primary_target:
                column_name = "label"
            else:
                column_name = task

            if column_name in df.columns:
                y_dict_train[task] = df.loc[y_train.index, column_name].dropna().tolist()
                y_dict_test[task] = df.loc[y_test.index, column_name].dropna().tolist()
                logger.info("Loaded %d train, %d test samples for task '%s'",
                           len(y_dict_train[task]), len(y_dict_test[task]), task)
            else:
                logger.warning("Task '%s' (column '%s') not found in data columns: %s",
                             task, column_name, list(df.columns))
    else:
        X_train, X_test, y_train, y_test = train_test_split_data(
            df,
            test_size=DATA_CONFIG.TEST_SIZE,
            random_state=args.random_seed,
        )

    logger.info("Train set: %d samples, Test set: %d samples", len(X_train), len(X_test))

    if args.model_type == "classical":
        results = train_classical_model(
            X_train,
            y_train,
            X_test,
            y_test,
            experiment_dir,
            model_name="logistic_regression",
        )

        if not args.skip_interpretability:
            run_interpretability_analysis(
                results["model"],
                results["vectorizer"],
                X_test,
                y_test,
                results["labels"],
                experiment_dir,
                "logistic_regression",
            )

    elif args.model_type == "transformer":
        if not TRANSFORMER_AVAILABLE:
            logger.error("Transformer models not available. Install transformers and torch.")
            return

        results = train_transformer_model(
            X_train.tolist(),
            y_train.tolist(),
            X_test.tolist(),
            y_test.tolist(),
            experiment_dir,
        )

    elif args.model_type == "multitask_classical":
        results = train_multitask_classical(
            X_train,
            y_dict_train,
            X_test,
            y_dict_test,
            experiment_dir,
        )

    elif args.model_type == "multitask_transformer":
        logger.error("Multi-task transformer not yet implemented")
        return

    else:
        logger.error("Unknown model type: %s", args.model_type)
        return

    if EVALUATION_CONFIG.RUN_TOPIC_MODELING and not args.skip_topic_modeling:
        run_topic_modeling(
            texts=X_train.tolist(),
            labels=y_train.tolist() if "multitask" not in args.model_type else None,
            experiment_dir=experiment_dir,
        )

    save_experiment_config(experiment_dir, args)

    summary = {
        "model_type": args.model_type,
        "metrics": results["metrics"],
        "experiment_dir": str(experiment_dir),
    }
    experiment_logger.save_summary(summary)

    logger.info("="*80)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*80)
    logger.info("Results saved to: %s", experiment_dir)
    logger.info("Metrics: %s", json.dumps(results["metrics"], indent=2, default=str))


if __name__ == "__main__":
    main()

