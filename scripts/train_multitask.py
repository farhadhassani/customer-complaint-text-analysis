"""Script to train multi-task classifier on TF-IDF features.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cfpb_nlp.config import (
    MODELS_DIR,
    MULTITASK_CONFIG,
    PROCESSED_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET_COLUMN,
    TEXT_COLUMN,
    TEST_SIZE,
)
from cfpb_nlp.data import load_processed_dataframe, train_test_split_data
from cfpb_nlp.features import build_tfidf_vectorizer, fit_vectorizer, transform_with_vectorizer
from src.models.multitask import (
    load_multitask_model,
    save_multitask_model,
    train_multitask_classifier,
)
from src.models.evaluate_multitask import (
    compute_cooccurrence_matrix,
    compute_multitask_metrics,
    evaluate_hierarchical_consistency,
    save_multitask_metrics,
)
from src.viz.plots import plot_cooccurrence_heatmap, plot_hierarchical_consistency

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train multi-task classifier for CFPB complaints."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(PROCESSED_DIR / "complaints_processed.parquet"),
        help="Path to processed parquet file.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=MULTITASK_CONFIG.MULTITASK_LABELS,
        help="List of tasks (e.g., product issue).",
    )
    parser.add_argument(
        "--loss-weights",
        type=float,
        nargs="+",
        default=None,
        help="Loss weights for each task (must match number of tasks).",
    )
    parser.add_argument(
        "--shared-dim",
        type=int,
        default=MULTITASK_CONFIG.MULTITASK_SHARED_DIM,
        help="Optional shared representation dimensionality.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODELS_DIR),
        help="Directory to save model.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory to save results.",
    )
    return parser.parse_args()


def main() -> None:
    """Main training function."""
    args = parse_arguments()

    logger.info("Loading data from %s", args.processed_data)
    df = load_processed_dataframe(Path(args.processed_data))

    tasks = args.tasks
    available_cols = set(df.columns)

    task_cols = {}
    for task in tasks:
        normalized = task.lower().replace(" ", "_")
        if normalized in available_cols:
            task_cols[task] = normalized
        elif task in available_cols:
            task_cols[task] = task
        else:
            logger.warning("Task '%s' not found in data columns: %s", task, list(available_cols))

    if len(task_cols) < 2:
        logger.error("Need at least 2 tasks for multi-task learning. Found: %s", list(task_cols.keys()))
        return

    logger.info("Using tasks: %s", list(task_cols.keys()))

    y_dict = {}
    for task, col in task_cols.items():
        y_dict[task] = df[col].dropna().tolist()
        logger.info("Task '%s': %d samples", task, len(y_dict[task]))

    min_len = min(len(labels) for labels in y_dict.values())
    for task in y_dict:
        y_dict[task] = y_dict[task][:min_len]

    primary_task = tasks[0]
    if primary_task not in task_cols:
        primary_task = list(task_cols.keys())[0]

    df_split = df.iloc[:min_len].copy()
    df_split["primary_label"] = df_split[task_cols[primary_task]]

    X_train, X_test, _, _ = train_test_split_data(
        df_split,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    train_indices = X_train.index.tolist()
    test_indices = X_test.index.tolist()

    y_dict_train = {task: [y_dict[task][i] for i in train_indices] for task in y_dict}
    y_dict_test = {task: [y_dict[task][i] for i in test_indices] for task in y_dict}

    logger.info("Building TF-IDF features...")
    vectorizer = build_tfidf_vectorizer()
    vectorizer, X_train_tfidf = fit_vectorizer(X_train.tolist(), vectorizer)
    X_test_tfidf = transform_with_vectorizer(X_test.tolist(), vectorizer)

    if args.loss_weights:
        if len(args.loss_weights) != len(tasks):
            logger.error("Number of loss weights must match number of tasks")
            return
        loss_weights = {task: weight for task, weight in zip(tasks, args.loss_weights)}
    else:
        loss_weights = MULTITASK_CONFIG.MULTITASK_LOSS_WEIGHTS

    logger.info("Training multi-task classifier...")
    model = train_multitask_classifier(
        X_train=X_train_tfidf,
        y_dict_train=y_dict_train,
        tasks=list(task_cols.keys()),
        loss_weights=loss_weights,
        shared_dim=args.shared_dim,
    )

    output_dir = Path(args.output_dir)
    model_path = output_dir / "multitask_tfidf.joblib"
    label_encoders_dir = output_dir / "label_encoders"

    save_multitask_model(model, model_path, label_encoders_dir)

    logger.info("Evaluating on test set...")
    y_pred_dict = model.predict(X_test_tfidf)

    y_pred_dict_list = {task: list(preds) for task, preds in y_pred_dict.items()}

    metrics = compute_multitask_metrics(y_dict_test, y_pred_dict_list)

    cooccurrence = compute_cooccurrence_matrix(y_dict_train, primary_task, tasks[1] if len(tasks) > 1 else None)
    consistency = evaluate_hierarchical_consistency(
        y_pred_dict_list,
        cooccurrence,
        primary_task,
        tasks[1] if len(tasks) > 1 else None,
    )

    metrics["hierarchical_consistency"] = consistency

    results_dir = Path(args.results_dir)
    metrics_path = save_multitask_metrics(metrics, results_dir / "multitask_metrics.json")

    logger.info("\n" + "="*80)
    logger.info("MULTI-TASK CLASSIFICATION RESULTS")
    logger.info("="*80)

    for task in tasks:
        if task in metrics["per_task"]:
            task_metrics = metrics["per_task"][task]
            logger.info("\nTask: %s", task)
            logger.info("  Accuracy: %.4f", task_metrics["accuracy"])
            logger.info("  Macro F1: %.4f", task_metrics["macro_f1"])
            logger.info("  Weighted F1: %.4f", task_metrics["weighted_f1"])

    if consistency:
        logger.info("\nHierarchical Consistency:")
        logger.info("  Consistency Rate: %.2f%%", consistency["consistency_rate"] * 100)
        logger.info("  Consistent: %d", consistency["consistent"])
        logger.info("  Inconsistent: %d", consistency["inconsistent"])

    plot_cooccurrence_heatmap(
        cooccurrence,
        title="Product-Issue Co-occurrence (Training Data)",
        save_path=results_dir / "cooccurrence_heatmap.png",
    )

    if consistency:
        plot_hierarchical_consistency(
            consistency_rate=consistency["consistency_rate"],
            total_predictions=consistency["total_predictions"],
            consistent=consistency["consistent"],
            inconsistent=consistency["inconsistent"],
            save_path=results_dir / "hierarchical_consistency.png",
        )

    logger.info("\nResults saved to %s", results_dir)
    logger.info("="*80)


if __name__ == "__main__":
    main()

