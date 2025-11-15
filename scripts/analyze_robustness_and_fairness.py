"""Script to analyze model robustness and performance by demographic/geographic groups.

Author: Farhad Hassani
"""


from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from cfpb_nlp.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR, TARGET_COLUMN, TEXT_COLUMN
from cfpb_nlp.analysis import (
    aggregate_performance_by_group,
    save_performance_by_group,
    test_prediction_robustness,
)
from cfpb_nlp.data import load_processed_dataframe, train_test_split_data
from cfpb_nlp.features import build_tfidf_vectorizer, load_vectorizer, transform_with_vectorizer
from cfpb_nlp.models import load_model, predict_labels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze model robustness and performance by groups."
    )
    parser.add_argument(
        "--processed-data",
        type=str,
        default=str(PROCESSED_DIR / "complaints_processed.parquet"),
        help="Path to processed parquet file.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="logistic_regression",
        help="Model name to analyze.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory to save results.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=500,
        help="Number of samples for robustness testing.",
    )
    return parser.parse_args()


def main() -> None:
    """Main analysis function."""
    args = parse_arguments()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed data from %s", args.processed_data)
    df = load_processed_dataframe(Path(args.processed_data))

    state_column = None
    company_column = None

    for col in df.columns:
        col_lower = col.lower()
        if "state" in col_lower and state_column is None:
            state_column = col
        if "company" in col_lower and company_column is None:
            company_column = col

    logger.info("Available columns: %s", list(df.columns))
    if state_column:
        logger.info("Found state column: %s", state_column)
    if company_column:
        logger.info("Found company column: %s", company_column)

    logger.info("Loading model: %s", args.model_name)
    model_path = MODELS_DIR / f"{args.model_name}.joblib"
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"

    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        logger.info("Please train a model first using scripts/train_multiple_models.py")
        return

    model = load_model(model_path)
    vectorizer = load_vectorizer(vectorizer_path)

    _, X_test, _, y_test = train_test_split_data(
        df,
        test_size=0.2,
        random_state=42,
    )

    X_test_tfidf = transform_with_vectorizer(X_test, vectorizer)
    y_pred = predict_labels(model, X_test_tfidf)

    logger.info("="*80)
    logger.info("ROBUSTNESS ANALYSIS")
    logger.info("="*80)

    logger.info("Testing prediction robustness with %d samples", args.n_samples)
    robustness_results = test_prediction_robustness(
        model,
        vectorizer,
        X_test,
        n_samples=args.n_samples,
        perturbation_types=["typos", "remove_stopwords", "swap_clauses"],
        random_seed=42,
    )

    logger.info("\nRobustness Results:")
    logger.info("  Overall stability rate: %.2f%%", robustness_results["stability_rate"] * 100)
    logger.info("  Mean confidence change: %.4f", robustness_results["mean_confidence_change"])
    logger.info("\n  Per-perturbation stability:")
    for pert_type, stability in robustness_results["per_perturbation_stability"].items():
        logger.info("    %s: %.2f%%", pert_type, stability * 100)

    robustness_path = results_dir / f"robustness_{args.model_name}.json"
    with open(robustness_path, "w") as f:
        json.dump(robustness_results, f, indent=2)
    logger.info("\nSaved robustness results to %s", robustness_path)

    if state_column or company_column:
        logger.info("\n" + "="*80)
        logger.info("PERFORMANCE BY GROUP ANALYSIS")
        logger.info("="*80)

        test_indices = df.index[-len(y_test):] if len(y_test) == len(df) else None

        if state_column:
            logger.info("\nAnalyzing performance by state...")
            if test_indices is not None:
                test_states = df.loc[test_indices, state_column].tolist()
            else:
                test_states = df[state_column].dropna().tolist()[:len(y_test)]

            if len(test_states) == len(y_test):
                state_perf = aggregate_performance_by_group(
                    y_test,
                    y_pred,
                    test_states,
                    labels=sorted(set(y_test)),
                )

                save_performance_by_group(state_perf, "state", results_dir)

                logger.info("\nTop 5 states by accuracy:")
                for _, row in state_perf.head(5).iterrows():
                    logger.info(
                        "  %s: Accuracy=%.3f, Macro F1=%.3f, N=%d",
                        row["group"],
                        row["accuracy"],
                        row["macro_f1"],
                        row["n_samples"],
                    )

                logger.info("\nBottom 5 states by accuracy:")
                for _, row in state_perf.tail(5).iterrows():
                    logger.info(
                        "  %s: Accuracy=%.3f, Macro F1=%.3f, N=%d",
                        row["group"],
                        row["accuracy"],
                        row["macro_f1"],
                        row["n_samples"],
                    )
            else:
                logger.warning(
                    "State column length (%d) doesn't match test set length (%d). Skipping state analysis.",
                    len(test_states),
                    len(y_test),
                )

        if company_column:
            logger.info("\nAnalyzing performance by company...")
            if test_indices is not None:
                test_companies = df.loc[test_indices, company_column].tolist()
            else:
                test_companies = df[company_column].dropna().tolist()[:len(y_test)]

            if len(test_companies) == len(y_test):
                company_perf = aggregate_performance_by_group(
                    y_test,
                    y_pred,
                    test_companies,
                    labels=sorted(set(y_test)),
                )

                company_perf_top = company_perf.head(20)
                save_performance_by_group(company_perf_top, "company", results_dir)

                logger.info("\nTop 5 companies by accuracy:")
                for _, row in company_perf_top.head(5).iterrows():
                    logger.info(
                        "  %s: Accuracy=%.3f, Macro F1=%.3f, N=%d",
                        row["group"],
                        row["accuracy"],
                        row["macro_f1"],
                        row["n_samples"],
                    )
            else:
                logger.warning(
                    "Company column length (%d) doesn't match test set length (%d). Skipping company analysis.",
                    len(test_companies),
                    len(y_test),
                )
    else:
        logger.info("\nNo state or company columns found. Skipping group-based analysis.")
        logger.info("To enable this analysis, ensure your data includes 'state' or 'company' columns.")

    logger.info("\n" + "="*80)
    logger.info("Analysis complete!")
    logger.info("="*80)


if __name__ == "__main__":
    main()

