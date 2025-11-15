"""Utilities for loading and splitting the CFPB complaints dataset.

Author: Farhad Hassani
"""


from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from cfpb_nlp.config import (
    PROCESSED_DIR,
    RAW_DATA_PATH,
    RANDOM_SEED,
    SUBSET_SIZE,
    TARGET_COLUMN,
    TEST_SIZE,
    TEXT_COLUMN,
)

logger = logging.getLogger(__name__)


def load_complaints_data(
    csv_path: Path = RAW_DATA_PATH,
    text_column: str = TEXT_COLUMN,
    target_column: str = TARGET_COLUMN,
    multitask_labels: list[str] | None = None,
    subset_size: int | None = SUBSET_SIZE,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Load the CFPB complaints CSV and return a cleaned DataFrame.

    Args:
        csv_path: Location of the raw CSV file.
        text_column: Name of the text feature column.
        target_column: Name of the primary target label column.
        multitask_labels: Optional list of additional label columns to load.
        subset_size: Optional maximum number of rows to load.
        random_state: Seed for reproducible sampling.

    Returns:
        DataFrame with `text`, `label` (primary), and optionally additional label columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing or invalid parameters provided.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        msg = f"CSV file not found at {csv_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    if subset_size is not None and subset_size <= 0:
        msg = f"subset_size must be positive, got {subset_size}"
        logger.error(msg)
        raise ValueError(msg)

    if not isinstance(random_state, int) or random_state < 0:
        msg = f"random_state must be a non-negative integer, got {random_state}"
        logger.error(msg)
        raise ValueError(msg)

    def _normalize(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

    expected_map = {
        _normalize(text_column): "text",
        _normalize(target_column): "label",
    }

    if multitask_labels:
        for label_col in multitask_labels:
            normalized = _normalize(label_col)
            if normalized != _normalize(target_column):
                expected_map[normalized] = normalized

    def _select_column(column_name: str) -> bool:
        return _normalize(column_name) in expected_map

    logger.info("Loading data from %s", csv_path)
    df = pd.read_csv(
        csv_path,
        dtype="string",
        encoding="utf-8",
        low_memory=False,
    )

    rename_map = {}
    for col in df.columns:
        normalized = _normalize(col)
        if normalized in expected_map:
            rename_map[col] = expected_map[normalized]

    df = df.rename(columns=rename_map)

    required_cols = ["text", "label"]
    if multitask_labels:
        required_cols.extend([_normalize(col) for col in multitask_labels])

    available_cols = [col for col in required_cols if col in df.columns]
    df = df[available_cols]

    missing_cols = set(["text", "label"]) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Required columns not found in CSV: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    initial_rows = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[~df["text"].str.strip().eq("")]

    if len(df) == 0:
        msg = "No valid data rows found after cleaning"
        logger.error(msg)
        raise ValueError(msg)

    if subset_size is not None and subset_size < len(df):
        logger.info(
            "Sampling %s rows (%.1f%% of data) with random_state=%s",
            subset_size,
            (subset_size / len(df)) * 100,
            random_state,
        )
        df = df.sample(n=subset_size, random_state=random_state)
    elif subset_size is not None and subset_size > len(df):
        logger.warning(
            "Requested subset_size (%d) exceeds available data (%d), using all available data",
            subset_size,
            len(df),
        )

    df = df.reset_index(drop=True)

    unique_labels = df["label"].nunique()
    if unique_labels < 2:
        msg = f"Dataset must contain at least 2 unique labels, found {unique_labels}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Loaded %d rows (dropped %d missing/empty entries) with %d unique labels",
        len(df),
        initial_rows - len(df),
        unique_labels,
    )
    return df


def save_processed_dataframe(
    df: pd.DataFrame,
    filename: str,
    directory: Path = PROCESSED_DIR,
    index: bool = False,
) -> Path:
    """Persist a DataFrame to parquet in the processed data directory."""
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"{filename}.parquet"
    df.to_parquet(output_path, index=index)
    logger.info("Saved processed data to %s", output_path)
    return output_path


def load_processed_dataframe(path: Path) -> pd.DataFrame:
    """Load a processed parquet DataFrame."""
    path = Path(path)
    if not path.exists():
        msg = f"Processed data not found at {path}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    logger.info("Loading processed data from %s", path)
    return pd.read_parquet(path)


def train_test_split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    stratify: bool = True,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split the dataset into train and test sets.

    Args:
        df: DataFrame with 'text' and 'label' columns.
        test_size: Fraction of data to use for testing (0.0 to 1.0).
        random_state: Seed for reproducible splitting.
        stratify: Whether to stratify by label to maintain class distribution.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) Series.

    Raises:
        ValueError: If invalid parameters or insufficient data for stratification.
    """
    if "text" not in df.columns or "label" not in df.columns:
        msg = "DataFrame must contain 'text' and 'label' columns"
        logger.error(msg)
        raise ValueError(msg)

    if not 0 < test_size < 1:
        msg = f"test_size must be between 0 and 1, got {test_size}"
        logger.error(msg)
        raise ValueError(msg)

    if len(df) < 2:
        msg = f"Insufficient data for train/test split: {len(df)} rows"
        logger.error(msg)
        raise ValueError(msg)

    if stratify:
        label_counts = df["label"].value_counts()
        min_class_size = label_counts.min()
        if min_class_size < 2:
            logger.warning(
                "Some classes have fewer than 2 samples, disabling stratification"
            )
            stratify = False

    stratify_labels = df["label"] if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )
    logger.info(
        "Created train/test split with %d train and %d test examples (%.1f%% / %.1f%%)",
        len(X_train),
        len(X_test),
        (len(X_train) / len(df)) * 100,
        (len(X_test) / len(df)) * 100,
    )
    return X_train, X_test, y_train, y_test


