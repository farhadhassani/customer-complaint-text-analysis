"""Unit tests for data loading utilities.

Author: Farhad Hassani
"""


from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.load_data import (
    load_complaints_data,
    load_processed_dataframe,
    save_processed_dataframe,
    train_test_split_data,
)


def test_load_complaints_data(sample_csv):
    """Test loading complaints data from CSV."""
    df = load_complaints_data(
        csv_path=sample_csv,
        text_column="consumer_complaint_narrative",
        target_column="product",
        subset_size=None,
    )
    assert not df.empty
    assert list(df.columns) == ["text", "label"]
    assert df["text"].dtype == "string"


def test_load_complaints_data_nonexistent():
    """Test loading non-existent CSV."""
    fake_path = Path("nonexistent_file.csv")
    with pytest.raises(FileNotFoundError):
        load_complaints_data(csv_path=fake_path)


def test_load_complaints_data_subset_size(sample_csv):
    """Test loading with subset size."""
    df = load_complaints_data(
        csv_path=sample_csv,
        text_column="consumer_complaint_narrative",
        target_column="product",
        subset_size=2,
    )
    assert len(df) <= 2


def test_load_complaints_data_invalid_subset_size(sample_csv):
    """Test loading with invalid subset size."""
    with pytest.raises(ValueError, match="must be positive"):
        load_complaints_data(
            csv_path=sample_csv,
            subset_size=-1,
        )


def test_load_complaints_data_invalid_random_state(sample_csv):
    """Test loading with invalid random state."""
    with pytest.raises(ValueError, match="non-negative integer"):
        load_complaints_data(
            csv_path=sample_csv,
            random_state=-1,
        )


def test_train_test_split_data(sample_dataframe: pd.DataFrame):
    """Test train/test split."""
    df = pd.DataFrame(
        {
            "text": sample_dataframe["consumer_complaint_narrative"],
            "label": sample_dataframe["product"],
        }
    )
    X_train, X_test, y_train, y_test = train_test_split_data(df, test_size=0.5, random_state=42)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(df)


def test_train_test_split_data_invalid_test_size(sample_dataframe):
    """Test train/test split with invalid test size."""
    df = pd.DataFrame(
        {
            "text": sample_dataframe["consumer_complaint_narrative"],
            "label": sample_dataframe["product"],
        }
    )
    with pytest.raises(ValueError, match="between 0 and 1"):
        train_test_split_data(df, test_size=1.5)


def test_train_test_split_data_missing_columns():
    """Test train/test split with missing columns."""
    df = pd.DataFrame({"wrong_column": [1, 2, 3]})
    with pytest.raises(ValueError, match="must contain"):
        train_test_split_data(df)


def test_train_test_split_data_insufficient_data():
    """Test train/test split with insufficient data."""
    df = pd.DataFrame({"text": ["one"], "label": ["a"]})
    with pytest.raises(ValueError, match="Insufficient data"):
        train_test_split_data(df)


def test_save_and_load_processed_dataframe(tmp_path, sample_dataframe):
    """Test saving and loading processed DataFrame."""
    df = pd.DataFrame(
        {
            "text": sample_dataframe["consumer_complaint_narrative"],
            "label": sample_dataframe["product"],
        }
    )
    save_dir = tmp_path / "processed"
    saved_path = save_processed_dataframe(df, "test_data", directory=save_dir)
    assert saved_path.exists()

    loaded_df = load_processed_dataframe(saved_path)
    assert len(loaded_df) == len(df)
    assert list(loaded_df.columns) == list(df.columns)


def test_load_processed_dataframe_nonexistent(tmp_path):
    """Test loading non-existent processed DataFrame."""
    fake_path = tmp_path / "nonexistent.parquet"
    with pytest.raises(FileNotFoundError):
        load_processed_dataframe(fake_path)
