"""Author: Farhad Hassani"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pytest


@pytest.fixture()
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "consumer_complaint_narrative": [
                "I was charged a late fee despite paying on time.",
                "The mortgage company lost my paperwork repeatedly.",
                "Unexpected overdraft fees on my checking account.",
                "Credit card interest rate increased without notice.",
            ],
            "product": [
                "Credit card",
                "Mortgage",
                "Checking account",
                "Credit card",
            ],
        }
    )


@pytest.fixture()
def sample_csv(tmp_path: Path, sample_dataframe: pd.DataFrame) -> Path:
    csv_path = tmp_path / "complaints.csv"
    sample_dataframe.to_csv(csv_path, index=False)
    return csv_path


