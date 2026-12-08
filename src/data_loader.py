"""Load the California Housing dataset and split it into train/test sets."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from config import SEED, TEST_SIZE


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return the features (X) and the target (y) as pandas objects.

    The target is the median house value in units of $100,000.
    """
    dataset = fetch_california_housing(as_frame=True)
    X = dataset.data
    y = dataset.target
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test sets.

    The test set is locked away until final evaluation. Every decision
    (scaling, feature choices, model selection) must use the train set only.
    """
    return train_test_split(X, y, test_size=test_size, random_state=seed)
