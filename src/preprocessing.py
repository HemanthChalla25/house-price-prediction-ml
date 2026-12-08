"""Feature engineering and scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add two ratio features that capture housing density and room mix.

    - BedroomRatio:   share of rooms that are bedrooms (a proxy for home type)
    - RoomsPerPerson: living space available to each resident
    """
    X = X.copy()
    X["BedroomRatio"] = X["AveBedrms"] / X["AveRooms"]
    X["RoomsPerPerson"] = X["AveRooms"] / X["AveOccup"]
    return X


def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Standardize features to mean 0 and standard deviation 1.

    IMPORTANT (data leakage): the scaler learns its mean and std from the
    TRAIN set only. The test set is then transformed with those same numbers,
    exactly like unseen data would be in the real world.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
