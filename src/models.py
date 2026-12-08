"""Benchmark models from scikit-learn (and XGBoost, if installed).

Each model is wrapped in a Pipeline where needed, so that scaling is learned
inside every cross-validation fold. This prevents data leakage.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from config import SEED

try:  # XGBoost is optional: the project still runs without it
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


def get_models() -> dict[str, object]:
    """Return a dictionary of model name -> unfitted estimator."""
    models: dict[str, object] = {
        # Baseline: the same maths as our from-scratch version, via sklearn
        "Linear Regression (sklearn)": make_pipeline(StandardScaler(), LinearRegression()),
        # Linear model + L2 penalty that shrinks large weights (less overfitting)
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        # Many decision trees averaged together (bagging). No scaling needed.
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
    }
    if XGBRegressor is not None:
        # Trees built one after another, each fixing the previous one's mistakes (boosting)
        models["XGBoost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
        )
    return models


def get_feature_importances(model, feature_names: list[str]) -> dict[str, float] | None:
    """Return feature importances for tree models, or None for linear models."""
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        return dict(zip(feature_names, estimator.feature_importances_))
    return None
