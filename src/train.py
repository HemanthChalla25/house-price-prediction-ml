"""End-to-end training pipeline.

Run from the project root:

    python -m src.train

Steps: load -> split -> engineer features -> train from-scratch model ->
train sklearn/XGBoost models -> cross-validate -> evaluate on the test set ->
save metrics, plots and the best model -> refresh the README results section.
"""
from __future__ import annotations

import logging
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from config import (
    CV_FOLDS,
    MODELS_DIR,
    README_PATH,
    RESULTS_DIR,
    SCRATCH_EPOCHS,
    SCRATCH_LEARNING_RATE,
    SEED,
)
from src.data_loader import load_data, split_data
from src.evaluate import (
    plot_feature_importance,
    plot_loss_curve,
    plot_model_comparison,
    plot_predictions,
    plot_residuals,
    regression_metrics,
)
from src.linear_regression import LinearRegressionGD
from src.models import get_feature_importances, get_models
from src.preprocessing import add_features, scale_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SCRATCH_NAME = "Linear Regression (from scratch)"


def cross_validate_scratch(X: pd.DataFrame, y: pd.Series, kfold: KFold) -> float:
    """Cross-validated RMSE for the from-scratch model.

    The scaler is fitted inside each fold on that fold's training part only,
    which keeps the validation part truly unseen (no leakage).
    """
    rmses = []
    for train_idx, val_idx in kfold.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        scaler = StandardScaler().fit(X_tr)
        model = LinearRegressionGD(SCRATCH_LEARNING_RATE, SCRATCH_EPOCHS)
        model.fit(scaler.transform(X_tr), y_tr)
        preds = model.predict(scaler.transform(X_val))
        rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
    return float(np.mean(rmses))


def to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    header = "| " + " | ".join(df.columns) + " |"
    divider = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = []
    for _, row in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def update_readme(block: str) -> None:
    """Replace the content between the RESULTS markers in README.md."""
    if not README_PATH.exists():
        logger.warning("README.md not found, skipping results update.")
        return
    text = README_PATH.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- RESULTS_START -->)(.*?)(<!-- RESULTS_END -->)", re.DOTALL)
    if not pattern.search(text):
        logger.warning("RESULTS markers not found in README.md, skipping update.")
        return
    new_text = pattern.sub(lambda m: f"{m.group(1)}\n\n{block}\n\n{m.group(3)}", text)
    README_PATH.write_text(new_text, encoding="utf-8")
    logger.info("README.md results section updated.")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # 1) Data
    logger.info("Loading data...")
    X, y = load_data()
    X = add_features(X)
    X_train, X_test, y_train, y_test = split_data(X, y)
    logger.info("Train size: %d | Test size: %d", len(X_train), len(X_test))

    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows: list[dict] = []

    # 2) From-scratch linear regression
    logger.info("Training %s...", SCRATCH_NAME)
    X_train_s, X_test_s, _ = scale_features(X_train, X_test)
    scratch = LinearRegressionGD(SCRATCH_LEARNING_RATE, SCRATCH_EPOCHS)
    scratch.fit(X_train_s, y_train)
    scratch_pred = scratch.predict(X_test_s)
    scratch_metrics = regression_metrics(y_test, scratch_pred)
    rows.append(
        {
            "Model": SCRATCH_NAME,
            "CV RMSE": cross_validate_scratch(X_train, y_train, kfold),
            "Test RMSE": scratch_metrics["RMSE"],
            "Test MAE": scratch_metrics["MAE"],
            "Test R2": scratch_metrics["R2"],
        }
    )
    plot_loss_curve(scratch.loss_history_, RESULTS_DIR / "loss_curve.png")

    # 3) Benchmark models
    fitted: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, model in get_models().items():
        logger.info("Training %s...", name)
        cv_rmse = -cross_val_score(
            model, X_train, y_train, cv=kfold, scoring="neg_root_mean_squared_error"
        ).mean()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        m = regression_metrics(y_test, preds)
        rows.append(
            {
                "Model": name,
                "CV RMSE": float(cv_rmse),
                "Test RMSE": m["RMSE"],
                "Test MAE": m["MAE"],
                "Test R2": m["R2"],
            }
        )
        fitted[name] = model
        predictions[name] = preds

    # 4) Results table
    results = pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)
    results.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    table_md = to_markdown_table(results)
    (RESULTS_DIR / "metrics.md").write_text(table_md + "\n", encoding="utf-8")
    plot_model_comparison(results, RESULTS_DIR / "model_comparison.png")
    logger.info("\n%s", results.to_string(index=False))

    # 5) Pick the best model using CV on the TRAIN set (never the test set)
    candidates = results[results["Model"].isin(fitted.keys())]
    best_name = candidates.iloc[0]["Model"]
    best_model = fitted[best_name]
    best_row = candidates.iloc[0]
    logger.info("Best model by cross-validation: %s", best_name)

    joblib.dump(
        {"model": best_model, "features": list(X_train.columns), "name": best_name},
        MODELS_DIR / "best_model.joblib",
    )

    # 6) Diagnostic plots for the best model
    plot_predictions(
        y_test, predictions[best_name], f"{best_name}: predicted vs actual",
        RESULTS_DIR / "predictions_vs_actual.png",
    )
    plot_residuals(
        y_test, predictions[best_name], f"{best_name}: residuals",
        RESULTS_DIR / "residuals.png",
    )
    importances = get_feature_importances(best_model, list(X_train.columns))
    if importances:
        plot_feature_importance(
            importances, f"{best_name}: feature importance",
            RESULTS_DIR / "feature_importance.png",
        )

    # 7) Refresh the README results section
    typical_error = float(best_row["Test MAE"]) * 100_000
    summary = (
        f"**Best model (selected by 5-fold cross-validation): {best_name}.** "
        f"On the held-out test set its average absolute error is about "
        f"**${typical_error:,.0f}** and it explains **{best_row['Test R2'] * 100:.1f}%** "
        f"of the variation in house prices.\n\n"
        f"_RMSE and MAE are in units of $100,000. Lower is better for errors; "
        f"higher is better for R2._"
    )
    images = (
        "![Model comparison](results/model_comparison.png)\n\n"
        "![Predicted vs actual](results/predictions_vs_actual.png)\n\n"
        "![Loss curve](results/loss_curve.png)"
    )
    update_readme(f"{table_md}\n\n{summary}\n\n{images}")
    logger.info("Done. Outputs saved in '%s' and '%s'.", RESULTS_DIR.name, MODELS_DIR.name)


if __name__ == "__main__":
    main()
