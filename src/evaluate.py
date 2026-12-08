"""Metrics and plots used to judge the models."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no display window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute RMSE, MAE and R2.

    - RMSE: typical error size, punishes big mistakes (same unit as the target)
    - MAE:  average absolute error, easier to explain to non-technical people
    - R2:   share of price variation the model explains (1.0 is perfect)
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def plot_loss_curve(loss_history: list[float], path: Path) -> None:
    """Show how the from-scratch model's loss falls as it learns."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(loss_history)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE")
    ax.set_title("Gradient descent: loss per epoch (from-scratch model)")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictions(y_true, y_pred, title: str, path: Path) -> None:
    """Predicted vs actual prices. Points on the red line are perfect predictions."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.25, s=10)
    lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    ax.plot(lims, lims, color="red", linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual price ($100,000s)")
    ax.set_ylabel("Predicted price ($100,000s)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(y_true, y_pred, title: str, path: Path) -> None:
    """Residual = actual - predicted. A good model shows a shapeless cloud around 0."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_pred, residuals, alpha=0.25, s=10)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted price ($100,000s)")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, path: Path) -> None:
    """Bar chart of test RMSE per model (lower is better)."""
    ordered = results.sort_values("Test RMSE", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(ordered["Model"], ordered["Test RMSE"])
    ax.set_xlabel("Test RMSE ($100,000s), lower is better")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(importances: dict[str, float], title: str, path: Path) -> None:
    """Which features did the tree model rely on most?"""
    series = pd.Series(importances).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(series.index, series.values)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
