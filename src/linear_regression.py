"""Linear regression implemented from scratch with NumPy (batch gradient descent).

The model predicts   y_hat = X @ w + b
and learns w and b by minimizing the Mean Squared Error (MSE):

    loss = (1/n) * sum((y_hat - y)^2)

Gradients (derived from the loss with calculus):

    dL/dw = (2/n) * X^T @ (y_hat - y)
    dL/db = (2/n) * sum(y_hat - y)

Each epoch we nudge the parameters a small step AGAINST the gradient.
"""
from __future__ import annotations

import numpy as np


class LinearRegressionGD:
    """Linear regression trained with batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_epochs: int = 1000,
        tol: float = 1e-10,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.tol = tol  # stop early if the loss barely improves
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        # Start from zeros: a neutral starting point for a convex problem.
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0.0
        self.loss_history_ = []

        for _ in range(self.n_epochs):
            # 1) Forward pass: current predictions
            y_hat = X @ self.weights_ + self.bias_

            # 2) Measure the error
            error = y_hat - y
            loss = float(np.mean(error**2))
            self.loss_history_.append(loss)

            # 3) Gradients of the loss with respect to w and b
            grad_w = (2 / n_samples) * (X.T @ error)
            grad_b = (2 / n_samples) * error.sum()

            # 4) Gradient descent step
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

            # 5) Early stopping once learning has converged
            if len(self.loss_history_) > 1:
                if abs(self.loss_history_[-2] - loss) < self.tol:
                    break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X = np.asarray(X, dtype=float)
        return X @ self.weights_ + self.bias_
