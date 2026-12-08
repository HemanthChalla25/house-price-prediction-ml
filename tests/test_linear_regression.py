"""Unit tests: prove the from-scratch maths is actually correct."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.linear_regression import LinearRegressionGD


@pytest.fixture
def synthetic_data():
    """Data generated from a known rule: y = 3*x1 - 2*x2 + 5 (+ tiny noise)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 5 + rng.normal(scale=0.01, size=500)
    return X, y


def test_recovers_true_parameters(synthetic_data):
    X, y = synthetic_data
    model = LinearRegressionGD(learning_rate=0.1, n_epochs=2000).fit(X, y)
    np.testing.assert_allclose(model.weights_, [3, -2], atol=0.05)
    assert model.bias_ == pytest.approx(5, abs=0.05)


def test_loss_decreases(synthetic_data):
    X, y = synthetic_data
    model = LinearRegressionGD(n_epochs=200).fit(X, y)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_matches_sklearn(synthetic_data):
    X, y = synthetic_data
    ours = LinearRegressionGD(n_epochs=3000).fit(X, y)
    reference = LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.predict(X), reference.predict(X), atol=0.05)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LinearRegressionGD().predict(np.zeros((1, 2)))
