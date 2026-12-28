import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ml.data import apply_label
from ml.model import train_model, compute_model_metrics, inference


# Model testing
@pytest.fixture(scope="module")
def sample_data():
    """Create a small dataset for model testing"""
    X = np.array([
        [25, 40],
        [30, 35],
        [45, 50],
        [50, 60],
        [22, 20],
        [55, 45]
    ])
    y = np.array([0, 0, 1, 1, 0, 1])
    return X, y


# Verify prediction are converted to the correct income labels
def test_apply_label():
    """Test the apply_label function."""
    assert apply_label(np.array([1])) == ">50K"
    assert apply_label(np.array([0])) == "<=50K"


# Verifying the model uses expected algorithm and configuration
def test_train_model(sample_data):
    """Test the train_model function."""
    X, y = sample_data
    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert model.random_state == 42


# Confirming precision, recall, and F1 score calculations are correct
def test_compute_model_metrics():
    """Test the compute_model_metrics function."""
    y = np.array([0, 0, 1, 1])
    preds = np.array([0, 1, 1, 1])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(1.0)
    assert fbeta == pytest.approx(0.8)


# Testing that the inference function returns predictions of the correct shape, values, and type
def test_inference(sample_data):
    """Test the inference function."""
    X, y = sample_data
    model = train_model(X, y)
    preds = inference(model, X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == y.shape
    assert set(preds).issubset({0, 1})
