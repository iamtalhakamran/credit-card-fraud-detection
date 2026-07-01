"""
model.py
Model definitions for baseline (v1) and improved (v2) fraud detection models.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def get_baseline_model(random_state: int = 42) -> LogisticRegression:
    """Model v1: simple Logistic Regression baseline."""
    return LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        n_jobs=-1
    )


def get_improved_model(random_state: int = 42) -> MLPClassifier:
    """Model v2: small feed-forward neural network."""
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=200,
        early_stopping=True,
        random_state=random_state
    )