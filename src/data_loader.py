"""
data_loader.py
Handles loading, splitting, and preprocessing of the credit card fraud dataset.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "deployment", "model_artifact", "scaler.joblib")


def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def split_features_target(df: pd.DataFrame):
    """Split into features (X) and target (y)."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def scale_features(X_train, X_test, save_scaler: bool = True):
    """Scale 'Time' and 'Amount' columns (others are already PCA-scaled)."""
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
    X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

    if save_scaler:
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)

    return X_train, X_test, scaler


def get_train_test_data(test_size: float = 0.2, random_state: int = 42):
    """Full pipeline: load, split, scale."""
    df = load_raw_data()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train, X_test, scaler = scale_features(X_train, X_test)

    return X_train, X_test, y_train, y_test, scaler


def load_scaler(path: str = SCALER_PATH):
    return joblib.load(path)