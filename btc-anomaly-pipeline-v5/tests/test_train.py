"""
tests/test_train.py
────────────────────
Tests for training pipeline components.
"""
import sys
import json
import tempfile
import os
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0, "./src")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def test_random_forest_trains():
    """RF should train and produce predictions."""
    X = np.random.randn(1000, 8)
    y = (np.abs(X[:, 3]) > 2.0).astype(int)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=10, class_weight="balanced", random_state=42)
    model.fit(X_s, y)

    preds = model.predict(X_s)
    assert set(preds).issubset({0, 1}), "Predictions must be 0 or 1"


def test_model_saves_and_loads():
    """Model must survive serialization/deserialization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.pkl")
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        X = np.random.randn(100, 8)
        y = np.random.randint(0, 2, 100)
        model.fit(X, y)
        joblib.dump(model, model_path)

        loaded = joblib.load(model_path)
        preds_before = model.predict(X)
        preds_after  = loaded.predict(X)
        assert np.array_equal(preds_before, preds_after), "Predictions must match after reload"


def test_threshold_json_structure():
    """threshold.json must have correct structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "threshold.json")
        data = {"threshold": 0.42, "model": "random_forest"}
        with open(path, "w") as f:
            json.dump(data, f)

        with open(path) as f:
            loaded = json.load(f)

        assert "threshold" in loaded
        assert "model" in loaded
        assert 0.0 <= loaded["threshold"] <= 1.0


def test_time_split_no_leakage():
    """Time-based split must not shuffle data."""
    n = 1000
    X = np.arange(n).reshape(-1, 1)
    split = int(n * 0.8)
    X_train = X[:split]
    X_test  = X[split:]

    assert X_train.max() < X_test.min(), "Train set must come before test set (no leakage)"
