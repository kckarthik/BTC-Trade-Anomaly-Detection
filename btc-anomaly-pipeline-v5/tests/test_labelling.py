"""
tests/test_labelling.py
────────────────────────
Tests for z-score based labelling.
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "./src")

from config import ANOMALY_THRESHOLD


def make_df(closes):
    return pd.DataFrame({"close": closes, "high": closes, "low": closes, "volume": [1.0]*len(closes)})


def compute_labels(df):
    rolling_mean = df["close"].rolling(20).mean()
    rolling_std  = df["close"].rolling(20).std()
    z_score      = (df["close"] - rolling_mean) / (rolling_std + 1e-9)
    return (z_score.abs() > ANOMALY_THRESHOLD).astype(int), z_score


def test_threshold_is_strict():
    assert ANOMALY_THRESHOLD >= 2.5, "Threshold should be >= 2.5 for ~1% anomalies"


def test_stable_prices_no_anomaly():
    closes = [67000.0] * 100
    df = make_df(closes)
    labels, _ = compute_labels(df)
    assert labels.sum() == 0, "Stable prices should produce no anomalies"


def test_spike_triggers_anomaly():
    closes = [67000.0] * 30 + [75000.0]
    df = make_df(closes)
    labels, _ = compute_labels(df)
    assert labels.iloc[-1] == 1, "Large price spike should be labelled anomaly"


def test_anomaly_rate_reasonable():
    np.random.seed(42)
    closes = np.random.normal(67000, 100, 10000).tolist()
    df = make_df(closes)
    labels, _ = compute_labels(df.dropna())
    rate = labels.mean()
    assert rate < 0.05, f"Anomaly rate {rate:.3f} too high for normal data"
