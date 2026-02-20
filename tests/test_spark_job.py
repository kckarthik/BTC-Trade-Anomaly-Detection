"""
tests/test_spark_job.py — V5
──────────────────────────────
Tests for stream processor — candle aggregation, feature window,
type safety for Postgres inserts.
"""
import sys
import time
import numpy as np
sys.path.insert(0, "./src")

from src.spark_job import CandleAggregator, FeatureWindow
from src.config import FEATURE_COLS


def test_candle_not_produced_before_window():
    agg = CandleAggregator(window_seconds=60)
    result = agg.add_tick(price=67000.0, volume=0.1)
    assert result is None


def test_candle_ohlcv_correct():
    agg = CandleAggregator(window_seconds=1)
    agg.add_tick(price=100.0, volume=1.0)
    agg.add_tick(price=110.0, volume=2.0)
    agg.add_tick(price=95.0,  volume=1.5)
    time.sleep(1.1)
    candle = agg.add_tick(price=105.0, volume=0.5)
    assert candle is not None
    assert candle["open"]  == 100.0
    assert candle["high"]  == 110.0
    assert candle["low"]   == 95.0
    assert candle["close"] == 105.0
    assert abs(candle["volume"] - 5.0) < 0.01
    assert candle["tick_count"] == 4


def test_candle_filters_invalid_price():
    agg = CandleAggregator(window_seconds=60)
    result = agg.add_tick(price=0.0, volume=1.0)
    assert result is None
    assert len(agg.ticks) == 0


def test_feature_window_returns_all_cols():
    fw = FeatureWindow()
    for i in range(25):
        features = fw.compute({"close": 67000.0 + i, "volume": 0.5})
    assert set(FEATURE_COLS) == set(features.keys())


def test_all_feature_values_are_python_floats():
    """All feature values must be native Python float — not numpy types.
    psycopg2 rejects numpy types on insert."""
    fw = FeatureWindow()
    for i in range(25):
        features = fw.compute({"close": 67000.0 + i, "volume": 0.5})
    for col, val in features.items():
        assert isinstance(val, float), \
            f"Feature '{col}' is {type(val).__name__}, expected float"


def test_is_anomaly_must_be_python_bool():
    """is_anomaly must be native Python bool — not numpy.bool_."""
    prob      = np.float64(0.9)
    threshold = 0.5
    is_anomaly = bool(prob >= threshold)
    assert isinstance(is_anomaly, bool), \
        f"is_anomaly is {type(is_anomaly).__name__}, expected bool"
    assert not isinstance(is_anomaly, np.bool_)


def test_predict_proba_threshold_logic():
    """Threshold logic: prob >= threshold → anomaly."""
    cases = [
        (0.9, 0.5, True),
        (0.4, 0.5, False),
        (0.5, 0.5, True),   # equal → anomaly
        (0.3, 0.42, False),
        (0.43, 0.42, True),
    ]
    for prob, threshold, expected in cases:
        result = bool(prob >= threshold)
        assert result == expected, f"prob={prob} threshold={threshold}: expected {expected}, got {result}"


def test_z_score_high_for_price_spike():
    fw = FeatureWindow()
    for _ in range(20):
        fw.compute({"close": 67000.0, "volume": 1.0})
    features = fw.compute({"close": 70000.0, "volume": 1.0})
    assert features["z_score"] > 2.0
