"""
tests/test_features.py
───────────────────────
Sanity tests for candle aggregation and feature engineering.
Run with: pytest tests/
"""

import sys
import time
sys.path.insert(0, "./src")

from src.config import FEATURE_COLS, ROLLING_WINDOW
from src.spark_job import CandleAggregator, FeatureWindow


# ── Config tests ───────────────────────────────────────────────────

def test_feature_cols_not_empty():
    assert len(FEATURE_COLS) > 0

def test_rolling_window_positive():
    assert ROLLING_WINDOW > 0


# ── CandleAggregator tests ─────────────────────────────────────────

def test_candle_not_produced_before_window():
    """No candle until 60 seconds have passed."""
    agg = CandleAggregator(window_seconds=60)
    result = agg.add_tick(price=67000.0, volume=0.1)
    assert result is None   # window not yet complete


def test_candle_ohlcv_correct():
    """OHLCV values must match tick data exactly."""
    agg = CandleAggregator(window_seconds=1)
    agg.add_tick(price=100.0, volume=1.0)
    agg.add_tick(price=110.0, volume=2.0)
    agg.add_tick(price=95.0,  volume=1.5)
    time.sleep(1.1)
    candle = agg.add_tick(price=105.0, volume=0.5)

    assert candle is not None
    assert candle["open"]   == 100.0          # first tick
    assert candle["high"]   == 110.0          # max
    assert candle["low"]    == 95.0           # min
    assert candle["close"]  == 105.0          # last tick
    assert abs(candle["volume"] - 5.0) < 0.01 # sum of volumes
    assert candle["tick_count"] == 4


def test_candle_filters_invalid_price():
    """Ticks with price <= 0 must be ignored."""
    agg = CandleAggregator(window_seconds=60)
    result = agg.add_tick(price=0.0, volume=1.0)
    assert result is None
    assert len(agg.ticks) == 0   # not added


def test_single_tick_candle_valid():
    """Even one tick should produce a valid candle."""
    agg = CandleAggregator(window_seconds=1)
    agg.add_tick(price=67000.0, volume=0.5)
    time.sleep(1.1)
    candle = agg.add_tick(price=67001.0, volume=0.1)
    assert candle["open"] == candle["high"] == candle["low"] == 67000.0


# ── FeatureWindow tests ────────────────────────────────────────────

def test_feature_window_returns_all_cols():
    """All feature columns must be present in output."""
    fw = FeatureWindow()
    for i in range(25):
        candle = {"close": 67000.0 + i, "volume": 0.5}
        features = fw.compute(candle)
    assert set(FEATURE_COLS) == set(features.keys())


def test_pct_return_uses_old_close():
    """pct_return must divide by OLD close, not new close."""
    fw = FeatureWindow()
    fw.compute({"close": 100.0, "volume": 1.0})
    features = fw.compute({"close": 110.0, "volume": 1.0})
    # 10% increase: (110 - 100) / 100 = 0.10
    assert abs(features["pct_return"] - 0.10) < 0.001


def test_z_score_near_zero_for_stable_prices():
    """Z-score should be near 0 when price is stable."""
    fw = FeatureWindow()
    for _ in range(25):
        features = fw.compute({"close": 67000.0, "volume": 1.0})
    assert abs(features["z_score"]) < 0.01


def test_z_score_high_for_price_spike():
    """Z-score should be high when price spikes."""
    fw = FeatureWindow()
    for _ in range(20):
        fw.compute({"close": 67000.0, "volume": 1.0})
    features = fw.compute({"close": 70000.0, "volume": 1.0})
    assert features["z_score"] > 2.0   # significant deviation
