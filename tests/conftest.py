from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone


@pytest.fixture
def sample_ohlcv_data():
    dates = pd.date_range(
        start="2023-01-01", periods=1000, freq="h"
    )
    np.random.seed(42)
    trend = np.linspace(0, 10, 1000)
    noise = np.random.randn(1000) * 2
    prices = 100 + trend + noise
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices + abs(np.random.randn(1000)) * 2,
            "low": prices - abs(np.random.randn(1000)) * 2,
            "close": prices,
            "volume": np.random.randint(
                1000, 10000, 1000
            ),
        },
        index=dates,
    )


@pytest.fixture
def sample_tick_data():
    dates = pd.date_range(
        start="2023-01-01", periods=1000, freq="1s"
    )
    np.random.seed(42)
    prices = 50000 + np.random.randn(1000).cumsum()
    return pd.DataFrame(
        {
            "price": prices,
            "volume": np.random.randint(1, 10, 1000),
            "timestamp": dates,
        }
    )


@pytest.fixture
def sample_returns():
    np.random.seed(42)
    return pd.Series(
        np.random.randn(500) * 0.02, name="returns"
    )
