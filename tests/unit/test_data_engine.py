from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from src.data_engine.base import ticks_to_ohlcv, dataframe_to_ohlcv
from src.data_engine.providers import SimulatedDataProvider, CSVDataProvider


class TestDataConversions:
    def test_ticks_to_ohlcv(self):
        ticks = pd.DataFrame({
            "price": [100, 102, 101, 103, 99, 98, 100, 101],
            "volume": [10, 20, 15, 25, 10, 5, 20, 15],
            "timestamp": pd.date_range(
                start="2023-01-01", periods=8, freq="1min"
            ),
        })
        ohlcv = ticks_to_ohlcv(ticks, freq="5min")
        assert not ohlcv.empty
        assert "open" in ohlcv.columns
        assert "close" in ohlcv.columns

    def test_dataframe_to_ohlcv(self):
        df = pd.DataFrame({
            "price": np.random.randn(100).cumsum() + 100,
            "timestamp": pd.date_range(
                start="2023-01-01", periods=100, freq="1h"
            ),
        })
        ohlcv = dataframe_to_ohlcv(df, freq="D")
        assert not ohlcv.empty

    def test_simulated_provider(self):
        provider = SimulatedDataProvider()
        data = provider.get_historical_data(
            symbol="BTC/USD",
            start=datetime(2023, 1, 1, tzinfo=timezone.utc),
            end=datetime(2023, 1, 10, tzinfo=timezone.utc),
        )
        assert not data.empty
        assert "close" in data.columns


class TestSimulatedProvider:
    def test_generate_ticks(self):
        provider = SimulatedDataProvider()
        ticks = provider.generate_ticks(
            n_ticks=100,
            start_price=50000.0,
        )
        assert len(ticks) == 100
        assert "price" in ticks.columns
        assert "volume" in ticks.columns
