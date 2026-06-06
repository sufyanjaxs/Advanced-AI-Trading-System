from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

from src.backtester.engine import BacktestConfig, BacktestEngine
from src.backtester.performance import PerformanceAnalyzer
from src.core.types import TradeAction
from src.signals.base import Signal, SignalResult
from src.risk.risk_manager import RiskManager


class SimpleTestSignal(Signal):
    def __init__(self):
        super().__init__("test_signal")

    def generate(self, data, **kwargs):
        close = data["close"]
        sma_20 = close.rolling(20).mean()
        if len(close) < 21 or pd.isna(sma_20.iloc[-1]):
            return None
        if close.iloc[-1] > sma_20.iloc[-1]:
            return SignalResult(
                action=TradeAction.BUY,
                confidence=0.6,
                strength=0.5,
                source="test",
            )
        elif close.iloc[-1] < sma_20.iloc[-1]:
            return SignalResult(
                action=TradeAction.SELL,
                confidence=0.6,
                strength=0.5,
                source="test",
            )
        return None


class TestTradingPipeline:
    @pytest.fixture
    def sample_data(self):
        dates = pd.date_range(
            start="2023-01-01", periods=500, freq="h"
        )
        np.random.seed(42)
        trend = np.linspace(0, 5, 500)
        noise = np.random.randn(500) * 2
        prices = 100 + trend + noise
        data = pd.DataFrame(
            {
                "open": prices,
                "high": prices + abs(np.random.randn(500)),
                "low": prices - abs(np.random.randn(500)),
                "close": prices,
                "volume": np.random.randint(
                    1000, 10000, 500
                ),
            },
            index=dates,
        )
        return {"BTC/USD": data}

    def test_backtest_with_signal(self, sample_data):
        config = BacktestConfig(
            initial_capital=100000.0,
            commission_pct=0.001,
            slippage_pct=0.0005,
        )

        def signal_fn(data, **kwargs):
            signal = SimpleTestSignal()
            result = signal.generate(data)
            if result is not None:
                return (result.action, result.confidence, {})
            return None

        engine = BacktestEngine(config)
        result = engine.run(sample_data, signal_fn)
        assert result.total_trades >= 0
        assert result.equity_curve.iloc[-1] > 0

    def test_performance_analyzer(self, sample_data):
        config = BacktestConfig(initial_capital=100000.0)

        def signal_fn(data, **kwargs):
            signal = SimpleTestSignal()
            result = signal.generate(data)
            if result is not None:
                return (result.action, result.confidence, {})
            return None

        engine = BacktestEngine(config)
        result = engine.run(sample_data, signal_fn)
        analyzer = PerformanceAnalyzer()
        metrics = analyzer.analyze(
            result.equity_curve,
            [t.pnl for t in result.trades],
        )
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics
        assert "total_return" in metrics

    def test_risk_manager_integration(self):
        rm = RiskManager()
        ok, msg = rm.check_trade(
            action=TradeAction.BUY,
            price=50000.0,
            position_size=1.0,
            portfolio_value=100000.0,
            current_volatility=0.02,
        )
        assert ok is True
        assert msg is None

    def test_dynamic_stop_and_take_profit(self):
        from src.risk.risk_manager import DynamicStopLoss, DynamicTakeProfit
        sl = DynamicStopLoss(atr_multiplier=2.0)
        tp = DynamicTakeProfit(risk_reward_min=2.0)
        stop = sl.calculate(
            entry_price=50000.0,
            current_price=50500.0,
            atr=800.0,
            direction=1,
        )
        target = tp.calculate(
            entry_price=50000.0,
            stop_price=stop,
            atr=800.0,
            direction=1,
        )
        assert stop < 50000.0
        assert target > 50000.0
        assert target > stop
