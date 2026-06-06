from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import datetime, timezone

from src.backtester.engine import BacktestConfig, BacktestEngine
from src.backtester.performance import PerformanceAnalyzer
from src.core.types import TradeAction
from src.signals.base import Signal, SignalResult


class MovingAverageCrossover(Signal):
    def __init__(self, fast: int = 20, slow: int = 50):
        super().__init__("ma_crossover")
        self.fast = fast
        self.slow = slow

    def generate(self, data: pd.DataFrame, **kwargs) -> SignalResult | None:
        close = data["close"]
        if len(close) < self.slow + 1:
            return None
        sma_fast = close.rolling(self.fast).mean()
        sma_slow = close.rolling(self.slow).mean()
        if pd.isna(sma_fast.iloc[-1]) or pd.isna(sma_slow.iloc[-1]):
            return None
        if sma_fast.iloc[-2] <= sma_slow.iloc[-2] and sma_fast.iloc[-1] > sma_slow.iloc[-1]:
            return SignalResult(TradeAction.BUY, 0.7, 0.6, self.name)
        elif sma_fast.iloc[-2] >= sma_slow.iloc[-2] and sma_fast.iloc[-1] < sma_slow.iloc[-1]:
            return SignalResult(TradeAction.SELL, 0.7, 0.6, self.name)
        return None


def main():
    print("Generating synthetic data...")
    dates = pd.date_range(start="2023-01-01", periods=1000, freq="h")
    np.random.seed(42)
    trend = np.linspace(0, 5, 1000)
    prices = 100 + trend + np.random.randn(1000) * 2
    data = pd.DataFrame({
        "open": prices,
        "high": prices + abs(np.random.randn(1000)),
        "low": prices - abs(np.random.randn(1000)),
        "close": prices,
        "volume": np.random.randint(1000, 10000, 1000),
    }, index=dates)
    config = BacktestConfig(
        initial_capital=100000.0,
        commission_pct=0.001,
        slippage_pct=0.0005,
    )
    signal = MovingAverageCrossover(fast=20, slow=50)

    def signal_fn(data, **kwargs):
        result = signal.generate(data)
        if result:
            return result.action, result.confidence, {"source": result.source}
        return None

    print("Running backtest...")
    engine = BacktestEngine(config)
    result = engine.run({"BTC/USD": data}, signal_fn)
    print(f"\nResults:")
    print(f"  Total Return: {result.total_return:.2%}")
    print(f"  Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"  Max Drawdown: {result.max_drawdown:.2%}")
    print(f"  Win Rate: {result.win_rate:.2%}")
    print(f"  Total Trades: {result.total_trades}")
    print(f"  Profit Factor: {result.profit_factor:.2f}")


if __name__ == "__main__":
    main()
