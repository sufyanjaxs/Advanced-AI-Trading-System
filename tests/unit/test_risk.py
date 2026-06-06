from __future__ import annotations

import pytest
import numpy as np

from src.risk.position_sizing import KellyPositionSizer, FixedFractionPositionSizer, VaRPositionSizer
from src.risk.risk_manager import CircuitBreaker, DrawdownController, DynamicStopLoss, DynamicTakeProfit


class TestPositionSizing:
    def test_kelly_sizer(self):
        sizer = KellyPositionSizer(kelly_fraction=0.25)
        size = sizer.calculate_size(
            capital=100000.0,
            price=50000.0,
            confidence=0.7,
            volatility=0.02,
            win_rate=0.55,
            avg_win=1.5,
            avg_loss=1.0,
        )
        assert size >= 0
        assert isinstance(size, float)

    def test_fixed_fraction_sizer(self):
        sizer = FixedFractionPositionSizer(risk_per_trade=0.01)
        size = sizer.calculate_size(
            capital=100000.0,
            price=50000.0,
            confidence=0.8,
            volatility=0.02,
        )
        assert size > 0

    def test_var_sizer(self):
        sizer = VaRPositionSizer()
        size = sizer.calculate_size(
            capital=100000.0,
            price=50000.0,
            confidence=0.7,
            volatility=0.02,
        )
        assert size >= 0


class TestCircuitBreaker:
    def test_circuit_breaker_allows_trades(self):
        cb = CircuitBreaker(
            max_daily_loss_pct=0.05,
            max_consecutive_losses=5,
        )
        ok, msg = cb.check()
        assert ok is True

    def test_circuit_breaker_triggered(self):
        cb = CircuitBreaker(
            max_daily_loss_pct=0.05,
            max_consecutive_losses=3,
        )
        for _ in range(3):
            cb.record_trade(-100.0)
        ok, msg = cb.check(pnl=-100.0)
        assert ok is False

    def test_daily_reset(self):
        cb = CircuitBreaker(max_consecutive_losses=3)
        cb._last_reset_day = 0
        cb._consecutive_losses = 3
        ok, _ = cb.check(pnl=-100.0)
        assert ok is True


class TestDrawdown:
    def test_drawdown_normal(self):
        dd = DrawdownController(
            max_drawdown_pct=0.20,
            warning_drawdown_pct=0.15,
        )
        result = dd.update(100000.0)
        assert result["action"] == "normal"

    def test_drawdown_warning(self):
        dd = DrawdownController(
            max_drawdown_pct=0.20,
            warning_drawdown_pct=0.15,
            reduction_drawdown_pct=0.10,
        )
        dd._peak_value = 100000.0
        result = dd.update(85000.0)
        assert result["action"] != "stop_trading"


class TestStopLoss:
    def test_dynamic_stop_loss_long(self):
        sl = DynamicStopLoss(atr_multiplier=2.0)
        stop = sl.calculate(
            entry_price=50000.0,
            current_price=51000.0,
            atr=1000.0,
            direction=1,
        )
        assert stop < 50000.0

    def test_dynamic_stop_loss_short(self):
        sl = DynamicStopLoss(atr_multiplier=2.0)
        stop = sl.calculate(
            entry_price=50000.0,
            current_price=49000.0,
            atr=1000.0,
            direction=-1,
        )
        assert stop > 50000.0


class TestTakeProfit:
    def test_dynamic_take_profit_long(self):
        tp = DynamicTakeProfit(risk_reward_min=2.0)
        target = tp.calculate(
            entry_price=50000.0,
            stop_price=49000.0,
            atr=500.0,
            direction=1,
        )
        assert target > 50000.0
