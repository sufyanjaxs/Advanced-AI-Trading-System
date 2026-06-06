from __future__ import annotations

import pytest
from datetime import datetime, timezone

from src.core.config import settings, trading_config, risk_config
from src.core.exceptions import (
    QuantumTradingError,
    ConfigError,
    DataError,
    RiskError,
)
from src.core.types import (
    TradeAction,
    MarketRegime,
    OrderType,
    OrderSide,
    OHLCV,
    TickData,
    Position,
    Order,
    Portfolio,
)


class TestCoreConfig:
    def test_settings_loaded(self):
        assert settings is not None
        assert hasattr(settings, "LOG_LEVEL")

    def test_trading_config(self):
        assert trading_config is not None

    def test_risk_config(self):
        assert risk_config is not None


class TestCoreExceptions:
    def test_base_error(self):
        error = QuantumTradingError("test error", code="TEST")
        assert str(error) == "test error"
        assert error.code == "TEST"

    def test_config_error(self):
        error = ConfigError("invalid config")
        assert isinstance(error, QuantumTradingError)

    def test_data_error(self):
        error = DataError("no data")
        assert isinstance(error, QuantumTradingError)

    def test_risk_error(self):
        error = RiskError("risk limit exceeded")
        assert isinstance(error, QuantumTradingError)


class TestCoreTypes:
    def test_trade_action_values(self):
        assert TradeAction.BUY.value == "BUY"
        assert TradeAction.SELL.value == "SELL"
        assert TradeAction.HOLD.value == "HOLD"

    def test_market_regime_values(self):
        assert MarketRegime.BULL.value == "BULL"
        assert MarketRegime.BEAR.value == "BEAR"

    def test_ohlcv_creation(self):
        ohlcv = OHLCV(
            timestamp=datetime.now(timezone.utc),
            open=100.0,
            high=110.0,
            low=99.0,
            close=105.0,
            volume=1000.0,
        )
        assert ohlcv.open == 100.0
        assert ohlcv.close == 105.0

    def test_tick_data(self):
        tick = TickData(
            timestamp=datetime.now(timezone.utc),
            symbol="BTC/USD",
            price=50000.0,
            volume=1.0,
            side="buy",
        )
        assert tick.symbol == "BTC/USD"
        assert tick.price == 50000.0

    def test_position(self):
        pos = Position(
            symbol="BTC/USD",
            size=1.0,
            entry_price=50000.0,
            current_price=51000.0,
            unrealized_pnl=1000.0,
            timestamp=datetime.now(timezone.utc),
        )
        assert pos.unrealized_pnl == 1000.0

    def test_order_defaults(self):
        order = Order(
            symbol="BTC/USD",
            side=OrderSide.BUY,
            quantity=1.0,
        )
        assert order.symbol == "BTC/USD"
        assert order.quantity == 1.0

    def test_portfolio(self):
        portfolio = Portfolio(
            initial_capital=100000.0,
            current_capital=100000.0,
        )
        assert portfolio.initial_capital == 100000.0
        assert portfolio.current_capital == 100000.0
