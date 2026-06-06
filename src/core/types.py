from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class TradeAction(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    EXIT = "EXIT"


class MarketRegime(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    RANGING = "ranging"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    CRISIS = "crisis"
    RECOVERY = "recovery"


class SignalStrength(Enum):
    STRONG_BUY = 2
    BUY = 1
    NEUTRAL = 0
    SELL = -1
    STRONG_SELL = -2


@dataclass
class TickData:
    symbol: str
    exchange: str
    timestamp: datetime
    price: float
    bid: float
    ask: float
    volume: float
    bid_volume: float = 0.0
    ask_volume: float = 0.0
    trade_id: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def mid_price(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        if self.mid_price == 0:
            return 0.0
        return (self.spread / self.mid_price) * 10000


@dataclass
class OHLCV:
    symbol: str
    exchange: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    tick_volume: float = 0.0
    trades: int = 0
    vwap: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "tick_volume": self.tick_volume,
            "trades": self.trades,
            "vwap": self.vwap,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OHLCV:
        return cls(**data)

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close >= self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def return_pct(self) -> float:
        if self.open == 0:
            return 0.0
        return ((self.close - self.open) / self.open) * 100


@dataclass
class OrderBookLevel:
    price: float
    size: float
    orders: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"price": self.price, "size": self.size, "orders": self.orders}


@dataclass
class OrderBook:
    symbol: str
    exchange: str
    timestamp: datetime
    bids: List[OrderBookLevel] = field(default_factory=list)
    asks: List[OrderBookLevel] = field(default_factory=list)

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid

    @property
    def mid_price(self) -> float:
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def total_bid_volume(self) -> float:
        return sum(level.size for level in self.bids)

    @property
    def total_ask_volume(self) -> float:
        return sum(level.size for level in self.asks)

    @property
    def imbalance(self) -> float:
        total = self.total_bid_volume + self.total_ask_volume
        if total == 0:
            return 0.0
        return (self.total_bid_volume - self.total_ask_volume) / total


@dataclass
class Signal:
    symbol: str
    timestamp: datetime
    action: TradeAction
    confidence: float
    strength: SignalStrength
    price: float
    models: List[str] = field(default_factory=list)
    model_weights: List[float] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    regime: Optional[MarketRegime] = None
    risk_score: float = 0.0
    expected_return: float = 0.0
    expected_risk: float = 0.0
    sharpe_estimate: float = 0.0
    rationale: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def weighted_confidence(self) -> float:
        if not self.model_weights:
            return self.confidence
        return sum(
            w * c
            for w, c in zip(self.model_weights, [self.confidence] * len(self.model_weights))
        ) / sum(self.model_weights) if self.model_weights else self.confidence


@dataclass
class Position:
    symbol: str
    side: OrderSide
    quantity: float
    entry_price: float
    current_price: float
    timestamp: datetime
    stop_loss: float = 0.0
    take_profit: float = 0.0
    trailing_stop: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    fees: float = 0.0
    leverage: float = 1.0
    liquidation_price: float = 0.0
    margin: float = 0.0
    strategy: str = ""
    signal_id: str = ""
    trade_id: str = ""

    @property
    def value(self) -> float:
        return self.quantity * self.current_price

    @property
    def entry_value(self) -> float:
        return self.quantity * self.entry_price

    @property
    def return_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        if self.side == "buy":
            return ((self.current_price - self.entry_price) / self.entry_price) * 100
        return ((self.entry_price - self.current_price) / self.entry_price) * 100

    @property
    def risk_amount(self) -> float:
        if self.stop_loss == 0:
            return 0.0
        if self.side == "buy":
            return (self.entry_price - self.stop_loss) * self.quantity
        return (self.stop_loss - self.entry_price) * self.quantity

    @property
    def reward_amount(self) -> float:
        if self.take_profit == 0:
            return 0.0
        if self.side == "buy":
            return (self.take_profit - self.entry_price) * self.quantity
        return (self.entry_price - self.take_profit) * self.quantity

    @property
    def risk_reward_ratio(self) -> float:
        if self.risk_amount == 0:
            return float("inf")
        return abs(self.reward_amount / self.risk_amount)


@dataclass
class Trade:
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float
    timestamp: datetime
    filled_quantity: float = 0.0
    filled_price: float = 0.0
    status: OrderStatus = OrderStatus.PENDING
    fees: float = 0.0
    pnl: float = 0.0
    signal_id: str = ""
    strategy: str = ""
    exchange: str = ""
    order_id: str = ""
    client_order_id: str = ""
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED

    @property
    def is_pending(self) -> bool:
        return self.status == OrderStatus.PENDING

    @property
    def fill_pct(self) -> float:
        if self.quantity == 0:
            return 0.0
        return (self.filled_quantity / self.quantity) * 100


@dataclass
class Portfolio:
    total_capital: float
    cash: float
    positions: List[Position] = field(default_factory=list)
    total_unrealized_pnl: float = 0.0
    total_realized_pnl: float = 0.0
    total_fees: float = 0.0
    total_trades: int = 0
    win_trades: int = 0
    loss_trades: int = 0
    peak_capital: float = 0.0
    current_drawdown: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def total_equity(self) -> float:
        return self.cash + self.total_unrealized_pnl

    @property
    def total_value(self) -> float:
        position_value = sum(p.value for p in self.positions)
        return self.cash + position_value

    @property
    def exposure(self) -> float:
        if self.total_capital == 0:
            return 0.0
        return sum(p.value for p in self.positions) / self.total_capital

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.win_trades / self.total_trades

    @property
    def profit_factor(self) -> float:
        if self.loss_trades == 0:
            return float("inf")
        avg_win = self.total_realized_pnl / self.win_trades if self.win_trades > 0 else 0
        avg_loss = (
            abs(self.total_realized_pnl) / self.loss_trades
            if self.loss_trades > 0
            else 1
        )
        return avg_win / avg_loss if avg_loss != 0 else float("inf")

    @property
    def is_in_drawdown(self) -> bool:
        return self.current_drawdown > 0


@dataclass
class BacktestResult:
    total_return: float = 0.0
    annualized_return: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0
    profit_factor: float = 0.0
    total_fees: float = 0.0
    total_slippage: float = 0.0
    avg_trade_duration: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    expectancy: float = 0.0
    sqn: float = 0.0
    equity_curve: Optional[pd.Series] = None
    drawdown_curve: Optional[pd.Series] = None
    monthly_returns: Optional[pd.Series] = None
    trades: List[Trade] = field(default_factory=list)
    signals: List[Signal] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MLPrediction:
    symbol: str
    timestamp: datetime
    predicted_return: float
    predicted_direction: int
    confidence: float
    model_name: str
    model_version: str = ""
    features_used: List[str] = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    prediction_interval_lower: float = 0.0
    prediction_interval_upper: float = 0.0
    ensemble_weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskMetrics:
    symbol: str
    timestamp: datetime
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    expected_shortfall: float = 0.0
    volatility: float = 0.0
    beta: float = 0.0
    correlation_to_portfolio: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    current_drawdown: float = 0.0
    position_size_risk: float = 0.0
    concentration_risk: float = 0.0
    liquidity_risk: float = 0.0
    tail_risk: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    regime: Optional[MarketRegime] = None


@dataclass
class OrderRequest:
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float = 0.0
    stop_price: float = 0.0
    limit_price: float = 0.0
    time_in_force: str = "GTC"
    reduce_only: bool = False
    post_only: bool = False
    client_order_id: str = ""
    strategy: str = ""
    signal_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionReport:
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    filled_quantity: float
    remaining_quantity: float
    price: float
    average_fill_price: float
    status: OrderStatus
    timestamp: datetime
    commission: float = 0.0
    commission_asset: str = ""
    trade_id: str = ""
    rejection_reason: str = ""
    latency_ms: float = 0.0
    exchange: str = ""


@dataclass
class FeatureSet:
    symbol: str
    timestamp: datetime
    features: Dict[str, float] = field(default_factory=dict)
    price_features: Dict[str, float] = field(default_factory=dict)
    volume_features: Dict[str, float] = field(default_factory=dict)
    technical_features: Dict[str, float] = field(default_factory=dict)
    statistical_features: Dict[str, float] = field(default_factory=dict)
    sentiment_features: Dict[str, float] = field(default_factory=dict)
    microstructure_features: Dict[str, float] = field(default_factory=dict)
    derived_features: Dict[str, float] = field(default_factory=dict)

    def to_array(self) -> np.ndarray:
        all_features = {}
        for feature_dict in [
            self.features,
            self.price_features,
            self.volume_features,
            self.technical_features,
            self.statistical_features,
            self.sentiment_features,
            self.microstructure_features,
            self.derived_features,
        ]:
            all_features.update(feature_dict)
        return np.array(list(all_features.values()))

    def to_dict(self) -> Dict[str, float]:
        result = {}
        for feature_dict in [
            self.features,
            self.price_features,
            self.volume_features,
            self.technical_features,
            self.statistical_features,
            self.sentiment_features,
            self.microstructure_features,
            self.derived_features,
        ]:
            result.update(feature_dict)
        return result

    @property
    def names(self) -> List[str]:
        return list(self.to_dict().keys())

    @property
    def values(self) -> List[float]:
        return list(self.to_dict().values())
