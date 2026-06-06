from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.exceptions import DataSnoopingError
from src.core.types import (
    BacktestMode,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Portfolio,
    Position,
    Trade,
    TradeAction,
)


@dataclass
class BacktestConfig:
    initial_capital: float = 100000.0
    commission_pct: float = 0.001
    slippage_pct: float = 0.0005
    mode: BacktestMode = BacktestMode.OHLCV
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    symbols: List[str] = field(default_factory=lambda: ["BTC/USD"])


@dataclass
class BacktestResult:
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    avg_holding_period: float = 0.0
    equity_curve: pd.Series = field(default_factory=pd.Series)
    drawdown_curve: pd.Series = field(default_factory=pd.Series)
    trades: List[Trade] = field(default_factory=list)
    monthly_returns: pd.Series = field(default_factory=pd.Series)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "largest_win": self.largest_win,
            "largest_loss": self.largest_loss,
            "avg_holding_period": self.avg_holding_period,
        }


class BacktestEngine(LoggerMixin):
    def __init__(self, config: BacktestConfig):
        self.config = config
        self._portfolio = Portfolio(
            initial_capital=config.initial_capital,
            current_capital=config.initial_capital,
        )
        self._positions: Dict[str, Position] = {}
        self._trades: List[Trade] = []
        self._equity_curve: List[float] = [config.initial_capital]
        self._current_prices: Dict[str, float] = {}

    def run(
        self,
        data: Dict[str, pd.DataFrame],
        signal_fn: Callable[
            ...,
            Optional[Tuple[TradeAction, float, Dict[str, Any]]],
        ],
    ) -> BacktestResult:
        common_index = self._get_common_index(data)
        for timestamp in common_index:
            for symbol in self.config.symbols:
                if symbol not in data:
                    continue
                row = data[symbol].loc[timestamp]
                self._current_prices[symbol] = row["close"]
                signal = signal_fn(
                    data[symbol].loc[:timestamp],
                    timestamp=timestamp,
                    position=self._positions.get(symbol),
                    portfolio=self._portfolio,
                )
                if signal is not None:
                    action, confidence, metadata = signal
                    self._process_signal(
                        symbol, action, row, timestamp, confidence, metadata
                    )
            self._update_portfolio_value()
        return self._compute_results(data)

    def _get_common_index(
        self, data: Dict[str, pd.DataFrame]
    ) -> pd.DatetimeIndex:
        indices = [df.index for df in data.values()]
        common = indices[0]
        for idx in indices[1:]:
            common = common.intersection(idx)
        if self.config.start_date:
            common = common[common >= self.config.start_date]
        if self.config.end_date:
            common = common[common <= self.config.end_date]
        return common

    def _process_signal(
        self,
        symbol: str,
        action: TradeAction,
        row: pd.Series,
        timestamp: datetime,
        confidence: float,
        metadata: Dict[str, Any],
    ) -> None:
        price = row["close"]
        if action == TradeAction.BUY:
            self._open_long(symbol, price, timestamp, confidence, metadata)
        elif action == TradeAction.SELL:
            self._open_short(symbol, price, timestamp, confidence, metadata)
        elif action == TradeAction.EXIT:
            self._close_position(symbol, price, timestamp, metadata)

    def _open_long(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        confidence: float,
        metadata: Dict[str, Any],
    ) -> None:
        if symbol in self._positions:
            return
        size = self._calculate_position_size(
            price, confidence, "long"
        )
        cost = size * price
        commission = cost * self.config.commission_pct
        slippage = price * self.config.slippage_pct
        if cost + commission > self._portfolio.current_capital:
            return
        self._portfolio.current_capital -= cost + commission
        self._positions[symbol] = Position(
            symbol=symbol,
            size=size,
            entry_price=price + slippage,
            current_price=price,
            unrealized_pnl=0.0,
            timestamp=timestamp,
        )

    def _open_short(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        confidence: float,
        metadata: Dict[str, Any],
    ) -> None:
        if symbol in self._positions:
            return
        size = self._calculate_position_size(
            price, confidence, "short"
        )
        cost = size * price
        commission = cost * self.config.commission_pct
        if cost * 0.5 > self._portfolio.current_capital:
            return
        self._portfolio.current_capital += cost - commission
        self._positions[symbol] = Position(
            symbol=symbol,
            size=-size,
            entry_price=price,
            current_price=price,
            unrealized_pnl=0.0,
            timestamp=timestamp,
        )

    def _close_position(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        metadata: Dict[str, Any],
    ) -> None:
        if symbol not in self._positions:
            return
        position = self._positions[symbol]
        exit_price = price
        if position.size > 0:
            pnl = position.size * (exit_price - position.entry_price)
        else:
            pnl = abs(position.size) * (
                position.entry_price - exit_price
            )
        commission = abs(position.size) * exit_price * self.config.commission_pct
        pnl_net = pnl - commission
        self._portfolio.current_capital += pnl_net + (
            position.size * exit_price
            if position.size > 0
            else 0
        )
        self._portfolio.realized_pnl += pnl_net
        self._trades.append(
            Trade(
                symbol=symbol,
                side=OrderSide.BUY if position.size > 0 else OrderSide.SELL,
                size=abs(position.size),
                entry_price=position.entry_price,
                exit_price=exit_price,
                pnl=pnl_net,
                entry_time=position.timestamp,
                exit_time=timestamp,
                metadata=metadata,
            )
        )
        del self._positions[symbol]

    def _calculate_position_size(
        self, price: float, confidence: float, direction: str
    ) -> float:
        max_risk = self._portfolio.current_capital * 0.02
        size = max_risk / (price * 0.02)
        size *= confidence
        return size

    def _update_portfolio_value(self) -> None:
        total_value = self._portfolio.current_capital
        for symbol, position in self._positions.items():
            current_price = self._current_prices.get(symbol, position.entry_price)
            position.current_price = current_price
            if position.size > 0:
                position.unrealized_pnl = position.size * (
                    current_price - position.entry_price
                )
            else:
                position.unrealized_pnl = abs(position.size) * (
                    position.entry_price - current_price
                )
            total_value += position.size * current_price if position.size > 0 else 0
        self._equity_curve.append(total_value)

    def _compute_results(
        self, data: Dict[str, pd.DataFrame]
    ) -> BacktestResult:
        equity = pd.Series(self._equity_curve)
        returns = equity.pct_change().dropna()
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        n_years = len(equity) / 252
        annualized_return = (
            (1 + total_return) ** (1 / n_years) - 1
            if n_years > 0
            else total_return
        )
        sharpe = (
            (returns.mean() / returns.std() * np.sqrt(252))
            if returns.std() > 0
            else 0.0
        )
        downside = returns[returns < 0]
        sortino = (
            (returns.mean() / downside.std() * np.sqrt(252))
            if len(downside) > 0 and downside.std() > 0
            else 0.0
        )
        rolling_max = equity.cummax()
        drawdown = (rolling_max - equity) / rolling_max
        max_dd = drawdown.max()
        calmar = (
            annualized_return / max_dd if max_dd > 0 else 0.0
        )
        winning_trades = [t for t in self._trades if t.pnl > 0]
        losing_trades = [t for t in self._trades if t.pnl <= 0]
        win_rate = (
            len(winning_trades) / len(self._trades)
            if self._trades
            else 0.0
        )
        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))
        profit_factor = (
            total_wins / total_losses if total_losses > 0 else float("inf")
        )
        result = BacktestResult(
            total_return=float(total_return),
            annualized_return=float(annualized_return),
            sharpe_ratio=float(sharpe),
            sortino_ratio=float(sortino),
            calmar_ratio=float(calmar),
            max_drawdown=float(max_dd),
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            total_trades=len(self._trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            avg_win=float(np.mean([t.pnl for t in winning_trades])) if winning_trades else 0.0,
            avg_loss=float(np.mean([t.pnl for t in losing_trades])) if losing_trades else 0.0,
            largest_win=float(max([t.pnl for t in winning_trades])) if winning_trades else 0.0,
            largest_loss=float(min([t.pnl for t in losing_trades])) if losing_trades else 0.0,
            equity_curve=equity,
            drawdown_curve=drawdown,
            trades=self._trades,
        )
        return result
