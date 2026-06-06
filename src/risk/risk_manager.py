from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.config import risk_config
from src.core.exceptions import RiskError
from src.core.types import TradeAction


class CircuitBreaker(LoggerMixin):
    def __init__(
        self,
        max_daily_loss_pct: float = 0.05,
        max_consecutive_losses: int = 5,
        max_daily_trades: int = 50,
        cooldown_minutes: int = 30,
    ):
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.max_daily_trades = max_daily_trades
        self.cooldown_minutes = cooldown_minutes
        self._daily_losses: List[float] = []
        self._consecutive_losses = 0
        self._daily_trades = 0
        self._tripped = False
        self._trip_time: Optional[datetime] = None
        self._last_reset_day: Optional[int] = None
        self._lock = threading.RLock()

    def check(self, pnl: Optional[float] = None) -> Tuple[bool, Optional[str]]:
        with self._lock:
            now = datetime.now(timezone.utc)
            if self._last_reset_day != now.day:
                self._reset_daily()
            if self._tripped:
                if self._trip_time is not None:
                    elapsed = (
                        now - self._trip_time
                    ).total_seconds() / 60
                    if elapsed >= self.cooldown_minutes:
                        self._tripped = False
                        self._trip_time = None
                        self.logger.info("Circuit breaker reset after cooldown")
                        return True, None
                return False, "Circuit breaker is active"
            if pnl is not None and pnl < 0:
                self._consecutive_losses += 1
            elif pnl is not None:
                self._consecutive_losses = 0
            initial_capital = 10000.0
            total_loss_pct = (
                abs(sum(self._daily_losses)) / initial_capital
            )
            if total_loss_pct >= self.max_daily_loss_pct:
                self._trip()
                return False, f"Max daily loss ({self.max_daily_loss_pct:.1%}) exceeded"
            if self._consecutive_losses >= self.max_consecutive_losses:
                self._trip()
                return False, f"{self.max_consecutive_losses} consecutive losses"
            if self._daily_trades >= self.max_daily_trades:
                self._trip()
                return False, f"Max daily trades ({self.max_daily_trades}) exceeded"
            return True, None

    def record_trade(self, pnl: float) -> None:
        with self._lock:
            self._daily_losses.append(pnl)
            self._daily_trades += 1

    def _trip(self) -> None:
        self._tripped = True
        self._trip_time = datetime.now(timezone.utc)
        self.logger.warning("Circuit breaker TRIPPED")

    def _reset_daily(self) -> None:
        self._daily_losses = []
        self._consecutive_losses = 0
        self._daily_trades = 0
        self._last_reset_day = datetime.now(timezone.utc).day
        self._tripped = False
        self.logger.info("Daily circuit breaker counters reset")

    @property
    def is_tripped(self) -> bool:
        return self._tripped


class DrawdownController(LoggerMixin):
    def __init__(
        self,
        max_drawdown_pct: float = 0.20,
        warning_drawdown_pct: float = 0.15,
        reduction_drawdown_pct: float = 0.10,
        position_reduction_factor: float = 0.5,
    ):
        self.max_drawdown_pct = max_drawdown_pct
        self.warning_drawdown_pct = warning_drawdown_pct
        self.reduction_drawdown_pct = reduction_drawdown_pct
        self.position_reduction_factor = position_reduction_factor
        self._peak_value: float = 0.0
        self._current_drawdown: float = 0.0

    def update(self, portfolio_value: float) -> Dict[str, Any]:
        self._peak_value = max(self._peak_value, portfolio_value)
        if self._peak_value > 0:
            self._current_drawdown = (
                self._peak_value - portfolio_value
            ) / self._peak_value
        if self._current_drawdown >= self.max_drawdown_pct:
            return {
                "action": "stop_trading",
                "drawdown": self._current_drawdown,
                "message": f"Max drawdown ({self.max_drawdown_pct:.1%}) reached",
                "reduction_factor": 0.0,
            }
        if self._current_drawdown >= self.warning_drawdown_pct:
            return {
                "action": "reduce_exposure",
                "drawdown": self._current_drawdown,
                "message": f"Warning drawdown ({self.warning_drawdown_pct:.1%}) triggered",
                "reduction_factor": self.position_reduction_factor
                if self._current_drawdown >= self.reduction_drawdown_pct
                else 1.0,
            }
        return {
            "action": "normal",
            "drawdown": self._current_drawdown,
            "message": "Normal trading",
            "reduction_factor": 1.0,
        }

    @property
    def current_drawdown(self) -> float:
        return self._current_drawdown

    @property
    def is_max_drawdown_reached(self) -> bool:
        return self._current_drawdown >= self.max_drawdown_pct


class VolatilityExposureController(LoggerMixin):
    def __init__(
        self,
        target_volatility: float = 0.20,
        max_volatility: float = 0.40,
        min_volatility: float = 0.05,
        scaling_factor: float = 1.0,
    ):
        self.target_volatility = target_volatility
        self.max_volatility = max_volatility
        self.min_volatility = min_volatility
        self.scaling_factor = scaling_factor
        self._current_volatility: float = 0.0

    def calculate_exposure_multiplier(
        self, current_volatility: float
    ) -> float:
        self._current_volatility = current_volatility
        if current_volatility <= 0:
            return 1.0
        vol = max(self.min_volatility, min(current_volatility, self.max_volatility))
        multiplier = (
            self.target_volatility / vol * self.scaling_factor
        )
        return max(0.0, min(multiplier, 2.0))

    @property
    def current_multiplier(self) -> float:
        return self.calculate_exposure_multiplier(
            self._current_volatility
        )


class DynamicStopLoss(LoggerMixin):
    def __init__(
        self,
        atr_multiplier: float = 2.0,
        min_stop_pct: float = 0.005,
        max_stop_pct: float = 0.10,
        trailing: bool = True,
        activation_pct: float = 0.02,
    ):
        self.atr_multiplier = atr_multiplier
        self.min_stop_pct = min_stop_pct
        self.max_stop_pct = max_stop_pct
        self.trailing = trailing
        self.activation_pct = activation_pct

    def calculate(
        self,
        entry_price: float,
        current_price: float,
        atr: float,
        direction: int,
        highest_price: Optional[float] = None,
    ) -> float:
        atr_stop = atr * self.atr_multiplier
        atr_stop_pct = atr / entry_price * self.atr_multiplier
        pct_stop = max(
            self.min_stop_pct,
            min(atr_stop_pct, self.max_stop_pct),
        )
        if direction > 0:
            base_stop = entry_price * (1 - pct_stop)
            if self.trailing and highest_price is not None:
                unrealized_pnl = (
                    current_price - entry_price
                ) / entry_price
                if unrealized_pnl >= self.activation_pct:
                    trail_stop = current_price * (1 - pct_stop)
                    base_stop = max(base_stop, trail_stop)
        else:
            base_stop = entry_price * (1 + pct_stop)
            if self.trailing and highest_price is not None:
                unrealized_pnl = (
                    entry_price - current_price
                ) / entry_price
                if unrealized_pnl >= self.activation_pct:
                    trail_stop = current_price * (1 + pct_stop)
                    base_stop = min(base_stop, trail_stop)
        return float(base_stop)


class DynamicTakeProfit(LoggerMixin):
    def __init__(
        self,
        risk_reward_min: float = 2.0,
        risk_reward_max: float = 5.0,
        atr_multiplier: float = 3.0,
    ):
        self.risk_reward_min = risk_reward_min
        self.risk_reward_max = risk_reward_max
        self.atr_multiplier = atr_multiplier

    def calculate(
        self,
        entry_price: float,
        stop_price: float,
        atr: float,
        direction: int,
        volatility: float = 0.0,
    ) -> float:
        risk = abs(entry_price - stop_price)
        atr_target = atr * self.atr_multiplier
        if direction > 0:
            target_by_risk = entry_price + risk * self.risk_reward_min
            target_by_atr = entry_price + atr_target
            target_max = entry_price + risk * self.risk_reward_max
        else:
            target_by_risk = entry_price - risk * self.risk_reward_min
            target_by_atr = entry_price - atr_target
            target_max = entry_price - risk * self.risk_reward_max
        if direction > 0:
            take_profit = min(target_by_risk, target_by_atr)
            take_profit = min(take_profit, target_max)
        else:
            take_profit = max(target_by_risk, target_by_atr)
            take_profit = max(take_profit, target_max)
        return float(take_profit)


class EmergencyShutdown(LoggerMixin):
    def __init__(self):
        self._shutdown_requested = False
        self._shutdown_time: Optional[datetime] = None
        self._callbacks: List[Callable[[], None]] = []

    def register_callback(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def shutdown(self, reason: str) -> None:
        self._shutdown_requested = True
        self._shutdown_time = datetime.now(timezone.utc)
        self.logger.critical(f"EMERGENCY SHUTDOWN: {reason}")
        for callback in self._callbacks:
            try:
                callback()
            except Exception as e:
                self.logger.error(f"Shutdown callback failed: {e}")

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown_requested


class RiskManager(LoggerMixin):
    def __init__(
        self,
        circuit_breaker: Optional[CircuitBreaker] = None,
        drawdown_controller: Optional[DrawdownController] = None,
        volatility_controller: Optional[VolatilityExposureController] = None,
        emergency_shutdown: Optional[EmergencyShutdown] = None,
    ):
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.drawdown_controller = (
            drawdown_controller or DrawdownController()
        )
        self.volatility_controller = (
            volatility_controller or VolatilityExposureController()
        )
        self.emergency_shutdown = emergency_shutdown or EmergencyShutdown()

    def check_trade(
        self,
        action: TradeAction,
        price: float,
        position_size: float,
        portfolio_value: float,
        current_volatility: float,
    ) -> Tuple[bool, Optional[str]]:
        if self.emergency_shutdown.is_shutdown:
            return False, "Emergency shutdown active"
        cb_ok, cb_msg = self.circuit_breaker.check()
        if not cb_ok:
            return False, cb_msg
        dd_result = self.drawdown_controller.update(portfolio_value)
        if dd_result["action"] == "stop_trading":
            return False, dd_result["message"]
        vol_mult = self.volatility_controller.calculate_exposure_multiplier(
            current_volatility
        )
        if vol_mult <= 0:
            return False, "Volatility exposure reduced to zero"
        return True, None

    def record_trade_result(self, pnl: float) -> None:
        self.circuit_breaker.record_trade(pnl)
