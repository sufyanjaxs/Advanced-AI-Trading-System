from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.common.helpers import safe_divide


class PositionSizer(ABC, LoggerMixin):
    @abstractmethod
    def calculate_size(
        self,
        capital: float,
        price: float,
        confidence: float,
        volatility: float,
        **kwargs,
    ) -> float:
        pass


class KellyPositionSizer(PositionSizer):
    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_pct: float = 0.1,
        min_position_pct: float = 0.01,
        win_loss_ratio: Optional[float] = None,
    ):
        self.kelly_fraction = kelly_fraction
        self.max_position_pct = max_position_pct
        self.min_position_pct = min_position_pct
        self.win_loss_ratio = win_loss_ratio

    def calculate_size(
        self,
        capital: float,
        price: float,
        confidence: float,
        volatility: float,
        win_rate: float = 0.5,
        avg_win: float = 1.0,
        avg_loss: float = 1.0,
        **kwargs,
    ) -> float:
        if self.win_loss_ratio is not None:
            b = self.win_loss_ratio
        else:
            b = safe_divide(avg_win, avg_loss)
        p = win_rate
        q = 1 - p
        kelly = safe_divide(b * p - q, b)
        kelly = max(0, min(kelly, 1))
        position_kelly = kelly * self.kelly_fraction
        vol_adjustment = 1.0 / (1.0 + volatility * 10)
        position_pct = position_kelly * vol_adjustment
        position_pct = max(
            self.min_position_pct,
            min(position_pct, self.max_position_pct),
        )
        if confidence < 0.5:
            position_pct *= confidence * 2
        return (capital * position_pct) / price


class FixedFractionPositionSizer(PositionSizer):
    def __init__(
        self,
        risk_per_trade: float = 0.01,
        max_position_pct: float = 0.1,
    ):
        self.risk_per_trade = risk_per_trade
        self.max_position_pct = max_position_pct

    def calculate_size(
        self,
        capital: float,
        price: float,
        confidence: float,
        volatility: float,
        stop_loss_pct: float = 0.02,
        **kwargs,
    ) -> float:
        risk_amount = capital * self.risk_per_trade
        if stop_loss_pct > 0:
            position_size = risk_amount / (price * stop_loss_pct)
        else:
            position_size = risk_amount / price
        max_size = (capital * self.max_position_pct) / price
        position_size = min(position_size, max_size)
        position_size *= max(0.5, min(1.0, confidence * 2))
        return position_size


class VaRPositionSizer(PositionSizer):
    def __init__(
        self,
        var_confidence: float = 0.95,
        max_var_exposure: float = 0.02,
        max_position_pct: float = 0.1,
    ):
        self.var_confidence = var_confidence
        self.max_var_exposure = max_var_exposure
        self.max_position_pct = max_position_pct

    def calculate_size(
        self,
        capital: float,
        price: float,
        confidence: float,
        volatility: float,
        returns: Optional[pd.Series] = None,
        **kwargs,
    ) -> float:
        if returns is not None and len(returns) > 20:
            var = float(
                np.percentile(
                    returns.tail(100).values, (1 - self.var_confidence) * 100
                )
            )
        else:
            var = -volatility * 1.645
        max_loss = capital * self.max_var_exposure
        position_value = abs(max_loss / var) if var != 0 else 0
        max_position_value = capital * self.max_position_pct
        position_value = min(position_value, max_position_value)
        position_value *= max(0.5, min(1.0, confidence * 2))
        return position_value / price if price > 0 else 0


class RiskParityPositionSizer(PositionSizer):
    def __init__(
        self,
        target_volatility: float = 0.15,
        max_leverage: float = 2.0,
    ):
        self.target_volatility = target_volatility
        self.max_leverage = max_leverage

    def calculate_size(
        self,
        capital: float,
        price: float,
        confidence: float,
        volatility: float,
        asset_volatility: Optional[float] = None,
        **kwargs,
    ) -> float:
        vol = asset_volatility or volatility
        if vol <= 0:
            return 0
        risk_budget = capital * self.target_volatility
        position_value = risk_budget / vol
        max_value = capital * self.max_leverage
        position_value = min(position_value, max_value)
        position_value *= max(0.5, min(1.0, confidence * 2))
        return position_value / price if price > 0 else 0

    def calculate_portfolio_weights(
        self,
        volatilities: Dict[str, float],
        correlations: pd.DataFrame,
    ) -> Dict[str, float]:
        assets = list(volatilities.keys())
        n = len(assets)
        if n == 0:
            return {}
        inv_vol = np.array([1.0 / v for v in volatilities.values()])
        weights = inv_vol / inv_vol.sum()
        return dict(zip(assets, weights.tolist()))
