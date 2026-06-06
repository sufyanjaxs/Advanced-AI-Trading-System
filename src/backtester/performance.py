from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.common.helpers import safe_divide


class MaximumDrawdown:
    @staticmethod
    def calculate(equity: pd.Series) -> float:
        rolling_max = equity.cummax()
        drawdown = (rolling_max - equity) / rolling_max
        return float(drawdown.max())

    @staticmethod
    def calculate_duration(equity: pd.Series) -> int:
        rolling_max = equity.cummax()
        drawdown = (rolling_max - equity) / rolling_max
        in_drawdown = False
        max_duration = 0
        current_duration = 0
        for dd in drawdown:
            if dd > 0:
                if not in_drawdown:
                    in_drawdown = True
                current_duration += 1
            else:
                if in_drawdown:
                    max_duration = max(max_duration, current_duration)
                    current_duration = 0
                    in_drawdown = False
        return max(max_duration, current_duration)

    @staticmethod
    def drawdown_curve(equity: pd.Series) -> pd.Series:
        rolling_max = equity.cummax()
        return (rolling_max - equity) / rolling_max


class SharpeRatio:
    @staticmethod
    def calculate(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
    ) -> float:
        if len(returns) < 2 or returns.std() == 0:
            return 0.0
        excess = returns - risk_free_rate / periods_per_year
        return float(
            excess.mean() / excess.std() * np.sqrt(periods_per_year)
        )


class SortinoRatio:
    @staticmethod
    def calculate(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
        target_return: float = 0.0,
    ) -> float:
        if len(returns) < 2:
            return 0.0
        excess = returns - risk_free_rate / periods_per_year
        downside = excess[excess < target_return]
        if len(downside) == 0 or downside.std() == 0:
            return (
                excess.mean() * np.sqrt(periods_per_year) / 0.01
                if excess.mean() > 0
                else 0.0
            )
        return float(
            excess.mean() / downside.std() * np.sqrt(periods_per_year)
        )


class CalmarRatio:
    @staticmethod
    def calculate(
        annualized_return: float, max_drawdown: float
    ) -> float:
        return safe_divide(annualized_return, max_drawdown)


class WinRate:
    @staticmethod
    def calculate(
        trades: List[float],
    ) -> float:
        if not trades:
            return 0.0
        wins = sum(1 for t in trades if t > 0)
        return wins / len(trades)


class ProfitFactor:
    @staticmethod
    def calculate(trades: List[float]) -> float:
        gross_profit = sum(t for t in trades if t > 0)
        gross_loss = abs(sum(t for t in trades if t < 0))
        return safe_divide(gross_profit, gross_loss, default=float("inf"))


class PerformanceAnalyzer(LoggerMixin):
    def __init__(self):
        self._sharpe = SharpeRatio()
        self._sortino = SortinoRatio()
        self._calmar = CalmarRatio()
        self._max_dd = MaximumDrawdown()
        self._win_rate = WinRate()
        self._profit_factor = ProfitFactor()

    def analyze(
        self,
        equity_curve: pd.Series,
        trades: Optional[List[float]] = None,
        risk_free_rate: float = 0.0,
    ) -> dict:
        returns = equity_curve.pct_change().dropna()
        total_return = (
            equity_curve.iloc[-1] - equity_curve.iloc[0]
        ) / equity_curve.iloc[0]
        n_years = len(returns) / 252
        ann_return = (
            (1 + total_return) ** (1 / n_years) - 1
            if n_years > 0
            else total_return
        )
        max_dd = self._max_dd.calculate(equity_curve)
        result = {
            "total_return": float(total_return),
            "annualized_return": float(ann_return),
            "sharpe_ratio": self._sharpe.calculate(returns, risk_free_rate),
            "sortino_ratio": self._sortino.calculate(returns, risk_free_rate),
            "calmar_ratio": self._calmar.calculate(ann_return, max_dd),
            "max_drawdown": float(max_dd),
            "max_drawdown_duration": self._max_dd.calculate_duration(equity_curve),
            "volatility": float(returns.std() * np.sqrt(252)),
            "skewness": float(returns.skew()),
            "kurtosis": float(returns.kurtosis()),
        }
        if trades:
            result["win_rate"] = self._win_rate.calculate(trades)
            result["profit_factor"] = self._profit_factor.calculate(trades)
            result["total_trades"] = len(trades)
            result["avg_trade"] = float(np.mean(trades))
            result["median_trade"] = float(np.median(trades))
            result["best_trade"] = float(max(trades))
            result["worst_trade"] = float(min(trades))
            result["std_trades"] = float(np.std(trades))
        return result
