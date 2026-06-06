from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import optimize

from src.common.logging import LoggerMixin


class VolatilityForecaster(ABC, LoggerMixin):
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> VolatilityForecaster:
        pass

    @abstractmethod
    def forecast(self, horizon: int = 1) -> pd.Series:
        pass


class GARCHModel(VolatilityForecaster):
    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        mean: str = "Zero",
        dist: str = "normal",
    ):
        self.p = p
        self.q = q
        self.mean = mean
        self.dist = dist
        self._model = None
        self._result = None

    def fit(self, data: pd.DataFrame) -> GARCHModel:
        if "close" not in data.columns:
            raise ValueError("Data must contain 'close' column")
        returns = data["close"].pct_change().dropna() * 100
        self._model = arch_model(
            returns,
            p=self.p,
            q=self.q,
            mean=self.mean,
            dist=self.dist,
        )
        self._result = self._model.fit(disp="off", show_warning=False)
        return self

    def forecast(self, horizon: int = 1) -> pd.Series:
        if self._result is None:
            raise RuntimeError("Model must be fitted before forecasting")
        forecast_result = self._result.forecast(horizon=horizon)
        variance = forecast_result.variance.values[-1, :]
        volatility = np.sqrt(variance) / 100.0
        return pd.Series(volatility, index=range(horizon), name="forecasted_vol")


class EWMAVolatility(VolatilityForecaster):
    def __init__(self, lambda_factor: float = 0.94):
        self.lambda_factor = lambda_factor
        self._volatility: Optional[pd.Series] = None

    def fit(self, data: pd.DataFrame) -> EWMAVolatility:
        if "close" not in data.columns:
            raise ValueError("Data must contain 'close' column")
        returns = data["close"].pct_change().dropna()
        variance = returns.iloc[0] ** 2
        variances = [variance]
        for ret in returns.iloc[1:]:
            variance = (
                self.lambda_factor * variance
                + (1 - self.lambda_factor) * ret**2
            )
            variances.append(variance)
        self._volatility = pd.Series(
            np.sqrt(variances),
            index=returns.index,
            name="ewma_volatility",
        )
        return self

    def forecast(self, horizon: int = 1) -> pd.Series:
        if self._volatility is None:
            raise RuntimeError("Model must be fitted before forecasting")
        last_vol = self._volatility.iloc[-1]
        return pd.Series(
            [last_vol] * horizon,
            index=range(horizon),
            name="forecasted_vol",
        )


class ParkinsonsVolatility:
    @staticmethod
    def compute(
        high: pd.Series, low: pd.Series, window: int = 20
    ) -> pd.Series:
        ratio = (high / low).apply(np.log)
        variance = ratio**2 / (4 * np.log(2))
        return np.sqrt(variance.rolling(window).mean())

    @staticmethod
    def annualized_factor(freq: str = "daily") -> float:
        factors = {
            "daily": np.sqrt(252),
            "hourly": np.sqrt(252 * 6.5),
            "minute": np.sqrt(252 * 6.5 * 60),
        }
        return factors.get(freq, np.sqrt(252))


class YangZhangVolatility:
    @staticmethod
    def compute(
        open: pd.Series,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 20,
    ) -> pd.Series:
        overnight = np.log(open / close.shift(1))
        open_close = np.log(close / open)
        hl_ratio = np.log(high / low)
        co_ratio = np.log(close / open)
        oc_ratio = np.log(open / close.shift(1))
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        sigma_overnight = (overnight**2).rolling(window).mean()
        sigma_open_close = (open_close**2).rolling(window).mean()
        sigma_hl = (hl_ratio**2).rolling(window).mean()
        sigma = sigma_overnight + k * sigma_open_close + (1 - k) * sigma_hl
        return np.sqrt(sigma)

    @staticmethod
    def annualized_factor(freq: str = "daily") -> float:
        factors = {
            "daily": np.sqrt(252),
            "hourly": np.sqrt(252 * 6.5),
            "minute": np.sqrt(252 * 6.5 * 60),
        }
        return factors.get(freq, np.sqrt(252))
