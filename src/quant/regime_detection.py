from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from hmmlearn import hmm
from scipy import stats
from sklearn.cluster import KMeans

from src.common.logging import LoggerMixin
from src.core.types import MarketRegime


class RegimeDetector(ABC, LoggerMixin):
    @abstractmethod
    def detect(self, data: pd.DataFrame) -> pd.Series:
        pass

    @abstractmethod
    def get_regime_probabilities(self) -> Optional[pd.DataFrame]:
        pass


class HMMRegimeDetector(RegimeDetector):
    def __init__(
        self,
        n_regimes: int = 3,
        n_iter: int = 100,
        lookback: int = 252,
        random_state: int = 42,
    ):
        self.n_regimes = n_regimes
        self.n_iter = n_iter
        self.lookback = lookback
        self.random_state = random_state
        self._model: Optional[hmm.GaussianHMM] = None
        self._probabilities: Optional[pd.DataFrame] = None

    def _prepare_features(self, data: pd.DataFrame) -> np.ndarray:
        features = []
        if "close" in data.columns:
            returns = data["close"].pct_change().fillna(0).values.reshape(-1, 1)
            features.append(returns)
        if "volume" in data.columns:
            vol_change = (
                data["volume"].pct_change().fillna(0).values.reshape(-1, 1)
            )
            features.append(vol_change)
        if "high" in data.columns and "low" in data.columns:
            volatility = (
                (data["high"] - data["low"]) / data["close"]
            ).fillna(0).values.reshape(-1, 1)
            features.append(volatility)
        return np.hstack(features)

    def detect(self, data: pd.DataFrame) -> pd.Series:
        features = self._prepare_features(data)
        self._model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self._model.fit(features)
        hidden_states = self._model.predict(features)
        state_probs = self._model.predict_proba(features)
        self._probabilities = pd.DataFrame(
            state_probs,
            columns=[f"regime_{i}" for i in range(self.n_regimes)],
            index=data.index,
        )
        regime_map = self._map_states_to_regimes(hidden_states, features)
        regime_series = pd.Series(
            [regime_map[s] for s in hidden_states],
            index=data.index,
            name="regime",
        )
        return regime_series

    def _map_states_to_regimes(
        self, states: np.ndarray, features: np.ndarray
    ) -> Dict[int, MarketRegime]:
        state_means: Dict[int, float] = {}
        for i in range(self.n_regimes):
            mask = states == i
            if mask.any():
                state_means[i] = float(np.mean(features[mask, 0]))
            else:
                state_means[i] = 0.0
        sorted_states = sorted(state_means, key=state_means.get)
        regime_mapping: Dict[int, MarketRegime] = {}
        if self.n_regimes == 2:
            regime_mapping[sorted_states[0]] = MarketRegime.BEAR
            regime_mapping[sorted_states[1]] = MarketRegime.BULL
        elif self.n_regimes >= 3:
            regime_mapping[sorted_states[0]] = MarketRegime.BEAR
            regime_mapping[sorted_states[1]] = MarketRegime.RANGING
            regime_mapping[sorted_states[2]] = MarketRegime.BULL
        if self.n_regimes > 3:
            for i, s in enumerate(sorted_states[3:], 3):
                regime_mapping[s] = MarketRegime.HIGH_VOLATILITY
        return regime_mapping

    def get_regime_probabilities(self) -> Optional[pd.DataFrame]:
        return self._probabilities


class VarianceRatioRegimeDetector(RegimeDetector):
    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self._probabilities: Optional[pd.DataFrame] = None

    def detect(self, data: pd.DataFrame) -> pd.Series:
        if "close" not in data.columns:
            raise ValueError("Data must contain 'close' column")
        prices = data["close"].values
        returns = np.diff(np.log(prices))
        var_1 = np.var(returns)
        regimes = []
        probs = []
        for i in range(self.lookback, len(returns)):
            segment = returns[i - self.lookback : i]
            var_q = np.var(segment)
            vr_ratio = var_q / var_1 if var_1 > 0 else 1.0
            n = len(segment)
            phi = 2 * (2 * n - 1) * (n - 1) / (3 * n * n)
            z_stat = (vr_ratio - 1) / np.sqrt(phi) if phi > 0 else 0.0
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            if p_value < 0.05 and vr_ratio < 1:
                regime = MarketRegime.TRENDING
                confidence = min(1.0, (1 - vr_ratio) * 5)
            elif p_value < 0.05 and vr_ratio > 1:
                regime = MarketRegime.HIGH_VOLATILITY
                confidence = min(1.0, (vr_ratio - 1) * 2)
            else:
                regime = MarketRegime.RANGING
                confidence = max(0.0, 1.0 - abs(vr_ratio - 1) * 3)
            regimes.append(regime)
            probs.append(
                {
                    "confidence": min(1.0, max(0.0, confidence)),
                    "vr_ratio": vr_ratio,
                    "z_stat": z_stat,
                    "p_value": p_value,
                }
            )
        regime_series = pd.Series(
            regimes, index=data.index[self.lookback + 1 :], name="regime"
        )
        self._probabilities = pd.DataFrame(
            probs, index=data.index[self.lookback + 1 :]
        )
        return regime_series

    def get_regime_probabilities(self) -> Optional[pd.DataFrame]:
        return self._probabilities


class VolatilityRegimeDetector(RegimeDetector):
    def __init__(
        self,
        lookback: int = 20,
        vol_percentile_low: float = 0.3,
        vol_percentile_high: float = 0.7,
    ):
        self.lookback = lookback
        self.vol_percentile_low = vol_percentile_low
        self.vol_percentile_high = vol_percentile_high
        self._probabilities: Optional[pd.DataFrame] = None

    def detect(self, data: pd.DataFrame) -> pd.Series:
        if "close" not in data.columns:
            raise ValueError("Data must contain 'close' column")
        returns = data["close"].pct_change().fillna(0)
        rolling_vol = returns.rolling(self.lookback).std()
        vol_percentile = rolling_vol.rolling(self.lookback * 5).apply(
            lambda x: (
                stats.percentileofscore(x, x[-1]) / 100.0
                if len(x) > 0
                else 0.5
            )
        )
        regimes: List[MarketRegime] = []
        probs: List[Dict[str, float]] = []
        for i in range(len(data)):
            if i < self.lookback * 6 or pd.isna(vol_percentile.iloc[i]):
                regimes.append(MarketRegime.UNKNOWN)
                probs.append({"low_vol": 0.0, "high_vol": 0.0, "normal_vol": 1.0})
            else:
                vp = vol_percentile.iloc[i]
                if vp <= self.vol_percentile_low:
                    regimes.append(MarketRegime.LOW_VOLATILITY)
                    probs.append(
                        {"low_vol": 1.0, "high_vol": 0.0, "normal_vol": 0.0}
                    )
                elif vp >= self.vol_percentile_high:
                    regimes.append(MarketRegime.HIGH_VOLATILITY)
                    probs.append(
                        {"low_vol": 0.0, "high_vol": 1.0, "normal_vol": 0.0}
                    )
                else:
                    regimes.append(MarketRegime.RANGING)
                    probs.append(
                        {"low_vol": 0.0, "high_vol": 0.0, "normal_vol": 1.0}
                    )
        regime_series = pd.Series(
            regimes, index=data.index, name="regime"
        )
        self._probabilities = pd.DataFrame(
            probs, index=data.index
        )
        return regime_series

    def get_regime_probabilities(self) -> Optional[pd.DataFrame]:
        return self._probabilities


class TrendStrengthRegimeDetector(RegimeDetector):
    def __init__(
        self,
        adx_period: int = 14,
        adx_threshold_trending: float = 25.0,
        adx_threshold_strong: float = 40.0,
    ):
        self.adx_period = adx_period
        self.adx_threshold_trending = adx_threshold_trending
        self.adx_threshold_strong = adx_threshold_strong
        self._probabilities: Optional[pd.DataFrame] = None

    def _compute_adx(self, data: pd.DataFrame) -> pd.Series:
        high = data["high"]
        low = data["low"]
        close = data["close"]
        tr = pd.concat(
            [
                high - low,
                abs(high - close.shift(1)),
                abs(low - close.shift(1)),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(self.adx_period).mean()
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        plus_dm = np.where(
            (up_move > down_move) & (up_move > 0), up_move, 0
        )
        minus_dm = np.where(
            (down_move > up_move) & (down_move > 0), down_move, 0
        )
        plus_di = (
            100
            * pd.Series(plus_dm, index=data.index).rolling(
                self.adx_period
            ).mean()
            / atr
        )
        minus_di = (
            100
            * pd.Series(minus_dm, index=data.index).rolling(
                self.adx_period
            ).mean()
            / atr
        )
        dx = (
            100
            * abs(plus_di - minus_di)
            / (plus_di + minus_di).replace(0, float("inf"))
        )
        adx = dx.rolling(self.adx_period).mean()
        return adx

    def detect(self, data: pd.DataFrame) -> pd.Series:
        adx = self._compute_adx(data)
        regimes: List[MarketRegime] = []
        probs: List[Dict[str, float]] = []
        for i in range(len(data)):
            if pd.isna(adx.iloc[i]):
                regimes.append(MarketRegime.UNKNOWN)
            else:
                val = adx.iloc[i]
                if val >= self.adx_threshold_strong:
                    regimes.append(MarketRegime.STRONG_TREND)
                elif val >= self.adx_threshold_trending:
                    regimes.append(MarketRegime.TRENDING)
                else:
                    regimes.append(MarketRegime.RANGING)
                probs.append(
                    {
                        "adx": val,
                        "trend_strength": min(val / 100.0, 1.0),
                    }
                )
        regime_series = pd.Series(
            regimes, index=data.index, name="regime"
        )
        self._probabilities = pd.DataFrame(
            probs, index=data.index
        )
        return regime_series

    def get_regime_probabilities(self) -> Optional[pd.DataFrame]:
        return self._probabilities
