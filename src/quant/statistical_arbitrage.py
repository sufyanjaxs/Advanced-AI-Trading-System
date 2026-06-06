from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import (
    adfuller,
    coint,
    acf,
)

from src.common.logging import LoggerMixin
from src.common.helpers import safe_divide


@dataclass
class CointegrationPair:
    asset_x: str
    asset_y: str
    hedge_ratio: float
    half_life: float
    adf_statistic: float
    adf_pvalue: float
    z_score: float
    spread: pd.Series
    is_cointegrated: bool


class HalfLifeCalculator:
    @staticmethod
    def calculate(spread: pd.Series) -> float:
        spread_lag = spread.shift(1).dropna()
        spread_diff = spread.diff().dropna()
        min_len = min(len(spread_lag), len(spread_diff))
        spread_lag = spread_lag.iloc[-min_len:]
        spread_diff = spread_diff.iloc[-min_len:]
        spread_lag_c = spread_lag - spread_lag.mean()
        theta = np.polyfit(spread_lag_c, spread_diff, 1)[0]
        if theta >= 0:
            return float("inf")
        half_life = -np.log(2) / theta
        return float(half_life) if np.isfinite(half_life) else float("inf")


class ZScoreCalculator:
    @staticmethod
    def calculate(
        spread: pd.Series, window: int = 20
    ) -> pd.Series:
        mean = spread.rolling(window).mean()
        std = spread.rolling(window).std()
        z_score = (spread - mean) / std.replace(0, float("inf"))
        return z_score


class HurstExponent:
    @staticmethod
    def calculate(
        prices: pd.Series, max_lag: int = 20
    ) -> float:
        if len(prices) < max_lag * 2:
            return 0.5
        lags = range(2, max_lag)
        tau = []
        for lag in lags:
            diff = np.subtract(
                prices[lag:].values, prices[:-lag].values
            )
            tau.append(np.std(diff))
        if not tau or any(t == 0 for t in tau):
            return 0.5
        m = np.polyfit(np.log(lags), np.log(tau), 1)
        h = m[0]
        return float(h) if np.isfinite(h) else 0.5


class PairsTradingStrategy(LoggerMixin):
    def __init__(
        self,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float = 3.5,
        lookback: int = 20,
    ):
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.lookback = lookback
        self._positions: Dict[str, float] = {}
        self._trades: List[Dict] = []

    def generate_signals(
        self, pair: CointegrationPair, data_x: pd.Series, data_y: pd.Series
    ) -> pd.DataFrame:
        z_scores = ZScoreCalculator.calculate(pair.spread, self.lookback)
        signals = pd.DataFrame(index=pair.spread.index)
        signals["z_score"] = z_scores
        signals["position_x"] = 0
        signals["position_y"] = 0
        position_x = 0
        position_y = 0
        for i in range(1, len(signals)):
            z = z_scores.iloc[i]
            if position_x == 0:
                if z > self.entry_z:
                    position_x = -1
                    position_y = pair.hedge_ratio
                    self._trades.append(
                        {
                            "timestamp": signals.index[i],
                            "type": "entry",
                            "direction": "short_x_long_y",
                            "z_score": z,
                        }
                    )
                elif z < -self.entry_z:
                    position_x = 1
                    position_y = -pair.hedge_ratio
                    self._trades.append(
                        {
                            "timestamp": signals.index[i],
                            "type": "entry",
                            "direction": "long_x_short_y",
                            "z_score": z,
                        }
                    )
            else:
                if abs(z) <= self.exit_z:
                    position_x = 0
                    position_y = 0
                    self._trades.append(
                        {
                            "timestamp": signals.index[i],
                            "type": "exit",
                            "reason": "mean_reversion",
                            "z_score": z,
                        }
                    )
                elif abs(z) >= self.stop_z:
                    position_x = 0
                    position_y = 0
                    self._trades.append(
                        {
                            "timestamp": signals.index[i],
                            "type": "exit",
                            "reason": "stop_loss",
                            "z_score": z,
                        }
                    )
            signals.iloc[i, signals.columns.get_loc("position_x")] = position_x
            signals.iloc[i, signals.columns.get_loc("position_y")] = position_y
        return signals


class StatisticalArbitrage(LoggerMixin):
    def __init__(
        self,
        adf_threshold: float = 0.05,
        min_half_life: float = 5,
        max_half_life: float = 250,
    ):
        self.adf_threshold = adf_threshold
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life

    def find_cointegrated_pairs(
        self, data: Dict[str, pd.Series]
    ) -> List[CointegrationPair]:
        assets = list(data.keys())
        pairs: List[CointegrationPair] = []
        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                x, y = assets[i], assets[j]
                pair = self.test_cointegration(data[x], data[y], x, y)
                if pair is not None:
                    pairs.append(pair)
        return pairs

    def test_cointegration(
        self,
        price_x: pd.Series,
        price_y: pd.Series,
        name_x: str = "x",
        name_y: str = "y",
    ) -> Optional[CointegrationPair]:
        try:
            common_idx = price_x.dropna().index.intersection(
                price_y.dropna().index
            )
            if len(common_idx) < 30:
                return None
            x_values = price_x.loc[common_idx]
            y_values = price_y.loc[common_idx]
            hedge_ratio, _, _, _, _ = np.polyfit(
                x_values.values, y_values.values, 1
            )
            spread = y_values - hedge_ratio * x_values
            adf_result = adfuller(spread.dropna(), maxlag=1)
            adf_stat = float(adf_result[0])
            adf_pval = float(adf_result[1])
            half_life = HalfLifeCalculator.calculate(spread)
            is_cointegrated = (
                adf_pval < self.adf_threshold
                and self.min_half_life < half_life < self.max_half_life
            )
            zs = ZScoreCalculator.calculate(spread)
            return CointegrationPair(
                asset_x=name_x,
                asset_y=name_y,
                hedge_ratio=hedge_ratio,
                half_life=half_life,
                adf_statistic=adf_stat,
                adf_pvalue=adf_pval,
                z_score=float(zs.iloc[-1]) if not zs.empty else 0.0,
                spread=spread,
                is_cointegrated=is_cointegrated,
            )
        except Exception as e:
            self.logger.error(
                f"Cointegration test failed for {name_x}-{name_y}: {e}"
            )
            return None
