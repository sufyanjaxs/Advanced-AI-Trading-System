from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
)

from src.common.logging import LoggerMixin


class TechnicalIndicatorFeatures(LoggerMixin):
    @staticmethod
    def add_all(
        data: pd.DataFrame,
        include: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        df = data.copy()
        if include is None:
            include = [
                "sma",
                "ema",
                "rsi",
                "macd",
                "bb",
                "atr",
                "obv",
                "stoch",
                "williams_r",
                "cci",
                "adx",
            ]
        if "sma" in include:
            for period in [5, 10, 20, 50, 200]:
                df[f"sma_{period}"] = df["close"].rolling(period).mean()
        if "ema" in include:
            for period in [5, 10, 20, 50, 200]:
                df[f"ema_{period}"] = (
                    df["close"]
                    .ewm(span=period, adjust=False)
                    .mean()
                )
        if "rsi" in include:
            df["rsi"] = TechnicalIndicatorFeatures._rsi(df["close"])
        if "macd" in include:
            macd_data = TechnicalIndicatorFeatures._macd(df["close"])
            df = pd.concat([df, macd_data], axis=1)
        if "bb" in include:
            bb_data = TechnicalIndicatorFeatures._bollinger_bands(df["close"])
            df = pd.concat([df, bb_data], axis=1)
        if "atr" in include:
            df["atr"] = TechnicalIndicatorFeatures._atr(df)
        if "obv" in include and "volume" in df.columns:
            df["obv"] = TechnicalIndicatorFeatures._obv(
                df["close"], df["volume"]
            )
        if "stoch" in include:
            stoch_data = TechnicalIndicatorFeatures._stochastic(df)
            df = pd.concat([df, stoch_data], axis=1)
        if "williams_r" in include:
            df["williams_r"] = TechnicalIndicatorFeatures._williams_r(df)
        if "cci" in include:
            df["cci"] = TechnicalIndicatorFeatures._cci(df)
        if "adx" in include:
            df["adx"] = TechnicalIndicatorFeatures._adx(df)
        return df

    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, float("inf"))
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _macd(close: pd.Series) -> pd.DataFrame:
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram = macd_line - signal_line
        return pd.DataFrame(
            {
                "macd": macd_line,
                "macd_signal": signal_line,
                "macd_hist": histogram,
            }
        )

    @staticmethod
    def _bollinger_bands(
        close: pd.Series, period: int = 20, std: int = 2
    ) -> pd.DataFrame:
        sma = close.rolling(period).mean()
        std_dev = close.rolling(period).std()
        return pd.DataFrame(
            {
                "bb_upper": sma + std * std_dev,
                "bb_middle": sma,
                "bb_lower": sma - std * std_dev,
                "bb_width": (sma + std * std_dev - sma + std * std_dev)
                / sma.replace(0, float("inf")),
                "bb_pct": (close - (sma - std * std_dev))
                / ((sma + std * std_dev) - (sma - std * std_dev)).replace(
                    0, float("inf")
                ),
            }
        )

    @staticmethod
    def _atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
        high, low, close = data["high"], data["low"], data["close"]
        tr = pd.concat(
            [
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        obv = np.where(
            close.diff() > 0, volume, np.where(close.diff() < 0, -volume, 0)
        )
        return pd.Series(obv, index=close.index).cumsum()

    @staticmethod
    def _stochastic(
        data: pd.DataFrame, k_period: int = 14, d_period: int = 3
    ) -> pd.DataFrame:
        low_min = data["low"].rolling(k_period).min()
        high_max = data["high"].rolling(k_period).max()
        k = 100 * (data["close"] - low_min) / (
            high_max - low_min
        ).replace(0, float("inf"))
        d = k.rolling(d_period).mean()
        return pd.DataFrame({"stoch_k": k, "stoch_d": d})

    @staticmethod
    def _williams_r(
        data: pd.DataFrame, period: int = 14
    ) -> pd.Series:
        low_min = data["low"].rolling(period).min()
        high_max = data["high"].rolling(period).max()
        return -100 * (high_max - data["close"]) / (
            high_max - low_min
        ).replace(0, float("inf"))

    @staticmethod
    def _cci(
        data: pd.DataFrame, period: int = 20
    ) -> pd.Series:
        tp = (data["high"] + data["low"] + data["close"]) / 3
        sma = tp.rolling(period).mean()
        mad = tp.rolling(period).apply(
            lambda x: np.abs(x - x.mean()).mean()
        )
        return (tp - sma) / (0.015 * mad).replace(0, float("inf"))

    @staticmethod
    def _adx(data: pd.DataFrame, period: int = 14) -> pd.Series:
        up_move = data["high"].diff()
        down_move = -data["low"].diff()
        plus_dm = np.where(
            (up_move > down_move) & (up_move > 0), up_move, 0
        )
        minus_dm = np.where(
            (down_move > up_move) & (down_move > 0), down_move, 0
        )
        tr = pd.concat(
            [
                data["high"] - data["low"],
                abs(data["high"] - data["close"].shift()),
                abs(data["low"] - data["close"].shift()),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(period).mean()
        plus_di = 100 * (
            pd.Series(plus_dm, index=data.index).rolling(period).mean()
            / atr.replace(0, float("inf"))
        )
        minus_di = 100 * (
            pd.Series(minus_dm, index=data.index).rolling(period).mean()
            / atr.replace(0, float("inf"))
        )
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, float("inf"))
        return dx.rolling(period).mean()


class MicrostructureFeatures(LoggerMixin):
    @staticmethod
    def add_all(
        trades: pd.DataFrame,
        quotes: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        features = pd.DataFrame(index=trades.index)
        features["trade_sign"] = np.where(
            trades["price"].diff() > 0, 1, -1
        )
        if "volume" in trades.columns:
            features["dollar_volume"] = (
                trades["price"] * trades["volume"]
            )
            features["log_volume"] = np.log1p(trades["volume"])
        features["price_impact"] = (
            trades["price"].diff() / trades["price"].shift()
        )
        if quotes is not None:
            features["spread"] = quotes["ask"] - quotes["bid"]
            features["mid_price"] = (quotes["ask"] + quotes["bid"]) / 2
            features["relative_spread"] = (
                features["spread"] / features["mid_price"]
            )
        return features


class StatisticalFeatures(LoggerMixin):
    @staticmethod
    def add_all(
        data: pd.DataFrame,
        windows: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        if windows is None:
            windows = [5, 10, 20, 50]
        df = data.copy()
        if "close" in df.columns:
            returns = df["close"].pct_change()
            for w in windows:
                df[f"return_{w}d"] = df["close"].pct_change(w)
                df[f"volatility_{w}d"] = returns.rolling(w).std()
                df[f"skew_{w}d"] = returns.rolling(w).skew()
                df[f"kurt_{w}d"] = returns.rolling(w).kurt()
                df[f"max_{w}d"] = df["close"].rolling(w).max()
                df[f"min_{w}d"] = df["close"].rolling(w).min()
                df[f"range_{w}d"] = (
                    df[f"max_{w}d"] - df[f"min_{w}d"]
                ) / df[f"min_{w}d"].replace(0, float("inf"))
                df[f"avg_{w}d"] = df["close"].rolling(w).mean()
                df[f"z_score_{w}d"] = (
                    df["close"] - df[f"avg_{w}d"]
                ) / df[f"volatility_{w}d"].replace(0, float("inf"))
        if "volume" in df.columns:
            vol_returns = df["volume"].pct_change()
            for w in windows:
                df[f"volume_ma_{w}d"] = df["volume"].rolling(w).mean()
                df[f"volume_std_{w}d"] = vol_returns.rolling(w).std()
        return df


class FeatureEngineer(LoggerMixin):
    def __init__(
        self,
        include_technical: bool = True,
        include_statistical: bool = True,
        include_microstructure: bool = False,
        include_price_features: bool = True,
        include_time_features: bool = True,
        scaler_type: str = "standard",
    ):
        self.include_technical = include_technical
        self.include_statistical = include_statistical
        self.include_microstructure = include_microstructure
        self.include_price_features = include_price_features
        self.include_time_features = include_time_features
        self._scaler: Any = None
        self._fitted = False
        if scaler_type == "standard":
            self._scaler = StandardScaler()
        elif scaler_type == "minmax":
            self._scaler = MinMaxScaler()
        elif scaler_type == "robust":
            self._scaler = RobustScaler()

    def create_features(
        self,
        data: pd.DataFrame,
        trades: Optional[pd.DataFrame] = None,
        quotes: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        df = data.copy()
        if self.include_price_features:
            df = self._add_price_features(df)
        if self.include_technical and {"high", "low", "close"}.issubset(
            df.columns
        ):
            df = TechnicalIndicatorFeatures.add_all(df)
        if self.include_statistical and "close" in df.columns:
            df = StatisticalFeatures.add_all(df)
        if self.include_microstructure and trades is not None:
            micro_features = MicrostructureFeatures.add_all(trades, quotes)
            df = pd.concat([df, micro_features], axis=1)
        if self.include_time_features:
            df = self._add_time_features(df)
        return df

    def fit_transform(
        self,
        data: pd.DataFrame,
        trades: Optional[pd.DataFrame] = None,
        quotes: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        df = self.create_features(data, trades, quotes)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.dropna()
        scaled_values = self._scaler.fit_transform(
            df[numeric_cols].values
        )
        df.loc[:, numeric_cols] = scaled_values
        self._fitted = True
        return df

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Feature engineer must be fitted first")
        df = self.create_features(data)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.dropna()
        scaled_values = self._scaler.transform(
            df[numeric_cols].values
        )
        df.loc[:, numeric_cols] = scaled_values
        return df

    @staticmethod
    def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
        if "close" in df.columns:
            df["returns"] = df["close"].pct_change()
            df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
            df["high_low_ratio"] = df["high"] / df["low"]
            df["close_open_ratio"] = df["close"] / df["open"]
        return df

    @staticmethod
    def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            return df
        df["hour"] = df.index.hour
        df["minute"] = df.index.minute
        df["day_of_week"] = df.index.dayofweek
        df["day_of_month"] = df.index.day
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["year"] = df.index.year
        return df


class FeaturePipeline(LoggerMixin):
    def __init__(
        self,
        engineer: Optional[FeatureEngineer] = None,
        target_column: str = "target",
        forecast_horizon: int = 1,
        validation_period: float = 0.2,
    ):
        self.engineer = engineer or FeatureEngineer()
        self.target_column = target_column
        self.forecast_horizon = forecast_horizon
        self.validation_period = validation_period

    def prepare_data(
        self,
        data: pd.DataFrame,
        trades: Optional[pd.DataFrame] = None,
        quotes: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        df = self.engineer.fit_transform(data, trades, quotes)
        df["target"] = (
            df["close"]
            .shift(-self.forecast_horizon)
            .pct_change(self.forecast_horizon)
            .shift(-self.forecast_horizon)
        )
        df["target"] = (df["target"] > 0).astype(int)
        df = df.dropna()
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        return X, y

    def train_test_split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        split_idx = int(len(X) * (1 - self.validation_period))
        return (
            X.iloc[:split_idx],
            X.iloc[split_idx:],
            y.iloc[:split_idx],
            y.iloc[split_idx:],
        )
