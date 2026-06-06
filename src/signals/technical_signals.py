from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.common.helpers import safe_divide
from src.core.types import TradeAction
from src.signals.base import Signal, SignalResult


class TrendSignal(Signal):
    def __init__(
        self,
        weight: float = 1.0,
        sma_fast: int = 20,
        sma_slow: int = 50,
        adx_threshold: float = 25.0,
    ):
        super().__init__("trend_signal", weight)
        self.sma_fast = sma_fast
        self.sma_slow = sma_slow
        self.adx_threshold = adx_threshold

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        if "close" not in data.columns or len(data) < self.sma_slow:
            return None
        close = data["close"]
        sma_fast = close.rolling(self.sma_fast).mean()
        sma_slow = close.rolling(self.sma_slow).mean()
        if pd.isna(sma_fast.iloc[-1]) or pd.isna(sma_slow.iloc[-1]):
            return None
        trend_strength = abs(sma_fast.iloc[-1] - sma_slow.iloc[-1]) / sma_slow.iloc[-1]
        if sma_fast.iloc[-1] > sma_slow.iloc[-1]:
            action = TradeAction.BUY
            confidence = min(1.0, trend_strength * 10)
        elif sma_fast.iloc[-1] < sma_slow.iloc[-1]:
            action = TradeAction.SELL
            confidence = min(1.0, trend_strength * 10)
        else:
            action = TradeAction.HOLD
            confidence = 0.0
        return SignalResult(
            action=action,
            confidence=float(confidence),
            strength=float(trend_strength),
            source=self.name,
            metadata={
                "weight": self.weight,
                "sma_fast": float(sma_fast.iloc[-1]),
                "sma_slow": float(sma_slow.iloc[-1]),
            },
        )


class MomentumSignal(Signal):
    def __init__(
        self,
        weight: float = 1.0,
        rsi_period: int = 14,
        rsi_overbought: float = 70.0,
        rsi_oversold: float = 30.0,
        macd_weight: float = 0.5,
    ):
        super().__init__("momentum_signal", weight)
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.macd_weight = macd_weight

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        if "close" not in data.columns or len(data) < self.rsi_period + 10:
            return None
        close = data["close"]
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = safe_divide(gain, loss)
        rsi = 100 - safe_divide(100, 1 + rs)
        rsi_val = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50.0
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line.iloc[-1] - macd_signal.iloc[-1]
        macd_hist_prev = macd_line.iloc[-2] - macd_signal.iloc[-2] if len(macd_line) > 1 else 0
        rsi_score = 0.0
        if rsi_val < self.rsi_oversold:
            rsi_score = 1.0
        elif rsi_val > self.rsi_overbought:
            rsi_score = -1.0
        else:
            rsi_score = (50 - rsi_val) / 50
        macd_score = 0.0
        if macd_hist > 0 and macd_hist_prev <= 0:
            macd_score = 1.0
        elif macd_hist < 0 and macd_hist_prev >= 0:
            macd_score = -1.0
        else:
            macd_score = macd_hist / abs(close.iloc[-1]) * 100
        combined_score = (1 - self.macd_weight) * rsi_score + self.macd_weight * macd_score
        if combined_score > 0.3:
            action = TradeAction.BUY
        elif combined_score < -0.3:
            action = TradeAction.SELL
        else:
            action = TradeAction.HOLD
        return SignalResult(
            action=action,
            confidence=float(min(abs(combined_score), 1.0)),
            strength=float(abs(combined_score)),
            source=self.name,
            metadata={
                "weight": self.weight,
                "rsi": float(rsi_val),
                "macd_hist": float(macd_hist),
            },
        )


class VolatilitySignal(Signal):
    def __init__(
        self,
        weight: float = 1.0,
        vol_window: int = 20,
        vol_factor: float = 2.0,
        atr_multiplier: float = 1.5,
    ):
        super().__init__("volatility_signal", weight)
        self.vol_window = vol_window
        self.vol_factor = vol_factor
        self.atr_multiplier = atr_multiplier

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        if "close" not in data.columns or len(data) < self.vol_window * 2:
            return None
        returns = data["close"].pct_change().dropna()
        current_vol = returns.tail(self.vol_window).std()
        hist_vol = returns.std()
        vol_ratio = safe_divide(current_vol, hist_vol)
        if vol_ratio > self.vol_factor:
            return SignalResult(
                action=TradeAction.HOLD,
                confidence=0.8,
                strength=float(vol_ratio),
                source=self.name,
                metadata={
                    "weight": self.weight,
                    "vol_ratio": float(vol_ratio),
                    "current_vol": float(current_vol),
                    "reason": "elevated_volatility",
                },
            )
        if current_vol < hist_vol * 0.5:
            return SignalResult(
                action=TradeAction.HOLD,
                confidence=0.6,
                strength=float(1 - vol_ratio),
                source=self.name,
                metadata={
                    "weight": self.weight,
                    "vol_ratio": float(vol_ratio),
                    "reason": "low_volatility",
                },
            )
        return None


class VolumeSignal(Signal):
    def __init__(
        self,
        weight: float = 1.0,
        volume_ma_period: int = 20,
        volume_spike_threshold: float = 2.0,
    ):
        super().__init__("volume_signal", weight)
        self.volume_ma_period = volume_ma_period
        self.volume_spike_threshold = volume_spike_threshold

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        if "volume" not in data.columns or "close" not in data.columns:
            return None
        if len(data) < self.volume_ma_period:
            return None
        volume = data["volume"]
        close = data["close"]
        vol_ma = volume.rolling(self.volume_ma_period).mean()
        vol_ratio = safe_divide(volume.iloc[-1], vol_ma.iloc[-1])
        if vol_ratio < self.volume_spike_threshold:
            return None
        price_change = close.pct_change().iloc[-1] or 0.0
        if price_change > 0 and vol_ratio > self.volume_spike_threshold:
            action = TradeAction.BUY
        elif price_change < 0 and vol_ratio > self.volume_spike_threshold:
            action = TradeAction.SELL
        else:
            action = TradeAction.HOLD
        return SignalResult(
            action=action,
            confidence=float(min((vol_ratio - 1) / 3, 1.0)),
            strength=float(vol_ratio),
            source=self.name,
            metadata={
                "weight": self.weight,
                "vol_ratio": float(vol_ratio),
                "price_change": float(price_change),
            },
        )


class TechnicalSignalGenerator(Signal):
    def __init__(self, weight: float = 1.0):
        super().__init__("technical_signal_generator", weight)
        self._sub_signals = [
            TrendSignal(weight=0.3),
            MomentumSignal(weight=0.3),
            VolatilitySignal(weight=0.2),
            VolumeSignal(weight=0.2),
        ]

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        results: list = []
        for sig in self._sub_signals:
            result = sig.generate(data, **kwargs)
            if result is not None and result.is_valid:
                results.append(result)
        if not results:
            return None
        total_weight = sum(
            r.metadata.get("weight", 1.0) for r in results
        )
        if total_weight == 0:
            return None
        avg_confidence = sum(
            r.confidence * r.metadata.get("weight", 1.0)
            for r in results
        ) / total_weight
        avg_strength = sum(
            r.strength * r.metadata.get("weight", 1.0)
            for r in results
        ) / total_weight
        action_votes: Dict = {}
        for r in results:
            w = r.metadata.get("weight", 1.0)
            action_votes[r.action] = action_votes.get(r.action, 0) + w
        best_action = max(action_votes, key=action_votes.get)
        return SignalResult(
            action=best_action,
            confidence=float(avg_confidence),
            strength=float(avg_strength),
            source=self.name,
            metadata={
                "weight": self.weight,
                "individual_signals": [r.to_dict() for r in results],
            },
        )


from typing import Dict  # noqa: E402
