from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.types import TradeAction
from src.signals.base import Signal, SignalResult


class NewsSentimentSignal(Signal):
    def __init__(
        self,
        weight: float = 1.0,
        sentiment_lookback: int = 10,
        positive_threshold: float = 0.3,
        negative_threshold: float = -0.3,
    ):
        super().__init__("news_sentiment", weight)
        self.sentiment_lookback = sentiment_lookback
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        sentiment_scores = kwargs.get("sentiment_scores")
        if sentiment_scores is not None:
            scores = sentiment_scores
        elif "sentiment" in data.columns:
            scores = data["sentiment"].dropna().values
        else:
            return None
        if len(scores) < 3:
            return None
        recent_scores = scores[-self.sentiment_lookback :]
        avg_sentiment = float(np.mean(recent_scores))
        sentiment_std = float(np.std(recent_scores)) if len(recent_scores) > 1 else 0.0
        momentum = avg_sentiment - float(np.mean(recent_scores[:2])) if len(recent_scores) > 3 else 0.0
        if avg_sentiment > self.positive_threshold and momentum > 0:
            action = TradeAction.BUY
            confidence = min(1.0, abs(avg_sentiment) * 2 + abs(momentum))
        elif avg_sentiment < self.negative_threshold and momentum < 0:
            action = TradeAction.SELL
            confidence = min(1.0, abs(avg_sentiment) * 2 + abs(momentum))
        else:
            action = TradeAction.HOLD
            confidence = 0.3
        return SignalResult(
            action=action,
            confidence=float(confidence),
            strength=float(abs(avg_sentiment)),
            source=self.name,
            metadata={
                "weight": self.weight,
                "avg_sentiment": avg_sentiment,
                "sentiment_std": sentiment_std,
                "momentum": momentum,
                "num_sources": len(scores),
            },
        )


class SentimentSignalGenerator(Signal):
    def __init__(self, weight: float = 1.0):
        super().__init__("sentiment_generator", weight)
        self._sub_signals = [NewsSentimentSignal(weight=1.0)]

    def add_signal(self, signal: Signal) -> SentimentSignalGenerator:
        self._sub_signals.append(signal)
        return self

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
        action_votes: Dict = {}
        for r in results:
            w = r.metadata.get("weight", 1.0)
            action_votes[r.action] = action_votes.get(r.action, 0) + w
        best_action = max(action_votes, key=action_votes.get)
        return SignalResult(
            action=best_action,
            confidence=float(avg_confidence),
            strength=float(avg_confidence),
            source=self.name,
            metadata={
                "weight": self.weight,
                "sentiment_signals": [r.to_dict() for r in results],
            },
        )


from typing import Dict  # noqa: E402
