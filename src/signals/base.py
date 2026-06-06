from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import TradeAction


@dataclass
class SignalResult:
    action: TradeAction
    confidence: float
    strength: float
    source: str
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: Dict[str, Any] = field(default_factory=dict)
    expected_return: Optional[float] = None
    expected_risk: Optional[float] = None

    @property
    def is_valid(self) -> bool:
        return self.confidence > 0.0 and self.strength > 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.value,
            "confidence": self.confidence,
            "strength": self.strength,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "expected_return": self.expected_return,
            "expected_risk": self.expected_risk,
        }


class Signal(ABC, LoggerMixin):
    def __init__(self, name: str, weight: float = 1.0):
        self.name = name
        self.weight = weight
        self._last_result: Optional[SignalResult] = None

    @abstractmethod
    def generate(
        self,
        data: pd.DataFrame,
        **kwargs: Any,
    ) -> Optional[SignalResult]:
        pass

    @property
    def last_result(self) -> Optional[SignalResult]:
        return self._last_result


class SignalCombiner(LoggerMixin):
    def __init__(self):
        self._signals: List[Signal] = []

    def add_signal(self, signal: Signal) -> SignalCombiner:
        self._signals.append(signal)
        return self

    def generate(
        self,
        data: pd.DataFrame,
        **kwargs: Any,
    ) -> Optional[SignalResult]:
        results: List[SignalResult] = []
        for signal in self._signals:
            try:
                result = signal.generate(data, **kwargs)
                if result is not None and result.is_valid:
                    results.append(result)
            except Exception as e:
                self.logger.error(
                    f"Signal {signal.name} failed: {e}"
                )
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
        action_votes: Dict[TradeAction, float] = {}
        for r in results:
            w = r.metadata.get("weight", 1.0)
            action_votes[r.action] = (
                action_votes.get(r.action, 0) + w
            )
        if not action_votes:
            return None
        best_action = max(action_votes, key=action_votes.get)
        return SignalResult(
            action=best_action,
            confidence=float(avg_confidence),
            strength=float(avg_strength),
            source="signal_combiner",
            metadata={
                "individual_results": [r.to_dict() for r in results],
                "weights": {
                    r.source: r.metadata.get("weight", 1.0)
                    for r in results
                },
            },
        )
