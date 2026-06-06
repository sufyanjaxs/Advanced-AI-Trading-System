from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import TradeAction
from src.signals.base import Signal, SignalResult


class MultiTimeframeConfirmation(LoggerMixin):
    def __init__(
        self,
        required_timeframes: int = 2,
        required_alignment: str = "majority",
    ):
        self.required_timeframes = required_timeframes
        self.required_alignment = required_alignment

    def confirm(
        self, signals: Dict[str, SignalResult]
    ) -> Optional[SignalResult]:
        if len(signals) < self.required_timeframes:
            return None
        action_counts: Dict[TradeAction, int] = {}
        weighted_confidence = 0.0
        total_weight = 0.0
        weighted_strength = 0.0
        for tf, result in signals.items():
            action_counts[result.action] = (
                action_counts.get(result.action, 0) + 1
            )
            weight = result.metadata.get("weight", 1.0)
            weighted_confidence += result.confidence * weight
            weighted_strength += result.strength * weight
            total_weight += weight
        if self.required_alignment == "unanimous":
            if len(action_counts) != 1:
                return None
        elif self.required_alignment == "majority":
            max_count = max(action_counts.values())
            if max_count < self.required_timeframes:
                return None
        if total_weight == 0:
            return None
        best_action = max(action_counts, key=action_counts.get)
        return SignalResult(
            action=best_action,
            confidence=weighted_confidence / total_weight,
            strength=weighted_strength / total_weight,
            source="multi_timeframe",
            metadata={
                "timeframe_signals": {
                    k: v.to_dict() for k, v in signals.items()
                },
                "action_votes": dict(action_counts),
            },
        )


class SignalEnsemble(Signal, LoggerMixin):
    def __init__(
        self,
        weight: float = 1.0,
        use_multi_timeframe: bool = True,
        dynamic_weighting: bool = True,
    ):
        super().__init__("signal_ensemble", weight)
        self.use_multi_timeframe = use_multi_timeframe
        self.dynamic_weighting = dynamic_weighting
        self._signal_groups: Dict[str, List[Signal]] = {}
        self._mtf = MultiTimeframeConfirmation()
        self._performance_history: Dict[str, List[float]] = {}

    def add_signal_group(
        self, group_name: str, signals: List[Signal]
    ) -> SignalEnsemble:
        self._signal_groups[group_name] = signals
        return self

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        group_results: Dict[str, SignalResult] = {}
        all_results: List[SignalResult] = []
        for group_name, signals in self._signal_groups.items():
            results = []
            for signal in signals:
                try:
                    result = signal.generate(data, **kwargs)
                    if result is not None and result.is_valid:
                        results.append(result)
                except Exception:
                    pass
            if results:
                combined = self._combine_group_results(
                    results, group_name
                )
                if combined is not None:
                    group_results[group_name] = combined
                    all_results.append(combined)
        if self.use_multi_timeframe and len(group_results) >= 2:
            confirmed = self._mtf.confirm(group_results)
            if confirmed is not None:
                return confirmed
        if not all_results:
            return None
        return self._combine_group_results(all_results, "ensemble")

    def _combine_group_results(
        self, results: List[SignalResult], group_name: str
    ) -> Optional[SignalResult]:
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
        action_votes: Dict[TradeAction, float] = {}
        for r in results:
            w = r.metadata.get("weight", 1.0)
            action_votes[r.action] = (
                action_votes.get(r.action, 0) + w
            )
        best_action = max(action_votes, key=action_votes.get)
        return SignalResult(
            action=best_action,
            confidence=float(avg_confidence),
            strength=float(
                action_votes[best_action] / total_weight
            ),
            source=group_name,
            metadata={
                "weight": self.weight,
                "results": [r.to_dict() for r in results],
            },
        )

    def update_performance(
        self, signal_name: str, was_correct: bool
    ) -> None:
        if signal_name not in self._performance_history:
            self._performance_history[signal_name] = []
        self._performance_history[signal_name].append(
            1.0 if was_correct else 0.0
        )
        if len(self._performance_history[signal_name]) > 100:
            self._performance_history[signal_name].pop(0)
