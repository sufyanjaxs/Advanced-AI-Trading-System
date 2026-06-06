from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.types import TradeAction
from src.ml_engine.base import BaseModel
from src.signals.base import Signal, SignalResult


class ModelPredictionSignal(Signal):
    def __init__(
        self,
        model: BaseModel,
        weight: float = 1.0,
        confidence_threshold: float = 0.6,
        prediction_lookback: int = 10,
    ):
        super().__init__(f"ml_{model.model_type.value}", weight)
        self._model = model
        self.confidence_threshold = confidence_threshold
        self.prediction_lookback = prediction_lookback
        self._prediction_history: List[float] = []

    def generate(
        self, data: pd.DataFrame, **kwargs: Any
    ) -> Optional[SignalResult]:
        if not self._model.fitted:
            return None
        feature_cols = kwargs.get("feature_columns")
        if feature_cols is not None:
            missing = [c for c in feature_cols if c not in data.columns]
            if missing:
                return None
            X = data[feature_cols].iloc[-1:].fillna(0)
        else:
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            X = data[numeric_cols].iloc[-1:].fillna(0)
        try:
            prediction = float(self._model.predict(X)[0])
        except Exception:
            return None
        self._prediction_history.append(prediction)
        if len(self._prediction_history) > self.prediction_lookback:
            self._prediction_history.pop(0)
        confidence = min(1.0, abs(prediction - 0.5) * 4)
        if confidence < self.confidence_threshold:
            return SignalResult(
                action=TradeAction.HOLD,
                confidence=float(confidence),
                strength=float(abs(prediction - 0.5)),
                source=self.name,
                metadata={
                    "weight": self.weight,
                    "prediction": prediction,
                    "reason": "below_confidence_threshold",
                },
            )
        if prediction > 0.5:
            action = TradeAction.BUY
        else:
            action = TradeAction.SELL
        return SignalResult(
            action=action,
            confidence=confidence,
            strength=float(abs(prediction - 0.5) * 2),
            source=self.name,
            metadata={
                "weight": self.weight,
                "prediction": float(prediction),
                "prediction_history": self._prediction_history[-5:],
            },
        )


class MLSignalGenerator(Signal):
    def __init__(
        self,
        models: Dict[str, BaseModel],
        weight: float = 1.0,
    ):
        super().__init__("ml_signal_generator", weight)
        self._sub_signals = [
            ModelPredictionSignal(model, weight=1.0 / len(models))
            for model in models.values()
        ]

    def add_model(
        self, name: str, model: BaseModel
    ) -> MLSignalGenerator:
        self._sub_signals.append(
            ModelPredictionSignal(model, weight=1.0)
        )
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
                "model_predictions": [r.to_dict() for r in results],
            },
        )


from typing import Dict  # noqa: E402
