from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import TradeAction
from src.quant.regime_detection import RegimeDetector
from src.xai.explainer import (
    ModelExplainer,
    SHApExplainer,
    FeatureImportanceExplainer,
)


@dataclass
class TradeRationale:
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    trade_action: TradeAction
    confidence: float = 0.5
    expected_return: Optional[float] = None
    expected_risk: Optional[float] = None
    reward_risk_ratio: Optional[float] = None
    model_predictions: Dict[str, float] = field(default_factory=dict)
    model_confidences: Dict[str, float] = field(default_factory=dict)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    top_features: List[Dict[str, Any]] = field(default_factory=list)
    market_regime: Optional[str] = None
    regime_confidence: Optional[float] = None
    signal_sources: List[str] = field(default_factory=list)
    risk_assessment: Dict[str, float] = field(default_factory=dict)
    explanation_text: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "trade_action": self.trade_action.value,
            "confidence": self.confidence,
            "expected_return": self.expected_return,
            "expected_risk": self.expected_risk,
            "reward_risk_ratio": self.reward_risk_ratio,
            "model_predictions": self.model_predictions,
            "model_confidences": self.model_confidences,
            "feature_importance": self.feature_importance,
            "top_features": self.top_features,
            "market_regime": self.market_regime,
            "regime_confidence": self.regime_confidence,
            "signal_sources": self.signal_sources,
            "risk_assessment": self.risk_assessment,
            "explanation_text": self.explanation_text,
            "warnings": self.warnings,
        }


class TradeExplanationEngine(LoggerMixin):
    def __init__(
        self,
        explainers: Optional[Dict[str, ModelExplainer]] = None,
        regime_detector: Optional[RegimeDetector] = None,
    ):
        self._explainers = explainers or {
            "feature_importance": FeatureImportanceExplainer(),
        }
        self._regime_detector = regime_detector

    def explain_trade(
        self,
        action: TradeAction,
        model_predictions: Dict[str, float],
        model_confidences: Dict[str, float],
        data: pd.DataFrame,
        features: pd.DataFrame,
        models: Dict[str, Any],
        current_position: Optional[Dict[str, Any]] = None,
        portfolio_value: float = 10000.0,
    ) -> TradeRationale:
        rationale = TradeRationale(
            trade_action=action,
            confidence=max(model_confidences.values()) if model_confidences else 0.5,
        )
        rationale.model_predictions = model_predictions
        rationale.model_confidences = model_confidences
        rationale.signal_sources = list(model_predictions.keys())
        for explainer_name, explainer in self._explainers.items():
            try:
                for model_name, model in models.items():
                    if hasattr(model, "_model") and model._model is not None:
                        explanation = explainer.explain(model, features.tail(100))
                        if "feature_importance" in explanation:
                            rationale.feature_importance.update(
                                explanation["feature_importance"]
                            )
                        if "top_features" in explanation:
                            rationale.top_features = explanation["top_features"]
            except Exception as e:
                self.logger.warning(
                    f"Explanation failed for {explainer_name}: {e}"
                )
        if self._regime_detector is not None and len(data) > 50:
            try:
                regime_series = self._regime_detector.detect(data)
                rationale.market_regime = str(
                    regime_series.iloc[-1]
                ) if not regime_series.empty else None
                probs = self._regime_detector.get_regime_probabilities()
                if probs is not None and not probs.empty:
                    rationale.regime_confidence = float(
                        probs.iloc[-1].max()
                    )
            except Exception as e:
                self.logger.warning(f"Regime detection failed: {e}")
        rationale.risk_assessment = self._assess_risk(
            action, data, portfolio_value, current_position
        )
        rationale.reward_risk_ratio = self._calculate_reward_risk(
            rationale.expected_return, rationale.expected_risk
        )
        rationale.explanation_text = self._generate_explanation_text(
            rationale
        )
        if (rationale.expected_risk or 0) > (rationale.expected_return or 1) * 2:
            rationale.warnings.append(
                "Risk exceeds expected return by factor of 2+"
            )
        if rationale.confidence < 0.3:
            rationale.warnings.append("Low model confidence")
        return rationale

    def _assess_risk(
        self,
        action: TradeAction,
        data: pd.DataFrame,
        portfolio_value: float,
        position: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        risk_metrics: Dict[str, float] = {}
        if "close" in data.columns and len(data) > 20:
            returns = data["close"].pct_change().dropna()
            risk_metrics["portfolio_volatility"] = float(
                returns.tail(20).std()
            )
            risk_metrics["var_95"] = float(
                np.percentile(returns.tail(100), 5)
                if len(returns) >= 100
                else 0.0
            )
            risk_metrics["cvar_95"] = float(
                returns.tail(100)[
                    returns.tail(100)
                    <= np.percentile(returns.tail(100), 5)
                ].mean()
                if len(returns) >= 100
                else 0.0
            )
        if position:
            risk_metrics["position_size"] = abs(
                position.get("size", 0)
            )
            risk_metrics["position_value"] = abs(
                position.get("value", 0)
            )
            risk_metrics["exposure_pct"] = (
                risk_metrics["position_value"] / portfolio_value
                if portfolio_value > 0
                else 0.0
            )
        return risk_metrics

    def _calculate_reward_risk(
        self,
        expected_return: Optional[float],
        expected_risk: Optional[float],
    ) -> Optional[float]:
        if expected_return is not None and expected_risk and expected_risk > 0:
            return expected_return / expected_risk
        return None

    def _generate_explanation_text(
        self, rationale: TradeRationale
    ) -> str:
        parts = [
            f"Decision: {rationale.trade_action.value}",
            f"Confidence: {rationale.confidence:.1%}",
        ]
        if rationale.market_regime:
            parts.append(f"Market Regime: {rationale.market_regime}")
        if rationale.reward_risk_ratio is not None:
            parts.append(
                f"Reward/Risk: {rationale.reward_risk_ratio:.2f}"
            )
        if rationale.top_features:
            top = rationale.top_features[:3]
            feature_str = ", ".join(
                [
                    f"{f['name']}: {f['importance']:.3f}"
                    if isinstance(f, dict)
                    else str(f)
                    for f in top
                ]
            )
            parts.append(f"Top Factors: {feature_str}")
        if rationale.warnings:
            parts.append(
                f"Warnings: {'; '.join(rationale.warnings)}"
            )
        return " | ".join(parts)


class SHAPExplainer:  # type: ignore[no-redef]
    ...
