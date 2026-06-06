from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common.logging import LoggerMixin


@dataclass
class XAIReport:
    model_name: str
    overall_importance: Dict[str, float]
    top_features: List[Dict[str, Any]]
    feature_stability: Dict[str, float]
    prediction_summary: Dict[str, Any]
    model_behavior: Dict[str, Any]
    recommendations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "overall_importance": self.overall_importance,
            "top_features": self.top_features,
            "feature_stability": self.feature_stability,
            "prediction_summary": self.prediction_summary,
            "model_behavior": self.model_behavior,
            "recommendations": self.recommendations,
        }


class XAIReportGenerator(LoggerMixin):
    def __init__(self):
        self._explainers: Dict[str, Any] = {}

    def register_explainer(
        self, name: str, explainer: Any
    ) -> XAIReportGenerator:
        self._explainers[name] = explainer
        return self

    def generate_report(
        self,
        model_name: str,
        model: Any,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> XAIReport:
        importance: Dict[str, float] = {}
        explanations: Dict[str, Any] = {}
        for exp_name, explainer in self._explainers.items():
            try:
                exp_result = explainer.explain(model, X)
                explanations[exp_name] = exp_result
                if "feature_importance" in exp_result:
                    for k, v in exp_result["feature_importance"].items():
                        if k in importance:
                            importance[k] = (
                                importance[k] + abs(v)
                            ) / 2
                        else:
                            importance[k] = abs(v)
            except Exception as e:
                self.logger.warning(
                    f"Explainer {exp_name} failed: {e}"
                )
        sorted_features = sorted(
            importance.items(), key=lambda x: x[1], reverse=True
        )
        if y is not None:
            predictions = model.predict(X) if hasattr(model, "predict") else []
            prediction_summary = {
                "mean_prediction": float(predictions.mean()) if len(predictions) > 0 else 0.0,
                "prediction_std": float(predictions.std()) if len(predictions) > 0 else 0.0,
                "class_balance": {
                    "positive": int((predictions > 0.5).sum()) if len(predictions) > 0 else 0,
                    "negative": int((predictions <= 0.5).sum()) if len(predictions) > 0 else 0,
                },
            }
        else:
            prediction_summary = {}
        feature_stability = self._calculate_stability(
            X, importance
        )
        recommendations = self._generate_recommendations(
            importance, feature_stability
        )
        return XAIReport(
            model_name=model_name,
            overall_importance=importance,
            top_features=[
                {"name": k, "importance": v}
                for k, v in sorted_features[:10]
            ],
            feature_stability=feature_stability,
            prediction_summary=prediction_summary,
            model_behavior={
                "num_features": len(importance),
                "explainers_used": list(explanations.keys()),
                "explanation_details": explanations,
            },
            recommendations=recommendations,
        )

    def _calculate_stability(
        self,
        X: pd.DataFrame,
        importance: Dict[str, float],
    ) -> Dict[str, float]:
        stability: Dict[str, float] = {}
        for col in X.columns:
            if col in importance and not X[col].std() == 0:
                stability[col] = float(
                    importance[col] / X[col].std()
                )
            else:
                stability[col] = 0.0
        return stability

    def _generate_recommendations(
        self,
        importance: Dict[str, float],
        stability: Dict[str, float],
    ) -> List[str]:
        recommendations = []
        high_importance_unstable = [
            f
            for f, s in stability.items()
            if importance.get(f, 0) > 0.1 and s < 0.01
        ]
        if high_importance_unstable:
            recommendations.append(
                f"Features with high importance but low stability: "
                f"{', '.join(high_importance_unstable[:5])}. "
                f"Consider monitoring or engineering more robust variants."
            )
        low_importance_features = [
            f for f, v in importance.items() if v < 0.01
        ]
        if len(low_importance_features) > 5:
            recommendations.append(
                f"Consider removing {len(low_importance_features)} "
                f"low-importance features to simplify the model."
            )
        top_3 = sorted(
            importance.items(), key=lambda x: x[1], reverse=True
        )[:3]
        if top_3:
            recommendations.append(
                f"Key drivers: {', '.join(f[0] for f in top_3)}. "
                f"Ensure data quality for these features."
            )
        return recommendations
