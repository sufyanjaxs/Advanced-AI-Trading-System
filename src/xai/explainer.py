from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.ml_engine.base import BaseModel


class ModelExplainer(ABC, LoggerMixin):
    @abstractmethod
    def explain(
        self,
        model: BaseModel,
        X: pd.DataFrame,
    ) -> Dict[str, Any]:
        pass


class SHAPExplainer(ModelExplainer):
    def __init__(self, n_samples: int = 100):
        self.n_samples = n_samples
        self._shap_values: Optional[np.ndarray] = None

    def explain(
        self, model: BaseModel, X: pd.DataFrame
    ) -> Dict[str, Any]:
        try:
            import shap
        except ImportError:
            return {
                "error": "SHAP not installed. Install with: pip install shap"
            }
        background = X.sample(
            min(self.n_samples, len(X)), random_state=42
        )
        if hasattr(model._model, "predict_proba"):
            predict_fn = model._model.predict_proba
        else:
            predict_fn = model._model.predict
        try:
            explainer = shap.TreeExplainer(
                model._model, background
            )
            shap_values = explainer.shap_values(X.iloc[: self.n_samples])
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            self._shap_values = np.array(shap_values)
            feature_importance = np.abs(self._shap_values).mean(axis=0)
            feature_names = X.columns.tolist()
            importance_dict = {
                feature_names[i]: float(feature_importance[i])
                for i in range(len(feature_names))
                if i < len(feature_importance)
            }
            return {
                "shap_values": self._shap_values.mean(axis=0).tolist(),
                "feature_importance": importance_dict,
                "top_features": sorted(
                    importance_dict,
                    key=importance_dict.get,
                    reverse=True,
                )[:10],
                "base_value": float(
                    explainer.expected_value
                    if not isinstance(explainer.expected_value, (list, np.ndarray))
                    else explainer.expected_value[1]
                    if len(explainer.expected_value) > 1
                    else explainer.expected_value[0]
                ),
            }
        except Exception as e:
            self.logger.error(f"SHAP explanation failed: {e}")
            return {"error": str(e)}


class LIMEExplainer(ModelExplainer):
    def __init__(self, n_features: int = 10, n_samples: int = 500):
        self.n_features = n_features
        self.n_samples = n_samples

    def explain(
        self, model: BaseModel, X: pd.DataFrame
    ) -> Dict[str, Any]:
        try:
            import lime
            import lime.lime_tabular
        except ImportError:
            return {
                "error": "LIME not installed. Install with: pip install lime"
            }
        try:
            if hasattr(model._model, "predict_proba"):
                predict_fn = model._model.predict_proba
            else:
                predict_fn = lambda x: np.column_stack(
                    [1 - model._model.predict(x), model._model.predict(x)]
                )
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X.values,
                feature_names=X.columns.tolist(),
                mode="classification",
                random_state=42,
            )
            explanations = []
            for i in range(min(5, len(X))):
                exp = explainer.explain_instance(
                    X.iloc[i].values,
                    predict_fn,
                    num_features=self.n_features,
                    num_samples=self.n_samples,
                )
                explanations.append(
                    {
                        "sample_idx": i,
                        "feature_importances": dict(
                            exp.as_list()
                        ),
                        "prediction": float(
                            predict_fn(X.iloc[i : i + 1].values)[0, 1]
                        ),
                    }
                )
            return {
                "explanations": explanations,
                "method": "lime",
                "n_features": self.n_features,
            }
        except Exception as e:
            self.logger.error(f"LIME explanation failed: {e}")
            return {"error": str(e)}


class FeatureImportanceExplainer(ModelExplainer):
    def explain(
        self, model: BaseModel, X: pd.DataFrame
    ) -> Dict[str, Any]:
        importance = model.get_feature_importance()
        if importance is None:
            return {"error": "Model does not provide feature importance"}
        sorted_features = sorted(
            importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return {
            "feature_importance": importance,
            "top_features": [
                {"name": name, "importance": float(val)}
                for name, val in sorted_features[:10]
            ],
            "feature_count": len(importance),
            "method": "built_in",
        }
