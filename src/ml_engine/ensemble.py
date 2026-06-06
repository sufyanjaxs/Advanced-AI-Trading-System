from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from src.common.logging import LoggerMixin
from src.core.types import ModelType
from src.ml_engine.base import BaseModel


class DynamicWeighting(LoggerMixin):
    def __init__(
        self,
        decay_factor: float = 0.95,
        min_weight: float = 0.05,
        performance_window: int = 100,
    ):
        self.decay_factor = decay_factor
        self.min_weight = min_weight
        self.performance_window = performance_window
        self._weights: Optional[np.ndarray] = None
        self._performance_history: Dict[str, List[float]] = {}

    def update(
        self,
        model_id: str,
        accuracy: float,
    ) -> None:
        if model_id not in self._performance_history:
            self._performance_history[model_id] = []
        self._performance_history[model_id].append(accuracy)
        if (
            len(self._performance_history[model_id])
            > self.performance_window
        ):
            self._performance_history[model_id].pop(0)

    def compute_weights(
        self, model_ids: List[str]
    ) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        total_weight = 0.0
        for model_id in model_ids:
            if model_id in self._performance_history:
                history = self._performance_history[model_id]
                if history:
                    n = len(history)
                    decay_weights = np.array(
                        [self.decay_factor ** (n - 1 - i) for i in range(n)]
                    )
                    perf = np.average(history, weights=decay_weights)
                    weights[model_id] = max(perf, self.min_weight)
                else:
                    weights[model_id] = self.min_weight
            else:
                weights[model_id] = self.min_weight
            total_weight += weights[model_id]
        if total_weight > 0:
            for k in weights:
                weights[k] /= total_weight
        self._weights = np.array([weights[m] for m in model_ids])
        return weights

    @property
    def weights(self) -> Optional[np.ndarray]:
        return self._weights


class EnsembleModel(BaseModel):
    def __init__(
        self,
        models: Dict[str, BaseModel],
        weighting: str = "dynamic",
        hyperparameters: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(ModelType.ENSEMBLE, hyperparameters)
        self._models = models
        self._weighting_strategy = weighting
        self._dynamic_weighting = DynamicWeighting()
        self._model_weights: Dict[str, float] = {}

    def add_model(
        self, name: str, model: BaseModel
    ) -> EnsembleModel:
        self._models[name] = model
        return self

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> EnsembleModel:
        for name, model in self._models.items():
            self.logger.info(f"Fitting model: {name}")
            model.fit(X, y, sample_weight)
        if self._weighting_strategy == "uniform":
            n = len(self._models)
            self._model_weights = {
                name: 1.0 / n for name in self._models
            }
        elif self._weighting_strategy == "dynamic":
            for name, model in self._models.items():
                preds = model.predict(X)
                accuracy = (
                    np.mean((preds > 0.5) == y.values[: len(preds)])
                    if len(preds) == len(y)
                    else 0.5
                )
                self._dynamic_weighting.update(name, accuracy)
            self._model_weights = self._dynamic_weighting.compute_weights(
                list(self._models.keys())
            )
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Ensemble must be fitted before prediction")
        predictions = []
        for name, model in self._models.items():
            pred = model.predict(X)
            predictions.append(pred)
        if self._weighting_strategy == "uniform":
            return np.mean(predictions, axis=0)
        weights = np.array(
            [self._model_weights.get(name, 1.0 / len(self._models)) for name in self._models]
        )
        weights = weights / weights.sum()
        weighted_pred = np.sum(
            np.array(predictions).T * weights, axis=1
        )
        return weighted_pred

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        predictions = []
        for name, model in self._models.items():
            pred = model.predict_proba(X)[:, 1]
            predictions.append(pred)
        weights = np.array(
            [self._model_weights.get(name, 1.0 / len(self._models)) for name in self._models]
        )
        weights = weights / weights.sum()
        weighted = np.sum(np.array(predictions).T * weights, axis=1)
        return np.column_stack([1 - weighted, weighted])

    @property
    def model_weights(self) -> Dict[str, float]:
        return self._model_weights


class StackingEnsemble(BaseModel):
    def __init__(
        self,
        base_models: Dict[str, BaseModel],
        meta_model: Optional[BaseModel] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(ModelType.ENSEMBLE, hyperparameters)
        self._base_models = base_models
        from sklearn.linear_model import LogisticRegression
        self._meta_model = meta_model or LogisticRegression(
            max_iter=1000, random_state=42
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> StackingEnsemble:
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        for name, model in self._base_models.items():
            self.logger.info(f"Fitting base model: {name}")
            model.fit(X_train, y_train)
        val_predictions = []
        for name, model in self._base_models.items():
            pred = model.predict(X_val)
            val_predictions.append(pred)
        meta_features = np.column_stack(val_predictions)
        self._meta_model.fit(meta_features, y_val.values[: len(meta_features)])
        for name, model in self._base_models.items():
            model.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(
                "Stacking ensemble must be fitted before prediction"
            )
        base_preds = []
        for name, model in self._base_models.items():
            pred = model.predict(X)
            base_preds.append(pred)
        meta_features = np.column_stack(base_preds)
        return self._meta_model.predict(meta_features)
