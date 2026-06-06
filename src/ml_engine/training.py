from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
)
from sklearn.model_selection import (
    TimeSeriesSplit,
    ParameterGrid,
)

from src.common.logging import LoggerMixin
from src.ml_engine.base import BaseModel


class CrossValidator(LoggerMixin):
    def __init__(
        self,
        n_splits: int = 5,
        gap: int = 0,
    ):
        self.n_splits = n_splits
        self.gap = gap
        self._results: List[Dict[str, float]] = []

    def validate(
        self,
        model: BaseModel,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Dict[str, float]:
        tscv = TimeSeriesSplit(
            n_splits=self.n_splits, gap=self.gap
        )
        metrics = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "roc_auc": [],
        }
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_val)[:, 1]
            else:
                probs = preds
            y_val_np = y_val.values[: len(preds)]
            if len(np.unique(y_val_np)) == 2 and len(np.unique(preds)) == 2:
                metrics["accuracy"].append(
                    accuracy_score(y_val_np, (preds > 0.5).astype(int))
                )
                metrics["precision"].append(
                    precision_score(
                        y_val_np,
                        (preds > 0.5).astype(int),
                        zero_division=0,
                    )
                )
                metrics["recall"].append(
                    recall_score(
                        y_val_np,
                        (preds > 0.5).astype(int),
                        zero_division=0,
                    )
                )
                metrics["f1"].append(
                    f1_score(
                        y_val_np,
                        (preds > 0.5).astype(int),
                        zero_division=0,
                    )
                )
                try:
                    metrics["roc_auc"].append(
                        roc_auc_score(y_val_np, probs[: len(y_val_np)])
                    )
                except ValueError:
                    pass
        averaged = {
            k: float(np.mean(v)) if v else 0.0
            for k, v in metrics.items()
        }
        self._results.append(averaged)
        return averaged


class HyperparameterOptimizer(LoggerMixin):
    def __init__(
        self,
        model_class: type,
        param_grid: Dict[str, List[Any]],
        n_splits: int = 3,
        metric: str = "roc_auc",
        maximize: bool = True,
    ):
        self.model_class = model_class
        self.param_grid = param_grid
        self.n_splits = n_splits
        self.metric = metric
        self.maximize = maximize
        self._best_params: Optional[Dict[str, Any]] = None
        self._best_score: float = 0.0
        self._results: List[Dict[str, Any]] = []

    def optimize(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[Dict[str, Any], float]:
        grid = ParameterGrid(self.param_grid)
        cv = CrossValidator(n_splits=self.n_splits)
        best_score = -float("inf") if self.maximize else float("inf")
        best_params = None
        for params in grid:
            model = self.model_class(hyperparameters=params)
            scores = cv.validate(model, X, y)
            score = scores.get(self.metric, 0.0)
            self._results.append({**params, self.metric: score})
            if (self.maximize and score > best_score) or (
                not self.maximize and score < best_score
            ):
                best_score = score
                best_params = params
        self._best_params = best_params
        self._best_score = best_score
        return best_params, best_score

    @property
    def best_params(self) -> Optional[Dict[str, Any]]:
        return self._best_params

    @property
    def best_score(self) -> float:
        return self._best_score


class WalkForwardTrainer(LoggerMixin):
    def __init__(
        self,
        model_class: type,
        window_size: int = 252,
        step_size: int = 21,
        min_train_size: int = 126,
        retrain_frequency: int = 21,
    ):
        self.model_class = model_class
        self.window_size = window_size
        self.step_size = step_size
        self.min_train_size = min_train_size
        self.retrain_frequency = retrain_frequency
        self._models: List[BaseModel] = []
        self._predictions: List[np.ndarray] = []
        self._performance: List[Dict[str, float]] = []

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_params: Optional[Dict[str, Any]] = None,
    ) -> WalkForwardTrainer:
        tscv = TimeSeriesSplit(
            n_splits=max(
                1,
                (len(X) - self.window_size) // self.step_size,
            )
        )
        for train_idx, val_idx in tscv.split(X):
            if len(train_idx) < self.min_train_size:
                continue
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            model = self.model_class(
                hyperparameters=model_params or {}
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            y_val_np = y_val.values[: len(preds)]
            if len(np.unique(y_val_np)) == 2:
                perf = {
                    "accuracy": float(
                        accuracy_score(
                            y_val_np, (preds > 0.5).astype(int)
                        )
                    ),
                    "precision": float(
                        precision_score(
                            y_val_np,
                            (preds > 0.5).astype(int),
                            zero_division=0,
                        )
                    ),
                    "recall": float(
                        recall_score(
                            y_val_np,
                            (preds > 0.5).astype(int),
                            zero_division=0,
                        )
                    ),
                }
            else:
                perf = {"mse": float(mean_squared_error(y_val_np, preds))}
            self._models.append(model)
            self._predictions.append(preds)
            self._performance.append(perf)
        return self

    @property
    def models(self) -> List[BaseModel]:
        return self._models

    @property
    def performance(self) -> List[Dict[str, float]]:
        return self._performance


class ModelTrainer(LoggerMixin):
    def __init__(
        self,
        model: BaseModel,
        cross_validator: Optional[CrossValidator] = None,
    ):
        self.model = model
        self.cross_validator = cross_validator or CrossValidator()
        self._train_metrics: Dict[str, float] = {}
        self._val_metrics: Dict[str, float] = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> ModelTrainer:
        self.model.fit(X_train, y_train)
        train_preds = self.model.predict(X_train)
        self._train_metrics = self._compute_metrics(
            y_train.values[: len(train_preds)],
            train_preds,
        )
        if X_val is not None and y_val is not None:
            val_preds = self.model.predict(X_val)
            self._val_metrics = self._compute_metrics(
                y_val.values[: len(val_preds)],
                val_preds,
            )
        return self

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, float]:
        return self.cross_validator.validate(self.model, X, y)

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if len(np.unique(y_true)) >= 2:
            metrics["accuracy"] = float(
                accuracy_score(y_true, (y_pred > 0.5).astype(int))
            )
            metrics["precision"] = float(
                precision_score(
                    y_true,
                    (y_pred > 0.5).astype(int),
                    zero_division=0,
                )
            )
            metrics["recall"] = float(
                recall_score(
                    y_true,
                    (y_pred > 0.5).astype(int),
                    zero_division=0,
                )
            )
            metrics["f1"] = float(
                f1_score(
                    y_true,
                    (y_pred > 0.5).astype(int),
                    zero_division=0,
                )
            )
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_pred)
                )
            except ValueError:
                pass
        else:
            metrics["mse"] = float(mean_squared_error(y_true, y_pred))
            metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        return metrics

    @property
    def train_metrics(self) -> Dict[str, float]:
        return self._train_metrics

    @property
    def val_metrics(self) -> Dict[str, float]:
        return self._val_metrics
