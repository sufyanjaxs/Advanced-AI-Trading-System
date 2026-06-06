from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    RandomForestRegressor,
    RandomForestClassifier,
)

from src.common.logging import LoggerMixin
from src.core.types import ModelType
from src.ml_engine.base import BaseModel


class XGBoostModel(BaseModel):
    def __init__(
        self,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task: str = "classification",
    ):
        super().__init__(ModelType.XGBOOST, hyperparameters)
        self.task = task
        self._model = self._build_model()

    def _build_model(self) -> Any:
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("XGBoost is required. Install with: pip install xgboost")
        params = {
            "n_estimators": self.hyperparameters.get("n_estimators", 100),
            "max_depth": self.hyperparameters.get("max_depth", 6),
            "learning_rate": self.hyperparameters.get("learning_rate", 0.01),
            "subsample": self.hyperparameters.get("subsample", 0.8),
            "colsample_bytree": self.hyperparameters.get("colsample_bytree", 0.8),
            "min_child_weight": self.hyperparameters.get("min_child_weight", 1),
            "gamma": self.hyperparameters.get("gamma", 0),
            "reg_alpha": self.hyperparameters.get("reg_alpha", 0),
            "reg_lambda": self.hyperparameters.get("reg_lambda", 1),
            "random_state": self.hyperparameters.get("random_state", 42),
            "n_jobs": self.hyperparameters.get("n_jobs", -1),
            "verbosity": 0,
        }
        if self.task == "classification":
            return xgb.XGBClassifier(**params)
        return xgb.XGBRegressor(**params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> XGBoostModel:
        eval_set = self.hyperparameters.get("eval_set")
        self._model.fit(
            X,
            y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=False,
        )
        self._fitted = True
        if hasattr(self._model, "feature_importances_"):
            self._feature_importance = {
                col: float(imp)
                for col, imp in zip(
                    X.columns, self._model.feature_importances_
                )
            }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)


class LightGBMModel(BaseModel):
    def __init__(
        self,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task: str = "classification",
    ):
        super().__init__(ModelType.LIGHTGBM, hyperparameters)
        self.task = task
        self._model = self._build_model()

    def _build_model(self) -> Any:
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "LightGBM is required. Install with: pip install lightgbm"
            )
        params = {
            "n_estimators": self.hyperparameters.get("n_estimators", 100),
            "max_depth": self.hyperparameters.get("max_depth", -1),
            "learning_rate": self.hyperparameters.get("learning_rate", 0.01),
            "num_leaves": self.hyperparameters.get("num_leaves", 31),
            "subsample": self.hyperparameters.get("subsample", 0.8),
            "colsample_bytree": self.hyperparameters.get("colsample_bytree", 0.8),
            "min_child_samples": self.hyperparameters.get("min_child_samples", 20),
            "reg_alpha": self.hyperparameters.get("reg_alpha", 0),
            "reg_lambda": self.hyperparameters.get("reg_lambda", 0),
            "random_state": self.hyperparameters.get("random_state", 42),
            "n_jobs": self.hyperparameters.get("n_jobs", -1),
            "verbose": -1,
        }
        if self.task == "classification":
            return lgb.LGBMClassifier(**params)
        return lgb.LGBMRegressor(**params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> LightGBMModel:
        self._model.fit(
            X,
            y,
            sample_weight=sample_weight,
        )
        self._fitted = True
        if hasattr(self._model, "feature_importances_"):
            self._feature_importance = {
                col: float(imp)
                for col, imp in zip(
                    X.columns, self._model.feature_importances_
                )
            }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)


class CatBoostModel(BaseModel):
    def __init__(
        self,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task: str = "classification",
    ):
        super().__init__(ModelType.CATBOOST, hyperparameters)
        self.task = task
        self._model = self._build_model()

    def _build_model(self) -> Any:
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError:
            raise ImportError(
                "CatBoost is required. Install with: pip install catboost"
            )
        params = {
            "iterations": self.hyperparameters.get("iterations", 100),
            "depth": self.hyperparameters.get("depth", 6),
            "learning_rate": self.hyperparameters.get("learning_rate", 0.01),
            "l2_leaf_reg": self.hyperparameters.get("l2_leaf_reg", 3),
            "border_count": self.hyperparameters.get("border_count", 128),
            "random_seed": self.hyperparameters.get("random_seed", 42),
            "thread_count": self.hyperparameters.get("thread_count", -1),
            "verbose": False,
        }
        if self.task == "classification":
            return CatBoostClassifier(**params)
        return CatBoostRegressor(**params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> CatBoostModel:
        self._model.fit(
            X,
            y,
            sample_weight=sample_weight,
            verbose=False,
        )
        self._fitted = True
        if hasattr(self._model, "feature_importances_"):
            self._feature_importance = {
                col: float(imp)
                for col, imp in zip(
                    X.columns, self._model.feature_importances_
                )
            }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)


class RandomForestModel(BaseModel):
    def __init__(
        self,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task: str = "classification",
    ):
        super().__init__(ModelType.RANDOM_FOREST, hyperparameters)
        self.task = task
        self._model = self._build_model()

    def _build_model(self) -> Any:
        params = {
            "n_estimators": self.hyperparameters.get("n_estimators", 100),
            "max_depth": self.hyperparameters.get("max_depth", None),
            "min_samples_split": self.hyperparameters.get(
                "min_samples_split", 2
            ),
            "min_samples_leaf": self.hyperparameters.get(
                "min_samples_leaf", 1
            ),
            "max_features": self.hyperparameters.get("max_features", "sqrt"),
            "random_state": self.hyperparameters.get("random_state", 42),
            "n_jobs": self.hyperparameters.get("n_jobs", -1),
        }
        if self.task == "classification":
            return RandomForestClassifier(**params)
        return RandomForestRegressor(**params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> RandomForestModel:
        self._model.fit(X, y, sample_weight=sample_weight)
        self._fitted = True
        if hasattr(self._model, "feature_importances_"):
            self._feature_importance = {
                col: float(imp)
                for col, imp in zip(
                    X.columns, self._model.feature_importances_
                )
            }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)


class ExtraTreesModel(BaseModel):
    def __init__(
        self,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task: str = "classification",
    ):
        super().__init__(ModelType.EXTRA_TREES, hyperparameters)
        self.task = task
        self._model = self._build_model()

    def _build_model(self) -> Any:
        params = {
            "n_estimators": self.hyperparameters.get("n_estimators", 100),
            "max_depth": self.hyperparameters.get("max_depth", None),
            "min_samples_split": self.hyperparameters.get(
                "min_samples_split", 2
            ),
            "min_samples_leaf": self.hyperparameters.get(
                "min_samples_leaf", 1
            ),
            "max_features": self.hyperparameters.get("max_features", "sqrt"),
            "random_state": self.hyperparameters.get("random_state", 42),
            "n_jobs": self.hyperparameters.get("n_jobs", -1),
        }
        if self.task == "classification":
            return ExtraTreesClassifier(**params)
        return ExtraTreesRegressor(**params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> ExtraTreesModel:
        self._model.fit(X, y, sample_weight=sample_weight)
        self._fitted = True
        if hasattr(self._model, "feature_importances_"):
            self._feature_importance = {
                col: float(imp)
                for col, imp in zip(
                    X.columns, self._model.feature_importances_
                )
            }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)
