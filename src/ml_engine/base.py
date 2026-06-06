from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import ModelType


@dataclass
class ModelArtifact:
    model_id: str
    model_type: ModelType
    version: str
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metrics: Dict[str, float] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    feature_importance: Optional[Dict[str, float]] = None
    model_data: Optional[bytes] = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> ModelArtifact:
        with open(path, "rb") as f:
            return pickle.load(f)


class ModelRegistry(LoggerMixin):
    def __init__(self, storage_path: Optional[Path] = None):
        self._models: Dict[str, ModelArtifact] = {}
        self._storage_path = storage_path or Path("data/models")
        self._storage_path.mkdir(parents=True, exist_ok=True)

    def register(self, artifact: ModelArtifact) -> None:
        self._models[artifact.model_id] = artifact
        self._persist(artifact)

    def get(self, model_id: str) -> Optional[ModelArtifact]:
        if model_id in self._models:
            return self._models[model_id]
        file_path = self._storage_path / f"{model_id}.pkl"
        if file_path.exists():
            artifact = ModelArtifact.load(file_path)
            self._models[model_id] = artifact
            return artifact
        return None

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "model_id": a.model_id,
                "model_type": a.model_type.value,
                "version": a.version,
                "created_at": a.created_at.isoformat(),
                "metrics": a.metrics,
            }
            for a in self._models.values()
        ]

    def get_best_model(
        self, metric: str = "sharpe_ratio"
    ) -> Optional[ModelArtifact]:
        valid = [
            a for a in self._models.values() if metric in a.metrics
        ]
        if not valid:
            return None
        return max(valid, key=lambda a: a.metrics[metric])

    def _persist(self, artifact: ModelArtifact) -> None:
        file_path = self._storage_path / f"{artifact.model_id}.pkl"
        artifact.save(file_path)


class BaseModel(ABC, LoggerMixin):
    def __init__(
        self,
        model_type: ModelType,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ):
        self.model_type = model_type
        self.hyperparameters = hyperparameters or {}
        self._model: Any = None
        self._fitted = False
        self._feature_importance: Optional[Dict[str, float]] = None
        self._metrics: Dict[str, float] = {}

    @abstractmethod
    def _build_model(self) -> Any:
        pass

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> BaseModel:
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)
        preds = self.predict(X)
        return np.column_stack([1 - preds, preds])

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def metrics(self) -> Dict[str, float]:
        return self._metrics

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        return self._feature_importance

    def to_artifact(
        self, model_id: str, version: str = "1.0.0"
    ) -> ModelArtifact:
        return ModelArtifact(
            model_id=model_id,
            model_type=self.model_type,
            version=version,
            hyperparameters=self.hyperparameters,
            metrics=self._metrics,
            feature_importance=self._feature_importance,
        )
