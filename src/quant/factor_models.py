from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.common.logging import LoggerMixin


class FactorModel(ABC, LoggerMixin):
    @abstractmethod
    def fit(self, returns: pd.DataFrame) -> FactorModel:
        pass

    @abstractmethod
    def factor_exposures(self) -> pd.DataFrame:
        pass

    @abstractmethod
    def risk_decomposition(self) -> Dict[str, float]:
        pass


class FamaFrenchModel(FactorModel):
    def __init__(self):
        self._exposures: Optional[pd.DataFrame] = None
        self._residuals: Optional[pd.Series] = None

    def fit(self, returns: pd.DataFrame) -> FamaFrenchModel:
        if not all(
            col in returns.columns
            for col in ["excess_return", "mkt_rf", "smb", "hml", "rmw", "cma"]
        ):
            market_factor = returns.mean(axis=1)
            excess_returns = returns.sub(
                returns.mean(axis=1), axis=0
            )
            self._exposures = excess_returns.T.apply(
                lambda x: np.polyfit(market_factor, x, 1)[0]
            ).to_frame("market_beta")
            return self
        X = returns[["mkt_rf", "smb", "hml", "rmw", "cma"]]
        y = returns["excess_return"]
        coeffs = np.linalg.lstsq(X.values, y.values, rcond=None)[0]
        self._exposures = pd.DataFrame(
            [coeffs],
            columns=["mkt_rf", "smb", "hml", "rmw", "cma"],
            index=[returns.index[-1]],
        )
        self._residuals = y - X @ coeffs
        return self

    def factor_exposures(self) -> pd.DataFrame:
        if self._exposures is None:
            raise RuntimeError("Model must be fitted first")
        return self._exposures

    def risk_decomposition(self) -> Dict[str, float]:
        if self._exposures is None:
            raise RuntimeError("Model must be fitted first")
        exposures = self._exposures.abs().iloc[0]
        total = exposures.sum()
        if total == 0:
            return {}
        return {
            k: v / total for k, v in exposures.to_dict().items()
        }


class PCAFactorModel(FactorModel):
    def __init__(self, n_components: int = 5):
        self.n_components = n_components
        self._pca: Optional[PCA] = None
        self._exposures_df: Optional[pd.DataFrame] = None
        self._components: Optional[np.ndarray] = None

    def fit(self, returns: pd.DataFrame) -> PCAFactorModel:
        standardized = (
            returns - returns.mean()
        ) / returns.std().replace(0, float("inf"))
        self._pca = PCA(n_components=min(self.n_components, returns.shape[1]))
        self._pca.fit(standardized.fillna(0))
        loadings = self._pca.components_.T
        self._exposures_df = pd.DataFrame(
            loadings,
            index=returns.columns,
            columns=[f"PC{i+1}" for i in range(self._pca.n_components_)],
        )
        self._components = self._pca.transform(standardized.fillna(0))
        return self

    def factor_exposures(self) -> pd.DataFrame:
        if self._exposures_df is None:
            raise RuntimeError("Model must be fitted first")
        return self._exposures_df

    def risk_decomposition(self) -> Dict[str, float]:
        if self._pca is None:
            raise RuntimeError("Model must be fitted first")
        explained = self._pca.explained_variance_ratio_
        return {
            f"PC{i+1}": float(explained[i])
            for i in range(len(explained))
        }

    def cumulative_explained_variance(
        self, threshold: float = 0.95
    ) -> int:
        if self._pca is None:
            raise RuntimeError("Model must be fitted first")
        cumsum = np.cumsum(self._pca.explained_variance_ratio_)
        return int(np.searchsorted(cumsum, threshold) + 1)
