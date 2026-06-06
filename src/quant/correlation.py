from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin


class CorrelationAnalyzer(LoggerMixin):
    @staticmethod
    def calculate_pearson(
        data: pd.DataFrame, window: Optional[int] = None
    ) -> pd.DataFrame:
        if window is not None:
            return data.rolling(window).corr()
        return data.corr()

    @staticmethod
    def calculate_spearman(
        data: pd.DataFrame, window: Optional[int] = None
    ) -> pd.DataFrame:
        if window is not None:
            return data.rolling(window).corr(method="spearman")
        return data.corr(method="spearman")

    @staticmethod
    def calculate_kendall(data: pd.DataFrame) -> pd.DataFrame:
        return data.corr(method="kendall")

    @staticmethod
    def find_highly_correlated(
        corr_matrix: pd.DataFrame,
        threshold: float = 0.8,
    ) -> List[tuple]:
        pairs: List[tuple] = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= threshold:
                    pairs.append((cols[i], cols[j], corr_val))
        return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    @staticmethod
    def calculate_rolling_correlation(
        x: pd.Series,
        y: pd.Series,
        window: int = 20,
    ) -> pd.Series:
        return x.rolling(window).corr(y)

    @staticmethod
    def calculate_correlation_breakdown(
        data: pd.DataFrame,
        lookback: int = 252,
        regime_windows: Optional[Dict[str, int]] = None,
    ) -> Dict[str, pd.DataFrame]:
        if regime_windows is None:
            regime_windows = {
                "short_term": 20,
                "medium_term": 60,
                "long_term": lookback,
            }
        results: Dict[str, pd.DataFrame] = {}
        for name, window in regime_windows.items():
            if len(data) >= window:
                results[name] = data.iloc[-window:].corr()
        return results


class DynamicConditionalCorrelation(LoggerMixin):
    def __init__(
        self,
        decay_factor: float = 0.94,
        initial_cov: Optional[np.ndarray] = None,
    ):
        self.decay_factor = decay_factor
        self._cov_matrix = initial_cov
        self._corr_matrix: Optional[np.ndarray] = None

    def update(self, data: pd.DataFrame) -> np.ndarray:
        returns = data.values
        n = returns.shape[1]
        if self._cov_matrix is None:
            self._cov_matrix = np.cov(returns, rowvar=False)
        for row in returns:
            row = row.reshape(-1, 1)
            self._cov_matrix = (
                self.decay_factor * self._cov_matrix
                + (1 - self.decay_factor) * (row @ row.T)
            )
        diag = np.sqrt(np.diag(self._cov_matrix))
        diag_inv = np.where(diag > 0, 1.0 / diag, 0.0)
        self._corr_matrix = (
            self._cov_matrix * diag_inv[np.newaxis, :]
            * diag_inv[:, np.newaxis]
        )
        return self._corr_matrix

    @property
    def correlation(self) -> Optional[np.ndarray]:
        return self._corr_matrix

    @property
    def covariance(self) -> Optional[np.ndarray]:
        return self._cov_matrix
