from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

from src.quant.regime_detection import VarianceRatioRegimeDetector, VolatilityRegimeDetector, TrendStrengthRegimeDetector
from src.quant.statistical_arbitrage import HalfLifeCalculator, HurstExponent, ZScoreCalculator
from src.quant.correlation import CorrelationAnalyzer
from src.quant.factor_models import PCAFactorModel


class TestRegimeDetection:
    def test_variance_ratio_detector(self):
        dates = pd.date_range(start="2023-01-01", periods=200, freq="D")
        prices = np.random.randn(200).cumsum() + 100
        data = pd.DataFrame({"close": prices}, index=dates)
        detector = VarianceRatioRegimeDetector(lookback=20)
        regimes = detector.detect(data)
        assert len(regimes) > 0
        assert detector.get_regime_probabilities() is not None

    def test_volatility_regime_detector(self):
        dates = pd.date_range(start="2023-01-01", periods=200, freq="D")
        prices = np.random.randn(200).cumsum() + 100
        data = pd.DataFrame({"close": prices}, index=dates)
        detector = VolatilityRegimeDetector()
        regimes = detector.detect(data)
        assert len(regimes) > 0

    def test_trend_detector(self):
        dates = pd.date_range(start="2023-01-01", periods=200, freq="D")
        trend = np.linspace(0, 10, 200)
        noise = np.random.randn(200) * 0.5
        data = pd.DataFrame({
            "high": 100 + trend + noise + 1,
            "low": 100 + trend + noise - 1,
            "close": 100 + trend + noise,
        }, index=dates)
        detector = TrendStrengthRegimeDetector()
        regimes = detector.detect(data)
        assert len(regimes) > 0


class TestStatisticalArbitrage:
    def test_half_life(self):
        np.random.seed(42)
        spread = pd.Series(np.random.randn(100).cumsum())
        hl = HalfLifeCalculator.calculate(spread)
        assert hl > 0

    def test_hurst_exponent(self):
        np.random.seed(42)
        prices = pd.Series(np.random.randn(200).cumsum() + 100)
        h = HurstExponent.calculate(prices)
        assert 0 < h < 1

    def test_z_score(self):
        spread = pd.Series(np.random.randn(100))
        zs = ZScoreCalculator.calculate(spread, window=20)
        assert len(zs) == 100


class TestCorrelation:
    def test_correlation_matrix(self):
        data = pd.DataFrame(
            np.random.randn(100, 3),
            columns=["A", "B", "C"],
        )
        corr = CorrelationAnalyzer.calculate_pearson(data)
        assert corr.shape == (3, 3)
        assert abs(corr.iloc[0, 0] - 1.0) < 0.001

    def test_highly_correlated(self):
        data = pd.DataFrame({
            "A": np.random.randn(100),
            "B": np.random.randn(100) * 0.1 + np.random.randn(100) * 0.9,
        })
        corr = CorrelationAnalyzer.calculate_pearson(data)
        pairs = CorrelationAnalyzer.find_highly_correlated(corr, 0.5)
        assert isinstance(pairs, list)


class TestFactorModels:
    def test_pca(self):
        returns = pd.DataFrame(
            np.random.randn(200, 5),
            columns=["A", "B", "C", "D", "E"],
        )
        pca = PCAFactorModel(n_components=3)
        pca.fit(returns)
        exposures = pca.factor_exposures()
        assert exposures.shape[1] == 3
        decomp = pca.risk_decomposition()
        assert len(decomp) == 3
