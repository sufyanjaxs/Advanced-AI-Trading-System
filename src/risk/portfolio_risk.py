from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.common.helpers import safe_divide


class VaRCalculator(LoggerMixin):
    def __init__(
        self,
        confidence_level: float = 0.95,
        horizon: int = 1,
        method: str = "historical",
    ):
        self.confidence_level = confidence_level
        self.horizon = horizon
        self.method = method

    def calculate(
        self, returns: pd.Series, portfolio_value: float
    ) -> Dict[str, float]:
        if self.method == "historical":
            var = self._historical_var(returns)
        elif self.method == "parametric":
            var = self._parametric_var(returns)
        elif self.method == "monte_carlo":
            var = self._monte_carlo_var(returns)
        else:
            var = self._historical_var(returns)
        var_value = portfolio_value * abs(var)
        return {
            "var_pct": float(abs(var)),
            "var_value": float(var_value),
            "cvar_pct": float(abs(self._conditional_var(returns))),
            "cvar_value": float(portfolio_value * abs(self._conditional_var(returns))),
            "method": self.method,
        }

    def _historical_var(self, returns: pd.Series) -> float:
        if len(returns) < 20:
            return 0.0
        return float(
            np.percentile(
                returns.dropna().values,
                (1 - self.confidence_level) * 100,
            )
        )

    def _parametric_var(self, returns: pd.Series) -> float:
        if len(returns) < 10:
            return 0.0
        mu = returns.mean()
        sigma = returns.std()
        from scipy import stats
        z = stats.norm.ppf(1 - self.confidence_level)
        return float(mu + z * sigma)

    def _monte_carlo_var(self, returns: pd.Series) -> float:
        if len(returns) < 10:
            return 0.0
        mu = returns.mean()
        sigma = returns.std()
        n_simulations = 10000
        np.random.seed(42)
        simulated = np.random.normal(mu, sigma, n_simulations)
        return float(
            np.percentile(simulated, (1 - self.confidence_level) * 100)
        )

    def _conditional_var(self, returns: pd.Series) -> float:
        var = self._historical_var(returns)
        tail = returns[returns <= var]
        if len(tail) == 0:
            return var
        return float(tail.mean())

    def marginal_var(
        self,
        weights: np.ndarray,
        cov_matrix: np.ndarray,
        portfolio_value: float,
    ) -> np.ndarray:
        portfolio_vol = np.sqrt(
            weights.T @ cov_matrix @ weights
        )
        if portfolio_vol == 0:
            return np.zeros_like(weights)
        beta = (cov_matrix @ weights) / (portfolio_vol**2)
        portfolio_var = (
            self._parametric_var_for_portfolio(
                weights, cov_matrix
            )
        )
        return beta * portfolio_var * portfolio_value

    def _parametric_var_for_portfolio(
        self, weights: np.ndarray, cov_matrix: np.ndarray
    ) -> float:
        portfolio_var = weights.T @ cov_matrix @ weights
        portfolio_vol = np.sqrt(portfolio_var)
        from scipy import stats
        z = stats.norm.ppf(1 - self.confidence_level)
        return float(z * portfolio_vol)


class CorrelationMatrix(LoggerMixin):
    @staticmethod
    def calculate(returns: pd.DataFrame) -> pd.DataFrame:
        return returns.corr()

    @staticmethod
    def condition_number(corr_matrix: pd.DataFrame) -> float:
        eigenvalues = np.linalg.eigvalsh(corr_matrix.values)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]
        if len(eigenvalues) == 0:
            return float("inf")
        return float(eigenvalues.max() / eigenvalues.min())


class StressTester(LoggerMixin):
    def __init__(
        self,
        scenarios: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.scenarios = scenarios or {
            "market_crash_2008": {"equity": -0.37, "bond": 0.05, "commodity": -0.20},
            "covid_crash_2020": {"equity": -0.30, "bond": 0.08, "commodity": -0.15},
            "rate_hike": {"equity": -0.10, "bond": -0.05, "commodity": 0.05},
            "inflation_shock": {"equity": -0.15, "bond": -0.10, "commodity": 0.20},
            "flash_crash": {"equity": -0.10, "bond": 0.02, "commodity": -0.05},
        }

    def run(
        self,
        portfolio_weights: Dict[str, float],
    ) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        for scenario, impacts in self.scenarios.items():
            total_impact = 0.0
            for asset, weight in portfolio_weights.items():
                impact = impacts.get(asset, 0.0)
                total_impact += weight * impact
            results[scenario] = {
                "total_impact": total_impact,
                "portfolio_loss_pct": abs(total_impact),
                "severity": "high"
                if abs(total_impact) > 0.2
                else "medium" if abs(total_impact) > 0.1
                else "low",
            }
        return results


class PortfolioRiskManager(LoggerMixin):
    def __init__(
        self,
        var_calculator: Optional[VaRCalculator] = None,
        stress_tester: Optional[StressTester] = None,
        max_correlation: float = 0.8,
        max_concentration_pct: float = 0.25,
    ):
        self.var_calculator = var_calculator or VaRCalculator()
        self.stress_tester = stress_tester or StressTester()
        self.max_correlation = max_correlation
        self.max_concentration_pct = max_concentration_pct

    def assess_portfolio_risk(
        self,
        positions: Dict[str, Dict[str, float]],
        returns: pd.DataFrame,
        portfolio_value: float,
    ) -> Dict[str, Any]:
        weights = np.array([
            pos["value"] / portfolio_value
            for pos in positions.values()
        ])
        cov_matrix = returns.cov().values
        portfolio_vol = np.sqrt(weights.T @ cov_matrix @ weights)
        var_result = self.var_calculator.calculate(
            returns.sum(axis=1), portfolio_value
        )
        portfolio_weights = {
            k: v["value"] / portfolio_value
            for k, v in positions.items()
        }
        stress_results = self.stress_tester.run(portfolio_weights)
        concentration_risk = max(weights) / (
            portfolio_value * self.max_concentration_pct
        )
        return {
            "portfolio_volatility": float(portfolio_vol),
            "var": var_result,
            "stress_tests": stress_results,
            "concentration_ratio": float(max(weights)),
            "concentration_risk_ok": concentration_risk <= 1.0,
            "num_positions": len(positions),
        }
