from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtester.performance import PerformanceAnalyzer
from src.common.logging import LoggerMixin


class MonteCarloSimulator(LoggerMixin):
    def __init__(
        self,
        n_simulations: int = 10000,
        confidence_level: float = 0.95,
        method: str = "historical",
    ):
        self.n_simulations = n_simulations
        self.confidence_level = confidence_level
        self.method = method
        self._simulations: List[pd.Series] = []

    def simulate(
        self,
        historical_returns: pd.Series,
        initial_capital: float = 100000.0,
        horizon_days: int = 252,
    ) -> Dict[str, Any]:
        if self.method == "historical":
            return self._bootstrap_simulation(
                historical_returns, initial_capital, horizon_days
            )
        elif self.method == "parametric":
            return self._parametric_simulation(
                historical_returns, initial_capital, horizon_days
            )
        else:
            return self._bootstrap_simulation(
                historical_returns, initial_capital, horizon_days
            )

    def _bootstrap_simulation(
        self,
        returns: pd.Series,
        initial_capital: float,
        horizon: int,
    ) -> Dict[str, Any]:
        sim_results: List[float] = []
        self._simulations = []
        for i in range(self.n_simulations):
            sampled = returns.sample(n=horizon, replace=True)
            sampled.index = range(horizon)
            equity = initial_capital * (1 + sampled).cumprod()
            final_value = equity.iloc[-1]
            sim_results.append(final_value)
            self._simulations.append(equity)
        results_array = np.array(sim_results)
        total_returns = results_array / initial_capital - 1
        prob_positive = np.mean(total_returns > 0)
        var = np.percentile(
            total_returns, (1 - self.confidence_level) * 100
        )
        cvar = total_returns[total_returns <= var].mean()
        return {
            "expected_final_value": float(np.mean(results_array)),
            "median_final_value": float(np.median(results_array)),
            "std_final_value": float(np.std(results_array)),
            "expected_return": float(np.mean(total_returns)),
            "median_return": float(np.median(total_returns)),
            "probability_positive": float(prob_positive),
            "var_{:.0%}".format(self.confidence_level): float(var),
            "cvar_{:.0%}".format(self.confidence_level): float(cvar),
            "percentile_5": float(np.percentile(total_returns, 5)),
            "percentile_25": float(np.percentile(total_returns, 25)),
            "percentile_75": float(np.percentile(total_returns, 75)),
            "percentile_95": float(np.percentile(total_returns, 95)),
            "n_simulations": self.n_simulations,
            "method": self.method,
            "horizon_days": horizon,
        }

    def _parametric_simulation(
        self,
        returns: pd.Series,
        initial_capital: float,
        horizon: int,
    ) -> Dict[str, Any]:
        mu = returns.mean()
        sigma = returns.std()
        sim_results: List[float] = []
        self._simulations = []
        for i in range(self.n_simulations):
            sampled = np.random.normal(
                mu, sigma, horizon
            )
            equity = initial_capital * (1 + sampled).cumprod()
            sim_results.append(equity[-1])
            self._simulations.append(
                pd.Series(equity)
            )
        results_array = np.array(sim_results)
        total_returns = results_array / initial_capital - 1
        return {
            "expected_final_value": float(np.mean(results_array)),
            "median_final_value": float(np.median(results_array)),
            "std_final_value": float(np.std(results_array)),
            "expected_return": float(np.mean(total_returns)),
            "probability_positive": float(np.mean(total_returns > 0)),
            "var_95": float(np.percentile(total_returns, 5)),
            "n_simulations": self.n_simulations,
            "method": "parametric",
        }

    def get_equity_percentiles(
        self, percentiles: Optional[List[float]] = None
    ) -> pd.DataFrame:
        if not self._simulations:
            raise RuntimeError("Run simulation first")
        if percentiles is None:
            percentiles = [5, 25, 50, 75, 95]
        sim_matrix = pd.DataFrame(self._simulations).T
        result = pd.DataFrame()
        for p in percentiles:
            result[f"p{p}"] = sim_matrix.quantile(p / 100, axis=1)
        return result
