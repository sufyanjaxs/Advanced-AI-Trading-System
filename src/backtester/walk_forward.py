from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtester.engine import BacktestConfig, BacktestEngine, BacktestResult
from src.backtester.performance import PerformanceAnalyzer
from src.common.logging import LoggerMixin


class WalkForwardOptimizer(LoggerMixin):
    def __init__(
        self,
        window_size: int = 252,
        step_size: int = 63,
        validation_size: int = 63,
        min_train_size: int = 126,
    ):
        self.window_size = window_size
        self.step_size = step_size
        self.validation_size = validation_size
        self.min_train_size = min_train_size
        self._results: List[Dict[str, Any]] = []

    def optimize(
        self,
        data: Dict[str, pd.DataFrame],
        signal_fn: Callable[..., Any],
        param_grid: List[Dict[str, Any]],
        initial_capital: float = 100000.0,
    ) -> Tuple[Dict[str, Any], BacktestResult]:
        best_params = None
        best_metric = -float("inf")
        best_result = None
        for params in param_grid:
            self.logger.info(
                f"Testing parameters: {params}"
            )
            results = self._walk_forward_test(
                data, signal_fn, params, initial_capital
            )
            avg_sharpe = np.mean(
                [r["sharpe_ratio"] for r in results]
            )
            avg_return = np.mean(
                [r["total_return"] for r in results]
            )
            avg_dd = np.mean([r["max_drawdown"] for r in results])
            composite = avg_sharpe * 0.5 + avg_return * 0.3 - avg_dd * 0.2
            self._results.append(
                {
                    "params": params,
                    "composite_score": composite,
                    "avg_sharpe": avg_sharpe,
                    "avg_return": avg_return,
                    "avg_max_drawdown": avg_dd,
                    "individual_results": results,
                }
            )
            if composite > best_metric:
                best_metric = composite
                best_params = params
                best_result = results[-1].get(
                    "full_result"
                )
        return best_params, best_result

    def _walk_forward_test(
        self,
        data: Dict[str, pd.DataFrame],
        signal_fn: Callable[..., Any],
        params: Dict[str, Any],
        initial_capital: float,
    ) -> List[Dict[str, float]]:
        results = []
        common_index = self._get_common_index(data)
        total_len = len(common_index)
        for start in range(0, total_len - self.window_size - self.validation_size, self.step_size):
            train_end = start + self.window_size
            val_end = train_end + self.validation_size
            if val_end > total_len:
                break
            train_data = self._slice_data(data, common_index[start:train_end])
            val_data = self._slice_data(data, common_index[train_end:val_end])
            config = BacktestConfig(
                initial_capital=initial_capital,
                start_date=common_index[train_end],
                end_date=common_index[val_end - 1],
            )
            engine = BacktestEngine(config)
            result = engine.run(val_data, signal_fn)
            metrics = PerformanceAnalyzer().analyze(
                result.equity_curve,
                [t.pnl for t in result.trades],
            )
            metrics["full_result"] = result
            results.append(metrics)
        return results

    def _get_common_index(
        self, data: Dict[str, pd.DataFrame]
    ) -> pd.DatetimeIndex:
        indices = [df.index for df in data.values()]
        common = indices[0]
        for idx in indices[1:]:
            common = common.intersection(idx)
        return common

    def _slice_data(
        self,
        data: Dict[str, pd.DataFrame],
        index: pd.DatetimeIndex,
    ) -> Dict[str, pd.DataFrame]:
        return {
            k: v.loc[v.index.intersection(index)]
            for k, v in data.items()
        }
