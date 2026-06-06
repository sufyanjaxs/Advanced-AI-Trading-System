from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import LoggerMixin
from src.reporting.templates import HTMLTemplate


@dataclass
class ReportMetrics:
    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0


class ReportGenerator(LoggerMixin):
    def __init__(
        self,
        output_dir: str = "reports",
        template: Optional[Any] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.template = template or HTMLTemplate()

    def generate(
        self,
        report_type: str,
        metrics: ReportMetrics,
        trades: Optional[List[Dict[str, Any]]] = None,
        equity_curve: Optional[pd.Series] = None,
        model_performance: Optional[Dict[str, float]] = None,
        additional_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        context = self._build_context(
            report_type,
            metrics,
            trades,
            equity_curve,
            model_performance,
            additional_data,
        )
        content = self.template.render(report_type, context)
        filename = (
            f"{report_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        )
        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        self.logger.info(f"Report generated: {filepath}")
        return str(filepath)

    def _build_context(
        self,
        report_type: str,
        metrics: ReportMetrics,
        trades: Optional[List[Dict[str, Any]]],
        equity_curve: Optional[pd.Series],
        model_performance: Optional[Dict[str, float]],
        additional_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "title": f"{report_type.title()} Report",
            "report_type": report_type,
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "period": self._get_period(report_type),
            "metrics": {
                "total_return": f"{metrics.total_return:.2%}",
                "sharpe_ratio": f"{metrics.sharpe_ratio:.2f}",
                "sortino_ratio": f"{metrics.sortino_ratio:.2f}",
                "calmar_ratio": f"{metrics.calmar_ratio:.2f}",
                "max_drawdown": f"{metrics.max_drawdown:.2%}",
                "win_rate": f"{metrics.win_rate:.2%}",
                "profit_factor": f"{metrics.profit_factor:.2f}",
                "total_trades": str(metrics.total_trades),
                "avg_win": f"${metrics.avg_win:.2f}",
                "avg_loss": f"${metrics.avg_loss:.2f}",
                "largest_win": f"${metrics.largest_win:.2f}",
                "largest_loss": f"${metrics.largest_loss:.2f}",
            },
            "trades": trades or [],
            "equity_curve": (
                equity_curve.tolist()
                if equity_curve is not None
                else []
            ),
            "model_performance": model_performance or {},
            "additional_data": additional_data or {},
        }

    def _get_period(self, report_type: str) -> str:
        now = datetime.now(timezone.utc)
        if report_type == "daily":
            return now.strftime("%Y-%m-%d")
        elif report_type == "weekly":
            start = now - timedelta(days=now.weekday())
            return f"{start.strftime('%Y-%m-%d')} to {now.strftime('%Y-%m-%d')}"
        elif report_type == "monthly":
            return now.strftime("%Y-%m")
        return ""


class DailyReport(ReportGenerator):
    def __init__(self, output_dir: str = "reports/daily"):
        super().__init__(output_dir)


class WeeklyReport(ReportGenerator):
    def __init__(self, output_dir: str = "reports/weekly"):
        super().__init__(output_dir)


class MonthlyReport(ReportGenerator):
    def __init__(self, output_dir: str = "reports/monthly"):
        super().__init__(output_dir)


class TradeJournal(LoggerMixin):
    def __init__(self, output_dir: str = "reports/journal"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self, trades: List[Dict[str, Any]]
    ) -> str:
        df = pd.DataFrame(trades)
        filename = (
            f"trade_journal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        filepath = self.output_dir / filename
        df.to_csv(filepath, index=False)
        return str(filepath)
