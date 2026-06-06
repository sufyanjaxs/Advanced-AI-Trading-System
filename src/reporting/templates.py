from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class ReportTemplate(ABC):
    @abstractmethod
    def render(
        self, report_type: str, context: Dict[str, Any]
    ) -> str:
        pass


class HTMLTemplate(ReportTemplate):
    def render(
        self, report_type: str, context: Dict[str, Any]
    ) -> str:
        metrics_rows = ""
        for key, value in context.get("metrics", {}).items():
            metrics_rows += f"""
            <tr>
                <td style="padding:8px;border-bottom:1px solid #eee;">
                    {key.replace('_', ' ').title()}
                </td>
                <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;">
                    {value}
                </td>
            </tr>"""
        trades_rows = ""
        for trade in context.get("trades", [])[:20]:
            trades_rows += f"""
            <tr>
                <td style="padding:6px;border-bottom:1px solid #f0f0f0;">
                    {trade.get('symbol', '')}
                </td>
                <td style="padding:6px;border-bottom:1px solid #f0f0f0;">
                    {trade.get('side', '')}
                </td>
                <td style="padding:6px;border-bottom:1px solid #f0f0f0;">
                    {trade.get('pnl', 0)}
                </td>
            </tr>"""
        model_rows = ""
        for model, perf in context.get(
            "model_performance", {}
        ).items():
            model_rows += f"""
            <tr>
                <td style="padding:6px;border-bottom:1px solid #f0f0f0;">
                    {model}
                </td>
                <td style="padding:6px;border-bottom:1px solid #f0f0f0;">
                    {perf:.2%}
                </td>
            </tr>"""
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{context.get('title', 'Report')}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 900px; margin: 0 auto; padding: 20px;
            color: #333; background: #fafafa;
        }}
        .header {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px;
        }}
        .header h1 {{ margin: 0; font-size: 28px; }}
        .header p {{ margin: 5px 0 0; opacity: 0.8; }}
        .metrics-grid {{
            display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px; margin-bottom: 30px;
        }}
        .metric-card {{
            background: white; padding: 20px; border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }}
        .metric-card h3 {{ margin: 0 0 5px; font-size: 12px; text-transform: uppercase;
            color: #666; letter-spacing: 0.5px; }}
        .metric-card .value {{ font-size: 24px; font-weight: 600; color: #1a1a2e; }}
        table {{ width: 100%; border-collapse: collapse; background: white;
            border-radius: 10px; overflow: hidden; margin-bottom: 30px; }}
        th {{ background: #1a1a2e; color: white; padding: 10px; text-align: left; }}
        td {{ padding: 10px; }}
        .section {{ margin-bottom: 30px; }}
        .section h2 {{ color: #1a1a2e; margin-bottom: 15px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{context.get('title', 'Trading Report')}</h1>
        <p>Generated: {context.get('generated_at', '')}</p>
        <p>Period: {context.get('period', '')}</p>
    </div>

    <div class="section">
        <h2>Performance Summary</h2>
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>Total Return</h3>
                <div class="value">{metrics_rows.split('Total Return')[1].split('</td>')[0] if 'Total Return' in metrics_rows else 'N/A'}</div>
            </div>
        </div>
        <table>
            <thead><tr><th>Metric</th><th>Value</th></tr></thead>
            <tbody>{metrics_rows}</tbody>
        </table>
    </div>

    <div class="section">
        <h2>Recent Trades</h2>
        <table>
            <thead><tr><th>Symbol</th><th>Side</th><th>P&L</th></tr></thead>
            <tbody>{trades_rows or '<tr><td colspan="3" style="text-align:center;">No trades</td></tr>'}</tbody>
        </table>
    </div>

    <div class="section">
        <h2>Model Performance</h2>
        <table>
            <thead><tr><th>Model</th><th>Accuracy</th></tr></thead>
            <tbody>{model_rows or '<tr><td colspan="2" style="text-align:center;">No models</td></tr>'}</tbody>
        </table>
    </div>

    <footer style="text-align:center;color:#999;margin-top:50px;">
        <p>Advanced AI Trading System - Automated Report</p>
    </footer>
</body>
</html>"""


class MarkdownTemplate(ReportTemplate):
    def render(
        self, report_type: str, context: Dict[str, Any]
    ) -> str:
        lines = [
            f"# {context.get('title', 'Report')}",
            "",
            f"**Generated:** {context.get('generated_at', '')}",
            f"**Period:** {context.get('period', '')}",
            "",
            "## Performance Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ]
        for key, value in context.get("metrics", {}).items():
            lines.append(
                f"| {key.replace('_', ' ').title()} | {value} |"
            )
        lines.extend(
            [
                "",
                "## Recent Trades",
                "",
                "| Symbol | Side | P&L |",
                "|--------|------|-----|",
            ]
        )
        for trade in context.get("trades", [])[:20]:
            lines.append(
                f"| {trade.get('symbol', '')} | "
                f"{trade.get('side', '')} | "
                f"{trade.get('pnl', 0)} |"
            )
        lines.extend(
            [
                "",
                "## Model Performance",
                "",
                "| Model | Accuracy |",
                "|-------|----------|",
            ]
        )
        for model, perf in context.get(
            "model_performance", {}
        ).items():
            lines.append(
                f"| {model} | {perf:.2%} |"
            )
        lines.append(
            "\n---\n*Advanced AI Trading System - Automated Report*"
        )
        return "\n".join(lines)
