# Backtesting Engine

Event-driven backtesting with realistic market assumptions.

## Features

- **Tick-level & OHLCV** backtesting modes
- **Walk-forward optimization** for parameter robustness
- **Monte Carlo simulation** for outcome distribution analysis
- **Slippage modeling** with configurable basis points
- **Commission modeling** with percentage or fixed fees

## Performance Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| Sharpe Ratio | (Rp - Rf) / σp | Risk-adjusted return |
| Sortino Ratio | (Rp - Rf) / σd | Downside risk-adjusted return |
| Calmar Ratio | Rp / MDD | Return vs max drawdown |
| Win Rate | Wins / Total | Percentage of profitable trades |
| Profit Factor | Gross Profit / Gross Loss | Ratio of wins to losses |
| Max Drawdown | Peak-to-trough decline | Maximum capital loss |
