# Advanced AI Trading System

Enterprise-grade algorithmic trading platform powered by machine learning, quantitative analysis, and institutional risk management.

## Overview

This system is a modular, production-ready trading platform designed for:

- **Quantitative Research**: Statistical analysis, regime detection, market microstructure
- **Machine Learning**: Traditional ML, Deep Learning, and Reinforcement Learning models
- **Risk Management**: Institutional-grade controls (Kelly, VaR, circuit breakers)
- **Live Trading**: Multi-exchange, low-latency execution with smart order routing
- **Explainability**: SHAP/LIME integration for every trade decision

## Key Capabilities

| Feature | Description |
|---------|-------------|
| 12 ML Models | XGBoost, LightGBM, CatBoost, LSTM, GRU, Transformer, TFT, CNN-LSTM, PPO, SAC, DQN |
| Market Data | Real-time WebSocket, REST, CSV ingestion with automatic cleaning |
| Risk Controls | Kelly Criterion, VaR, dynamic stops, circuit breakers, stress testing |
| Backtesting | Event-driven, walk-forward optimization, Monte Carlo simulation |
| Live Trading | Async execution engine, OMS, smart routing, CCXT integration |
| XAI | SHAP, LIME, trade rationale with feature importance per decision |

## Project Structure

```
src/
├── core/           # Configuration, domain types, exceptions
├── common/         # Logging, caching, async utilities, metrics
├── data_engine/    # Market data providers (WebSocket, REST, CSV, Simulated)
├── quant/          # Regime detection, volatility, statarb, microstructure
├── ml_engine/      # All ML models, ensemble, feature pipeline, training
├── signals/        # Technical, ML, sentiment signal generators
├── xai/            # SHAP/LIME explainers, trade rationale engine
├── risk/           # Position sizing, drawdown control, circuit breakers
├── backtester/     # Backtest engine, walk-forward, Monte Carlo
├── live_trading/   # Execution engine, OMS, broker interfaces, audit
├── dashboard/      # FastAPI REST API + Streamlit real-time UI
└── reporting/      # Daily/weekly/monthly HTML report generation
```

## Quick Links

- [Architecture Overview](architecture.md)
- [Quick Start Guide](quickstart.md)
- [Deployment Guide](deployment.md)
- [API Reference](api.md)

## Risk Disclaimer

**This software is for educational and research purposes only.** Trading carries significant financial risk. Past performance does not guarantee future results. Always use risk capital and consult with qualified financial advisors.
