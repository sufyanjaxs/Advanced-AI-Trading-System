# Advanced AI Trading System

Enterprise-grade algorithmic trading platform with machine learning, quantitative analysis, and institutional risk management.

## Architecture

```
src/
├── core/           # Configuration, types, exceptions
├── common/         # Utilities, caching, logging, metrics
├── data_engine/    # Market data ingestion (WebSocket, REST, CSV)
├── quant/          # Quantitative analysis (regimes, volatility, statarb)
├── ml_engine/      # ML models (XGBoost, LSTM, Transformers, RL)
├── signals/        # Signal generation (technical, ML, sentiment)
├── xai/            # Explainable AI (SHAP, LIME, trade rationale)
├── risk/           # Risk management (VaR, Kelly, circuit breakers)
├── backtester/     # Backtesting engine (walk-forward, Monte Carlo)
├── live_trading/   # Live execution (OMS, smart routing, audit)
├── dashboard/      # Real-time dashboard (FastAPI + Streamlit)
└── reporting/      # Report generation (daily/weekly/monthly)
```

## Features

### Market Data Engine
- Real-time WebSocket streaming
- Multi-exchange support (CCXT)
- Historical data collection
- Automatic data cleaning & validation
- Tick, minute, hourly, daily data

### Machine Learning
- **Traditional:** XGBoost, LightGBM, CatBoost, Random Forest, Extra Trees
- **Deep Learning:** LSTM, GRU, Transformer, Temporal Fusion Transformer, CNN-LSTM
- **Reinforcement Learning:** PPO, SAC, DQN
- **Ensemble:** Dynamic weighting, stacking, online learning

### Quantitative Analysis
- Regime detection (HMM, variance ratio, volatility)
- Volatility forecasting (GARCH, EWMA)
- Statistical arbitrage & cointegration
- Market microstructure (VPIN, order flow)
- Factor models (PCA, Fama-French)

### Risk Management
- Kelly Criterion position sizing
- Value at Risk (VaR, CVaR)
- Dynamic stop-loss & take-profit
- Circuit breakers & emergency shutdown
- Volatility-based exposure control
- Portfolio risk limits

### Backtesting
- Event-driven engine
- Walk-forward optimization
- Monte Carlo simulation
- Slippage & commission modeling
- Comprehensive performance analytics

### Explainable AI
- SHAP & LIME explanations
- Feature importance analysis
- Trade rationale generation
- Model confidence scoring

### Dashboard
- FastAPI REST API
- Streamlit real-time UI
- Live P&L and positions
- Risk metrics & AI insights
- Equity curve & drawdown

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/anomalyco/advanced-ai-trading-system.git
cd advanced-ai-trading-system

# Install dependencies
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env
```

### Configuration

Edit `.env` with your settings:

```env
LOG_LEVEL=INFO
ENVIRONMENT=development
TRADING_INITIAL_CAPITAL=100000
RISK_MAX_DRAWDOWN=0.20
```

### Running

```bash
# Start API server
python -m src.main --mode dashboard

# Or use Docker
docker-compose up
```

### Running Tests

```bash
pytest tests/ -v --tb=short --cov=src
```

## Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# Or build individual services
docker build -f docker/Dockerfile -t trading-system .
docker run -p 8000:8000 trading-system
```

## Security

- API keys stored as encrypted environment variables
- JWT-based authentication
- Rate limiting on all endpoints
- Secure secret management
- Sandbox mode for testing

## Risk Disclaimer

**This software is for educational and research purposes only.** Trading cryptocurrencies and other financial instruments carries significant risk. Past performance does not guarantee future results. Always:

- Use only risk capital you can afford to lose
- Start with small positions in sandbox mode
- Understand that AI/ML models can and will be wrong
- Never rely solely on automated trading systems
- Consult with qualified financial advisors

## License

MIT License - see LICENSE file for details.
