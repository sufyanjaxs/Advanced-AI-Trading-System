# Architecture

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         External Data Sources                        │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌──────────┐  ┌─────────┐ │
│  │ Binance │  │ Coinbase│  │  Kraken │  │  WebSocket│  │   CSV   │ │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬─────┘  └────┬────┘ │
└───────┼─────────────┼────────────┼────────────┼──────────────┼──────┘
        └─────────────┼────────────┼────────────┼──────────────┘
                      │            │            │
┌─────────────────────▼────────────▼────────────▼───────────────────┐
│                     Market Data Engine                              │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  WebSocketProvider  │  RESTProvider  │  CSVProvider  │ Sim  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Data Cleaning  │  Validation  │  Normalization  │ Storage  │  │
│  └──────────────────────────────────────────────────────────────┘  │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│                      Feature Engineering                            │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Technical Indicators  │  Statistical  │  Microstructure     │  │
│  │  (RSI, MACD, BB, ATR)  │  (Vol, Skew)  │  (VPIN, OrderFlow) │  │
│  └──────────────────────────────────────────────────────────────┘  │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│                        ML Engine                                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────────┐ │
│  │Traditional│ │   Deep   │ │    RL    │ │      Ensemble        │ │
│  │ XGB,LGBM  │ │ LSTM,GRU │ │PPO,SAC   │ │ Dynamic Weighting   │ │
│  │ CatBoost  │ │Transformer│ │   DQN    │ │ Stacking            │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────────────┘ │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐ │
│  │    Quant     │  │   Signals    │  │     Explainable AI       │ │
│  │  Analysis    │  │  Generation  │  │                          │ │
│  │ ┌──────────┐ │  │ ┌──────────┐ │  │ ┌────────┐ ┌──────────┐ │ │
│  │ │Regime    │ │  │ │Technical │ │  │ │ SHAP   │ │ Trade    │ │ │
│  │ │Detection │ │  │ │ML Pred.  │ │  │ │ LIME   │ │ Rationale│ │ │
│  │ │Stat Arb  │ │  │ │Sentiment │ │  │ │Feature │ │ Explain  │ │ │
│  │ │Volatility│ │  │ │Ensemble  │ │  │ │Import. │ │ Engine   │ │ │
│  │ └──────────┘ │  │ └──────────┘ │  │ └────────┘ └──────────┘ │ │
│  └──────────────┘  └──────────────┘  └──────────────────────────┘ │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│                      Risk Management                                │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────────┐  │
│  │ Position │ │Drawdown  │ │Circuit   │ │  Portfolio Risk     │  │
│  │ Sizing   │ │Control   │ │Breaker   │ │  VaR, Stress Test   │  │
│  │(Kelly)   │ │          │ │          │ │                     │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────────────┘  │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│                ┌─────────────────┐  ┌──────────────────────────┐  │
│                │   Backtester    │  │     Live Trading         │  │
│                │ ┌─────────────┐ │  │ ┌────────────┐ ┌──────┐ │  │
│                │ │Event-Driven │ │  │ │Execution   │ │ OMS  │ │  │
│                │ │Walk-Forward │ │  │ │Engine      │ │Audit │ │  │
│                │ │Monte Carlo  │ │  │ │Smart Route │ │      │ │  │
│                │ └─────────────┘ │  │ └────────────┘ └──────┘ │  │
│                └─────────────────┘  └──────────────────────────┘  │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────────────────┐
│                    Dashboard & Reporting                            │
│  ┌─────────────────────┐  ┌─────────────────────────────────────┐ │
│  │   FastAPI REST API  │  │   Streamlit Real-Time Dashboard     │ │
│  │   /api/v1/*         │  │   P&L, Positions, Risk, AI Insights │ │
│  └─────────────────────┘  └─────────────────────────────────────┘ │
│  ┌──────────────────────────────────────────────────────────────┐ │
│  │  Reporting: Daily / Weekly / Monthly HTML Reports            │ │
│  └──────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Flow

1. **Ingestion** → Market data enters via WebSocket/REST/CSV providers
2. **Cleaning** → Automatic validation, outlier removal, gap filling
3. **Features** → Technical indicators, statistical features, microstructure analysis
4. **Prediction** → ML models generate predictions (traditional, deep learning, RL)
5. **Signals** → Multi-source signals are combined with ensemble weighting
6. **Risk Check** → All signals pass through risk controls (drawdown, VaR, circuit breaker)
7. **Execution** → Orders are routed to exchanges via smart order router
8. **Explanation** → Every trade is logged with SHAP/LIME rationale
9. **Dashboard** → Real-time monitoring via API + Streamlit
10. **Reporting** → Automated daily/weekly/monthly performance reports

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12+ |
| ML/DL | PyTorch, scikit-learn, XGBoost, LightGBM, CatBoost |
| RL | Stable-Baselines3 (PPO, SAC, DQN) |
| Data | pandas, numpy, scipy, statsmodels |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Async | asyncio, aiohttp, websockets |
| Exchange | CCXT |
| Database | PostgreSQL, Redis |
| Container | Docker, Docker Compose |
| XAI | SHAP, LIME |
