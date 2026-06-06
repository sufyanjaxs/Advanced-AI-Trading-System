# Configuration

## Environment Variables (.env)

```env
# Logging
LOG_LEVEL=INFO
LOG_DIR=logs

# Environment
ENVIRONMENT=development

# Database
DATABASE_URL=postgresql://trading:trading_secret@localhost:5432/trading_db
DATABASE_POOL_SIZE=10
DATABASE_MAX_OVERFLOW=20

# Redis
REDIS_URL=redis://localhost:6379/0

# Trading Configuration
TRADING_INITIAL_CAPITAL=100000
TRADING_MAX_POSITION_SIZE=0.1
TRADING_MAX_LEVERAGE=2.0

# Risk Parameters
RISK_MAX_DRAWDOWN=0.20
RISK_MAX_DAILY_LOSS=0.05
RISK_MAX_POSITION_PCT=0.10
RISK_MAX_LEVERAGE=2.0
RISK_STOP_LOSS_ATR=2.0
RISK_TAKE_PROFIT_ATR=3.0
RISK_KELLY_FRACTION=0.25

# ML Configuration
ML_BATCH_SIZE=64
ML_LEARNING_RATE=0.001
ML_RETRAIN_INTERVAL_HOURS=24

# Dashboard
DASHBOARD_HOST=0.0.0.0
DASHBOARD_PORT=8000

# Security
SECRET_KEY=change-this-to-a-random-secret-key
JWT_SECRET=change-this-to-a-random-jwt-secret
```

## YAML Config (config/config.yaml)

```yaml
environment: "development"
trading:
  initial_capital: 100000.0
  max_position_pct: 0.10
  max_leverage: 2.0
risk:
  max_drawdown: 0.20
  max_daily_loss: 0.05
  kelly_fraction: 0.25
ml:
  models:
    traditional: ["xgboost", "lightgbm", "random_forest"]
    deep_learning: ["lstm", "transformer"]
    reinforcement: ["ppo"]
features:
  technical: true
  statistical: true
```
