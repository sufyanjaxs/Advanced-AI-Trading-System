# API Reference

## Base URL

When running locally: `http://localhost:8000`

## Endpoints

### System Status

```http
GET /
```

Returns system name, version, and status.

### System Status Detail

```http
GET /api/v1/status
```

Returns detailed system state including portfolio value, open positions, and system health.

### Portfolio

```http
GET /api/v1/portfolio
```

Returns portfolio value, cash balance, open positions, and P&L.

### Positions

```http
GET /api/v1/positions
```

Returns all open positions with entry price, current price, and unrealized P&L.

### Performance

```http
GET /api/v1/performance
```

Returns Sharpe ratio, max drawdown, and trades today.

### Risk Metrics

```http
GET /api/v1/risk
```

Returns VaR (95%), current drawdown, exposure, and circuit breaker status.

### Predictions

```http
GET /api/v1/predictions
```

Returns current model predictions, market regime, and ensemble confidence.

### Equity Curve

```http
GET /api/v1/equity_curve?days=30
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| days | int | 30 | Number of days of equity curve data |

### System Health

```http
GET /api/v1/system/health
```

Returns system health metrics: uptime, active models, memory/CPU usage.

### Trading Control

```http
POST /api/v1/trading/start
POST /api/v1/trading/stop
```

Start or stop the trading engine.

### Recent Trades

```http
GET /api/v1/trades/recent?limit=50
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| limit | int | 50 | Number of recent trades to return |
