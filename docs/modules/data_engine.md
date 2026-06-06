# Market Data Engine

Real-time and historical market data ingestion with multi-exchange support.

## Providers

| Provider | Type | Description |
|----------|------|-------------|
| WebSocketDataProvider | Real-time | Live streaming via WebSocket |
| RESTDataProvider | Historical | HTTP API with rate limiting |
| CSVDataProvider | File | Local file-based data loading |
| SimulatedDataProvider | Synthetic | Random walk with realistic microstructure |

## Features

- Multi-exchange architecture (CCXT integration)
- Automatic data cleaning and validation
- Tick, minute, hourly, daily OHLCV aggregation
- Order book and trade data support
- Rate limiting and connection management
