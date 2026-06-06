# Live Trading Engine

## Architecture

Multi-threaded, asynchronous execution engine for production trading.

## Components

- **Execution Engine**: Async order execution with retry logic
- **Order Manager**: Centralized order tracking and lifecycle
- **Smart Order Router**: Routes orders to best available exchange
- **Retry Handler**: Exponential backoff with configurable max retries
- **Audit Logger**: JSON-line trade journal with rotation

## Broker Interfaces

| Interface | Description |
|-----------|-------------|
| CCXTBroker | Real exchange connectivity via CCXT |
| SimulatedBroker | Paper trading with configurable latency |

## Features

- Multi-threaded async architecture
- Automatic failure recovery
- Comprehensive audit trail
- Real-time position tracking
