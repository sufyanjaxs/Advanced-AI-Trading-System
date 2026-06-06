from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    BACKTEST = "backtest"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ExchangeType(str, Enum):
    BINANCE = "binance"
    COINBASE = "coinbase"
    KRAKEN = "kraken"
    FTX = "ftx"
    BYBIT = "bybit"
    OKX = "okx"
    SIMULATED = "simulated"


class DataFrequency(str, Enum):
    TICK = "tick"
    MINUTE = "1m"
    FIVE_MINUTE = "5m"
    FIFTEEN_MINUTE = "15m"
    THIRTY_MINUTE = "30m"
    HOURLY = "1h"
    FOUR_HOUR = "4h"
    DAILY = "1d"
    WEEKLY = "1w"


class MlModelType(str, Enum):
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    RANDOM_FOREST = "random_forest"
    EXTRA_TREES = "extra_trees"
    LSTM = "lstm"
    GRU = "gru"
    TRANSFORMER = "transformer"
    TEMPORAL_FUSION = "temporal_fusion"
    CNN_LSTM = "cnn_lstm"
    PPO = "ppo"
    SAC = "sac"
    DQN = "dqn"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    PENDING = "pending"
    OPEN = "open"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TradingMode(str, Enum):
    LIVE = "live"
    PAPER = "paper"
    BACKTEST = "backtest"
    DRY_RUN = "dry_run"


class CircuitBreakerState(str, Enum):
    NORMAL = "normal"
    TRIGGERED = "triggered"
    HALTED = "halted"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Quantum Trading System"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = True
    LOG_LEVEL: LogLevel = LogLevel.INFO
    LOG_FORMAT: str = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} | {message}"
    LOG_PATH: str = "logs"

    # Data Engine
    DATA_DIR: str = "data"
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    MODEL_DIR: str = "data/models"
    TICK_BATCH_SIZE: int = 10000
    MAX_DATA_RETENTION_DAYS: int = 365
    ENABLE_REALTIME: bool = True
    WEBSOCKET_RECONNECT_DELAY: float = 5.0
    WEBSOCKET_MAX_RETRIES: int = 10
    HISTORICAL_DATA_CHUNK_SIZE: int = 100000

    # Exchange Configuration
    EXCHANGES: Dict[str, Dict[str, str | bool]] = {
        "binance": {
            "api_key": "",
            "api_secret": "",
            "testnet": True,
        },
        "coinbase": {
            "api_key": "",
            "api_secret": "",
            "testnet": True,
        },
    }
    DEFAULT_EXCHANGE: ExchangeType = ExchangeType.SIMULATED
    PAPER_TRADING_ENABLED: bool = True
    CONNECTION_TIMEOUT: int = 30
    RATE_LIMIT_ENABLED: bool = True
    MAX_REQUESTS_PER_SECOND: int = 10

    # ML Engine
    ML_MODELS: List[str] = [
        "xgboost",
        "lightgbm",
        "catboost",
        "lstm",
        "gru",
    ]
    ENABLE_DEEP_LEARNING: bool = True
    ENABLE_REINFORCEMENT_LEARNING: bool = False
    MODEL_RETRAIN_INTERVAL_HOURS: int = 24
    ONLINE_LEARNING_ENABLED: bool = True
    ENSEMBLE_WEIGHT_UPDATE_INTERVAL: int = 100
    GPU_ENABLED: bool = False
    DEVICE: str = "cpu"
    RANDOM_SEED: int = 42
    BATCH_SIZE: int = 256
    LEARNING_RATE: float = 0.001
    N_EPOCHS: int = 100
    EARLY_STOPPING_PATIENCE: int = 10
    VALIDATION_SPLIT: float = 0.2
    TEST_SPLIT: float = 0.1
    N_FOLDS: int = 5
    HYPERPARAMETER_TUNING: bool = True
    N_TRIALS: int = 50

    # Risk Management
    MAX_POSITION_SIZE_PCT: float = 0.25
    MAX_PORTFOLIO_RISK_PCT: float = 0.02
    MAX_DRAWDOWN_PCT: float = 0.25
    MAX_LEVERAGE: float = 2.0
    KELLY_FRACTION: float = 0.25
    VOLATILITY_WINDOW: int = 20
    VAR_CONFIDENCE_LEVEL: float = 0.95
    STOP_LOSS_ATR_MULTIPLIER: float = 2.0
    TAKE_PROFIT_ATR_MULTIPLIER: float = 4.0
    TRAILING_STOP_ACTIVATION_PCT: float = 0.02
    CIRCUIT_BREAKER_DRAWDOWN: float = 0.15
    CIRCUIT_BREAKER_LOSS_STREAK: int = 5
    CIRCUIT_BREAKER_VOLATILITY: float = 0.05
    EMERGENCY_SHUTDOWN_ENABLED: bool = True
    DAILY_LOSS_LIMIT_PCT: float = 0.05
    POSITION_CONCENTRATION_LIMIT_PCT: float = 0.10
    CORRELATION_RISK_LIMIT: float = 0.70

    # Backtesting
    BACKTEST_START_DATE: str = "2020-01-01"
    BACKTEST_END_DATE: str = "2024-01-01"
    BACKTEST_INITIAL_CAPITAL: float = 100_000.0
    BACKTEST_COMMISSION_PCT: float = 0.001
    BACKTEST_SLIPPAGE_PCT: float = 0.0005
    BACKTEST_SLIPPAGE_MODEL: str = "linear"
    WALK_FORWARD_WINDOW: int = 252
    WALK_FORWARD_STEP: int = 63
    MONTE_CARLO_RUNS: int = 1000
    MONTE_CARLO_CONFIDENCE: float = 0.95
    ENABLE_SHORT_SELLING: bool = True
    ENABLE_MARGIN: bool = False

    # Live Trading
    TRADING_MODE: TradingMode = TradingMode.PAPER
    MAX_OPEN_TRADES: int = 10
    MAX_ORDERS_PER_SECOND: int = 5
    ORDER_RETRY_MAX_ATTEMPTS: int = 3
    ORDER_RETRY_DELAY_SECONDS: float = 1.0
    ORDER_TIMEOUT_SECONDS: int = 30
    EXECUTION_ENGINE_THREADS: int = 4
    AUDIT_LOG_ENABLED: bool = True
    AUDIT_LOG_PATH: str = "logs/audit"
    HEALTH_CHECK_INTERVAL: int = 10

    # Dashboard
    DASHBOARD_HOST: str = "0.0.0.0"
    DASHBOARD_PORT: int = 8080
    DASHBOARD_REFRESH_INTERVAL: int = 1000
    STREAMLIT_PORT: int = 8501
    ENABLE_LIVE_DASHBOARD: bool = True
    DASHBOARD_AUTH_ENABLED: bool = True
    DASHBOARD_USERNAME: str = "admin"
    DASHBOARD_PASSWORD_HASH: str = ""

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    API_TIMEOUT: int = 60
    API_MAX_REQUESTS: int = 100
    API_RATE_LIMIT_WINDOW: int = 60
    CORS_ORIGINS: List[str] = ["*"]
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_MINUTES: int = 60
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///data/trading.db"
    REDIS_URL: str = "redis://localhost:6379/0"
    ENABLE_CACHE: bool = True
    CACHE_TTL_SECONDS: int = 300
    DB_ECHO: bool = False
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # Notification
    ENABLE_EMAIL_ALERTS: bool = False
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    ALERT_EMAIL_FROM: str = ""
    ALERT_EMAIL_TO: List[str] = []
    ENABLE_SLACK_ALERTS: bool = False
    SLACK_WEBHOOK_URL: str = ""
    ENABLE_TELEGRAM_ALERTS: bool = False
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""

    # Sentiment Analysis
    ENABLE_SENTIMENT: bool = False
    NEWS_API_KEY: str = ""
    TWITTER_API_KEY: str = ""
    TWITTER_API_SECRET: str = ""
    SENTIMENT_UPDATE_INTERVAL_MINUTES: int = 15

    # Performance
    ENABLE_PROFILING: bool = False
    PROFILING_OUTPUT: str = "logs/profiling"
    VECTORIZED_OPERATIONS: bool = True
    NUMBA_ENABLED: bool = True
    MEMORY_CACHE_SIZE_MB: int = 1024

    # Symbol Configuration
    TRADING_SYMBOLS: List[str] = [
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "BNB/USDT",
        "AVAX/USDT",
    ]
    WATCH_SYMBOLS: List[str] = [
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "BNB/USDT",
        "AVAX/USDT",
        "LINK/USDT",
        "DOT/USDT",
        "MATIC/USDT",
        "ATOM/USDT",
        "UNI/USDT",
    ]
    QUOTE_CURRENCY: str = "USDT"

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def is_backtest(self) -> bool:
        return self.TRADING_MODE == TradingMode.BACKTEST

    @property
    def data_path(self) -> Path:
        return Path(self.DATA_DIR)

    @property
    def models_path(self) -> Path:
        return Path(self.MODEL_DIR)

    @property
    def logs_path(self) -> Path:
        return Path(self.LOG_PATH)


settings = Settings()


class TradingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TRADING_", env_file=".env")

    SYMBOLS: List[str] = Field(default_factory=lambda: settings.TRADING_SYMBOLS)
    INITIAL_CAPITAL: float = 100_000.0
    MAX_POSITIONS: int = 5
    REBALANCE_INTERVAL: str = "1d"
    COMMISSION_MODEL: str = "percentage"
    COMMISSION_RATE: float = 0.001
    SLIPPAGE_MODEL: str = "percentage"
    SLIPPAGE_RATE: float = 0.0005


class RiskConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RISK_", env_file=".env")

    MAX_DRAWDOWN: float = 0.25
    MAX_LEVERAGE: float = 2.0
    MAX_POSITION_SIZE: float = 0.25
    KELLY_FRACTION: float = 0.25
    STOP_LOSS_ATR: float = 2.0
    TAKE_PROFIT_ATR: float = 4.0
    VAR_CONFIDENCE: float = 0.95
    DAILY_LOSS_LIMIT: float = 0.05
    CORRELATION_LIMIT: float = 0.70
    CONCENTRATION_LIMIT: float = 0.10


trading_config = TradingConfig()
risk_config = RiskConfig()
