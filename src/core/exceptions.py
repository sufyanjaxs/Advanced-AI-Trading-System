from __future__ import annotations


class QuantumTradingError(Exception):
    """Base exception for the trading system."""

    def __init__(self, message: str, error_code: str = "UNKNOWN") -> None:
        self.error_code = error_code
        super().__init__(f"[{error_code}] {message}")


class ConfigError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="CONFIG")


class DataError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="DATA")


class ExchangeError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="EXCHANGE")


class ConnectionError(ExchangeError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Connection failed: {message}")


class AuthenticationError(ExchangeError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Authentication failed: {message}")


class RateLimitError(ExchangeError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Rate limit exceeded: {message}")


class InsufficientFundsError(ExchangeError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Insufficient funds: {message}")


class OrderError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="ORDER")


class OrderRejectedError(OrderError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Order rejected: {message}")


class OrderTimeoutError(OrderError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Order timeout: {message}")


class PartialFillError(OrderError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Partial fill: {message}")


class RiskError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="RISK")


class MaxDrawdownExceeded(RiskError):
    def __init__(self, current: float, limit: float) -> None:
        super().__init__(
            f"Max drawdown exceeded: {current:.2%} (limit: {limit:.2%})"
        )


class PositionLimitExceeded(RiskError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Position limit exceeded: {message}")


class CircuitBreakerTriggered(RiskError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"Circuit breaker triggered: {reason}")


class MLModelError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="ML")


class ModelNotTrainedError(MLModelError):
    def __init__(self, model_name: str) -> None:
        super().__init__(f"Model '{model_name}' has not been trained yet")


class InferenceError(MLModelError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Inference failed: {message}")


class TrainingError(MLModelError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Training failed: {message}")


class BacktestError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="BACKTEST")


class LookAheadBiasError(BacktestError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Look-ahead bias detected: {message}")


class DataSnoopingError(BacktestError):
    def __init__(self, message: str) -> None:
        super().__init__(f"Data snooping detected: {message}")


class SignalError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="SIGNAL")


class DashboardError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="DASHBOARD")


class ReportingError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="REPORT")


class ValidationError(QuantumTradingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="VALIDATION")
