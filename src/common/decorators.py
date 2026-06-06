from __future__ import annotations

import asyncio
import functools
import time
from typing import (
    Any,
    Callable,
    Dict,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    ParamSpec,
    Awaitable,
)

from src.core.exceptions import RateLimitError, ValidationError

F = TypeVar("F", bound=Callable[..., Any])
P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_exception: Optional[Exception] = None
            current_delay = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        raise
                    time.sleep(current_delay)
                    current_delay *= backoff
            raise last_exception  # type: ignore[misc]
        return wrapper
    return decorator


def async_retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    def decorator(func: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_exception: Optional[Exception] = None
            current_delay = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        raise
                    await asyncio.sleep(current_delay)
                    current_delay *= backoff
            raise last_exception  # type: ignore[misc]
        return wrapper
    return decorator


def measure_time(func: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        wrapper._last_duration = elapsed  # type: ignore[attr-defined]
        return result
    wrapper._last_duration = 0.0  # type: ignore[attr-defined]
    return wrapper


class circuit_breaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        exceptions: Tuple[Type[Exception], ...] = (Exception,),
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.exceptions = exceptions
        self._failure_count = 0
        self._last_failure_time = 0.0
        self._state = "closed"

    def __call__(self, func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if self._state == "open":
                if time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                    self._state = "half-open"
                else:
                    raise RuntimeError(
                        f"Circuit breaker is OPEN for {func.__name__}"
                    )
            try:
                result = func(*args, **kwargs)
                if self._state == "half-open":
                    self._state = "closed"
                    self._failure_count = 0
                return result
            except self.exceptions:
                self._failure_count += 1
                self._last_failure_time = time.monotonic()
                if self._failure_count >= self.failure_threshold:
                    self._state = "open"
                raise
        return wrapper


def rate_limit(
    max_calls: int = 10, period: float = 1.0
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    calls: list = []

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            now = time.monotonic()
            cutoff = now - period
            while calls and calls[0] < cutoff:
                calls.pop(0)
            if len(calls) >= max_calls:
                raise RateLimitError(
                    f"Rate limit exceeded: {max_calls} calls per {period}s"
                )
            calls.append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def validate_params(
    validators: Dict[str, Callable[[Any], bool]]
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for param_name, validator in validators.items():
                if param_name in kwargs:
                    value = kwargs[param_name]
                else:
                    try:
                        func_params = list(func.__annotations__.keys())
                        param_index = func_params.index(param_name) - 1
                        value = args[param_index] if param_index >= 0 else None
                    except (ValueError, IndexError):
                        continue
                if not validator(value):
                    raise ValidationError(
                        f"Validation failed for parameter '{param_name}': {value}"
                    )
            return func(*args, **kwargs)
        return wrapper
    return decorator
