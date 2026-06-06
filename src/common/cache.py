from __future__ import annotations

import functools
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class TTLCache:
    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 1000):
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._cache:
                return None
            value, expiry = self._cache[key]
            if time.monotonic() > expiry:
                del self._cache[key]
                return None
            return value

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            expiry = time.monotonic() + (ttl if ttl is not None else self._ttl)
            if len(self._cache) >= self._max_size:
                oldest_key = min(
                    self._cache.keys(),
                    key=lambda k: self._cache[k][1],
                )
                del self._cache[oldest_key]
            self._cache[key] = (value, expiry)

    def delete(self, key: str) -> bool:
        with self._lock:
            return bool(self._cache.pop(key, None))

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)


class AsyncTTLCache:
    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 1000):
        self._cache = TTLCache(ttl_seconds, max_size)

    async def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key)

    async def set(
        self, key: str, value: Any, ttl: Optional[float] = None
    ) -> None:
        self._cache.set(key, value, ttl)

    async def delete(self, key: str) -> bool:
        return self._cache.delete(key)

    async def clear(self) -> None:
        self._cache.clear()


def cached(
    ttl_seconds: float = 300.0, max_size: int = 1000, key_func: Optional[Callable[..., str]] = None
) -> Callable[[F], F]:
    cache = TTLCache(ttl_seconds, max_size)

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = f"{func.__name__}:{args}:{sorted(kwargs.items())}"
            result = cache.get(cache_key)
            if result is not None:
                return result
            result = func(*args, **kwargs)
            cache.set(cache_key, result)
            return result
        return wrapper  # type: ignore[return-value]
    return decorator
