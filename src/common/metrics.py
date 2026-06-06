from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class MetricsCollector:
    def __init__(self, name: str):
        self.name = name
        self._count: int = 0
        self._total_time: float = 0.0
        self._min_time: float = float("inf")
        self._max_time: float = 0.0
        self._values: List[float] = []
        self._errors: int = 0
        self._lock = threading.RLock()

    def record(self, duration: float, error: bool = False) -> None:
        with self._lock:
            self._count += 1
            self._total_time += duration
            self._min_time = min(self._min_time, duration)
            self._max_time = max(self._max_time, duration)
            self._values.append(duration)
            if error:
                self._errors += 1
            if len(self._values) > 10000:
                self._values = self._values[-5000:]

    @property
    def avg_time(self) -> float:
        with self._lock:
            return self._total_time / self._count if self._count else 0.0

    @property
    def p50(self) -> float:
        with self._lock:
            if not self._values:
                return 0.0
            sorted_vals = sorted(self._values)
            return sorted_vals[len(sorted_vals) // 2]

    @property
    def p95(self) -> float:
        with self._lock:
            if not self._values:
                return 0.0
            sorted_vals = sorted(self._values)
            idx = int(len(sorted_vals) * 0.95)
            return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def p99(self) -> float:
        with self._lock:
            if not self._values:
                return 0.0
            sorted_vals = sorted(self._values)
            idx = int(len(sorted_vals) * 0.99)
            return sorted_vals[min(idx, len(sorted_vals) - 1)]

    @property
    def error_rate(self) -> float:
        with self._lock:
            return self._errors / self._count if self._count else 0.0

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "count": self._count,
                "avg": self.avg_time,
                "min": self._min_time if self._count else 0.0,
                "max": self._max_time,
                "p50": self.p50,
                "p95": self.p95,
                "p99": self.p99,
                "errors": self._errors,
                "error_rate": self.error_rate,
            }


class MetricsRegistry:
    _instance: Optional[MetricsRegistry] = None
    _collectors: Dict[str, MetricsCollector] = {}
    _lock = threading.RLock()

    def __new__(cls) -> MetricsRegistry:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_collector(cls, name: str) -> MetricsCollector:
        with cls._lock:
            if name not in cls._collectors:
                cls._collectors[name] = MetricsCollector(name)
            return cls._collectors[name]

    @classmethod
    def snapshot_all(cls) -> Dict[str, Dict[str, Any]]:
        with cls._lock:
            return {
                name: collector.snapshot()
                for name, collector in cls._collectors.items()
            }

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._collectors.clear()


def monitored(name: Optional[str] = None) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        metric_name = name or func.__name__
        collector = MetricsRegistry.get_collector(metric_name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            error = False
            try:
                return func(*args, **kwargs)
            except Exception:
                error = True
                raise
            finally:
                duration = time.perf_counter() - start
                collector.record(duration, error=error)

        return wrapper  # type: ignore[return-value]
    return decorator
