from __future__ import annotations

import pytest
import time
from datetime import datetime, timezone

from src.common.helpers import (
    chunk_list,
    safe_divide,
    Timer,
    calculate_correlation,
    exponential_moving_average,
)
from src.common.cache import TTLCache
from src.common.metrics import MetricsCollector, MetricsRegistry


class TestHelpers:
    def test_chunk_list(self):
        result = chunk_list([1, 2, 3, 4, 5], 2)
        assert result == [[1, 2], [3, 4], [5]]

    def test_safe_divide_normal(self):
        assert safe_divide(10, 2) == 5.0

    def test_safe_divide_zero(self):
        assert safe_divide(10, 0) == 0.0

    def test_timer(self):
        timer = Timer()
        timer.start()
        time.sleep(0.01)
        elapsed = timer.stop()
        assert elapsed > 0.0

    def test_timer_context_manager(self):
        with Timer() as t:
            time.sleep(0.01)
        assert t.elapsed > 0.0

    def test_calculate_correlation(self):
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]
        corr = calculate_correlation(x, y)
        assert abs(corr - 1.0) < 0.001

    def test_ema(self):
        values = [1, 2, 3, 4, 5]
        ema = exponential_moving_average(values, 0.5)
        assert ema > 0


class TestCache:
    def test_ttl_cache(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"
        assert cache.get("nonexistent") is None
        assert "key1" in cache

    def test_cache_expiry(self):
        cache = TTLCache(ttl_seconds=0.1)
        cache.set("key", "value")
        time.sleep(0.15)
        assert cache.get("key") is None

    def test_cache_clear(self):
        cache = TTLCache()
        cache.set("a", 1)
        cache.set("b", 2)
        cache.clear()
        assert cache.size == 0


class TestMetrics:
    def test_collector_record(self):
        collector = MetricsCollector("test")
        collector.record(0.1)
        collector.record(0.2)
        assert collector.count == 2
        assert collector.avg_time == 0.15

    def test_collector_error_rate(self):
        collector = MetricsCollector("test_errors")
        collector.record(0.1, error=True)
        collector.record(0.2, error=False)
        assert collector.error_rate == 0.5

    def test_registry(self):
        collector = MetricsRegistry.get_collector("registry_test")
        collector.record(0.05)
        snapshot = MetricsRegistry.snapshot_all()
        assert "registry_test" in snapshot
