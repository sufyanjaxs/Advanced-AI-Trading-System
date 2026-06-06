from __future__ import annotations

import math
import random
import string
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, TypeVar, Union

import numpy as np
import pandas as pd

T = TypeVar("T")


def chunk_list(lst: List[T], chunk_size: int) -> List[List[T]]:
    return [
        lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)
    ]


def flatten_dict(
    d: Dict[str, Any], parent_key: str = "", sep: str = "."
) -> Dict[str, Any]:
    items: List[tuple] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def parse_datetime(value: Union[str, datetime, int, float, None]) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        for fmt in [
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        ]:
            try:
                return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def generate_id(length: int = 16) -> str:
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choices(chars, k=length))


def truncate_string(s: str, max_length: int = 100) -> str:
    if len(s) <= max_length:
        return s
    return s[: max_length - 3] + "..."


def safe_divide(
    numerator: float, denominator: float, default: float = 0.0
) -> float:
    if denominator == 0 or math.isnan(denominator) or math.isinf(denominator):
        return default
    result = numerator / denominator
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def calculate_percentile(
    values: Sequence[float], percentile: float
) -> float:
    if not values:
        return 0.0
    arr = np.array(values)
    return float(np.percentile(arr, percentile))


def weighted_average(
    values: Sequence[float], weights: Sequence[float]
) -> float:
    if not values or not weights:
        return 0.0
    v = np.array(values)
    w = np.array(weights)
    return float(np.average(v, weights=w))


def exponential_moving_average(
    values: Sequence[float], alpha: float
) -> float:
    if not values:
        return 0.0
    arr = np.array(values)
    weights = (1 - alpha) ** np.arange(len(arr) - 1, -1, -1)
    return float(np.average(arr, weights=weights))


def calculate_correlation(
    x: Sequence[float], y: Sequence[float]
) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


class Timer:
    def __init__(self) -> None:
        self._start: float = 0.0
        self._elapsed: float = 0.0
        self._running: bool = False

    def start(self) -> Timer:
        self._start = time.perf_counter()
        self._running = True
        return self

    def stop(self) -> float:
        if self._running:
            self._elapsed = time.perf_counter() - self._start
            self._running = False
        return self._elapsed

    @property
    def elapsed(self) -> float:
        if self._running:
            return time.perf_counter() - self._start
        return self._elapsed

    def __enter__(self) -> Timer:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


class PriceFormatter:
    @staticmethod
    def format_price(price: float, symbol: str = "USD") -> str:
        if price >= 10000:
            return f"{price:,.2f} {symbol}"
        elif price >= 1:
            return f"{price:.4f} {symbol}"
        elif price >= 0.01:
            return f"{price:.6f} {symbol}"
        else:
            return f"{price:.8f} {symbol}"

    @staticmethod
    def format_quantity(qty: float) -> str:
        if qty >= 1000:
            return f"{qty:.4f}"
        elif qty >= 1:
            return f"{qty:.6f}"
        else:
            return f"{qty:.8f}"

    @staticmethod
    def format_percentage(value: float) -> str:
        return f"{value * 100:.2f}%"
