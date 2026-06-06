from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from src.core.types import OHLCV, OrderBook, TickData


class DataProvider(ABC):
    provider_id: str
    connected: bool = False

    @abstractmethod
    async def connect(self) -> bool:
        ...

    @abstractmethod
    async def disconnect(self) -> bool:
        ...

    @abstractmethod
    async def is_connected(self) -> bool:
        ...

    @abstractmethod
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[OHLCV]:
        ...

    @abstractmethod
    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        ...

    @abstractmethod
    async def fetch_order_book(self, symbol: str, depth: int = 10) -> OrderBook:
        ...

    @abstractmethod
    async def fetch_trades(
        self, symbol: str, since: Optional[datetime] = None, limit: int = 1000
    ) -> List[TickData]:
        ...

    @abstractmethod
    async def fetch_available_symbols(self) -> List[str]:
        ...

    @abstractmethod
    async def get_exchange_name(self) -> str:
        ...

    async def __aenter__(self) -> DataProvider:
        await self.connect()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.disconnect()


class DataStore(ABC):
    store_id: str

    @abstractmethod
    async def initialize(self) -> bool:
        ...

    @abstractmethod
    async def close(self) -> bool:
        ...

    @abstractmethod
    async def store_ohlcv(self, data: List[OHLCV]) -> int:
        ...

    @abstractmethod
    async def store_tick(self, data: List[TickData]) -> int:
        ...

    @abstractmethod
    async def store_order_book(self, data: OrderBook) -> bool:
        ...

    @abstractmethod
    async def load_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: datetime,
        until: datetime,
    ) -> List[OHLCV]:
        ...

    @abstractmethod
    async def load_ticks(
        self,
        symbol: str,
        since: datetime,
        until: datetime,
    ) -> List[TickData]:
        ...

    @abstractmethod
    async def load_order_books(
        self,
        symbol: str,
        since: datetime,
        until: datetime,
    ) -> List[OrderBook]:
        ...

    @abstractmethod
    async def delete_older_than(
        self, symbol: str, cutoff: datetime
    ) -> int:
        ...

    @abstractmethod
    async def get_storage_stats(self) -> Dict[str, Any]:
        ...

    async def __aenter__(self) -> DataStore:
        await self.initialize()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


@dataclass
class DataSourceConfig:
    name: str
    exchange: str
    symbols: List[str]
    timeframes: List[str]
    provider_type: str = "rest"
    api_key: str = ""
    api_secret: str = ""
    testnet: bool = True
    rate_limit: int = 10
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataEvent:
    event_type: str
    symbol: str
    exchange: str
    timestamp: datetime
    data: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


class DataTransformer(ABC):
    @abstractmethod
    async def transform(self, data: Any) -> Any:
        ...

    @abstractmethod
    async def transform_batch(self, data: List[Any]) -> List[Any]:
        ...


class DataFilter(ABC):
    @abstractmethod
    async def apply(self, data: Any) -> bool:
        ...


class DataPipelineStage(ABC):
    stage_name: str

    @abstractmethod
    async def process(self, item: DataEvent) -> Optional[DataEvent]:
        ...

    @abstractmethod
    async def process_batch(
        self, items: List[DataEvent]
    ) -> List[DataEvent]:
        ...


class DataPipeline:
    def __init__(self, stages: List[DataPipelineStage]) -> None:
        self.stages = stages
        self.logger = logger.bind(pipeline=True)

    async def execute(self, event: DataEvent) -> Optional[DataEvent]:
        current: Optional[DataEvent] = event
        for stage in self.stages:
            try:
                current = await stage.process(current)
                if current is None:
                    break
            except Exception as e:
                self.logger.error(
                    "Pipeline stage {stage} failed: {error}",
                    stage=stage.stage_name,
                    error=str(e),
                )
                raise
        return current

    async def execute_batch(
        self, events: List[DataEvent]
    ) -> List[DataEvent]:
        results: List[DataEvent] = []
        for event in events:
            result = await self.execute(event)
            if result is not None:
                results.append(result)
        return results


@dataclass
class DataQualityReport:
    symbol: str
    timeframe: str
    total_rows: int
    missing_values: int
    duplicate_rows: int
    outlier_count: int
    gap_count: int
    gap_durations: List[float]
    data_quality_score: float
    first_timestamp: Optional[datetime] = None
    last_timestamp: Optional[datetime] = None
    coverage_pct: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def resample_ticks_to_ohlcv(
    ticks: List[TickData], timeframe: str
) -> List[OHLCV]:
    if not ticks:
        return []

    df = pd.DataFrame(
        [
            {
                "timestamp": t.timestamp,
                "price": t.price,
                "volume": t.volume,
            }
            for t in ticks
        ]
    )
    df.set_index("timestamp", inplace=True)
    freq_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1D",
    }
    freq = freq_map.get(timeframe, "1min")
    resampled = df.resample(freq)
    ohlcv_df = pd.DataFrame(
        {
            "open": resampled["price"].first(),
            "high": resampled["price"].max(),
            "low": resampled["price"].min(),
            "close": resampled["price"].last(),
            "volume": resampled["volume"].sum(),
        }
    )
    ohlcv_df.dropna(inplace=True)
    symbol = ticks[0].symbol
    exchange = ticks[0].exchange
    return [
        OHLCV(
            symbol=symbol,
            exchange=exchange,
            timestamp=idx.to_pydatetime(),
            open=row.open,
            high=row.high,
            low=row.low,
            close=row.close,
            volume=row.volume,
        )
        for idx, row in ohlcv_df.iterrows()
    ]


import pandas as pd
