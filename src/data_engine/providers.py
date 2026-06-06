from __future__ import annotations

import asyncio
import csv
import io
import json
import random
import time
from abc import ABC
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import aiohttp
import numpy as np
import pandas as pd
from loguru import logger

from src.core.config import ExchangeType, settings
from src.core.exceptions import ConnectionError, DataError, ExchangeError, RateLimitError
from src.core.types import OHLCV, OrderBook, OrderBookLevel, TickData

from .base import DataProvider, DataSourceConfig


class WebSocketDataProvider(DataProvider, ABC):
    def __init__(
        self,
        config: DataSourceConfig,
        ws_url: str,
        reconnect_delay: float = 5.0,
        max_retries: int = 10,
    ) -> None:
        self.config = config
        self.ws_url = ws_url
        self.reconnect_delay = reconnect_delay
        self.max_retries = max_retries
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._connected = False
        self._retry_count = 0
        self._subscriptions: set = set()
        self._message_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=10000)
        self._running = False
        self._listener_task: Optional[asyncio.Task] = None
        self.logger = logger.bind(provider=self.config.name, type="websocket")

    async def connect(self) -> bool:
        if self._connected:
            return True

        try:
            self._session = aiohttp.ClientSession()
            self._ws = await self._session.ws_connect(
                self.ws_url,
                heartbeat=30.0,
                receive_timeout=60.0,
                max_msg_size=0,
            )
            self._connected = True
            self._retry_count = 0
            self._running = True
            self._listener_task = asyncio.create_task(self._message_listener())
            self.logger.info("Connected to WebSocket: {url}", url=self.ws_url)
            return True
        except Exception as e:
            self.logger.error("WebSocket connection failed: {error}", error=str(e))
            raise ConnectionError(f"WebSocket connection to {self.ws_url}: {e}")

    async def disconnect(self) -> bool:
        self._running = False
        if self._listener_task is not None:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass
            self._listener_task = None

        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        if self._session is not None:
            await self._session.close()
            self._session = None

        self._connected = False
        self.logger.info("Disconnected from WebSocket")
        return True

    async def is_connected(self) -> bool:
        if self._ws is None:
            return False
        return not self._ws.closed

    async def _message_listener(self) -> None:
        while self._running and self._ws is not None:
            try:
                msg = await self._ws.receive()
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    await self._message_queue.put(data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    data = json.loads(msg.data.decode())
                    await self._message_queue.put(data)
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    self.logger.warning("WebSocket closed")
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    self.logger.error("WebSocket error: {error}", error=msg.data)
                    break
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error("Message listener error: {error}", error=str(e))
                break

        if self._running:
            await self._reconnect()

    async def _reconnect(self) -> None:
        while self._retry_count < self.max_retries and self._running:
            self._retry_count += 1
            delay = self.reconnect_delay * (2 ** (self._retry_count - 1))
            self.logger.info(
                "Reconnecting in {delay}s (attempt {attempt}/{max})",
                delay=delay,
                attempt=self._retry_count,
                max=self.max_retries,
            )
            await asyncio.sleep(delay)
            try:
                await self.disconnect()
                if await self.connect():
                    for sub in self._subscriptions:
                        await self._subscribe_channel(sub)
                    break
            except Exception as e:
                self.logger.error("Reconnect failed: {error}", error=str(e))

        if self._retry_count >= self.max_retries:
            self.logger.error("Max retries reached, giving up")
            self._running = False

    async def _subscribe_channel(self, channel: str) -> None:
        if self._ws is not None and not self._ws.closed:
            msg = json.dumps({"type": "subscribe", "channel": channel})
            await self._ws.send_str(msg)

    async def subscribe(self, channel: str) -> bool:
        self._subscriptions.add(channel)
        try:
            await self._subscribe_channel(channel)
            return True
        except Exception as e:
            self.logger.error("Subscribe failed: {error}", error=str(e))
            return False

    async def unsubscribe(self, channel: str) -> bool:
        self._subscriptions.discard(channel)
        if self._ws is not None and not self._ws.closed:
            try:
                msg = json.dumps({"type": "unsubscribe", "channel": channel})
                await self._ws.send_str(msg)
                return True
            except Exception as e:
                self.logger.error("Unsubscribe failed: {error}", error=str(e))
        return False

    async def send_message(self, message: Dict[str, Any]) -> bool:
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.send_str(json.dumps(message))
                return True
            except Exception as e:
                self.logger.error("Send failed: {error}", error=str(e))
        return False

    async def get_messages(self, timeout: float = 1.0) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        try:
            while True:
                msg = await asyncio.wait_for(self._message_queue.get(), timeout=timeout)
                messages.append(msg)
        except asyncio.TimeoutError:
            pass
        return messages

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[OHLCV]:
        raise NotImplementedError("WebSocket provider does not support fetch_ohlcv directly")

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        raise NotImplementedError("WebSocket provider does not support fetch_ticker directly")

    async def fetch_order_book(self, symbol: str, depth: int = 10) -> OrderBook:
        raise NotImplementedError("WebSocket provider does not support fetch_order_book directly")

    async def fetch_trades(
        self, symbol: str, since: Optional[datetime] = None, limit: int = 1000
    ) -> List[TickData]:
        raise NotImplementedError("WebSocket provider does not support fetch_trades directly")

    async def fetch_available_symbols(self) -> List[str]:
        return list(self.config.symbols)

    async def get_exchange_name(self) -> str:
        return self.config.exchange


class RESTDataProvider(DataProvider):
    def __init__(
        self,
        config: DataSourceConfig,
        base_url: str,
        timeout: int = 30,
        rate_limit_per_second: int = 10,
    ) -> None:
        self.config = config
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.rate_limit_per_second = rate_limit_per_second
        self._session: Optional[aiohttp.ClientSession] = None
        self._connected = False
        self._last_request_time: float = 0.0
        self._request_semaphore: asyncio.Semaphore = asyncio.Semaphore(10)
        self.logger = logger.bind(provider=self.config.name, type="rest")

    @staticmethod
    def _build_auth_headers(api_key: str, api_secret: str) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if api_key:
            headers["X-API-Key"] = api_key
        if api_secret:
            headers["X-API-Secret"] = api_secret
        return headers

    async def connect(self) -> bool:
        if self._connected:
            return True
        try:
            headers: Dict[str, str] = {
                "User-Agent": "QuantumTradingSystem/1.0",
                "Accept": "application/json",
            }
            if self.config.api_key:
                headers.update(self._build_auth_headers(self.config.api_key, self.config.api_secret))

            self._session = aiohttp.ClientSession(
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.timeout),
            )
            self._connected = True
            self.logger.info("REST client initialized: {url}", url=self.base_url)
            return True
        except Exception as e:
            self.logger.error("REST client initialization failed: {error}", error=str(e))
            raise ConnectionError(f"REST client init: {e}")

    async def disconnect(self) -> bool:
        if self._session is not None:
            await self._session.close()
            self._session = None
        self._connected = False
        self.logger.info("REST client disconnected")
        return True

    async def is_connected(self) -> bool:
        return self._connected and self._session is not None

    async def _rate_limited_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self._session is None:
            raise ConnectionError("REST client not connected")

        now = time.monotonic()
        elapsed = now - self._last_request_time
        min_interval = 1.0 / self.rate_limit_per_second
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        self._last_request_time = time.monotonic()

        url = urljoin(self.base_url, endpoint)
        async with self._request_semaphore:
            try:
                async with self._session.request(method, url, params=params, json=data) as resp:
                    if resp.status == 429:
                        retry_after = int(resp.headers.get("Retry-After", "5"))
                        raise RateLimitError(f"Rate limited, retry after {retry_after}s")

                    resp.raise_for_status()
                    content_type = resp.headers.get("Content-Type", "")
                    if "application/json" in content_type:
                        return await resp.json()
                    text = await resp.text()
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return {"raw": text}

            except aiohttp.ClientResponseError as e:
                raise ExchangeError(f"HTTP {e.status}: {e.message}")
            except aiohttp.ClientError as e:
                raise ConnectionError(f"Request failed: {e}")

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[OHLCV]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since is not None:
            params["since"] = int(since.timestamp() * 1000)

        data = await self._rate_limited_request("GET", "/api/v1/klines", params=params)

        results: List[OHLCV] = []
        for item in data:
            if isinstance(item, list):
                ohlcv = OHLCV(
                    symbol=symbol,
                    exchange=self.config.exchange,
                    timestamp=datetime.fromtimestamp(item[0] / 1000, tz=timezone.utc),
                    open=float(item[1]),
                    high=float(item[2]),
                    low=float(item[3]),
                    close=float(item[4]),
                    volume=float(item[5]),
                )
                results.append(ohlcv)
            elif isinstance(item, dict):
                ohlcv = OHLCV(
                    symbol=symbol,
                    exchange=self.config.exchange,
                    timestamp=datetime.fromisoformat(item.get("timestamp", item.get("time", ""))),
                    open=float(item["open"]),
                    high=float(item["high"]),
                    low=float(item["low"]),
                    close=float(item["close"]),
                    volume=float(item["volume"]),
                )
                results.append(ohlcv)
        return results

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        data = await self._rate_limited_request(
            "GET", "/api/v1/ticker", params={"symbol": symbol}
        )
        return data

    async def fetch_order_book(self, symbol: str, depth: int = 10) -> OrderBook:
        data = await self._rate_limited_request(
            "GET",
            "/api/v1/orderbook",
            params={"symbol": symbol, "depth": depth},
        )

        timestamp = datetime.now(timezone.utc)
        if "timestamp" in data:
            timestamp = datetime.fromtimestamp(data["timestamp"] / 1000, tz=timezone.utc)

        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange=self.config.exchange,
            timestamp=timestamp,
            bids=bids,
            asks=asks,
        )

    async def fetch_trades(
        self, symbol: str, since: Optional[datetime] = None, limit: int = 1000
    ) -> List[TickData]:
        params: Dict[str, Any] = {"symbol": symbol, "limit": min(limit, 1000)}
        if since is not None:
            params["since"] = int(since.timestamp() * 1000)

        data = await self._rate_limited_request("GET", "/api/v1/trades", params=params)

        results: List[TickData] = []
        for item in data:
            if isinstance(item, list):
                trade = TickData(
                    symbol=symbol,
                    exchange=self.config.exchange,
                    timestamp=datetime.fromtimestamp(item[0] / 1000, tz=timezone.utc),
                    price=float(item[1]),
                    volume=float(item[2]),
                    bid=float(item[1]),
                    ask=float(item[1]),
                    trade_id=str(item[3]) if len(item) > 3 else "",
                )
                results.append(trade)
            elif isinstance(item, dict):
                trade = TickData(
                    symbol=symbol,
                    exchange=self.config.exchange,
                    timestamp=datetime.fromisoformat(item.get("timestamp", "")),
                    price=float(item["price"]),
                    volume=float(item.get("volume", item.get("amount", 0))),
                    bid=float(item.get("price", 0)),
                    ask=float(item.get("price", 0)),
                    trade_id=str(item.get("id", "")),
                )
                results.append(trade)
        return results

    async def fetch_available_symbols(self) -> List[str]:
        try:
            data = await self._rate_limited_request("GET", "/api/v1/symbols")
            if isinstance(data, list):
                return [s["symbol"] if isinstance(s, dict) else str(s) for s in data]
            return data.get("symbols", [])
        except Exception as e:
            self.logger.error("Failed to fetch symbols: {error}", error=str(e))
            return list(self.config.symbols)

    async def get_exchange_name(self) -> str:
        return self.config.exchange


class CSVDataProvider(DataProvider):
    def __init__(
        self,
        config: DataSourceConfig,
        data_dir: str = "data/raw",
    ) -> None:
        self.config = config
        self.data_dir = Path(data_dir)
        self._connected = False
        self._file_cache: Dict[str, pd.DataFrame] = {}
        self.logger = logger.bind(provider=self.config.name, type="csv")

    async def connect(self) -> bool:
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.logger.warning("Created data directory: {dir}", dir=self.data_dir)
        self._connected = True
        return True

    async def disconnect(self) -> bool:
        self._file_cache.clear()
        self._connected = False
        return True

    async def is_connected(self) -> bool:
        return self._connected

    def _resolve_file_path(
        self, symbol: str, timeframe: str
    ) -> Path:
        safe_symbol = symbol.replace("/", "_")
        return self.data_dir / f"{self.config.exchange}_{safe_symbol}_{timeframe}.csv"

    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        cache_key = str(file_path)
        if cache_key in self._file_cache:
            return self._file_cache[cache_key]

        if not file_path.exists():
            return pd.DataFrame()

        df = pd.read_csv(file_path, parse_dates=["timestamp"])
        if "timestamp" in df.columns:
            df.set_index("timestamp", inplace=True)
        self._file_cache[cache_key] = df
        return df

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[OHLCV]:
        file_path = self._resolve_file_path(symbol, timeframe)
        df = self._load_csv(file_path)

        if df.empty:
            return []

        if since is not None:
            df = df[df.index >= pd.Timestamp(since)]

        df = df.tail(limit)

        results: List[OHLCV] = []
        for idx, row in df.iterrows():
            ohlcv = OHLCV(
                symbol=symbol,
                exchange=self.config.exchange,
                timestamp=idx.to_pydatetime() if isinstance(idx, pd.Timestamp) else idx,
                open=float(row.get("open", 0)),
                high=float(row.get("high", 0)),
                low=float(row.get("low", 0)),
                close=float(row.get("close", 0)),
                volume=float(row.get("volume", 0)),
            )
            results.append(ohlcv)
        return results

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        df = self._load_csv(self._resolve_file_path(symbol, "1m"))
        if df.empty:
            return {"symbol": symbol, "price": 0.0, "error": "no data"}

        latest = df.iloc[-1]
        return {
            "symbol": symbol,
            "price": float(latest.get("close", 0)),
            "high": float(df["high"].max()),
            "low": float(df["low"].min()),
            "volume": float(df["volume"].sum()),
            "timestamp": str(df.index[-1]),
        }

    async def fetch_order_book(self, symbol: str, depth: int = 10) -> OrderBook:
        return OrderBook(
            symbol=symbol,
            exchange=self.config.exchange,
            timestamp=datetime.now(timezone.utc),
            bids=[],
            asks=[],
        )

    async def fetch_trades(
        self, symbol: str, since: Optional[datetime] = None, limit: int = 1000
    ) -> List[TickData]:
        return []

    async def fetch_available_symbols(self) -> List[str]:
        symbols: set = set()
        for f in self.data_dir.glob(f"{self.config.exchange}_*.csv"):
            parts = f.stem.split("_")
            if len(parts) >= 3:
                symbol = parts[1]
                symbols.add(symbol.replace("_", "/"))
        return list(symbols)

    async def get_exchange_name(self) -> str:
        return self.config.exchange


class SimulatedDataProvider(DataProvider):
    def __init__(
        self,
        config: DataSourceConfig,
        seed: int = 42,
        initial_price: float = 50000.0,
        volatility: float = 0.02,
    ) -> None:
        self.config = config
        self.seed = seed
        self.initial_price = initial_price
        self.volatility = volatility
        self._rng = np.random.default_rng(seed)
        self._prices: Dict[str, float] = {}
        self._connected = False
        self.logger = logger.bind(provider=self.config.name, type="simulated")

    async def connect(self) -> bool:
        for symbol in self.config.symbols:
            self._prices[symbol] = self.initial_price
        self._connected = True
        self.logger.info(
            "Simulated provider initialized with {n} symbols",
            n=len(self.config.symbols),
        )
        return True

    async def disconnect(self) -> bool:
        self._prices.clear()
        self._connected = False
        return True

    async def is_connected(self) -> bool:
        return self._connected

    def _generate_price(self, symbol: str) -> float:
        current = self._prices.get(symbol, self.initial_price)
        drift = 0.0001
        shock = self._rng.normal(0, self.volatility)
        new_price = current * np.exp(drift + shock)
        new_price = max(new_price, current * 0.9)
        new_price = min(new_price, current * 1.1)
        self._prices[symbol] = new_price
        return new_price

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: Optional[datetime] = None,
        limit: int = 1000,
    ) -> List[OHLCV]:
        base_price = self._generate_price(symbol)
        freq_map = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
        interval_seconds = freq_map.get(timeframe, 60)

        now = datetime.now(timezone.utc)
        if since is None:
            since = now - timedelta(seconds=interval_seconds * limit)

        results: List[OHLCV] = []
        current_time = since

        for _ in range(limit):
            if current_time > now:
                break

            open_price = base_price
            high_price = open_price * (1 + abs(self._rng.normal(0, self.volatility / 2)))
            low_price = open_price * (1 - abs(self._rng.normal(0, self.volatility / 2)))
            close_price = self._rng.uniform(low_price, high_price)
            volume = abs(self._rng.normal(100, 30))

            ohlcv = OHLCV(
                symbol=symbol,
                exchange=self.config.exchange,
                timestamp=current_time,
                open=round(open_price, 2),
                high=round(high_price, 2),
                low=round(low_price, 2),
                close=round(close_price, 2),
                volume=round(volume, 4),
            )
            results.append(ohlcv)
            current_time += timedelta(seconds=interval_seconds)
            base_price = close_price

        self._prices[symbol] = base_price
        return results

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        price = self._generate_price(symbol)
        return {
            "symbol": symbol,
            "price": round(price, 2),
            "bid": round(price * 0.999, 2),
            "ask": round(price * 1.001, 2),
            "volume": round(abs(self._rng.normal(1000, 300)), 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    async def fetch_order_book(self, symbol: str, depth: int = 10) -> OrderBook:
        mid_price = self._generate_price(symbol)
        spread = mid_price * 0.001
        now = datetime.now(timezone.utc)

        bids: List[OrderBookLevel] = []
        asks: List[OrderBookLevel] = []

        for i in range(depth):
            bid_price = mid_price - spread * (i + 1)
            ask_price = mid_price + spread * (i + 1)
            bid_size = abs(self._rng.normal(1, 0.3))
            ask_size = abs(self._rng.normal(1, 0.3))
            bids.append(OrderBookLevel(price=round(bid_price, 2), size=round(bid_size, 6)))
            asks.append(OrderBookLevel(price=round(ask_price, 2), size=round(ask_size, 6)))

        return OrderBook(
            symbol=symbol,
            exchange=self.config.exchange,
            timestamp=now,
            bids=bids,
            asks=asks,
        )

    async def fetch_trades(
        self, symbol: str, since: Optional[datetime] = None, limit: int = 1000
    ) -> List[TickData]:
        price = self._generate_price(symbol)
        now = datetime.now(timezone.utc)

        results: List[TickData] = []
        for i in range(limit):
            trade_price = price * (1 + self._rng.normal(0, 0.0001))
            trade = TickData(
                symbol=symbol,
                exchange=self.config.exchange,
                timestamp=now - timedelta(milliseconds=i * 100),
                price=round(trade_price, 2),
                bid=round(trade_price * 0.999, 2),
                ask=round(trade_price * 1.001, 2),
                volume=round(abs(self._rng.normal(0.1, 0.05)), 6),
                trade_id=f"sim_{now.timestamp()}_{i}",
            )
            results.append(trade)
        return results

    async def fetch_available_symbols(self) -> List[str]:
        return list(self.config.symbols)

    async def get_exchange_name(self) -> str:
        return self.config.exchange


def create_provider(
    config: DataSourceConfig,
    ws_url: str = "",
    base_url: str = "",
    data_dir: str = "data/raw",
) -> DataProvider:
    provider_type = config.provider_type.lower()
    if provider_type == "websocket":
        return WebSocketDataProvider(config, ws_url=ws_url)
    elif provider_type == "rest":
        return RESTDataProvider(config, base_url=base_url)
    elif provider_type == "csv":
        return CSVDataProvider(config, data_dir=data_dir)
    elif provider_type == "simulated":
        return SimulatedDataProvider(config)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
