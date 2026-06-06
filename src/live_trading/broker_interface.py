from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.common.logging import LoggerMixin
from src.core.types import Order, OrderBook, OrderStatus, OrderType, TickData, TimeInForce


class BrokerInterface(ABC, LoggerMixin):
    @abstractmethod
    async def connect(self) -> bool:
        pass

    @abstractmethod
    async def disconnect(self) -> bool:
        pass

    @abstractmethod
    async def place_order(self, order: Order) -> Order:
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        pass

    @abstractmethod
    async def get_order_status(self, order_id: str) -> OrderStatus:
        pass

    @abstractmethod
    async def get_balance(self) -> Dict[str, float]:
        pass

    @abstractmethod
    async def get_positions(self) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    async def get_ticker(self, symbol: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def get_orderbook(self, symbol: str) -> OrderBook:
        pass


class CCXTBroker(BrokerInterface):
    def __init__(
        self,
        exchange_id: str,
        api_key: str = "",
        api_secret: str = "",
        sandbox: bool = True,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.exchange_id = exchange_id
        self.api_key = api_key
        self.api_secret = api_secret
        self.sandbox = sandbox
        self.config = config or {}
        self._exchange: Any = None

    async def connect(self) -> bool:
        try:
            import ccxt.async_support as ccxt
        except ImportError:
            raise ImportError(
                "CCXT is required. Install with: pip install ccxt"
            )
        exchange_class = getattr(ccxt, self.exchange_id)
        self._exchange = exchange_class(
            {
                "apiKey": self.api_key,
                "secret": self.api_secret,
                "sandbox": self.sandbox,
                **self.config,
            }
        )
        try:
            await self._exchange.load_markets()
            self.logger.info(
                f"Connected to {self.exchange_id}"
            )
            return True
        except Exception as e:
            self.logger.error(
                f"Failed to connect to {self.exchange_id}: {e}"
            )
            return False

    async def disconnect(self) -> bool:
        if self._exchange:
            await self._exchange.close()
        return True

    async def place_order(self, order: Order) -> Order:
        if self._exchange is None:
            raise RuntimeError("Not connected")
        ccxt_order_type = "market" if order.order_type == OrderType.MARKET else "limit"
        ccxt_side = "buy" if order.side == OrderSide.BUY else "sell"
        params: Dict[str, Any] = {}
        result = await self._exchange.create_order(
            symbol=order.symbol,
            type=ccxt_order_type,
            side=ccxt_side,
            amount=order.quantity,
            price=order.price,
            params=params,
        )
        order.status = (
            OrderStatus.FILLED
            if result.get("filled", 0) > 0
            else OrderStatus.OPEN
        )
        order.exchange_order_id = result.get("id", "")
        order.filled_quantity = float(result.get("filled", 0))
        order.avg_price = float(
            result.get("average", order.price or 0)
        )
        return order

    async def cancel_order(self, order_id: str) -> bool:
        if self._exchange is None:
            return False
        try:
            await self._exchange.cancel_order(order_id)
            return True
        except Exception:
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        if self._exchange is None:
            return OrderStatus.UNKNOWN
        result = await self._exchange.fetch_order(order_id)
        status_map = {
            "open": OrderStatus.OPEN,
            "closed": OrderStatus.FILLED,
            "canceled": OrderStatus.CANCELLED,
            "expired": OrderStatus.EXPIRED,
            "rejected": OrderStatus.REJECTED,
        }
        return status_map.get(result.get("status", ""), OrderStatus.UNKNOWN)

    async def get_balance(self) -> Dict[str, float]:
        if self._exchange is None:
            return {}
        balance = await self._exchange.fetch_balance()
        return {
            k: float(v.get("free", 0))
            for k, v in balance.get("free", {}).items()
        }

    async def get_positions(self) -> List[Dict[str, Any]]:
        if self._exchange is None:
            return []
        try:
            return await self._exchange.fetch_positions()
        except Exception:
            return []

    async def get_ticker(self, symbol: str) -> Dict[str, Any]:
        if self._exchange is None:
            return {}
        ticker = await self._exchange.fetch_ticker(symbol)
        return {
            "symbol": ticker.get("symbol", symbol),
            "bid": ticker.get("bid"),
            "ask": ticker.get("ask"),
            "last": ticker.get("last"),
            "volume": ticker.get("baseVolume"),
            "timestamp": ticker.get("timestamp"),
        }

    async def get_orderbook(self, symbol: str) -> OrderBook:
        if self._exchange is None:
            return OrderBook(symbol=symbol)
        ob = await self._exchange.fetch_order_book(symbol)
        return OrderBook(
            symbol=symbol,
            bids=ob.get("bids", []),
            asks=ob.get("asks", []),
            timestamp=ob.get("timestamp"),
        )


class SimulatedBroker(BrokerInterface):
    def __init__(
        self,
        initial_balance: float = 10000.0,
        latency_ms: float = 50.0,
    ):
        self._connected = False
        self._balance: Dict[str, float] = {
            "USD": initial_balance,
            "BTC": 0.0,
            "ETH": 0.0,
        }
        self._latency = latency_ms / 1000.0
        self._positions: List[Dict[str, Any]] = []
        self._order_history: List[Dict[str, Any]] = []

    async def connect(self) -> bool:
        await asyncio.sleep(self._latency)
        self._connected = True
        return True

    async def disconnect(self) -> bool:
        self._connected = False
        return True

    async def place_order(self, order: Order) -> Order:
        await asyncio.sleep(self._latency)
        order.status = OrderStatus.FILLED
        order.filled_quantity = order.quantity
        order.avg_price = order.price or 50000.0
        cost = order.quantity * order.avg_price
        if order.side == OrderSide.BUY:
            if self._balance.get("USD", 0) >= cost:
                self._balance["USD"] -= cost
                base_currency = order.symbol.split("/")[0]
                self._balance[base_currency] = (
                    self._balance.get(base_currency, 0)
                    + order.quantity
                )
        else:
            base_currency = order.symbol.split("/")[0]
            if self._balance.get(base_currency, 0) >= order.quantity:
                self._balance[base_currency] -= order.quantity
                self._balance["USD"] += cost
        self._order_history.append(
            {
                "order_id": order.id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "price": order.avg_price,
                "timestamp": order.timestamp.isoformat(),
            }
        )
        return order

    async def cancel_order(self, order_id: str) -> bool:
        await asyncio.sleep(self._latency * 0.5)
        return True

    async def get_order_status(self, order_id: str) -> OrderStatus:
        await asyncio.sleep(self._latency * 0.3)
        return OrderStatus.FILLED

    async def get_balance(self) -> Dict[str, float]:
        await asyncio.sleep(self._latency * 0.3)
        return dict(self._balance)

    async def get_positions(self) -> List[Dict[str, Any]]:
        await asyncio.sleep(self._latency * 0.3)
        return list(self._positions)

    async def get_ticker(self, symbol: str) -> Dict[str, Any]:
        await asyncio.sleep(self._latency * 0.2)
        import random
        return {
            "symbol": symbol,
            "bid": 50000 + random.uniform(-100, 100),
            "ask": 50100 + random.uniform(-100, 100),
            "last": 50050 + random.uniform(-100, 100),
            "volume": random.uniform(1000, 10000),
            "timestamp": time.time() * 1000,
        }

    async def get_orderbook(
        self, symbol: str
    ) -> OrderBook:
        await asyncio.sleep(self._latency * 0.2)
        import random
        base_price = 50000
        bids = [
            [base_price - i * 10, random.uniform(0.1, 10)]
            for i in range(10)
        ]
        asks = [
            [base_price + i * 10, random.uniform(0.1, 10)]
            for i in range(10)
        ]
        return OrderBook(
            symbol=symbol,
            bids=bids,
            asks=asks,
            timestamp=time.time() * 1000,
        )


import asyncio  # noqa: E402
import time  # noqa: E402
