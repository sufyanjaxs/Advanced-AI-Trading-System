from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.common.async_utils import AsyncTaskRunner, GracefulKiller
from src.common.logging import LoggerMixin
from src.core.exceptions import OrderError
from src.core.types import (
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)
from src.live_trading.broker_interface import BrokerInterface


class RetryHandler(LoggerMixin):
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 0.1,
        max_delay: float = 10.0,
        backoff: float = 2.0,
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff = backoff

    async def execute(
        self,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        last_exception: Optional[Exception] = None
        delay = self.base_delay
        for attempt in range(1, self.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries:
                    self.logger.warning(
                        f"Retry {attempt}/{self.max_retries} "
                        f"after error: {e}"
                    )
                    await asyncio.sleep(
                        min(delay, self.max_delay)
                    )
                    delay *= self.backoff
        raise last_exception  # type: ignore[misc]


class SmartOrderRouter(LoggerMixin):
    def __init__(self):
        self._routing_rules: Dict[str, str] = {}

    def register_route(
        self, symbol: str, exchange: str
    ) -> None:
        self._routing_rules[symbol] = exchange

    def route_order(
        self, order: Order, exchanges: Dict[str, BrokerInterface]
    ) -> BrokerInterface:
        preferred = self._routing_rules.get(order.symbol)
        if preferred and preferred in exchanges:
            return exchanges[preferred]
        best_exchange = None
        best_liquidity = -1
        for name, exchange in exchanges.items():
            liquidity = (
                exchange.get_liquidity(order.symbol)
                if hasattr(exchange, "get_liquidity")
                else 0
            )
            if liquidity > best_liquidity:
                best_liquidity = liquidity
                best_exchange = exchange
        if best_exchange is None:
            raise OrderError(f"No exchange available for {order.symbol}")
        return best_exchange


class OrderManager(LoggerMixin):
    def __init__(self):
        self._orders: Dict[str, Order] = {}
        self._order_history: List[Order] = []
        self._lock = asyncio.Lock()

    async def submit_order(
        self, order: Order, broker: BrokerInterface
    ) -> Order:
        async with self._lock:
            self._orders[order.id] = order
            self._order_history.append(order)
        try:
            result = await broker.place_order(order)
            async with self._lock:
                self._orders[order.id] = result
            return result
        except Exception as e:
            order.status = OrderStatus.FAILED
            order.metadata["error"] = str(e)
            async with self._lock:
                self._orders[order.id] = order
            raise

    async def cancel_order(
        self, order_id: str, broker: BrokerInterface
    ) -> bool:
        async with self._lock:
            if order_id not in self._orders:
                return False
        result = await broker.cancel_order(order_id)
        if result:
            async with self._lock:
                self._orders[order_id].status = (
                    OrderStatus.CANCELLED
                )
        return result

    async def get_order(self, order_id: str) -> Optional[Order]:
        async with self._lock:
            return self._orders.get(order_id)

    async def get_open_orders(self) -> List[Order]:
        async with self._lock:
            return [
                o
                for o in self._orders.values()
                if o.status == OrderStatus.OPEN
            ]

    async def update_order(
        self, order_id: str, updates: Dict[str, Any]
    ) -> None:
        async with self._lock:
            if order_id in self._orders:
                for k, v in updates.items():
                    setattr(self._orders[order_id], k, v)

    @property
    def order_count(self) -> int:
        return len(self._orders)


class ExecutionEngine(LoggerMixin):
    def __init__(
        self,
        exchanges: Dict[str, BrokerInterface],
        order_manager: Optional[OrderManager] = None,
        router: Optional[SmartOrderRouter] = None,
        retry_handler: Optional[RetryHandler] = None,
        max_concurrent: int = 10,
    ):
        self.exchanges = exchanges
        self.order_manager = order_manager or OrderManager()
        self.router = router or SmartOrderRouter()
        self.retry_handler = retry_handler or RetryHandler()
        self._task_runner = AsyncTaskRunner(max_concurrent)
        self._killer = GracefulKiller.instance()

    async def start(self) -> None:
        self.logger.info("Execution engine started")

    async def stop(self) -> None:
        await self._task_runner.shutdown()
        self.logger.info("Execution engine stopped")

    async def execute_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[float] = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Order:
        order = Order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            price=price,
            time_in_force=time_in_force,
            metadata=metadata or {},
        )
        broker = self.router.route_order(order, self.exchanges)
        result = await self.retry_handler.execute(
            self.order_manager.submit_order, order, broker
        )
        return result

    async def execute_batch(
        self, orders: List[Order]
    ) -> List[Order]:
        tasks = []
        for order in orders:
            broker = self.router.route_order(order, self.exchanges)
            task = self._task_runner.run(
                self.order_manager.submit_order(order, broker)
            )
            tasks.append(task)
        return await asyncio.gather(
            *tasks, return_exceptions=True
        )

    async def cancel_all_orders(self) -> None:
        open_orders = await self.order_manager.get_open_orders()
        for order in open_orders:
            for broker in self.exchanges.values():
                try:
                    await self.order_manager.cancel_order(
                        order.id, broker
                    )
                except Exception:
                    pass
