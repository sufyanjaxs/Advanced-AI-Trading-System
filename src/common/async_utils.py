from __future__ import annotations

import asyncio
import signal
from typing import (
    Any,
    Awaitable,
    Callable,
    Coroutine,
    List,
    Optional,
    Set,
    TypeVar,
)

T = TypeVar("T")


class GracefulKiller:
    _instance: Optional[GracefulKiller] = None

    def __init__(self) -> None:
        self._shutdown_requested = False
        self._shutdown_callbacks: List[Callable[[], Awaitable[None]]] = []
        if GracefulKiller._instance is None:
            GracefulKiller._instance = self

    @classmethod
    def instance(cls) -> GracefulKiller:
        if cls._instance is None:
            cls._instance = GracefulKiller()
        return cls._instance

    def register_shutdown_callback(
        self, callback: Callable[[], Awaitable[None]]
    ) -> None:
        self._shutdown_callbacks.append(callback)

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_requested

    async def shutdown(self) -> None:
        self._shutdown_requested = True
        for callback in self._shutdown_callbacks:
            try:
                await callback()
            except Exception:
                pass


class PeriodicTask:
    def __init__(
        self,
        interval: float,
        callback: Callable[..., Awaitable[None]],
        *args: Any,
        **kwargs: Any,
    ):
        self._interval = interval
        self._callback = callback
        self._args = args
        self._kwargs = kwargs
        self._task: Optional[asyncio.Task[None]] = None
        self._running = False

    async def _run(self) -> None:
        self._running = True
        killer = GracefulKiller.instance()
        while not killer.shutdown_requested:
            try:
                await self._callback(*self._args, **self._kwargs)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(self._interval)
        self._running = False

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._running = False


class AsyncTaskRunner:
    def __init__(self, max_concurrent: int = 10):
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._tasks: Set[asyncio.Task[Any]] = set()

    async def run(self, coro: Coroutine[Any, Any, T]) -> T:
        async with self._semaphore:
            task = asyncio.create_task(coro)
            self._tasks.add(task)
            try:
                result = await task
                return result
            finally:
                self._tasks.discard(task)

    async def run_batch(
        self, coros: List[Coroutine[Any, Any, T]]
    ) -> List[T]:
        results: List[T] = []
        for coro in coros:
            result = await self.run(coro)
            results.append(result)
        return results

    async def shutdown(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()


async def async_concurrent_map(
    func: Callable[[T], Awaitable[Any]],
    items: List[T],
    max_concurrent: int = 10,
) -> List[Any]:
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _worker(item: T) -> Any:
        async with semaphore:
            return await func(item)

    tasks = [asyncio.create_task(_worker(item)) for item in items]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [
        r for r in results if not isinstance(r, Exception)
    ]


def async_rate_limiter(
    max_calls: int = 10, period: float = 1.0
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    calls: List[float] = []

    def decorator(
        func: Callable[..., Awaitable[T]]
    ) -> Callable[..., Awaitable[T]]:
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            now = time.monotonic()
            cutoff = now - period
            while calls and calls[0] < cutoff:
                calls.pop(0)
            if len(calls) >= max_calls:
                wait_time = calls[0] + period - now
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
            calls.append(time.monotonic())
            return await func(*args, **kwargs)
        return wrapper
    return decorator


import time  # noqa: E402 - needed for async_rate_limiter
