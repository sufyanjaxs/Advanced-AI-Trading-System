from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.common.logging import LoggerMixin
from src.core.types import OrderSide, Position


class PositionManager(LoggerMixin):
    def __init__(self):
        self._positions: Dict[str, Position] = {}
        self._position_history: List[Dict[str, Any]] = []

    def open_position(
        self,
        symbol: str,
        size: float,
        entry_price: float,
        side: OrderSide,
        timestamp: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Position:
        position = Position(
            symbol=symbol,
            size=size if side == OrderSide.BUY else -size,
            entry_price=entry_price,
            current_price=entry_price,
            unrealized_pnl=0.0,
            timestamp=timestamp,
            metadata=metadata or {},
        )
        self._positions[symbol] = position
        self._position_history.append(
            {
                "action": "open",
                "symbol": symbol,
                "size": position.size,
                "entry_price": entry_price,
                "timestamp": timestamp,
            }
        )
        return position

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        timestamp: Any,
    ) -> Optional[Dict[str, float]]:
        if symbol not in self._positions:
            return None
        position = self._positions[symbol]
        if position.size > 0:
            pnl = position.size * (exit_price - position.entry_price)
        else:
            pnl = abs(position.size) * (
                position.entry_price - exit_price
            )
        self._position_history.append(
            {
                "action": "close",
                "symbol": symbol,
                "size": position.size,
                "entry_price": position.entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
                "timestamp": timestamp,
            }
        )
        result = {
            "symbol": symbol,
            "pnl": pnl,
            "size": position.size,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "holding_period": (
                timestamp - position.timestamp
            ).total_seconds()
            if hasattr(timestamp, "timestamp") and hasattr(position.timestamp, "timestamp")
            else 0,
        }
        del self._positions[symbol]
        return result

    def update_position(
        self, symbol: str, current_price: float
    ) -> Optional[Position]:
        if symbol not in self._positions:
            return None
        position = self._positions[symbol]
        position.current_price = current_price
        if position.size > 0:
            position.unrealized_pnl = position.size * (
                current_price - position.entry_price
            )
        else:
            position.unrealized_pnl = abs(position.size) * (
                position.entry_price - current_price
            )
        return position

    def get_position(self, symbol: str) -> Optional[Position]:
        return self._positions.get(symbol)

    def get_all_positions(self) -> Dict[str, Position]:
        return dict(self._positions)

    def total_exposure(self) -> float:
        return sum(
            abs(p.size * p.current_price)
            for p in self._positions.values()
        )

    def total_unrealized_pnl(self) -> float:
        return sum(
            p.unrealized_pnl for p in self._positions.values()
        )

    @property
    def position_count(self) -> int:
        return len(self._positions)
