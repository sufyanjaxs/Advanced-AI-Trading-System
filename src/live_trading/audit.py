from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.common.logging import LoggerMixin


class TradeAudit:
    def __init__(
        self,
        trade_id: str,
        symbol: str,
        action: str,
        price: float,
        quantity: float,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.trade_id = trade_id
        self.symbol = symbol
        self.action = action
        self.price = price
        self.quantity = quantity
        self.timestamp = timestamp or datetime.now(timezone.utc)
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "symbol": self.symbol,
            "action": self.action,
            "price": self.price,
            "quantity": self.quantity,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class AuditLogger(LoggerMixin):
    def __init__(
        self,
        log_dir: str = "logs/audit",
        max_file_size: int = 100 * 1024 * 1024,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size = max_file_size
        self._current_file: Optional[Path] = None
        self._current_trades: List[Dict[str, Any]] = []

    def log_trade(self, audit: TradeAudit) -> None:
        trade_dict = audit.to_dict()
        self._current_trades.append(trade_dict)
        self._write_batch()

    def log_trades(self, audits: List[TradeAudit]) -> None:
        for audit in audits:
            self._current_trades.append(audit.to_dict())
        self._write_batch()

    def _write_batch(self) -> None:
        if not self._current_trades:
            return
        batch = self._current_trades
        self._current_trades = []
        file_path = self._get_write_file()
        with open(file_path, "a", encoding="utf-8") as f:
            for trade in batch:
                f.write(json.dumps(trade) + "\n")

    def _get_write_file(self) -> Path:
        if self._current_file is None or self._file_too_large(
            self._current_file
        ):
            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S"
            )
            self._current_file = (
                self.log_dir / f"trades_{timestamp}.jsonl"
            )
        return self._current_file

    def _file_too_large(self, file_path: Path) -> bool:
        if not file_path.exists():
            return False
        return file_path.stat().st_size >= self.max_file_size

    def read_trades(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        trades: List[Dict[str, Any]] = []
        for file_path in sorted(self.log_dir.glob("trades_*.jsonl")):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    trade = json.loads(line.strip())
                    trade_time = datetime.fromisoformat(
                        trade["timestamp"]
                    )
                    if start_date and trade_time < start_date:
                        continue
                    if end_date and trade_time > end_date:
                        continue
                    trades.append(trade)
        return trades

    def get_recent_trades(
        self, n: int = 100
    ) -> List[Dict[str, Any]]:
        all_trades = self.read_trades()
        return all_trades[-n:]
