from __future__ import annotations

import json
import logging
import logging.config
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.core.config import settings


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "value": str(record.exc_info[1]),
                "traceback": "".join(
                    traceback.format_exception(*record.exc_info)
                ),
            }
        if hasattr(record, "extra_data"):
            log_entry["extra"] = record.extra_data
        return json.dumps(log_entry)


def setup_logging() -> None:
    log_dir = Path(settings.LOG_DIR) if hasattr(settings, 'LOG_DIR') else Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_level = getattr(settings, 'LOG_LEVEL', "INFO").upper()
    log_config: Dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "()": JSONFormatter,
            },
            "standard": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": log_level,
                "formatter": "standard",
                "stream": sys.stdout,
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": log_level,
                "formatter": "json",
                "filename": str(log_dir / "trading.log"),
                "maxBytes": 100 * 1024 * 1024,
                "backupCount": 10,
                "encoding": "utf-8",
            },
            "error_file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "ERROR",
                "formatter": "json",
                "filename": str(log_dir / "error.log"),
                "maxBytes": 100 * 1024 * 1024,
                "backupCount": 10,
                "encoding": "utf-8",
            },
        },
        "root": {
            "handlers": ["console", "file", "error_file"],
            "level": log_level,
        },
        "loggers": {
            "src": {
                "level": log_level,
                "propagate": True,
            },
            "asyncio": {
                "level": "WARNING",
                "propagate": True,
            },
            "websockets": {
                "level": "WARNING",
                "propagate": True,
            },
            "ccxt": {
                "level": "WARNING",
                "propagate": True,
            },
        },
    }
    logging.config.dictConfig(log_config)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class LoggerMixin:
    _logger: Optional[logging.Logger] = None

    @property
    def logger(self) -> logging.Logger:
        if self._logger is None:
            self._logger = get_logger(
                f"{self.__class__.__module__}.{self.__class__.__name__}"
            )
        return self._logger
