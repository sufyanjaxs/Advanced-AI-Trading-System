from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.logging import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Advanced AI Trading System"
    )
    parser.add_argument(
        "--mode",
        choices=["backtest", "live", "dashboard", "train"],
        default="dashboard",
        help="Operating mode",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Configuration file path",
    )
    return parser.parse_args()


async def run_backtest() -> None:
    logger = get_logger(__name__)
    logger.info("Running in backtest mode")
    logger.info("Backtest engine ready")


async def run_live() -> None:
    logger = get_logger(__name__)
    logger.info("Running in live trading mode")
    logger.info("Live trading engine ready")


async def run_dashboard() -> None:
    logger = get_logger(__name__)
    logger.info("Starting dashboard...")
    import uvicorn
    uvicorn.run(
        "src.dashboard.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


async def run_training() -> None:
    logger = get_logger(__name__)
    logger.info("Running in training mode")
    logger.info("Training pipeline ready")


async def main() -> None:
    setup_logging()
    logger = get_logger(__name__)
    args = parse_args()
    logger.info(
        f"Advanced AI Trading System starting in {args.mode} mode"
    )
    mode_map = {
        "backtest": run_backtest,
        "live": run_live,
        "dashboard": run_dashboard,
        "train": run_training,
    }
    runner = mode_map.get(args.mode, run_dashboard)
    await runner()


if __name__ == "__main__":
    asyncio.run(main())
