from __future__ import annotations

import os
import sys
from pathlib import Path


def create_directories() -> None:
    dirs = [
        "data/raw",
        "data/processed",
        "data/models",
        "logs",
        "reports/daily",
        "reports/weekly",
        "reports/monthly",
        "reports/journal",
        "config",
        "notebooks",
        "examples",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"Created: {d}")


def create_env_file() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        example_path = Path(".env.example")
        if example_path.exists():
            content = example_path.read_text()
            env_path.write_text(content)
            print("Created .env from .env.example")


def main() -> None:
    print("Setting up Advanced AI Trading System...")
    create_directories()
    create_env_file()
    print("\nSetup complete!")
    print("\nNext steps:")
    print("1. Edit .env with your configuration")
    print("2. Run: pip install -e .[dev]")
    print("3. Run: pytest tests/ -v")
    print("4. Run: python -m src.main --mode dashboard")


if __name__ == "__main__":
    main()
