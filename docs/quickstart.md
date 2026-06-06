# Quick Start Guide

## Prerequisites

- Python 3.12+
- Git
- (Optional) Docker & Docker Compose

## Installation

```bash
# Clone the repository
git clone https://github.com/sufyanjaxs/Advanced-AI-Trading-System.git
cd Advanced-AI-Trading-System

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
# source venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Copy environment configuration
cp .env.example .env
```

## Run the Dashboard

```bash
# Start the API server
python -m src.main --mode dashboard
```

The API will be available at `http://localhost:8000`

Open the interactive API docs at `http://localhost:8000/docs`

## Run the Streamlit Dashboard

```bash
streamlit run src/dashboard/streamlit_app.py --server.port=8501
```

The dashboard will be available at `http://localhost:8501`

## Run a Backtest

```bash
python examples/basic_backtest.py
```

## Run Tests

```bash
pytest tests/ -v
```

## Docker Deployment

```bash
# Start all services
docker-compose up --build

# Services:
# - API: http://localhost:8000
# - Dashboard: http://localhost:8501
# - Redis: localhost:6379
# - PostgreSQL: localhost:5432
```

## Project Setup Script

```bash
python scripts/setup.py
```
