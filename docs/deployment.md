# Deployment Guide

## Option 1: Local Development

```bash
# Install and run directly
pip install -e ".[dev]"
python -m src.main --mode dashboard
streamlit run src/dashboard/streamlit_app.py
```

## Option 2: Docker Compose (Recommended)

```bash
# Build and start all services
docker-compose up --build

# Services:
# - API Server: http://localhost:8000
# - Streamlit Dashboard: http://localhost:8501
# - PostgreSQL: port 5432
# - Redis: port 6379
```

## Option 3: Production Deployment

### Backend API

```bash
# Using uvicorn directly
uvicorn src.dashboard.api:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 4 \
    --log-level info
```

### Frontend Dashboard

```bash
streamlit run src/dashboard/streamlit_app.py \
    --server.port=8501 \
    --server.address=0.0.0.0
```

## Environment Variables

Configure via `.env` file:

```env
LOG_LEVEL=INFO
ENVIRONMENT=production
TRADING_INITIAL_CAPITAL=100000
RISK_MAX_DRAWDOWN=0.20
DATABASE_URL=postgresql://user:pass@localhost:5432/trading_db
REDIS_URL=redis://localhost:6379/0
```

## Cloud Deployment

### AWS EC2 / DigitalOcean Droplet

```bash
# SSH into server
ssh user@your-server

# Install Docker
curl -fsSL https://get.docker.com | sh

# Clone and deploy
git clone https://github.com/sufyanjaxs/Advanced-AI-Trading-System.git
cd Advanced-AI-Trading-System
docker-compose up -d
```
