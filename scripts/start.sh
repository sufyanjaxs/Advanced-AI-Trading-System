#!/bin/bash
set -e

echo "Starting Advanced AI Trading System..."

# Set environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export ENVIRONMENT="${ENVIRONMENT:-development}"

# Create required directories
mkdir -p data/{raw,processed,models}
mkdir -p logs
mkdir -p reports/{daily,weekly,monthly,journal}

# Function to start services
start_api() {
    echo "Starting API server..."
    uvicorn src.dashboard.api:app \
        --host "${DASHBOARD_HOST:-0.0.0.0}" \
        --port "${DASHBOARD_PORT:-8000}" \
        --reload \
        --log-level info
}

start_streamlit() {
    echo "Starting Streamlit dashboard..."
    streamlit run src/dashboard/streamlit_app.py \
        --server.port=8501 \
        --server.address=0.0.0.0
}

start_trading() {
    echo "Starting trading engine..."
    python -m src.main --mode live
}

# Main
case "${1:-all}" in
    api)
        start_api
        ;;
    streamlit)
        start_streamlit
        ;;
    trading)
        start_trading
        ;;
    all)
        echo "Starting all services..."
        start_api &
        start_streamlit &
        wait
        ;;
    *)
        echo "Usage: $0 {api|streamlit|trading|all}"
        exit 1
        ;;
esac
