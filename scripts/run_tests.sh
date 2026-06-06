#!/bin/bash
set -e

echo "Running tests..."
python -m pytest tests/ \
    -v \
    --tb=short \
    --junitxml=reports/test_results.xml \
    --cov=src \
    --cov-report=term-missing \
    --cov-report=html:reports/coverage \
    -x \
    --timeout=60

echo "All tests passed!"
