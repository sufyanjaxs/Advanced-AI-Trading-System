param(
    [ValidateSet("api", "streamlit", "trading", "all")]
    [string]$Service = "all"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$env:PYTHONPATH;$(Get-Location)"

Write-Host "Starting Advanced AI Trading System..." -ForegroundColor Green

# Create required directories
@("data/raw", "data/processed", "data/models", "logs", "reports/daily", "reports/weekly", "reports/monthly", "reports/journal") | ForEach-Object {
    if (-not (Test-Path $_)) {
        New-Item -ItemType Directory -Path $_ -Force | Out-Null
    }
}

function Start-Api {
    Write-Host "Starting API server..." -ForegroundColor Yellow
    uvicorn src.dashboard.api:app --host 0.0.0.0 --port 8000 --reload
}

function Start-Streamlit {
    Write-Host "Starting Streamlit dashboard..." -ForegroundColor Yellow
    streamlit run src/dashboard/streamlit_app.py --server.port=8501 --server.address=0.0.0.0
}

switch ($Service) {
    "api" { Start-Api }
    "streamlit" { Start-Streamlit }
    "all" {
        Write-Host "Starting all services..." -ForegroundColor Green
        $apiJob = Start-Job -ScriptBlock { uvicorn src.dashboard.api:app --host 0.0.0.0 --port 8000 }
        $streamlitJob = Start-Job -ScriptBlock { streamlit run src/dashboard/streamlit_app.py --server.port=8501 --server.address=0.0.0.0 }
        Write-Host "API: http://localhost:8000" -ForegroundColor Cyan
        Write-Host "Dashboard: http://localhost:8501" -ForegroundColor Cyan
        Wait-Job $apiJob, $streamlitJob
    }
}
