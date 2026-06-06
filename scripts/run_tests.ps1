param(
    [string]$Path = "tests",
    [string]$Report = "reports/test_results.xml"
)

Write-Host "Running tests..." -ForegroundColor Green
python -m pytest $Path `
    -v `
    --tb=short `
    --junitxml=$Report `
    --cov=src `
    --cov-report=term-missing `
    --cov-report=html:reports/coverage `
    -x `
    --timeout=60

if ($LASTEXITCODE -eq 0) {
    Write-Host "All tests passed!" -ForegroundColor Green
} else {
    Write-Host "Some tests failed." -ForegroundColor Red
    exit $LASTEXITCODE
}
