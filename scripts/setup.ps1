# One-time setup for Windows (PowerShell). Safe to re-run.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv not found. Install it first:"
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama not found. Install it from https://ollama.com/download and start it, then re-run."
    exit 1
}

Write-Host "==> Installing Python 3.12 + dependencies into .venv"
uv sync --extra dev
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "==> Created .env from .env.example"
}

Write-Host "==> Pulling Ollama models (about 10 GB the first time)"
foreach ($model in @("llama3.1:8b", "qwen3:8b", "nomic-embed-text")) {
    ollama pull $model
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "==> Building indexes and checking the setup"
uv run guided-purchase doctor --deep
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Done. Start the app with:   uv run guided-purchase web     (then open http://127.0.0.1:8080)"
