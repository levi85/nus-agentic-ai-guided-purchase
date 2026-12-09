#!/usr/bin/env bash
# One-time setup for macOS / Linux. Safe to re-run.   Usage:  ./scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it first:  curl -LsSf https://astral.sh/uv/install.sh | sh   (or: brew install uv)"
  exit 1
fi
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama not found. Install it from https://ollama.com/download and start it, then re-run."
  exit 1
fi

echo "==> Installing Python 3.12 + dependencies into .venv"
uv sync --extra dev

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
fi

echo "==> Pulling Ollama models (about 10 GB the first time)"
for model in llama3.1:8b qwen3:8b nomic-embed-text; do
  ollama pull "$model"
done

echo "==> Building indexes and checking the setup"
uv run guided-purchase doctor --deep

echo
echo "Done. Start the app with:   uv run guided-purchase web     (then open http://127.0.0.1:8080)"
