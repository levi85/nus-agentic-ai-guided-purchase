"""Runtime settings, read once from the environment (and .env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b")
    judge_model: str = os.getenv("OLLAMA_JUDGE_MODEL", "qwen2.5:7b")
    embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    chroma_dir: Path = _path(os.getenv("CHROMA_PERSIST_DIRECTORY", ".chroma"))
    catalog_db: Path = _path(os.getenv("CATALOG_DB_PATH", "data/catalog.db"))
    # Optional integrations: empty means "use the in-process implementation".
    catalog_mcp_url: str = os.getenv("CATALOG_MCP_URL", "")
    policy_a2a_url: str = os.getenv("POLICY_A2A_URL", "")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    langsmith_tracing: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "guided-purchase")
    max_clarify_rounds: int = int(os.getenv("MAX_CLARIFY_ROUNDS", "3"))
    max_tool_rounds: int = int(os.getenv("MAX_TOOL_ROUNDS", "3"))


settings = Settings()
