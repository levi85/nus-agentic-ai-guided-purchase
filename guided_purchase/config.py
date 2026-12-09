"""Runtime settings, read from the environment (and `.env` at the project root if present).

Every path is resolved relative to the project root, so the same `.env` works on macOS and Windows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Chroma phones home by default; keep local runs quiet and offline-friendly.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _bool(name: str, default: bool = False) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Models (Ollama only)
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: _env("OLLAMA_CHAT_MODEL", "llama3.1:8b"))
    judge_model: str = field(default_factory=lambda: _env("OLLAMA_JUDGE_MODEL", "qwen3:8b"))
    embed_model: str = field(default_factory=lambda: _env("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "180")))

    # Reference data (committed) and runtime state (git-ignored)
    data_dir: Path = field(default_factory=lambda: _path(_env("GP_DATA_DIR", "data")))
    state_dir: Path = field(default_factory=lambda: _path(_env("GP_STATE_DIR", "var")))

    # Integrations
    mcp_url: str = field(default_factory=lambda: _env("MCP_SERVER_URL", ""))  # empty -> in-process MCP server
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY", ""))
    langsmith_tracing: bool = field(default_factory=lambda: _bool("LANGSMITH_TRACING"))
    langsmith_project: str = field(default_factory=lambda: _env("LANGSMITH_PROJECT", "purchase-guide-agent"))

    # Behaviour knobs
    max_react_rounds: int = field(default_factory=lambda: int(_env("MAX_REACT_ROUNDS", "6")))
    policy_min_relevance: float = field(default_factory=lambda: float(_env("POLICY_MIN_RELEVANCE", "0.45")))
    catalog_min_relevance: float = field(default_factory=lambda: float(_env("CATALOG_MIN_RELEVANCE", "0.55")))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "10")))

    @property
    def policy_manual(self) -> Path:
        return self.data_dir / "policy" / "procurement_manual.md"

    @property
    def catalog_file(self) -> Path:
        return self.data_dir / "catalog.json"

    @property
    def restricted_file(self) -> Path:
        return self.data_dir / "restricted_items.json"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def chroma_dir(self) -> Path:
        return self.state_dir / "chroma"

    @property
    def uploads_dir(self) -> Path:
        return self.state_dir / "uploads"

    @property
    def records_db(self) -> Path:
        return self.state_dir / "records.sqlite"

    @property
    def checkpoint_db(self) -> Path:
        return self.state_dir / "checkpoints.sqlite"


settings = Settings()
