"""Application configuration: loads settings from .env and validates them.

Responsibility: read environment variables ONCE and expose them as constants.
No other file is allowed to call os.getenv directly.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Project root = the folder that contains this file's parent (store-agent/)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
TESTS_DIR = PROJECT_ROOT / "tests"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"

PRODUCTS_FILE = DATA_DIR / "products.json"
ORDERS_FILE = DATA_DIR / "orders.json"
RETURNS_FILE = DATA_DIR / "returns.json"


class ConfigError(Exception):
    """Raised when the configuration is missing or invalid."""


def _load_env() -> None:
    """Load .env from the project root. Missing file is not fatal:
    variables may also come from the real environment (e.g. CI)."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _get_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _get_float(name: str, default: float) -> float:
    raw = _get_str(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a number, got: {raw!r}") from exc


def _get_int(name: str, default: int) -> int:
    raw = _get_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer, got: {raw!r}") from exc


_load_env()

# --- LLM settings -----------------------------------------------------------
LLM_PROVIDER: str = _get_str("LLM_PROVIDER", "openai") or "openai"
LLM_API_KEY: Optional[str] = _get_str("LLM_API_KEY")
LLM_MODEL: str = _get_str("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini"
LLM_BASE_URL: Optional[str] = _get_str("LLM_BASE_URL")
LLM_TIMEOUT_SECONDS: float = _get_float("LLM_TIMEOUT_SECONDS", 30.0)
LLM_TEMPERATURE: float = _get_float("LLM_TEMPERATURE", 0.2)

# --- Agent limits -----------------------------------------------------------
MAX_TOOL_ROUNDS: int = _get_int("MAX_TOOL_ROUNDS", 6)      # max tool-call loops per user message
MAX_HISTORY_MESSAGES: int = _get_int("MAX_HISTORY_MESSAGES", 20)  # conversation memory window
RAG_TOP_K: int = _get_int("RAG_TOP_K", 3)                  # how many chunks to retrieve
EMBEDDING_MODEL: str = _get_str(
    "EMBEDDING_MODEL", "all-MiniLM-L6-v2"                 # good English embedding model
) or "all-MiniLM-L6-v2"
DEBUG: bool = (_get_str("DEBUG", "0") or "0").lower() in ("1", "true", "yes")


def validate() -> None:
    """Validate required configuration. Raises ConfigError with a clear,
    API-key-safe message. Never prints the key itself."""
    if LLM_PROVIDER != "openai":
        raise ConfigError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER!r}. Use 'openai'.")
    if not LLM_API_KEY:
        raise ConfigError(
            "LLM_API_KEY is missing. Copy .env.example to .env and paste your "
            "OpenAI API key into it (never commit .env to git)."
        )
    if not LLM_MODEL:
        raise ConfigError("LLM_MODEL is missing in .env.")
    if LLM_TIMEOUT_SECONDS <= 0:
        raise ConfigError("LLM_TIMEOUT_SECONDS must be a positive number.")
    if not 0 <= LLM_TEMPERATURE <= 2:
        raise ConfigError("LLM_TEMPERATURE must be between 0 and 2.")


def masked_summary() -> str:
    """A debug-friendly summary that hides the API key."""
    key_part = "set (hidden)" if LLM_API_KEY else "MISSING"
    return (
        f"provider={LLM_PROVIDER} model={LLM_MODEL} api_key={key_part} "
        f"base_url={LLM_BASE_URL or 'default'} timeout={LLM_TIMEOUT_SECONDS}s "
        f"temperature={LLM_TEMPERATURE} max_tool_rounds={MAX_TOOL_ROUNDS}"
    )
