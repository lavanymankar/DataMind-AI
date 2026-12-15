"""Application configuration with environment-based secret management."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLE_DIR = DATA_DIR / "samples"
REPORTS_DIR = BASE_DIR / "reports" / "generated"

for _d in (DATA_DIR, UPLOAD_DIR, SAMPLE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DataMind AI"
    app_version: str = "1.0.0"
    built_by: str = "APEX PROGRAMMERS"
    app_env: str = "development"

    database_url: str = f"sqlite:///{(DATA_DIR / 'datamind.db').as_posix()}"
    secret_key: str = Field(default="datamind-dev-ephemeral-secret-key-rotate-in-prod")
    access_token_expire_minutes: int = 720
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
    max_upload_mb: int = 50
    auth_required: bool = False

    # AI Provider configuration
    llm_provider: str = "deterministic"  # deterministic | openai | gemini
    allow_external_llm_data: bool = False
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # Execution engine limits
    agent_timeout_seconds: int = 90
    agent_max_retries: int = 1

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
