"""Settings read from environment variables and the local .env file."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: SecretStr  # owner: creates tables and data, never used by the agent
    reader_password: SecretStr
    writer_password: SecretStr

    ollama_base_url: str = "http://127.0.0.1:11434"
    extract_model: str = "qwen3.5:4b"
    agent_model: str = "qwen3.5:4b"


@lru_cache
def get_settings() -> Settings:
    return Settings()
