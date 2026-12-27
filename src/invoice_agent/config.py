"""Settings read from environment variables and the local .env file."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,  # a rejected secret must not be printed
    )

    database_url: SecretStr  # owner: creates tables and data, never used by the agent
    reader_password: SecretStr
    writer_password: SecretStr

    mcp_token: SecretStr = Field(min_length=32)
    mcp_port: int = 9000

    ollama_base_url: str = "http://127.0.0.1:11434"
    extract_model: str = "qwen3.5:4b"
    agent_model: str = "qwen3.5:4b"

    embed_model: str = "BAAI/bge-small-en-v1.5"  # 384 numbers per text, as in doc_chunks
    embed_cache: Path = Path(".cache/fastembed")

    price_tolerance: Decimal = Decimal("1.00")
    vat_rate: Decimal = Decimal("0.19")

    @property
    def reader_url(self) -> str:
        return self._url("reader", self.reader_password)

    @property
    def writer_url(self) -> str:
        return self._url("writer", self.writer_password)

    def _url(self, role: str, password: SecretStr) -> str:
        return make_conninfo(
            self.database_url.get_secret_value(), user=role, password=password.get_secret_value()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
