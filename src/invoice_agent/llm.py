"""The only place where chat models are created.

Settings measured on an RTX 2070 (8 GB) with qwen3.5:4b:
- num_ctx is always explicit: Ollama defaults to 4096 tokens on GPUs under 24 GB.
- Extraction copies values, so it runs without reasoning and at temperature 0.
- The agent reasons before each step; it chose the right reason more often that way.
"""

from typing import Any, Literal

from langchain_ollama import ChatOllama

from invoice_agent.config import get_settings

Role = Literal["extract", "agent"]


class ModelUnavailable(Exception):
    """The model server failed. This says nothing about the invoice: fix the server and retry."""


def chat_model(role: Role, *, check_model: bool = True, **overrides: Any) -> ChatOllama:
    """Overrides are for tests, which replace the network but keep these exact settings."""
    settings = get_settings()
    if role == "extract":
        return ChatOllama(
            model=settings.extract_model,
            base_url=settings.ollama_base_url,
            num_ctx=8192,
            num_predict=3000,
            temperature=0,
            reasoning=False,
            keep_alive="10m",
            validate_model_on_init=check_model,
            **overrides,
        )
    return ChatOllama(
        model=settings.agent_model,
        base_url=settings.ollama_base_url,
        num_ctx=16384,
        num_predict=4000,
        temperature=0.2,
        reasoning=True,
        keep_alive="10m",
        validate_model_on_init=check_model,
        **overrides,
    )
