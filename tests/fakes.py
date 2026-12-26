"""A fake Ollama server. Everything above the network is the real code with the real settings."""

import json
import re
import zlib
from collections.abc import Sequence

import httpx

from invoice_agent.datagen.document import InvoiceDocument
from invoice_agent.llm import chat_model


def perfect_answer(doc: InvoiceDocument) -> dict:
    """What the model returns when it reads everything correctly: numbers are strings."""
    answer = doc.model_dump(mode="json")
    for line in answer["lines"]:
        line["quantity"] = str(line["quantity"])
    return answer


class FakeOllama:
    def __init__(self, answer: str = "", *, done_reason: str = "stop", status: int = 200) -> None:
        self.answer = answer
        self.done_reason = done_reason
        self.status = status
        self.requests: list[dict] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "server failure"})
        reply = {
            "model": "fake",
            "created_at": "2026-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": self.answer},
            "done": True,
            "done_reason": self.done_reason,
            "prompt_eval_count": 1000,
            "eval_count": 200,
        }
        return httpx.Response(200, text=json.dumps(reply) + "\n")

    def model(self):
        kwargs = {"transport": httpx.MockTransport(self._handle)}
        return chat_model("extract", check_model=False, async_client_kwargs=kwargs)


class FakeAgent:
    """An agent model that follows a script. Each reply is text or a list of (tool, arguments)."""

    def __init__(self, *replies: str | list[tuple[str, dict]], repeat: bool = False) -> None:
        self.replies = list(replies)
        self.repeat = repeat  # give the last reply forever
        self.requests: list[dict] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        last = self.repeat and len(self.replies) == 1
        reply = self.replies[0] if last else self.replies.pop(0)
        message: dict = {"role": "assistant", "content": reply if isinstance(reply, str) else ""}
        if not isinstance(reply, str):
            message["tool_calls"] = [
                {"function": {"name": name, "arguments": arguments}} for name, arguments in reply
            ]
        body = {
            "model": "fake",
            "created_at": "2026-01-01T00:00:00Z",
            "message": message,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 100,
            "eval_count": 10,
        }
        return httpx.Response(200, text=json.dumps(body) + "\n")

    def model(self):
        kwargs = {"transport": httpx.MockTransport(self._handle)}
        return chat_model("agent", check_model=False, async_client_kwargs=kwargs)


def fake_embed(texts: Sequence[str]) -> list[list[float]]:
    """Texts that share words get similar vectors. Enough to test ranking without a model."""
    vectors = []
    for text in texts:
        vector = [0.0] * 384
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 384] += 1.0
        vectors.append(vector)
    return vectors
