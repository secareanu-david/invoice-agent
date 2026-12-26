"""Turn text into vectors, on this computer. Texts with a similar meaning get similar vectors."""

from collections.abc import Callable, Sequence
from pathlib import Path

from fastembed import TextEmbedding

# One vector for each text. Tests pass their own function and never load the model.
Embed = Callable[[Sequence[str]], list[list[float]]]


def load_embedder(model_name: str, cache_dir: Path) -> Embed:
    """The first call downloads the model (67 MB). After that it works offline."""
    model = TextEmbedding(model_name, cache_dir=str(cache_dir))

    def embed(texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in model.embed(list(texts))]

    return embed
