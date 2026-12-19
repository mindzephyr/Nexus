"""1024-dimensional text embeddings.

``bge`` is the model the architecture specifies (BGE Large English 1.5, normalised). ``hash`` is a
dependency-free lexical stand-in with the same shape, so the project runs offline without a 1.2 GB
download. It matches shared words, not meaning: use ``bge`` for anything but demos and tests.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

DIM = 1024
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class HashEmbedder:
    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        words = re.findall(r"[a-z0-9]+", text.lower())
        for token in [*words, *(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))]:
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "big") % DIM] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            vector[0] = norm = 1.0
        return [x / norm for x in vector]

    def documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def query(self, text: str) -> list[float]:
        return self._embed(text)


class BgeEmbedder:
    def __init__(self) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError('NEXUS_EMBEDDER=bge needs: pip install -e ".[embeddings]"') from exc
        self._model = TextEmbedding("BAAI/bge-large-en-v1.5")

    def documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts))]

    def query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([BGE_QUERY_PREFIX + text]))).tolist()


def make_embedder(name: str) -> Embedder:
    return BgeEmbedder() if name == "bge" else HashEmbedder()
