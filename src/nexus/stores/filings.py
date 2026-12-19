"""Store 1: SEC filings, chunked by regulatory section and filtered by ticker and time."""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from qdrant_client import QdrantClient, models as q

from nexus.config import Settings
from nexus.stores.embeddings import DIM, Embedder

COLLECTION = "filings_news"
CHUNK_TOKENS, CHUNK_OVERLAP, BATCH_SIZE = 512, 64, 64

_SECTION = re.compile(
    r"^\s*(?:item\s+\d+[a-z]?(?:\.\d+)?[.:]?\s*)?"
    r"(risk factors|management.s discussion (?:and|&) analysis.*|results of operations.*|liquidity.*"
    r"|financial statements.*|legal proceedings|other events|other information|material agreements"
    r"|entry into a material definitive agreement)\s*$",
    re.IGNORECASE,
)


class StoreBusy(RuntimeError):
    pass


def open_qdrant(settings: Settings, local_name: str) -> QdrantClient:
    """Qdrant server when QDRANT_URL is set, otherwise an embedded on-disk store. Each embedded
    store has its own folder because an embedded folder can be opened by one process at a time."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    try:
        return QdrantClient(path=str(settings.var_dir / local_name))
    except RuntimeError as exc:
        if "already accessed" not in str(exc):
            raise
        raise StoreBusy("another nexus process is using the embedded stores; stop it, or run a Qdrant "
                        "server and set QDRANT_URL to allow several processes") from exc


def ensure_collection(
    client: QdrantClient, name: str, indexes: dict[str, q.PayloadSchemaType], remote: bool
) -> None:
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=q.VectorParams(size=DIM, distance=q.Distance.COSINE))
        if remote:  # payload indexes are a no-op in embedded mode
            for field, kind in indexes.items():
                client.create_payload_index(name, field, field_schema=kind)


def chunk_document(text: str) -> list[tuple[str, str]]:
    """Split on section headers first, then into 512-token windows overlapping by 64. Tokens are
    whitespace-delimited; slices of the original text are kept so quotes stay exact substrings."""
    sections: list[tuple[str, list[str]]] = [("Preamble", [])]
    for line in text.splitlines():
        header = _SECTION.match(line)
        if header:
            sections.append((header.group(1).strip().title(), []))
        else:
            sections[-1][1].append(line)
    chunks = []
    for name, lines in sections:
        body = "\n".join(lines).strip()
        spans = [m.span() for m in re.finditer(r"\S+", body)]
        for start in range(0, len(spans), CHUNK_TOKENS - CHUNK_OVERLAP):
            window = spans[start : start + CHUNK_TOKENS]
            chunks.append((name, body[window[0][0] : window[-1][1]]))
            if start + CHUNK_TOKENS >= len(spans):
                break
    return chunks


class FilingStore:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.embedder = embedder
        self.client = open_qdrant(settings, "qdrant_filings")
        ensure_collection(self.client, COLLECTION, {
            "ticker": q.PayloadSchemaType.KEYWORD, "doc_type": q.PayloadSchemaType.KEYWORD,
            "section": q.PayloadSchemaType.KEYWORD, "filed_at": q.PayloadSchemaType.DATETIME,
        }, remote=bool(settings.qdrant_url))

    def close(self) -> None:
        self.client.close()

    async def ingest(self, documents: Iterable[dict[str, Any]]) -> int:
        """Background worker: a producer chunks documents, a consumer embeds and upserts by 64."""
        queue: asyncio.Queue[list[dict[str, Any]] | None] = asyncio.Queue(maxsize=4)

        async def produce() -> None:
            batch: list[dict[str, Any]] = []
            for doc in documents:
                for n, (section, text) in enumerate(chunk_document(doc["text"])):
                    batch.append({
                        "chunk_id": f"{doc['id']}#{n}", "ticker": doc["ticker"], "doc_type": doc["doc_type"],
                        "section": section, "filed_at": doc["filed_at"], "text": text,
                    })
                    if len(batch) == BATCH_SIZE:
                        await queue.put(batch)
                        batch = []
            if batch:
                await queue.put(batch)

        async def consume() -> int:
            total = 0
            while (batch := await queue.get()) is not None:
                vectors = await asyncio.to_thread(self.embedder.documents, [c["text"] for c in batch])
                self.client.upsert(COLLECTION, [
                    q.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])), vector=v, payload=c)
                    for c, v in zip(batch, vectors, strict=True)
                ])
                total += len(batch)
            return total

        async def produce_then_stop() -> None:
            try:
                await produce()
            finally:
                await queue.put(None)

        _, total = await asyncio.gather(produce_then_stop(), consume())
        return total

    def search(
        self, ticker: str, query: str, not_before: datetime, as_of: datetime,
        section: str | None = None, limit: int = 4,
    ) -> list[dict[str, Any]]:
        must: list[Any] = [
            q.FieldCondition(key="ticker", match=q.MatchValue(value=ticker)),
            q.FieldCondition(key="filed_at", range=q.DatetimeRange(gte=not_before, lte=as_of)),
        ]
        if section:
            must.append(q.FieldCondition(key="section", match=q.MatchValue(value=section)))
        hits = self.client.query_points(
            COLLECTION, query=self.embedder.query(query), query_filter=q.Filter(must=must), limit=limit
        ).points
        return [{**(h.payload or {}), "score": round(h.score, 4)} for h in hits]
